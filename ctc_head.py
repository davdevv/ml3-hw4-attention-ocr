import argparse
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from rapidfuzz.distance.Levenshtein import distance

from model import ALPHABET
from train import choose_device


class CTCHead(nn.Module):
    def __init__(self, width=192, layers=2, input_channels=256, input_columns=15):
        super().__init__()
        self.input_channels = input_channels
        self.input_columns = input_columns
        self.norm = nn.LayerNorm(input_channels)
        self.project = nn.Linear(input_channels, width)
        self.position = nn.Parameter(torch.empty(1, 30, width))
        nn.init.trunc_normal_(self.position, std=.02)
        layer = nn.TransformerEncoderLayer(width, 6, width * 2, .1, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.output = nn.Linear(width, len(ALPHABET) + 1)
        for block in self.encoder.layers:
            for parameter in block.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)

    def forward(self, features):
        sequence = features.reshape(-1, self.input_channels, self.input_columns).transpose(1, 2)
        sequence = self.project(self.norm(sequence))
        sequence = F.interpolate(sequence.transpose(1, 2), size=30, mode='linear', align_corners=False).transpose(1, 2)
        return self.output(self.encoder(sequence + self.position)).log_softmax(-1)


def encode_targets(labels):
    lengths = torch.tensor([len(label) for label in labels], dtype=torch.long)
    targets = torch.zeros(len(labels), int(lengths.max()), dtype=torch.long)
    for index, label in enumerate(labels):
        targets[index, :len(label)] = torch.tensor([ALPHABET.index(char) + 1 for char in label])
    return targets, lengths


def decode_greedy(log_probs):
    return [''.join(ALPHABET[token - 1] for token, _ in itertools.groupby(row) if token)
            for row in log_probs.argmax(-1).tolist()]


@torch.inference_mode()
def predict(model, features, device, batch_size=256):
    model.eval()
    return torch.cat([model(torch.from_numpy(np.asarray(features[start:start + batch_size])).to(device)).cpu()
                      for start in range(0, len(features), batch_size)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='runs/ctc_head')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--features', default='runs/reference_search/reference_vectors.npy')
    parser.add_argument('--full-data', action='store_true')
    parser.add_argument('--init-from')
    parser.add_argument('--learning-rate', type=float, default=.001)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(4096)
    np.random.seed(4096)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    assert not (run / 'history.json').exists()
    records = pd.read_csv('data/split.csv', dtype=str)
    signature = json.loads(Path(args.features).with_suffix('.json').read_text())
    assert signature['records_sha256'] == hashlib.sha256(records.to_csv(index=False).encode()).hexdigest()
    assert signature['split_sha256'] == hashlib.sha256(Path('data/split.csv').read_bytes()).hexdigest()
    assert signature['checkpoint_sha256'] == hashlib.sha256(Path('runs/strong/best.pt').read_bytes()).hexdigest()
    source = torch.load('runs/strong/best.pt', map_location='cpu', weights_only=True)
    assert not source['signature'].get('validation_used_for_training', False)
    del source
    features = np.load(args.features, mmap_mode='c')
    train_ids = np.flatnonzero(records.split.eq('train').to_numpy())
    val_ids = np.flatnonzero(records.split.eq('validation').to_numpy())
    assert len(train_ids) == 21033 and len(val_ids) == 3506
    assert not set(records.iloc[train_ids].group_id) & set(records.iloc[val_ids].group_id)
    if args.full_data:
        assert args.init_from
        train_ids = np.arange(len(records))
    targets, lengths = encode_targets(records.label.tolist())
    device = choose_device(args.device)
    channels, columns = signature.get('input_channels', 256), signature.get('input_columns', 15)
    assert features.shape == (len(records), channels * columns)
    model = CTCHead(input_channels=channels, input_columns=columns).to(device)
    initial_digest = None
    if args.init_from:
        initial = torch.load(args.init_from, map_location='cpu', weights_only=True)
        assert initial['signature']['checkpoint_sha256'] == signature['checkpoint_sha256']
        assert initial['signature']['split_sha256'] == signature['split_sha256']
        if not args.full_data:
            assert not initial['signature']['validation_used_for_training']
        model.load_state_dict(initial['model'])
        initial_digest = hashlib.sha256(Path(args.init_from).read_bytes()).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    criterion = nn.CTCLoss(blank=0, zero_infinity=False)
    config = {'width': 192, 'layers': 2, 'input_channels': channels, 'input_columns': columns,
              'epochs': args.epochs, 'batch_size': args.batch_size,
              'seed': 4096, 'learning_rate': args.learning_rate, 'weight_decay': .01,
              'frozen_encoder': 'runs/strong/best.pt', 'features': args.features,
              'loss_device': 'cpu', 'model_device': str(device)}
    signature = {**signature, 'validation_used_for_training': args.full_data, 'training_images': len(train_ids),
                 'validation_images': 0 if args.full_data else len(val_ids), 'initial_weights_sha256': initial_digest}
    (run / 'manifest.json').write_text(json.dumps({'config': config, 'signature': signature}, indent=2))
    best, history = float('inf'), []
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        permutation = np.random.permutation(train_ids)
        total_loss = 0.
        learning_rate = args.learning_rate * (.1 + .9 * (1 + math.cos(math.pi * (epoch - 1) / args.epochs)) / 2)
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
        for start in range(0, len(permutation), args.batch_size):
            indices = permutation[start:start + args.batch_size]
            inputs = torch.from_numpy(np.asarray(features[indices])).to(device)
            optimizer.zero_grad(set_to_none=True)
            probabilities = model(inputs).transpose(0, 1).cpu()
            loss = criterion(probabilities, targets[indices], torch.full((len(indices),), 30, dtype=torch.long), lengths[indices])
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total_loss += loss.item() * len(indices)
        metrics = {}
        if not args.full_data:
            probabilities = predict(model, features[val_ids], device, args.batch_size)
            predictions = decode_greedy(probabilities)
            distances = [distance(label, prediction) for label, prediction in zip(records.iloc[val_ids].label, predictions)]
            metrics = {'edits': sum(distances), 'levenshtein': float(np.mean(distances)),
                       'exact_match': float(np.mean(np.asarray(distances) == 0))}
        report = {'epoch': epoch, 'train_loss': total_loss / len(train_ids), **metrics,
                  'seconds': time.monotonic() - started, 'learning_rate': learning_rate}
        history.append(report)
        (run / 'history.json').write_text(json.dumps(history, indent=2))
        checkpoint = {'model': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                      'epoch': epoch, 'config': config, 'signature': signature, 'metrics': metrics}
        torch.save(checkpoint, run / 'last.pt')
        if args.full_data:
            torch.save(checkpoint, run / 'final.pt')
        elif report['edits'] < best:
            best = report['edits']
            torch.save(checkpoint, run / 'best.pt')
            torch.save(probabilities, run / 'validation_log_probs.pt')
            pd.DataFrame({'path': records.iloc[val_ids].path, 'target': records.iloc[val_ids].label,
                          'prediction': predictions, 'distance': distances}).to_csv(run / 'validation_predictions.csv', index=False)
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
