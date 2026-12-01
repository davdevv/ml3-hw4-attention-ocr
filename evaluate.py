import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from rapidfuzz.distance.Levenshtein import distance

from dataset import PlateDataset, collate
from model import ALPHABET, PlateAttention
from train import choose_device, metric_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--checkpoint', default='runs/strong/best.pt')
    parser.add_argument('--split', default='data/split.csv')
    parser.add_argument('--output', default='runs/strong/decoding')
    parser.add_argument('--beam-size', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert checkpoint['signature']['alphabet'] == ALPHABET
    if hashlib.sha256(Path(args.split).read_bytes()).hexdigest() != checkpoint['signature']['split_sha256']:
        raise ValueError('Validation split differs from checkpoint.')
    if checkpoint['signature']['overfit']:
        raise ValueError('An overfit diagnostic checkpoint is not a validation model.')
    if checkpoint['signature'].get('validation_used_for_training', False):
        raise ValueError('This model was trained on the validation images; independent validation is unavailable.')
    config = checkpoint['config']['model']
    model = PlateAttention(**config, pretrained=False).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    records = pd.read_csv(args.split, dtype={'label': str})
    records = records[records.split.eq('validation')]
    dataset = PlateDataset(records, args.root, height=config['height'], width=config['width'])
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate)
    results = []
    for batch in loader:
        images = batch['images'].to(device)
        texts, scores = (model.generate(images) if args.beam_size == 1
                         else model.generate_beam(images, beam_size=args.beam_size))
        for path, target, prediction, score in zip(batch['paths'], batch['texts'], texts, scores):
            results.append({'path': path, 'target': target, 'prediction': prediction,
                            'distance': distance(target, prediction), 'sequence_log_probability': score})
    metrics = {'beam_size': args.beam_size, 'checkpoint_epoch': checkpoint['epoch'], **metric_summary(results)}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / f'beam_{args.beam_size}_metrics.json').write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(results).to_csv(output / f'beam_{args.beam_size}_predictions.csv', index=False)
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
