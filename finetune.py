import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from dataset import PlateDataset, collate, seed_worker
from decoding_search import load_model
from model import ALPHABET, PAD
from rectification import AffineRectifier
from train import atomic_save, choose_device, evaluate, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--init-from', required=True)
    parser.add_argument('--config', default='configs/refine.json')
    parser.add_argument('--split', default='data/split.csv')
    parser.add_argument('--output', default='runs/refine')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--full-data', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.epochs is not None:
        config['epochs'] = args.epochs
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'last.pt').exists() and not args.resume:
        raise ValueError('Output already contains a checkpoint.')
    set_seed(config['seed'])
    torch.set_num_threads(6)
    device = choose_device(args.device)
    records = pd.read_csv(args.split, dtype={'label': str})
    training = records[records.split.eq('train')]
    validation = records[records.split.eq('validation')]
    for key in ['label', 'hash', 'group_id']:
        assert not set(training[key]) & set(validation[key])
    if args.full_data:
        training = records
    dimensions = {key: config['model'][key] for key in ['height', 'width']}
    train_dataset = PlateDataset(training, args.root, **dimensions, augment=True,
        center_crop_probability=config['center_crop_probability'],
        perspective_probability=config['perspective_probability'],
        stretch_probability=config.get('stretch_probability', 0.0))
    val_dataset = PlateDataset(validation, args.root, **dimensions)
    generator = torch.Generator().manual_seed(config['seed'])
    loader_kwargs = {'batch_size': config['batch_size'], 'num_workers': config['workers'],
                     'collate_fn': collate, 'worker_init_fn': seed_worker}
    train_loader = torch.utils.data.DataLoader(train_dataset, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = torch.utils.data.DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    initial_signature = torch.load(args.init_from, map_location='cpu', weights_only=True)['signature']
    assert initial_signature['split_sha256'] == hashlib.sha256(Path(args.split).read_bytes()).hexdigest()
    if not args.full_data:
        assert not initial_signature.get('validation_used_for_training', False)
    model, model_config = load_model(args.init_from, device, (dimensions['height'], dimensions['width']))
    if config['model'].get('rectify', False) and not model_config.get('rectify', False):
        model.rectifier = AffineRectifier().to(device)
        model_config['rectify'] = True
    assert model_config == config['model']
    if config.get('freeze_rectifier', False):
        assert config['model'].get('rectify', False)
        model.rectifier.requires_grad_(False)
    backbone, head, rectifier = [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group = rectifier if name.startswith('rectifier.') else backbone if name.startswith('backbone.') else head
        group.append(parameter)
    groups = [
        {'params': backbone, 'lr': config['backbone_learning_rate']},
        {'params': head, 'lr': config['learning_rate']},
    ]
    if rectifier:
        groups.append({'params': rectifier, 'lr': config['rectifier_learning_rate']})
    optimizer = torch.optim.AdamW(groups, weight_decay=config['weight_decay'])
    steps_per_epoch = math.ceil(len(train_loader) / config['accumulation'])
    warmup = max(1, round(config['warmup_epochs'] * steps_per_epoch))
    total_steps = config['epochs'] * steps_per_epoch

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, total_steps - warmup))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    signature = {'alphabet': ALPHABET, 'split_sha256': hashlib.sha256(Path(args.split).read_bytes()).hexdigest(),
                 'initial_weights_sha256': hashlib.sha256(Path(args.init_from).read_bytes()).hexdigest(),
                 'overfit': False, 'full_data': args.full_data, 'validation_used_for_training': args.full_data}
    best, history, start_epoch = float('inf'), [], 0
    if args.resume:
        state = torch.load(output / 'last.pt', map_location='cpu', weights_only=False)
        assert state['config'] == config and state['signature'] == signature
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        best, history, start_epoch = state['best'], state['history'], state['epoch']
        random.setstate(state['rng_python'])
        np.random.set_state(state['rng_numpy'])
        torch.set_rng_state(state['rng_torch'])
        generator.set_state(state['rng_loader'])
        if device.type == 'mps':
            torch.mps.set_rng_state(state['rng_mps'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['rng_cuda'])
    manifest = {'config': config, 'signature': signature, 'device': str(device),
                'train_count': len(training), 'validation_count': 0 if args.full_data else len(validation),
                'evaluation': 'no independent validation; fixed epoch budget' if args.full_data else 'unchanged grouped validation'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)
    if config.get('evaluate_initial', False) and not args.resume:
        assert not args.full_data
        initial_metrics, initial_predictions = evaluate(model, val_loader, device)
        (output / 'initial_validation.json').write_text(json.dumps(initial_metrics, indent=2))
        pd.DataFrame(initial_predictions).to_csv(output / 'initial_validation_predictions.csv', index=False)
        print(json.dumps({'stage': 'initial_validation', **initial_metrics}), flush=True)
    for epoch in range(start_epoch, config['epochs']):
        started = time.perf_counter()
        model.train()
        if config.get('freeze_rectifier', False):
            model.rectifier.eval()
        optimizer.zero_grad(set_to_none=True)
        total_loss, seen = 0.0, 0
        for step, batch in enumerate(train_loader):
            images, targets = batch['images'].to(device), batch['targets'].to(device)
            logits = model(images, targets[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), targets[:, 1:].flatten(),
                                   ignore_index=PAD, label_smoothing=config['label_smoothing'])
            assert torch.isfinite(loss), 'Non-finite loss'
            group_start = step // config['accumulation'] * config['accumulation']
            group_size = min(config['accumulation'], len(train_loader) - group_start)
            (loss / group_size).backward()
            if (step + 1) % config['accumulation'] == 0 or step + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * len(images)
            seen += len(images)
            if step == 0 or (step + 1) % config.get('log_every_batches', 100) == 0:
                print(json.dumps({'epoch': epoch + 1, 'batch': step + 1, 'batches': len(train_loader),
                                  'train_loss': total_loss / seen,
                                  'images_per_second': seen / (time.perf_counter() - started)}), flush=True)
        if args.full_data:
            metrics, predictions = {}, None
        else:
            metrics, predictions = evaluate(model, val_loader, device)
        row = {'epoch': epoch + 1, 'train_loss': total_loss / seen,
               'seconds': time.perf_counter() - started, **metrics}
        history.append(row)
        weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        if args.full_data:
            atomic_save({'model': weights, 'config': config, 'signature': signature,
                         'epoch': epoch + 1, 'metrics': {}}, output / 'final.pt')
        elif metrics['levenshtein'] < best:
            best = metrics['levenshtein']
            atomic_save({'model': weights, 'config': config, 'signature': signature,
                         'epoch': epoch + 1, 'metrics': metrics}, output / 'best.pt')
            pd.DataFrame(predictions).to_csv(output / 'best_validation_predictions.csv', index=False)
        state = {'model': weights, 'config': config, 'signature': signature, 'epoch': epoch + 1,
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'best': best, 'history': history, 'rng_python': random.getstate(),
                 'rng_numpy': np.random.get_state(), 'rng_torch': torch.get_rng_state(),
                 'rng_loader': generator.get_state(),
                 'rng_mps': torch.mps.get_rng_state() if device.type == 'mps' else None,
                 'rng_cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
        atomic_save(state, output / 'last.pt')
        (output / 'history.json').write_text(json.dumps(history, indent=2))
        if not args.full_data:
            from plot_training import plot_run
            plot_run(output)
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
