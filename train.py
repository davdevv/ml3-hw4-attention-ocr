import argparse
import contextlib
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rapidfuzz.distance.Levenshtein import distance
from torch.nn import functional as F

from dataset import PlateDataset, collate, seed_worker
from model import ALPHABET, PAD, PlateAttention


def choose_device(requested):
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    return torch.device(requested)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(state, destination):
    temporary = destination.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(destination)


def metric_summary(rows):
    count = len(rows)
    return {'count': count, 'levenshtein': sum(row['distance'] for row in rows) / count,
            'exact_match': sum(row['distance'] == 0 for row in rows) / count,
            'cer': sum(row['distance'] for row in rows) / sum(len(row['target']) for row in rows)}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    rows = []
    for batch in loader:
        predictions, log_probs = model.generate(batch['images'].to(device))
        for path, subset, target, prediction, probability in zip(
            batch['paths'], batch['subsets'], batch['texts'], predictions, log_probs,
        ):
            rows.append({'path': path, 'subset': subset, 'target': target,
                         'prediction': prediction, 'distance': distance(target, prediction),
                         'sequence_log_probability': probability})
    metrics = metric_summary(rows)
    metrics['by_subset'] = {
        subset: metric_summary([row for row in rows if row['subset'] == subset])
        for subset in sorted({row['subset'] for row in rows})
    }
    metrics['by_length'] = {
        str(length): metric_summary([row for row in rows if len(row['target']) == length])
        for length in sorted({len(row['target']) for row in rows})
    }
    return metrics, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--config', default='configs/strong.json')
    parser.add_argument('--split', default='data/split.csv')
    parser.add_argument('--output', default='runs/strong')
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--all-epochs', action='store_true')
    parser.add_argument('--mirror')
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--train-limit', type=int)
    parser.add_argument('--val-limit', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--no-augment', action='store_true')
    parser.add_argument('--overfit', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    for name in ['epochs', 'batch_size', 'workers']:
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    if args.no_augment or args.overfit:
        config['augment'] = False
    if args.overfit:
        config['label_smoothing'] = 0.0
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'last.pt').exists() and not args.resume:
        raise ValueError('Output already has a checkpoint; choose another output or resume.')
    set_seed(config['seed'])
    torch.set_num_threads(6)
    device = choose_device(args.device)
    records = pd.read_csv(args.split, dtype={'label': str})
    train_records = records[records.split.eq('train')]
    val_records = records[records.split.eq('validation')]
    for key in ['group_id', 'label', 'hash']:
        if set(train_records[key]) & set(val_records[key]):
            raise ValueError('Split overlap: ' + key)
    if args.train_limit:
        train_records = train_records.sample(min(args.train_limit, len(train_records)), random_state=config['seed'])
    if args.val_limit:
        val_records = val_records.sample(min(args.val_limit, len(val_records)), random_state=config['seed'])
    if args.overfit:
        val_records = train_records.copy()
    dataset_options = {key: config['model'][key] for key in ['height', 'width']}
    train_dataset = PlateDataset(train_records, args.root, augment=config['augment'], **dataset_options)
    val_dataset = PlateDataset(val_records, args.root, **dataset_options)
    generator = torch.Generator().manual_seed(config['seed'])
    loader_options = {'batch_size': config['batch_size'], 'num_workers': config['workers'],
                      'collate_fn': collate, 'worker_init_fn': seed_worker,
                      'pin_memory': device.type == 'cuda', 'persistent_workers': False}
    train_loader = torch.utils.data.DataLoader(train_dataset, shuffle=True, generator=generator, **loader_options)
    val_loader = torch.utils.data.DataLoader(val_dataset, shuffle=False, **loader_options)
    model = PlateAttention(**config['model'], pretrained=not args.resume).to(device)
    backbone, head = [], []
    for name, parameter in model.named_parameters():
        (backbone if name.startswith('backbone.') else head).append(parameter)
    optimizer = torch.optim.AdamW([
        {'params': backbone, 'lr': config['backbone_learning_rate']},
        {'params': head, 'lr': config['learning_rate']},
    ], weight_decay=config['weight_decay'])
    updates_per_epoch = math.ceil(len(train_loader) / config['accumulation'])
    total_updates = config['epochs'] * updates_per_epoch
    warmup = max(1, config['warmup_epochs'] * updates_per_epoch)

    def lr_multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_updates - warmup))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    amp_dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and amp_dtype == torch.float16)
    split_hash = hashlib.sha256(Path(args.split).read_bytes()).hexdigest()
    signature = {'split_sha256': split_hash, 'train_limit': args.train_limit,
                 'val_limit': args.val_limit, 'overfit': args.overfit, 'alphabet': ALPHABET}
    start_epoch, best, stale, history = 0, float('inf'), 0, []
    if args.resume:
        state = torch.load(output / 'last.pt', map_location='cpu', weights_only=False)
        if state['config'] != config or state['signature'] != signature:
            raise ValueError('Resume configuration or data differs from checkpoint.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        start_epoch, best, stale, history = state['epoch'], state['best'], state['stale'], state['history']
        torch.set_rng_state(state['rng_torch'])
        random.setstate(state['rng_python'])
        np.random.set_state(state['rng_numpy'])
        generator.set_state(state['rng_loader'])
        if device.type == 'mps' and state.get('rng_mps') is not None:
            torch.mps.set_rng_state(state['rng_mps'])
        if device.type == 'cuda' and state.get('rng_cuda') is not None:
            torch.cuda.set_rng_state_all(state['rng_cuda'])
    manifest = {'config': config, 'signature': signature, 'device': str(device),
                'parameters': sum(p.numel() for p in model.parameters()),
                'train_count': len(train_records), 'validation_count': len(val_records),
                'evaluation': 'training subset only' if args.overfit else 'held-out grouped validation',
                'torch': torch.__version__, 'pretraining': 'torchvision ImageNet1K ConvNeXt-Tiny',
                'selection_metric': 'mean raw Levenshtein distance, autoregressive greedy decoding',
                'early_stopping_enabled': not args.all_epochs}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)
    for epoch in range(start_epoch, config['epochs']):
        started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, examples = 0.0, 0
        for step, batch in enumerate(train_loader):
            images = batch['images'].to(device)
            targets = batch['targets'].to(device)
            group_start = step // config['accumulation'] * config['accumulation']
            group_size = min(config['accumulation'], len(train_loader) - group_start)
            autocast = torch.autocast('cuda', dtype=amp_dtype) if device.type == 'cuda' else contextlib.nullcontext()
            with autocast:
                logits = model(images, targets[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets[:, 1:].reshape(-1),
                                       ignore_index=PAD, label_smoothing=config['label_smoothing'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            scaler.scale(loss / group_size).backward()
            if (step + 1) % config['accumulation'] == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * len(images)
            examples += len(images)
            if step == 0 or (step + 1) % 50 == 0:
                print(json.dumps({'epoch': epoch + 1, 'batch': step + 1, 'batches': len(train_loader),
                                  'train_loss': total_loss / examples,
                                  'images_per_second': examples / (time.perf_counter() - started)}), flush=True)
        metrics, predictions = evaluate(model, val_loader, device)
        row = {'epoch': epoch + 1, 'train_loss': total_loss / examples,
               'seconds': time.perf_counter() - started, **metrics}
        history.append(row)
        improved = metrics['levenshtein'] < best
        if improved:
            best, stale = metrics['levenshtein'], 0
        else:
            stale += 1
        model_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        if improved:
            atomic_save({'model': model_state, 'config': config, 'signature': signature,
                         'epoch': epoch + 1, 'metrics': metrics}, output / 'best.pt')
            pd.DataFrame(predictions).to_csv(output / 'best_validation_predictions.csv', index=False)
        state = {'model': model_state, 'config': config, 'signature': signature, 'epoch': epoch + 1,
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'scaler': scaler.state_dict(), 'best': best, 'stale': stale, 'history': history,
                 'rng_torch': torch.get_rng_state(), 'rng_python': random.getstate(),
                 'rng_numpy': np.random.get_state(), 'rng_loader': generator.get_state(),
                 'rng_mps': torch.mps.get_rng_state() if device.type == 'mps' else None,
                 'rng_cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
        atomic_save(state, output / 'last.pt')
        (output / 'history.json').write_text(json.dumps(history, indent=2))
        from plot_training import plot_run
        plot_run(output)
        if args.mirror:
            mirror = Path(args.mirror)
            mirror.mkdir(parents=True, exist_ok=True)
            for name in ['best.pt', 'last.pt', 'manifest.json', 'history.json',
                         'best_validation_predictions.csv', 'learning_curves.png', 'learning_curves.svg']:
                source = output / name
                destination = mirror / name
                if destination.exists() and destination.stat().st_mtime_ns == source.stat().st_mtime_ns:
                    continue
                temporary = destination.with_suffix(destination.suffix + '.tmp')
                shutil.copy2(source, temporary)
                temporary.replace(destination)
        print(json.dumps(row), flush=True)
        if (not args.all_epochs and stale >= config['early_stopping']) or (args.stop_after_epoch and epoch + 1 >= args.stop_after_epoch):
            break


if __name__ == '__main__':
    main()
