import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from rapidfuzz.distance.Levenshtein import distance

from decoding_search import beam_candidates, cache_memory, load_model, minimum_risk
from train import choose_device, metric_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--candidate-run', default='runs/refine96')
    parser.add_argument('--baseline', default='runs/stretch/stretch_quarter.csv')
    parser.add_argument('--include-half', action='store_true')
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--recipes', nargs='+', choices=['base_ensemble', 'balanced'])
    args = parser.parse_args()
    assert args.batch_size > 0
    run = Path(args.candidate_run)
    history = json.loads((run / 'history.json').read_text())
    assert len(history) == 2
    selected = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    assert selected['epoch'] == min(history, key=lambda row: row['levenshtein'])['epoch']
    del selected
    output = run / 'decoding'
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    device = choose_device('auto')
    split_sha = hashlib.sha256(Path('data/split.csv').read_bytes()).hexdigest()
    records = pd.read_csv('data/split.csv', dtype=str)
    records = records[records.split.eq('validation')].reset_index(drop=True)
    baseline = pd.read_csv(args.baseline).set_index('path')
    assert baseline.loc[records.path, 'target'].tolist() == records.label.tolist()
    baseline_edits = int(baseline.distance.sum())
    paths = ['runs/strong/best.pt', 'runs/refine/best.pt', str(run / 'best.pt')]
    models, memories, signatures = [], [], []
    views = [('base', .375), ('center', .375), ('stretch', .25)]
    for path in paths:
        signature = torch.load(path, map_location='cpu', weights_only=True)['signature']
        assert not signature.get('validation_used_for_training', False)
        assert signature['split_sha256'] == split_sha
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        signatures.append({'path': path, 'sha256': digest})
        model, config = load_model(path, device)
        models.append(model)
        memory = {}
        for view, _ in views:
            name = f'memory_{digest[:12]}_{split_sha[:8]}_{view}.pt'
            candidates = [Path('runs/improvement/decoding') / name, Path('runs/stretch') / name]
            cache = next((candidate for candidate in candidates if candidate.exists()), output / name)
            memory[view] = cache_memory(model, records, args.root, config, view, device, cache, batch_size=32)
            assert len(memory[view]) == len(records)
            print(json.dumps({'encoded': view, 'checkpoint': path}), flush=True)
        memories.append(memory)
    summaries = []
    recipes = [('new_model', [0, 0, 1]), ('new_quarter', [.375, .375, .25])]
    if args.include_half:
        recipes.append(('new_half', [.5, 0, .5]))
    if args.recipes:
        available = {'base_ensemble': [.5, .5, 0], 'balanced': [.5, .25, .25]}
        recipes = [(name, available[name]) for name in args.recipes]
        if (output / 'comparison.json').exists():
            summaries = [row for row in json.loads((output / 'comparison.json').read_text()) if row['recipe'] not in args.recipes]
    for name, model_weights in recipes:
        rows = []
        candidate_rows = []
        for start in range(0, len(records), args.batch_size):
            decoders, batch, weights = [], [], []
            for model, memory, model_weight in zip(models, memories, model_weights):
                if model_weight == 0:
                    continue
                for view, view_weight in views:
                    decoders.append(model)
                    batch.append(memory[view][start:start + args.batch_size].to(device))
                    weights.append(model_weight * view_weight)
            texts, scores = beam_candidates(decoders, batch, weights, constrained=True)
            for source, candidates, probabilities in zip(records.iloc[start:start + args.batch_size].itertuples(), texts, scores):
                prediction = minimum_risk(candidates, probabilities)
                rows.append({'path': source.path, 'target': source.label, 'prediction': prediction,
                             'distance': distance(source.label, prediction), 'subset': source.subset})
                candidate_rows.append({'path': source.path, 'candidates': candidates, 'scores': probabilities})
            if start % (args.batch_size * 20) == 0:
                print(json.dumps({'recipe': name, 'processed': len(rows), 'total': len(records)}), flush=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(output / f'{name}.csv', index=False)
        (output / f'{name}_candidates.json').write_text(json.dumps(candidate_rows))
        old = baseline.loc[frame.path, 'distance'].to_numpy()
        report = {'recipe': name, 'model_weights': model_weights, **metric_summary(rows),
                  'edits': int(frame.distance.sum()), 'baseline_edits': baseline_edits,
                  'improved_images': int((frame.distance.to_numpy() < old).sum()),
                  'worsened_images': int((frame.distance.to_numpy() > old).sum())}
        summaries.append(report)
        (output / 'comparison.json').write_text(json.dumps(summaries, indent=2))
        print(json.dumps(report), flush=True)
    (output / 'provenance.json').write_text(json.dumps({'models': signatures, 'split_sha256': split_sha,
        'views': views, 'baseline': args.baseline, 'baseline_edits': baseline_edits,
        'decoding_batch_size': args.batch_size, 'validation_used_for_training': False, 'public_score': None}, indent=2))


if __name__ == '__main__':
    main()
