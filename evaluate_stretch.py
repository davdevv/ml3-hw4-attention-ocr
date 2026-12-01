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
    parser.add_argument('--output', default='runs/stretch')
    args = parser.parse_args()
    torch.set_num_threads(6)
    device = choose_device('auto')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    split = Path('data/split.csv')
    split_sha = hashlib.sha256(split.read_bytes()).hexdigest()
    records = pd.read_csv(split, dtype=str)
    records = records[records.split.eq('validation')].reset_index(drop=True)
    models, memories, provenance = [], [], []
    for checkpoint in ['runs/strong/best.pt', 'runs/refine/best.pt']:
        signature = torch.load(checkpoint, map_location='cpu', weights_only=True)['signature']
        assert not signature.get('validation_used_for_training', False)
        assert signature['split_sha256'] == split_sha
        digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        model, config = load_model(checkpoint, device)
        models.append(model)
        views = {}
        for view in ['base', 'center', 'stretch']:
            name = f'memory_{digest[:12]}_{split_sha[:8]}_{view}.pt'
            existing = Path('runs/improvement/decoding') / name
            cache = existing if existing.exists() else output / name
            views[view] = cache_memory(model, records, args.root, config, view, device, cache)
            assert len(views[view]) == len(records)
            print(json.dumps({'encoded': view, 'checkpoint': checkpoint}), flush=True)
        memories.append(views)
        provenance.append({'checkpoint': checkpoint, 'sha256': digest})
    baseline = pd.read_csv('runs/refine/ensemble_validation.csv').set_index('path')
    assert baseline.loc[records.path, 'target'].tolist() == records.label.tolist()
    results = []
    for name, views, view_weights in [('stretch_only', ['stretch'], [1.0]),
                                     ('stretch_quarter', ['base', 'center', 'stretch'], [.375, .375, .25])]:
        predictions = []
        for start in range(0, len(records), 32):
            decoders = [model for model in models for _ in views]
            batch = [memory[view][start:start + 32].to(device) for memory in memories for view in views]
            weights = [weight / len(models) for _ in models for weight in view_weights]
            candidates, scores = beam_candidates(decoders, batch, weights, constrained=True)
            predictions.extend(minimum_risk(texts, values) for texts, values in zip(candidates, scores))
            if start % 640 == 0:
                print(json.dumps({'recipe': name, 'processed': len(predictions), 'total': len(records)}), flush=True)
        rows = [{'path': row.path, 'target': row.label, 'prediction': prediction,
                 'subset': row.subset, 'distance': distance(row.label, prediction)}
                for row, prediction in zip(records.itertuples(), predictions)]
        frame = pd.DataFrame(rows)
        frame.to_csv(output / f'{name}.csv', index=False)
        old = baseline.loc[frame.path, 'distance'].to_numpy()
        report = {'recipe': name, **metric_summary(rows), 'edits': int(frame.distance.sum()),
                  'improved_images': int((frame.distance.to_numpy() < old).sum()),
                  'worsened_images': int((frame.distance.to_numpy() > old).sum())}
        results.append(report)
        (output / 'comparison.json').write_text(json.dumps(results, indent=2))
        print(json.dumps(report), flush=True)
    (output / 'provenance.json').write_text(json.dumps({'models': provenance, 'split_sha256': split_sha,
        'validation_used_for_training': False, 'threshold_tuning_on_validation': True,
        'baseline_edits': int(baseline.distance.sum()), 'public_score': None}, indent=2))


if __name__ == '__main__':
    main()
