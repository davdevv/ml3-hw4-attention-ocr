import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from rapidfuzz.distance.Levenshtein import distance

from ctc_head import encode_targets
from decoding_search import minimum_risk


def candidate_scores(log_probs, candidates, batch_size=128):
    assert len(log_probs) == len(candidates)
    rows = []
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        sizes = [len(row['candidates']) for row in batch]
        assert all(size > 0 for size in sizes)
        strings = [text for row in batch for text in row['candidates']]
        targets, lengths = encode_targets(strings)
        expanded = log_probs[start:start + len(batch)].repeat_interleave(torch.tensor(sizes), dim=0).transpose(0, 1)
        scores = -F.ctc_loss(expanded, targets, torch.full((len(strings),), expanded.shape[0], dtype=torch.long),
                             lengths, blank=0, reduction='none', zero_infinity=False)
        assert torch.isfinite(scores).all()
        rows.extend([part.tolist() for part in scores.split(sizes)])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='runs/ctc_head')
    parser.add_argument('--candidates', default='runs/stn80/decoding/new_half_candidates.json')
    parser.add_argument('--baseline', default='runs/stn80/decoding/new_half.csv')
    parser.add_argument('--output')
    args = parser.parse_args()
    torch.set_num_threads(4)
    run = Path(args.run)
    output_dir = Path(args.output) if args.output else run
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    assert not checkpoint['signature']['validation_used_for_training']
    candidates = json.loads(Path(args.candidates).read_text())
    baseline = pd.read_csv(args.baseline, dtype=str)
    records = pd.read_csv('data/split.csv', dtype=str)
    records = records[records.split.eq('validation')].reset_index(drop=True)
    assert [row['path'] for row in candidates] == baseline.path.tolist() == records.path.tolist()
    assert records.label.tolist() == baseline.target.tolist()
    probabilities = torch.load(run / 'validation_log_probs.pt', map_location='cpu', weights_only=True)
    scores = candidate_scores(probabilities, candidates)
    (output_dir / 'candidate_ctc_scores.json').write_text(json.dumps(scores))
    old = baseline.distance.astype(int).to_numpy()
    tuning = np.asarray([int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 2 == 0 for group in records.group_id])
    summaries = []
    for weight in [0., .025, .05, .1, .2, .35, .5]:
        predictions = [minimum_risk(row['candidates'], np.asarray(row['scores']) + weight * np.asarray(ctc))
                       for row, ctc in zip(candidates, scores)]
        edits = np.asarray([distance(target, prediction) for target, prediction in zip(baseline.target, predictions)])
        if weight == 0:
            assert predictions == baseline.prediction.tolist()
        report = {'ctc_weight': weight, 'edits': int(edits.sum()), 'levenshtein': float(edits.mean()),
                  'improved_images': int((edits < old).sum()), 'worsened_images': int((edits > old).sum()),
                  'selection_half_edits': int(edits[tuning].sum()), 'selection_half_baseline': int(old[tuning].sum()),
                  'confirmation_half_edits': int(edits[~tuning].sum()), 'confirmation_half_baseline': int(old[~tuning].sum())}
        summaries.append(report)
        output = baseline.copy()
        output['prediction'] = predictions
        output['distance'] = edits
        output.to_csv(output_dir / f'rerank_{weight:g}.csv', index=False)
        print(json.dumps(report), flush=True)
    chosen = min(summaries, key=lambda row: (row['selection_half_edits'], row['ctc_weight']))
    (output_dir / 'reranking.json').write_text(json.dumps({'experiments': summaries, 'chosen_on_selection_half': chosen,
        'checkpoint_epoch': checkpoint['epoch'], 'checkpoint_sha256': hashlib.sha256((run / 'best.pt').read_bytes()).hexdigest(),
        'candidates_sha256': hashlib.sha256(Path(args.candidates).read_bytes()).hexdigest(),
        'validation_used_for_training': False, 'split_warning': 'The whole validation set has previously informed model development; the two halves are a sensitivity check, not a new independent test.'}, indent=2))


if __name__ == '__main__':
    main()
