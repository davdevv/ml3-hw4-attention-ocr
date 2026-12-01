import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ctc_head import CTCHead, predict
from decoding_search import minimum_risk, load_model
from reference_search import encode_records
from rerank_ctc import candidate_scores
from train import choose_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--features', required=True)
    parser.add_argument('--encoder-checkpoint', default='runs/strong/best.pt')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--weight', required=True, type=float)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    assert args.weight > 0
    torch.set_num_threads(4)
    source, output = Path(args.submission), Path(args.output)
    report = json.loads(source.with_suffix('.json').read_text())
    assert report['csv_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    candidate_path = source.parent / report['candidates_file']
    assert report['candidates_sha256'] == hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    candidates = json.loads(candidate_path.read_text())
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    template = pd.read_csv(Path(args.root) / 'submission.csv', dtype=str, keep_default_na=False)
    assert frame['index'].tolist() == template['index'].tolist()
    records = pd.DataFrame({'path': 'test/result/' + template['index'] + '.png'})
    assert records.path.tolist() == [row['path'] for row in candidates]
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    device = choose_device('auto')
    feature_path = Path(args.features)
    if not feature_path.exists() or not feature_path.with_suffix('.json').exists():
        assert state['config']['input_channels'] == 256 and state['config']['input_columns'] == 15
        digest = hashlib.sha256(Path(args.encoder_checkpoint).read_bytes()).hexdigest()
        assert digest == state['signature']['checkpoint_sha256']
        encoder, encoder_config = load_model(args.encoder_checkpoint, device)
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        encode_records(encoder, encoder_config, records, args.root, feature_path,
                       {'checkpoint_sha256': digest, 'split_sha256': state['signature']['split_sha256']}, device)
        del encoder
        if device.type == 'mps':
            torch.mps.empty_cache()
    feature_signature = json.loads(feature_path.with_suffix('.json').read_text())
    assert feature_signature['records_sha256'] == hashlib.sha256(records.to_csv(index=False).encode()).hexdigest()
    assert state['signature']['checkpoint_sha256'] == feature_signature['checkpoint_sha256']
    assert state['signature']['split_sha256'] == feature_signature['split_sha256']
    config = state['config']
    model = CTCHead(**{key: config[key] for key in ['width', 'layers', 'input_channels', 'input_columns']}).to(device)
    model.load_state_dict(state['model'])
    features = np.load(args.features, mmap_mode='c')
    assert len(features) == len(frame)
    probabilities = predict(model, features, device)
    scores = candidate_scores(probabilities, candidates)
    previous = frame.label.copy()
    frame['label'] = [minimum_risk(row['candidates'], np.asarray(row['scores']) + args.weight * np.asarray(ctc))
                      for row, ctc in zip(candidates, scores)]
    assert frame.label.str.fullmatch(r'[ABCEHKMOPTXY]\d{3}[ABCEHKMOPTXY]{2}\d{2,3}').all()
    frame.to_csv(output, index=False)
    metadata = {'rows': len(frame), 'ctc_weight': args.weight, 'changed_predictions': int(frame.label.ne(previous).sum()),
        'source_submission_sha256': report['csv_sha256'], 'ctc_checkpoint_sha256': hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        'frozen_encoder_checkpoint_sha256': feature_signature['checkpoint_sha256'],
        'validation_used_for_training': report['validation_used_for_training'] or state['signature']['validation_used_for_training'],
        'independent_validation_score': None, 'public_score': None, 'csv_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    pd.DataFrame({'index': frame['index'], 'before': previous, 'after': frame.label}).to_csv(output.with_suffix('.audit.csv'), index=False)
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
