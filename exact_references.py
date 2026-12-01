import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--submission', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', default='data/split.csv')
    parser.add_argument('--index', default='data/image_hash_index.csv')
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    assert output.resolve() != Path(args.submission).resolve()
    frame = pd.read_csv(args.index, dtype=str, keep_default_na=False)
    clean = pd.read_csv(args.split, dtype=str, keep_default_na=False)
    train = frame.merge(clean[['path', 'label']], on='path', validate='one_to_one')
    assert len(train) == len(clean)
    labels = train.groupby('hash').label.agg(['nunique', 'first'])
    valid = labels[labels['nunique'].eq(1)]
    references = train[train.hash.isin(valid.index)].groupby('hash').path.agg(list).to_dict()
    test = frame[frame.subset.eq('test')].copy()
    test['index'] = test.path.map(lambda value: Path(value).stem)
    submission = pd.read_csv(args.submission, dtype=str, keep_default_na=False)
    template = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
    assert submission['index'].tolist() == template['index'].tolist()
    merged = submission.merge(test[['index', 'path', 'hash']], on='index', how='left', sort=False, validate='one_to_one')
    assert merged['index'].tolist() == submission['index'].tolist() and merged['hash'].notna().all()
    rows, covered = [], 0
    for index, row in merged.iterrows():
        paths = references.get(row['hash'])
        if not paths:
            continue
        source_path = sorted(paths)[0]
        with Image.open(root / row['path']) as source, Image.open(root / source_path) as reference:
            a, b = source.convert('RGB'), reference.convert('RGB')
            assert a.size == b.size and a.tobytes() == b.tobytes()
        covered += 1
        label = valid.loc[row['hash'], 'first']
        if label != row['label']:
            rows.append({'index': row['index'], 'before': row['label'], 'after': label,
                         'reference': source_path, 'matching_training_images': len(paths), 'pixels_verified_equal': True})
            submission.loc[index, 'label'] = label
    assert submission.label.str.fullmatch(r'[ABCEHKMOPTXY]\d{3}[ABCEHKMOPTXY]{2}\d{2,3}').all()
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False)
    pd.DataFrame(rows, columns=['index', 'before', 'after', 'reference', 'matching_training_images', 'pixels_verified_equal']).to_csv(output.with_suffix('.changes.csv'), index=False)
    report = {'rows': len(submission), 'exact_reference_coverage': covered, 'changed_predictions': len(rows),
              'source_submission_sha256': hashlib.sha256(Path(args.submission).read_bytes()).hexdigest(),
              'csv_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
              'reference_split_sha256': hashlib.sha256(Path(args.split).read_bytes()).hexdigest(),
              'method': 'use provided training label only for pixel-identical RGB images with unanimous reference labels',
              'reference_scope': 'all clean labeled training images; includes former validation',
              'validation_used_for_training': True,
              'independent_validation_score': None, 'public_score': None}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
