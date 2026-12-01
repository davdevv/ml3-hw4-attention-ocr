import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    args = parser.parse_args()
    directory = Path(args.data)
    records = pd.read_csv(directory / 'eda_groups.csv', dtype={'label': str, 'region': str})
    strata = records['subset'] + '_' + records['label'].str.len().astype(str)
    target = strata.value_counts(normalize=True)
    candidates = []
    for seed in [17, 42, 73, 101, 2026]:
        splitter = StratifiedGroupKFold(7, shuffle=True, random_state=seed)
        for fold, (train_index, val_index) in enumerate(splitter.split(records, strata, records.group_id)):
            val_fraction = len(val_index) / len(records)
            composition = strata.iloc[val_index].value_counts(normalize=True).reindex(target.index, fill_value=0)
            score = float((composition - target).abs().max() + abs(val_fraction - 1 / 7))
            candidates.append((score, seed, fold, train_index, val_index))
    score, seed, fold, train_index, val_index = min(candidates, key=lambda row: row[:3])
    records['split'] = 'train'
    records.loc[val_index, 'split'] = 'validation'
    training = records[records.split.eq('train')]
    validation = records[records.split.eq('validation')]
    checks = {}
    for name in ['label', 'hash', 'group_id']:
        checks[name + '_overlap'] = len(set(training[name]) & set(validation[name]))
    pairs = pd.read_csv(directory / 'near_duplicate_candidates.csv')
    lookup = records.set_index('path')['split'].to_dict()
    checks['near_pair_overlap'] = sum(
        lookup.get(row.a_path) is not None and lookup.get(row.b_path) is not None
        and lookup[row.a_path] != lookup[row.b_path] for row in pairs.itertuples()
    )
    assert not any(checks.values()), checks
    records.to_csv(directory / 'split.csv', index=False)
    report = {'seed': seed, 'fold': fold, 'selection': 'minimum stratum and size imbalance; no model scores',
              'score': score, 'train_count': len(training), 'validation_count': len(validation),
              'train_unique_labels': training.label.nunique(),
              'validation_unique_labels': validation.label.nunique(),
              'checks': checks, 'composition': {},
              'sha256': hashlib.sha256((directory / 'split.csv').read_bytes()).hexdigest()}
    for name, frame in [('train', training), ('validation', validation)]:
        report['composition'][name] = {
            'simple_fraction': float(frame.subset.eq('simple').mean()),
            'length9_fraction': float(frame.label.str.len().eq(9).mean()),
        }
    (directory / 'split_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
