import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--output', default='data', type=Path)
    args = parser.parse_args()
    tables = args.study / 'tables'
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tables / 'proposed_split.csv', args.output / 'eda_groups.csv')
    shutil.copyfile(tables / 'near_duplicate_candidates.csv', args.output / 'near_duplicate_candidates.csv')
    features = pd.read_csv(tables / 'image_features.csv.gz', usecols=['path', 'subset', 'hash'], dtype=str)
    features.to_csv(args.output / 'image_hash_index.csv', index=False)
    subprocess.run([sys.executable, str(Path(__file__).with_name('prepare_split.py')), '--data', str(args.output)], check=True)


if __name__ == '__main__':
    main()
