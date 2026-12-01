import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from reference_search import audit_gallery, search, sha


def image_vector(path):
    with Image.open(path) as image:
        gray = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2GRAY)
    vector = cv2.resize(gray, (96, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    vector -= vector.mean()
    return vector / max(np.linalg.norm(vector), 1e-8)


def vectors(root, paths):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return np.stack(list(pool.map(image_vector, [root / path for path in paths])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--submission', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', default='data/split.csv')
    parser.add_argument('--cache', default='runs/pixel_reference')
    parser.add_argument('--similarity', type=float, default=.995)
    parser.add_argument('--margin', type=float, default=.05)
    args = parser.parse_args()
    assert 0 <= args.similarity <= 1 and 0 <= args.margin <= 2
    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    root, output, cache = Path(args.root), Path(args.output), Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    records = pd.read_csv(args.split, dtype=str)
    template = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
    submission = pd.read_csv(args.submission, dtype=str, keep_default_na=False)
    assert records.path.is_unique and template['index'].is_unique
    assert submission['index'].tolist() == template['index'].tolist()
    references = vectors(root, records.path)
    label_ids, _ = pd.factorize(records.label, sort=True)
    report = audit_gallery(records, references, label_ids, 'runs/refine/ensemble_validation.csv', cache, args.similarity, args.margin,
                           protocol='leave-one-image-out pixel correlation; other validation labels used as references')
    report['protocol'] = 'leave-one-image-out pixel correlation; other validation labels used as references'
    report['threshold_selection'] = 'selected on this auxiliary audit; not an independent estimate'
    (cache / 'gallery_audit.json').write_text(json.dumps(report, indent=2))
    assert report['accepted'] > 0 and report['accepted_wrong'] == 0
    assert report['edits_after'] < report['edits_before']
    queries = vectors(root, 'test/result/' + template['index'] + '.png')
    neighbors, scores, margins = search(queries, references, label_ids)
    accepted = (scores >= args.similarity) & (margins >= args.margin)
    previous = submission.label.copy()
    proposed = records.iloc[neighbors].label.to_numpy()
    submission.loc[accepted, 'label'] = proposed[accepted]
    assert submission.label.str.fullmatch(r'[ABCEHKMOPTXY]\d{3}[ABCEHKMOPTXY]{2}\d{2,3}').all()
    changed = submission.label.ne(previous)
    audit = pd.DataFrame({'index': template['index'], 'before': previous, 'after': submission.label,
                          'reference': records.iloc[neighbors].path.to_numpy(), 'similarity': scores,
                          'margin': margins, 'accepted': accepted, 'changed': changed})
    output.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output.with_suffix('.audit.csv'), index=False)
    submission.to_csv(output, index=False)
    result = {'rows': len(submission), 'accepted_references': int(accepted.sum()),
              'changed_predictions': int(changed.sum()), 'similarity_threshold': args.similarity, 'margin_threshold': args.margin,
              'method': 'mean-centered normalized grayscale 96x32 pixel correlation, OpenCV INTER_AREA',
              'opencv_version': cv2.__version__, 'source_submission_sha256': sha(args.submission),
              'reference_split_sha256': sha(args.split), 'csv_sha256': sha(output),
              'reference_scope': 'all clean labeled images including former validation',
              'validation_used_for_training': True, 'independent_validation_score': None, 'public_score': None,
              'auxiliary_audit': report}
    output.with_suffix('.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
