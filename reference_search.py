import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rapidfuzz.distance.Levenshtein import distance

from decoding_search import InferenceImages, load_model
from train import choose_device


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def encode_records(model, config, records, root, destination, signature, device):
    manifest = destination.with_suffix('.json')
    fingerprint = {**signature, 'records_sha256': hashlib.sha256(records.to_csv(index=False).encode()).hexdigest(),
                   'pool_columns': 15, 'feature_dimension': 3840}
    if destination.exists() and manifest.exists():
        assert json.loads(manifest.read_text()) == fingerprint
        return np.load(destination, mmap_mode='c')
    dataset = InferenceImages(records, root, config['height'], config['width'], 'base')
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, num_workers=2)
    temporary = destination.with_suffix('.partial.npy')
    result = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=(len(records), 3840))
    start = 0
    for images in loader:
        memory = model.encode_images(images.to(device))
        memory = memory.reshape(len(images), config['height'] // 32, config['width'] // 8 - 2, 256).mean(1).transpose(1, 2)
        vector = torch.nn.functional.adaptive_avg_pool1d(memory, 15).flatten(1)
        vector = torch.nn.functional.normalize(vector, dim=1).cpu().numpy()
        result[start:start + len(images)] = vector
        start += len(images)
        if start == len(images) or start % 2048 == 0 or start == len(records):
            print(json.dumps({'stage': 'encode', 'cache': destination.name, 'processed': start, 'total': len(records)}), flush=True)
    result.flush()
    del result
    os.replace(temporary, destination)
    manifest.write_text(json.dumps(fingerprint, indent=2))
    return np.load(destination, mmap_mode='c')


@torch.inference_mode()
def search(query, reference, label_ids, excluded=None):
    refs = torch.from_numpy(reference)
    ids = torch.as_tensor(label_ids)
    choices, similarities, margins = [], [], []
    for start in range(0, len(query), 128):
        block = torch.from_numpy(np.asarray(query[start:start + 128]))
        scores = block @ refs.T
        if excluded is not None:
            scores[torch.arange(len(block)), torch.as_tensor(excluded[start:start + len(block)])] = -torch.inf
        values, indices = scores.max(1)
        scores.masked_fill_(ids[None].eq(ids[indices, None]), -torch.inf)
        rival = scores.max(1).values
        choices.extend(indices.tolist())
        similarities.extend(values.tolist())
        margins.extend((values - rival).tolist())
    return np.asarray(choices), np.asarray(similarities), np.asarray(margins)


def audit_gallery(records, vectors, label_ids, baseline_path, output, similarity, margin,
                  protocol='leave-one-image-out reference classifier; frozen encoder never trained on query images; includes known plates'):
    validation = np.flatnonzero(records.split.eq('validation').to_numpy())
    neighbors, scores, gaps = search(vectors[validation], vectors, label_ids, validation)
    assert not np.any(neighbors == validation)
    accepted = (scores >= similarity) & (gaps >= margin)
    baseline = pd.read_csv(baseline_path, dtype=str).set_index('path')
    query = records.iloc[validation].reset_index(drop=True)
    previous = baseline.loc[query.path, 'prediction'].to_numpy()
    proposed = records.iloc[neighbors].label.to_numpy()
    chosen = np.where(accepted, proposed, previous)
    targets = query.label.to_numpy()
    before = np.asarray([distance(a, b) for a, b in zip(targets, previous)])
    after = np.asarray([distance(a, b) for a, b in zip(targets, chosen)])
    pd.DataFrame({'path': query.path, 'target': targets, 'before': previous, 'after': chosen,
                  'reference': records.iloc[neighbors].path.to_numpy(), 'neighbor_label': proposed,
                  'similarity': scores, 'margin': gaps, 'accepted': accepted,
                  'distance_before': before, 'distance_after': after}).to_csv(output / 'gallery_audit.csv', index=False)
    correct = proposed == targets
    report = {'query_images': len(query), 'gallery_images_before_self_exclusion': len(records),
              'accepted': int(accepted.sum()), 'accepted_correct': int(correct[accepted].sum()),
              'accepted_wrong': int((~correct[accepted]).sum()), 'edits_before': int(before.sum()),
              'edits_after': int(after.sum()), 'similarity_threshold': similarity, 'margin_threshold': margin,
              'query_image_excluded_from_own_gallery': True,
              'other_validation_labels_used_as_references': True,
              'comparable_to_original_grouped_validation': False,
              'protocol': protocol}
    (output / 'gallery_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'stage': 'gallery_audit', **report}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--checkpoint', default='runs/strong/best.pt')
    parser.add_argument('--split', default='data/split.csv')
    parser.add_argument('--cache', default='runs/reference_search')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--similarity', type=float, default=0.95)
    parser.add_argument('--margin', type=float, default=0.05)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    torch.set_num_threads(6)
    device = choose_device(args.device)
    root, cache, output = Path(args.root), Path(args.cache), Path(args.output)
    cache.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert not checkpoint['signature'].get('validation_used_for_training', False)
    assert checkpoint['signature']['split_sha256'] == sha(args.split)
    del checkpoint
    records = pd.read_csv(args.split, dtype=str).reset_index(drop=True)
    assert records.path.is_unique
    template = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
    test_records = pd.DataFrame({'path': 'test/result/' + template['index'] + '.png'})
    model, config = load_model(args.checkpoint, device)
    signature = {'checkpoint_sha256': sha(args.checkpoint), 'split_sha256': sha(args.split)}
    references = encode_records(model, config, records, root, cache / 'reference_vectors.npy', signature, device)
    queries = encode_records(model, config, test_records, root, cache / 'test_vectors.npy', signature, device)
    del model
    if device.type == 'mps':
        torch.mps.empty_cache()
    label_ids, _ = pd.factorize(records.label, sort=True)
    gallery_report = audit_gallery(records, references, label_ids, 'runs/refine/ensemble_validation.csv', cache, args.similarity, args.margin)
    assert gallery_report['accepted'] > 0
    assert gallery_report['accepted_wrong'] / gallery_report['accepted'] <= 0.005, 'Reference matching precision is insufficient.'
    assert gallery_report['edits_after'] < gallery_report['edits_before'], 'Reference matching did not improve the auxiliary check.'
    nearest_path = cache / 'test_neighbors.csv'
    if nearest_path.exists():
        nearest = pd.read_csv(nearest_path)
        assert nearest['index'].astype(str).tolist() == template['index'].tolist()
        neighbors, similarities, margins = nearest.reference_index.to_numpy(), nearest.similarity.to_numpy(), nearest.margin.to_numpy()
    else:
        neighbors, similarities, margins = search(queries, references, label_ids)
        pd.DataFrame({'index': template['index'], 'reference_index': neighbors, 'similarity': similarities,
                      'margin': margins}).to_csv(nearest_path, index=False)
    accepted = (similarities >= args.similarity) & (margins >= args.margin)
    submission = pd.read_csv(args.submission, dtype=str, keep_default_na=False)
    assert submission['index'].tolist() == template['index'].tolist()
    previous = submission.label.copy()
    reference_labels = records.iloc[neighbors].label.to_numpy()
    submission.loc[accepted, 'label'] = reference_labels[accepted]
    assert submission.label.str.fullmatch(r'[ABCEHKMOPTXY]\d{3}[ABCEHKMOPTXY]{2}\d{2,3}').all()
    changed = submission.label.ne(previous).to_numpy()
    audit = pd.DataFrame({'index': template['index'], 'before': previous, 'after': submission.label,
                          'reference': records.iloc[neighbors].path.to_numpy(), 'similarity': similarities,
                          'margin': margins, 'accepted': accepted, 'changed': changed})
    audit.to_csv(output.with_suffix('.audit.csv'), index=False)
    submission.to_csv(output, index=False)
    report = {'rows': len(submission), 'accepted_references': int(accepted.sum()), 'changed_predictions': int(changed.sum()),
              'similarity_threshold': args.similarity, 'margin_threshold': args.margin,
              'source_submission_sha256': sha(args.submission), 'encoder_checkpoint_sha256': sha(args.checkpoint),
              'reference_split_sha256': sha(args.split), 'csv_sha256': sha(output),
              'validation_used_for_training': True, 'reference_scope': 'all clean labeled images including former validation',
              'independent_validation_score': None, 'public_score': None}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'stage': 'reference_submission', **report}), flush=True)


if __name__ == '__main__':
    main()
