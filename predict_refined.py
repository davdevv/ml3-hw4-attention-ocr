import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch

from decoding_search import InferenceImages, beam_candidates, load_model, minimum_risk
from train import choose_device, metric_summary
from inference_reuse import encode_with_reuse
from rapidfuzz.distance.Levenshtein import distance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--checkpoint', default='runs/strong/best.pt')
    parser.add_argument('--ensemble-checkpoint', action='append', default=[])
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', default='data/split.csv')
    parser.add_argument('--validation', action='store_true')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--stretch-weight', type=float, default=0.0)
    parser.add_argument('--model-weights', type=float, nargs='+')
    parser.add_argument('--save-candidates', action='store_true')
    parser.add_argument('--reuse-identical-views', action='store_true')
    parser.add_argument('--log-every-batches', type=int, default=50)
    args = parser.parse_args()
    assert 0 <= args.stretch_weight <= 1
    assert args.log_every_batches > 0
    torch.set_num_threads(6)
    device = choose_device(args.device)
    checkpoint_paths = [args.checkpoint, *args.ensemble_checkpoint]
    model_weights = args.model_weights or [1 / len(checkpoint_paths)] * len(checkpoint_paths)
    assert len(model_weights) == len(checkpoint_paths)
    assert all(weight > 0 for weight in model_weights) and math.isclose(sum(model_weights), 1.0)
    loaded = [load_model(path, device) for path in checkpoint_paths]
    signatures = [torch.load(path, map_location='cpu', weights_only=True)['signature'] for path in checkpoint_paths]
    root, output = Path(args.root), Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.validation:
        for signature in signatures:
            assert not signature.get('validation_used_for_training', False)
            assert hashlib.sha256(Path(args.split).read_bytes()).hexdigest() == signature['split_sha256']
        records = pd.read_csv(args.split, dtype={'label': str})
        records = records[records.split.eq('validation')].reset_index(drop=True)
        template = None
    else:
        template = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
        records = pd.DataFrame({'path': ['test/result/' + value + '.png' for value in template['index']]})
    loaders = []
    decoders = []
    weights = []
    views = [(name, weight) for name, weight in [('base', (1 - args.stretch_weight) / 2),
             ('center', (1 - args.stretch_weight) / 2), ('stretch', args.stretch_weight)] if weight > 0]
    for (model, config), model_weight in zip(loaded, model_weights):
        for variant, weight in views:
            dataset = InferenceImages(records, root, config['height'], config['width'], variant)
            loaders.append(torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=0))
            decoders.append(model)
            weights.append(weight * model_weight)
    predictions = []
    candidate_rows = []
    reused_images = 0
    started = time.monotonic()
    with torch.inference_mode():
        for batch_index, images in enumerate(zip(*loaders)):
            if args.reuse_identical_views:
                memories, reused = encode_with_reuse(decoders, images, device)
                reused_images += reused
            else:
                memories = [model.encode_images(image.to(device)) for model, image in zip(decoders, images)]
            candidates, scores = beam_candidates(decoders, memories, weights, beam_size=8, constrained=True)
            if args.save_candidates:
                start = len(predictions)
                candidate_rows.extend({'path': source.path, 'candidates': texts, 'scores': values}
                                      for source, texts, values in zip(records.iloc[start:start + len(candidates)].itertuples(), candidates, scores))
            predictions.extend(minimum_risk(texts, probabilities) for texts, probabilities in zip(candidates, scores))
            if batch_index == 0 or (batch_index + 1) % args.log_every_batches == 0:
                elapsed = time.monotonic() - started
                print(json.dumps({'processed': len(predictions), 'total': len(records),
                                  'seconds': elapsed, 'images_per_second': len(predictions) / elapsed}), flush=True)
    assert len(predictions) == len(records)
    report = {'rows': len(records), 'recipe': 'weighted image-view probability ensemble, syntax beam8, minimum Levenshtein risk',
              'views': views, 'per_stream_weights': weights,
              'model_weights': model_weights,
              'identical_encoder_views_reused': reused_images,
              'checkpoint_sha256': hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
              'ensemble_checkpoints_sha256': [hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in checkpoint_paths],
              'validation_used_for_training': any(signature.get('validation_used_for_training', False) for signature in signatures)}
    if args.validation:
        rows = [{'path': record.path, 'target': record.label, 'prediction': prediction,
                 'distance': distance(record.label, prediction), 'subset': record.subset}
                for record, prediction in zip(records.itertuples(), predictions)]
        pd.DataFrame(rows).to_csv(output, index=False)
        report.update(metric_summary(rows))
    else:
        template['label'] = predictions
        assert template['index'].is_unique
        assert template['label'].str.fullmatch(r'[ABCEHKMOPTXY]\d{3}[ABCEHKMOPTXY]{2}\d{2,3}').all()
        template.to_csv(output, index=False)
        report['submission_status'] = 'not_submitted'
    report['csv_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    if args.save_candidates:
        candidates_path = output.with_suffix('.candidates.json')
        candidates_path.write_text(json.dumps(candidate_rows))
        report['candidates_file'] = candidates_path.name
        report['candidates_sha256'] = hashlib.sha256(candidates_path.read_bytes()).hexdigest()
    output.with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
