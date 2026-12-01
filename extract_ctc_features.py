import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from decoding_search import InferenceImages, load_model
from train import choose_device


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', default='runs/ctc_features')
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    split = Path('data/split.csv')
    checkpoint_path = Path('runs/strong/best.pt')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    assert not checkpoint['signature'].get('validation_used_for_training', False)
    assert checkpoint['signature']['split_sha256'] == hashlib.sha256(split.read_bytes()).hexdigest()
    del checkpoint
    if args.test:
        template = pd.read_csv(Path(args.root) / 'submission.csv', dtype=str)
        records = pd.DataFrame({'path': 'test/result/' + template['index'] + '.png'})
    else:
        records = pd.read_csv(split, dtype=str)
    signature = {'checkpoint_sha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                 'split_sha256': hashlib.sha256(split.read_bytes()).hexdigest(),
                 'records_sha256': hashlib.sha256(records.to_csv(index=False).encode()).hexdigest(),
                 'input_channels': 512, 'input_columns': 30, 'feature_dimension': 15360,
                 'layout': 'channel-major flattened; channels concatenate top and bottom spatial row; no spatial pooling',
                 'view': 'base', 'validation_used_for_training': False}
    destination = output / ('test_vectors.npy' if args.test else 'reference_vectors.npy')
    assert not destination.exists()
    device = choose_device('auto')
    model, config = load_model(str(checkpoint_path), device)
    dataset = InferenceImages(records, args.root, config['height'], config['width'], 'base')
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, num_workers=2)
    temporary = destination.with_suffix('.partial.npy')
    result = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=(len(records), 15360))
    start = 0
    for images in loader:
        memory = model.encode_images(images.to(device))
        sequence = memory.reshape(len(images), 2, 30, 256).permute(0, 2, 1, 3).reshape(len(images), 30, 512)
        result[start:start + len(images)] = sequence.transpose(1, 2).flatten(1).cpu().numpy()
        start += len(images)
        if start % 2048 == 0 or start == len(records):
            print(json.dumps({'encoded': start, 'total': len(records)}), flush=True)
    result.flush()
    del result
    os.replace(temporary, destination)
    destination.with_suffix('.json').write_text(json.dumps(signature, indent=2))


if __name__ == '__main__':
    main()
