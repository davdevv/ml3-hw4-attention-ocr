import argparse
from pathlib import Path

import pandas as pd
import torch

from dataset import PlateDataset, collate
from model import ALPHABET, PlateAttention
from train import choose_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--checkpoint', default='runs/strong/best.pt')
    parser.add_argument('--output', default='submission.csv')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--beam-size', type=int, default=1)
    args = parser.parse_args()
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert checkpoint['signature']['alphabet'] == ALPHABET
    config = checkpoint['config']['model']
    model = PlateAttention(**config, pretrained=False).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    root = Path(args.root)
    submission = pd.read_csv(root / 'submission.csv', dtype={'index': str}, keep_default_na=False)
    assert submission['index'].is_unique
    records = pd.DataFrame({'path': ['test/result/' + str(index) + '.png' for index in submission['index']],
                            'label': '', 'subset': 'test'})
    missing = [path for path in records.path if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError(str(missing[:5]))
    dataset = PlateDataset(records, root, height=config['height'], width=config['width'])
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate)
    predictions = []
    with torch.inference_mode():
        for batch in loader:
            images = batch['images'].to(device)
            texts, _ = (model.generate(images) if args.beam_size == 1
                        else model.generate_beam(images, beam_size=args.beam_size))
            predictions.extend(texts)
    assert len(predictions) == len(submission)
    submission['label'] = predictions
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print('Saved rows:', len(submission))


if __name__ == '__main__':
    main()
