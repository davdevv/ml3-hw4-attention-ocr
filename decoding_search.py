import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from rapidfuzz.distance.Levenshtein import distance
from torchvision.transforms import functional as TF

from model import ALPHABET, BOS, EOS, PAD, VOCAB_SIZE, PlateAttention, decode
from train import choose_device, metric_summary


class InferenceImages(torch.utils.data.Dataset):
    def __init__(self, records, root, height, width, variant='base'):
        self.records = records.reset_index(drop=True)
        self.root = Path(root)
        self.height, self.width, self.variant = height, width, variant

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        with Image.open(self.root / self.records.iloc[index]['path']) as source:
            image = source.convert('RGB')
        if self.variant == 'center' and image.width / image.height < 2.5:
            height = round(max(image.height * 0.5, image.width / 2.5))
            top = max(0, min(image.height - height, round(image.height * 0.55 - height / 2)))
            image = image.crop((0, top, image.width, top + height))
        if self.variant == 'contrast':
            image = ImageOps.autocontrast(image, cutoff=1)
        if self.variant == 'stretch':
            canvas = image.resize((self.width, self.height), Image.Resampling.BICUBIC)
            return TF.normalize(TF.to_tensor(canvas), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        image = ImageOps.contain(image, (self.width, self.height), method=Image.Resampling.BICUBIC)
        canvas = Image.new('RGB', (self.width, self.height), (124, 116, 104))
        canvas.paste(image, ((self.width - image.width) // 2, (self.height - image.height) // 2))
        return TF.normalize(TF.to_tensor(canvas), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def load_model(checkpoint_path, device, size=None):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    assert checkpoint['signature']['alphabet'] == ALPHABET
    config = dict(checkpoint['config']['model'])
    state = checkpoint['model']
    if size:
        config.update(height=size[0], width=size[1])
        state['row_position'] = torch.nn.functional.interpolate(
            state['row_position'], size=(size[0] // 32, 1), mode='bilinear', align_corners=False)
        state['col_position'] = torch.nn.functional.interpolate(
            state['col_position'], size=(1, size[1] // 8 - 2), mode='bilinear', align_corners=False)
    model = PlateAttention(**config, pretrained=False).to(device).eval()
    model.load_state_dict(state)
    return model, config


@torch.inference_mode()
def cache_memory(model, records, root, config, variant, device, cache, batch_size=64):
    if cache.exists():
        return torch.load(cache, map_location='cpu', weights_only=True)
    dataset = InferenceImages(records, root, config['height'], config['width'], variant)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=0)
    chunks = [model.encode_images(images.to(device)).cpu() for images in loader]
    memory = torch.cat(chunks)
    torch.save(memory, cache)
    return memory


def syntax_mask(step, device):
    mask = torch.zeros(VOCAB_SIZE, dtype=torch.bool, device=device)
    if step in [0, 4, 5]:
        allowed = [index + 3 for index, char in enumerate(ALPHABET) if char.isalpha()]
    elif step < 8:
        allowed = [index + 3 for index, char in enumerate(ALPHABET) if char.isdigit()]
    elif step == 8:
        allowed = [EOS] + [index + 3 for index, char in enumerate(ALPHABET) if char.isdigit()]
    else:
        allowed = [EOS]
    mask[allowed] = True
    return mask


@torch.inference_mode()
def beam_candidates(model, memories, weights, beam_size=8, constrained=False):
    models = list(model) if isinstance(model, (list, tuple)) else [model] * len(memories)
    assert len(models) == len(memories) == len(weights)
    assert all(weight > 0 for weight in weights) and math.isclose(sum(weights), 1.0)
    device = memories[0].device
    batch_size = len(memories[0])
    memories = [memory.repeat_interleave(beam_size, 0) for memory in memories]
    tokens = torch.full((batch_size, beam_size, 1), BOS, dtype=torch.long, device=device)
    scores = torch.full((batch_size, beam_size), -torch.inf, device=device)
    scores[:, 0] = 0
    finished = torch.zeros(batch_size, beam_size, dtype=torch.bool, device=device)
    for step in range(10):
        parts = []
        for decoder, memory, weight in zip(models, memories, weights):
            logits = decoder.decode_tokens(memory, tokens.flatten(0, 1))[:, -1]
            logits[:, [PAD, BOS]] = -torch.inf
            parts.append(logits.log_softmax(-1) + math.log(weight))
        log_probs = torch.logsumexp(torch.stack(parts), dim=0).reshape(batch_size, beam_size, VOCAB_SIZE)
        if constrained:
            log_probs = log_probs.masked_fill(~syntax_mask(step, device)[None, None], -torch.inf)
        log_probs = log_probs.masked_fill(finished[:, :, None], -torch.inf)
        log_probs[:, :, EOS] = torch.where(finished, 0.0, log_probs[:, :, EOS])
        scores, selected = (scores[:, :, None] + log_probs).flatten(1).topk(beam_size, dim=1)
        parents, next_tokens = selected // VOCAB_SIZE, selected % VOCAB_SIZE
        tokens = tokens.gather(1, parents[:, :, None].expand(-1, -1, tokens.size(-1)))
        tokens = torch.cat([tokens, next_tokens[:, :, None]], -1)
        finished = finished.gather(1, parents) | next_tokens.eq(EOS)
        if finished.all():
            break
    return [[decode(sequence) for sequence in item] for item in tokens[:, :, 1:].cpu().tolist()], scores.cpu().tolist()


def minimum_risk(candidates, scores):
    scores = np.asarray(scores, dtype=float)
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    risks = [sum(probability * distance(candidate, other)
                 for probability, other in zip(probabilities, candidates)) for candidate in candidates]
    return candidates[int(np.argmin(risks))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--checkpoint', default='runs/strong/best.pt')
    parser.add_argument('--split', default='data/split.csv')
    parser.add_argument('--output', default='runs/improvement/decoding')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    torch.set_num_threads(6)
    device = choose_device(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records = pd.read_csv(args.split, dtype={'label': str})
    records = records[records.split.eq('validation')].reset_index(drop=True)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert not checkpoint['signature'].get('validation_used_for_training', False)
    split_hash = hashlib.sha256(Path(args.split).read_bytes()).hexdigest()
    assert checkpoint['signature']['split_sha256'] == split_hash
    weight_hash = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()[:12]
    model, config = load_model(args.checkpoint, device)
    memories = {}
    for variant in ['base', 'center', 'contrast']:
        cache = output / f'memory_{weight_hash}_{split_hash[:8]}_{variant}.pt'
        memories[variant] = cache_memory(model, records, args.root, config, variant, device, cache)
        print('Encoded variant:', variant, flush=True)
    recipes = [
        ('beam8', ['base'], [1.0], False),
        ('syntax_beam8', ['base'], [1.0], True),
        ('center_syntax', ['center'], [1.0], True),
        ('center_tta', ['base', 'center'], [0.5, 0.5], True),
        ('contrast_tta', ['base', 'contrast'], [0.5, 0.5], True),
    ]
    summary = []
    for name, variants, weights, constrained in recipes:
        candidates_path = output / f'{weight_hash}_{split_hash[:8]}_{name}_candidates.json'
        if candidates_path.exists():
            candidates_rows = json.loads(candidates_path.read_text())
        else:
            candidates_rows = []
            for start in range(0, len(records), 32):
                batch_memories = [memories[variant][start:start + 32].to(device) for variant in variants]
                texts, scores = beam_candidates(model, batch_memories, weights, constrained=constrained)
                candidates_rows.extend({'candidates': candidates, 'scores': probabilities}
                                       for candidates, probabilities in zip(texts, scores))
            candidates_path.write_text(json.dumps(candidates_rows))
        for mode in ['map', 'mbr']:
            rows = []
            for source, candidates in zip(records.itertuples(), candidates_rows):
                prediction = (candidates['candidates'][0] if mode == 'map'
                              else minimum_risk(candidates['candidates'], candidates['scores']))
                rows.append({'path': source.path, 'target': source.label, 'prediction': prediction,
                             'distance': distance(source.label, prediction), 'subset': source.subset})
            metrics = {'recipe': name, 'decision': mode, **metric_summary(rows)}
            summary.append(metrics)
            pd.DataFrame(rows).to_csv(output / f'{name}_{mode}_predictions.csv', index=False)
            print(json.dumps(metrics), flush=True)
        pd.DataFrame(summary).to_csv(output / 'comparison.csv', index=False)
    (output / 'provenance.json').write_text(json.dumps({'weights_sha256_prefix': weight_hash,
        'split_sha256': split_hash, 'selection': 'grouped validation', 'recipes': recipes}, indent=2))


if __name__ == '__main__':
    main()
