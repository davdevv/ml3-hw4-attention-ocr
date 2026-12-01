import io
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from model import PAD, encode


class PlateDataset(torch.utils.data.Dataset):
    def __init__(self, records, root, height=64, width=256, augment=False,
                 center_crop_probability=0.0, perspective_probability=0.0, stretch_probability=0.0):
        self.records = records.reset_index(drop=True)
        self.root = Path(root)
        self.height, self.width = height, width
        self.augment = augment
        self.center_crop_probability = center_crop_probability
        self.perspective_probability = perspective_probability
        assert 0 <= stretch_probability <= 1
        self.stretch_probability = stretch_probability

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]
        with Image.open(self.root / row['path']) as original:
            image = original.convert('RGB')
        if (self.augment and self.center_crop_probability > 0 and
                image.width / image.height < 2.5 and random.random() < self.center_crop_probability):
            height = round(max(image.height * 0.5, image.width / 2.5))
            top = max(0, min(image.height - height, round(image.height * random.uniform(0.5, 0.6) - height / 2)))
            image = image.crop((0, top, image.width, top + height))
        stretch = self.augment and self.stretch_probability > 0 and random.random() < self.stretch_probability
        image = (image.resize((self.width, self.height), Image.Resampling.BICUBIC) if stretch else
                 ImageOps.contain(image, (self.width, self.height), method=Image.Resampling.BICUBIC))
        canvas = Image.new('RGB', (self.width, self.height), (124, 116, 104))
        left = (self.width - image.width) // 2
        top = (self.height - image.height) // 2
        canvas.paste(image, (left, top))
        if self.augment:
            if self.perspective_probability > 0 and random.random() < self.perspective_probability:
                width, height = canvas.size
                dx, dy = max(1, round(width * 0.06)), max(1, round(height * 0.15))
                starts = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
                ends = [[random.randint(0, dx), random.randint(0, dy)],
                        [width - 1 - random.randint(0, dx), random.randint(0, dy)],
                        [width - 1 - random.randint(0, dx), height - 1 - random.randint(0, dy)],
                        [random.randint(0, dx), height - 1 - random.randint(0, dy)]]
                canvas = TF.perspective(canvas, starts, ends, InterpolationMode.BILINEAR, fill=(124, 116, 104))
            canvas = TF.affine(canvas, random.uniform(-4, 4),
                               [random.randint(-3, 3), random.randint(-2, 2)],
                               random.uniform(0.92, 1.04), [random.uniform(-3, 3), 0],
                               interpolation=InterpolationMode.BILINEAR, fill=(124, 116, 104))
            if random.random() < 0.7:
                canvas = ImageEnhance.Brightness(canvas).enhance(random.uniform(0.75, 1.25))
                canvas = ImageEnhance.Contrast(canvas).enhance(random.uniform(0.75, 1.3))
                canvas = ImageEnhance.Color(canvas).enhance(random.uniform(0.5, 1.4))
            if random.random() < 0.15:
                canvas = canvas.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 0.8)))
            if random.random() < 0.15:
                buffer = io.BytesIO()
                canvas.save(buffer, format='JPEG', quality=random.randint(50, 95))
                buffer.seek(0)
                with Image.open(buffer) as compressed:
                    canvas = compressed.convert('RGB')
        tensor = TF.to_tensor(canvas)
        tensor = TF.normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        label = str(row.get('label', ''))
        return {'image': tensor, 'text': label, 'path': row['path'],
                'subset': row.get('subset', 'test')}


def collate(batch):
    sequences = [encode(item['text']) for item in batch]
    targets = torch.full((len(batch), max(map(len, sequences))), PAD, dtype=torch.long)
    for index, sequence in enumerate(sequences):
        targets[index, :len(sequence)] = torch.tensor(sequence)
    return {'images': torch.stack([item['image'] for item in batch]), 'targets': targets,
            'texts': [item['text'] for item in batch],
            'paths': [item['path'] for item in batch],
            'subsets': [item['subset'] for item in batch]}


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
