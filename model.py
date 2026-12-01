import math

import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from rectification import AffineRectifier


ALPHABET = "0123456789ABCEHKMOPTXY"
PAD, BOS, EOS = 0, 1, 2
VOCAB_SIZE = len(ALPHABET) + 3


def encode(text):
    return [BOS] + [ALPHABET.index(char) + 3 for char in text] + [EOS]


def decode(tokens):
    result = []
    for token in tokens:
        if token == EOS:
            break
        if token >= 3:
            result.append(ALPHABET[token - 3])
    return "".join(result)


class PlateAttention(nn.Module):
    def __init__(self, width=256, height=64, d_model=256, heads=8,
                 layers=4, dropout=0.1, pretrained=True, rectify=False):
        super().__init__()
        self.rectifier = AffineRectifier() if rectify else nn.Identity()
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = convnext_tiny(weights=weights, stochastic_depth_prob=0.1)
        self.backbone = backbone.features
        self.backbone[4][1].stride = (2, 1)
        self.backbone[6][1].stride = (2, 1)
        self.projection = nn.Conv2d(768, d_model, 1)
        self.row_position = nn.Parameter(torch.empty(1, d_model, height // 32, 1))
        self.col_position = nn.Parameter(torch.empty(1, d_model, 1, width // 8 - 2))
        self.memory_norm = nn.LayerNorm(d_model)
        self.embedding = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD)
        self.text_position = nn.Parameter(torch.empty(1, 11, d_model))
        layer = nn.TransformerDecoderLayer(
            d_model, heads, d_model * 4, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(d_model))
        self.head = nn.Linear(d_model, VOCAB_SIZE)
        self.d_model = d_model
        for param in [self.row_position, self.col_position, self.text_position]:
            nn.init.trunc_normal_(param, std=0.02)
        for block in self.decoder.layers:
            for param in block.parameters():
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)

    def encode_images(self, images):
        images = self.rectifier(images)
        feature_map = self.projection(self.backbone(images))
        feature_map = feature_map + self.row_position + self.col_position
        return self.memory_norm(feature_map.flatten(2).transpose(1, 2))

    def decode_tokens(self, memory, tokens):
        length = tokens.shape[1]
        embeddings = self.embedding(tokens) * math.sqrt(self.d_model)
        embeddings = embeddings + self.text_position[:, :length]
        mask = torch.ones(length, length, device=tokens.device, dtype=torch.bool).triu(1)
        output = self.decoder(
            embeddings, memory, tgt_mask=mask, tgt_key_padding_mask=tokens.eq(PAD),
        )
        return self.head(output)

    def forward(self, images, tokens):
        return self.decode_tokens(self.encode_images(images), tokens)

    @torch.no_grad()
    def generate(self, images, max_steps=10):
        memory = self.encode_images(images)
        tokens = torch.full((len(images), 1), BOS, dtype=torch.long, device=images.device)
        finished = torch.zeros(len(images), dtype=torch.bool, device=images.device)
        log_probability = torch.zeros(len(images), device=images.device)
        for _ in range(max_steps):
            logits = self.decode_tokens(memory, tokens)[:, -1]
            logits[:, [PAD, BOS]] = -torch.inf
            log_probs = logits.log_softmax(-1)
            next_token = log_probs.argmax(-1)
            log_probability += torch.where(
                finished, 0.0, log_probs.gather(1, next_token[:, None]).squeeze(1),
            )
            next_token = torch.where(finished, EOS, next_token)
            tokens = torch.cat([tokens, next_token[:, None]], dim=1)
            finished |= next_token.eq(EOS)
            if finished.all():
                break
        texts = [decode(row) for row in tokens[:, 1:].cpu().tolist()]
        return texts, log_probability.cpu().tolist()

    @torch.no_grad()
    def generate_beam(self, images, beam_size=5, max_steps=10):
        if not 1 <= beam_size <= VOCAB_SIZE - 2:
            raise ValueError('Invalid beam size')
        batch_size = len(images)
        memory = self.encode_images(images).repeat_interleave(beam_size, dim=0)
        tokens = torch.full((batch_size, beam_size, 1), BOS, dtype=torch.long, device=images.device)
        scores = torch.full((batch_size, beam_size), -torch.inf, device=images.device)
        scores[:, 0] = 0
        finished = torch.zeros(batch_size, beam_size, dtype=torch.bool, device=images.device)
        for _ in range(max_steps):
            logits = self.decode_tokens(memory, tokens.flatten(0, 1))[:, -1]
            logits[:, [PAD, BOS]] = -torch.inf
            log_probs = logits.log_softmax(-1).reshape(batch_size, beam_size, VOCAB_SIZE)
            log_probs = log_probs.masked_fill(finished[:, :, None], -torch.inf)
            log_probs[:, :, EOS] = torch.where(finished, 0.0, log_probs[:, :, EOS])
            candidates = (scores[:, :, None] + log_probs).flatten(1)
            scores, selected = candidates.topk(beam_size, dim=1)
            parents = selected // VOCAB_SIZE
            next_tokens = selected % VOCAB_SIZE
            tokens = tokens.gather(1, parents[:, :, None].expand(-1, -1, tokens.size(-1)))
            tokens = torch.cat([tokens, next_tokens[:, :, None]], dim=-1)
            finished = finished.gather(1, parents) | next_tokens.eq(EOS)
            if finished.all():
                break
        best_tokens = tokens[:, 0, 1:].cpu().tolist()
        return [decode(row) for row in best_tokens], scores[:, 0].cpu().tolist()
