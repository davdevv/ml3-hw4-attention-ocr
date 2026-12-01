import torch
from torch import nn
from torch.nn import functional as F


class AffineRectifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 8)), nn.Flatten(),
            nn.Linear(1024, 64), nn.GELU(),
        )
        self.regression = nn.Linear(64, 6)
        nn.init.zeros_(self.regression.weight)
        nn.init.zeros_(self.regression.bias)

    def transform(self, images):
        parameters = self.regression(self.features(images)).tanh()
        angle = parameters[:, 0] * (torch.pi / 12)
        scale_x = (.15 * parameters[:, 1]).exp()
        scale_y = (.15 * parameters[:, 2]).exp()
        shear = .15 * parameters[:, 3]
        cosine, sine = angle.cos(), angle.sin()
        ratio = images.shape[-1] / images.shape[-2]
        first = torch.stack([cosine * scale_x, (cosine * shear - sine * scale_y) / ratio,
                             .15 * parameters[:, 4]], dim=-1)
        second = torch.stack([sine * scale_x * ratio, sine * shear + cosine * scale_y,
                              .15 * parameters[:, 5]], dim=-1)
        return torch.stack([first, second], dim=1)

    def forward(self, images):
        theta = self.transform(images)
        grid = F.affine_grid(theta, images.shape, align_corners=False)
        return F.grid_sample(images, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
