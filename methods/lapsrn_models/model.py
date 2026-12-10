"""LapSRN (Lai et al., 2017), written from the paper, using RGB as input. """

import torch
import torch.nn as nn
import torch.nn.functional as F


def bilinear_kernel(channels, kernel_size=4):
    """Weights that make a 4x4, stride-2 transposed conv do bilinear x2 upsampling (paper's initialisation)."""
    factor = (kernel_size + 1) // 2
    centre = factor - 0.5
    filt = 1 - torch.abs(torch.arange(kernel_size).float() - centre) / factor
    weight = torch.zeros(channels, channels, kernel_size, kernel_size)
    for i in range(channels):
        weight[i, i] = filt[:, None] * filt[None, :]
    return weight


class PyramidLevel(nn.Module):
    """One x2 level: the features predict a residual that is added to the upsampled image."""

    def __init__(self, channels=64, depth=5):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.LeakyReLU(0.2, inplace=True)]
        # 4x4 transposed conv with stride 2 and padding 1 exactly doubles H and W.
        layers += [nn.ConvTranspose2d(channels, channels, 4, stride=2, padding=1),
                   nn.LeakyReLU(0.2, inplace=True)]
        self.features = nn.Sequential(*layers)
        self.to_residual = nn.Conv2d(channels, 3, 3, padding=1)
        self.upsample_image = nn.ConvTranspose2d(3, 3, 4, stride=2, padding=1, bias=False)

    def forward(self, features, image):
        features = self.features(features)
        image = self.upsample_image(image) + self.to_residual(features)
        return features, image


class LapSRN(nn.Module):
    """Stack of pyramid levels: 3 levels give x8, 4 give x16."""
    def __init__(self, levels=3, channels=64, depth=5):
        super().__init__()
        self.num_levels = levels
        self.head = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1), nn.LeakyReLU(0.2, inplace=True))
        self.levels = nn.ModuleList([PyramidLevel(channels, depth) for _ in range(levels)])
        self._init_weights()

    @property
    def scale(self):
        return 2 ** self.num_levels

    def _init_weights(self):
        # He initialisation
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, a=0.2, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for level in self.levels:
            level.upsample_image.weight.data.copy_(bilinear_kernel(3))

    def forward(self, lr):
        """lr [B, 3, h, w] in [0, 1] -> list of outputs [x2, x4, x8(, x16)]."""
        features, image = self.head(lr), lr
        outputs = []
        for level in self.levels:
            features, image = level(features, image)
            outputs.append(image)
        return outputs


def charbonnier(pred, target, eps=1e-3):
    """Charbonnier loss, a smooth L1"""
    return torch.sqrt((pred - target) ** 2 + eps ** 2).mean()


def lapsrn_loss(outputs, hr):
    """Sum of Charbonnier losses over all levels, each against the HR image resized to its size."""
    loss = 0.0
    for output in outputs:
        if output.shape[-2:] == hr.shape[-2:]:
            target = hr
        else:
            target = F.interpolate(hr, size=output.shape[-2:], mode="bicubic",
                                   antialias=True, align_corners=False)
        loss = loss + charbonnier(output, target)
    return loss