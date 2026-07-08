"""
The supervised flow-signature model: a deliberately SMALL 2-D CNN, plus the
frequency-shift augmentation that makes it tolerate a site-to-site band shift.

Why small (~24k parameters)?
    The training labels come from only 3 controlled cascade releases (one night).
    A large network would memorise those 3 events and report inflated metrics that
    do not generalise. With so few independent events, a small model that is forced
    to learn the general spectral shape is the CORRECT choice, not a compromise.

Why frequency-shift augmentation?
    Coupling and site effects move the cascade band from sensor to sensor and, more
    importantly, from site A to site B. Randomly translating the spectrogram along
    the frequency axis during training forces the model to key on the SHAPE of the
    pattern, not an absolute frequency -- a spectral analogue of SpecAugment's
    frequency masking (Park et al., 2019, Interspeech). See docs/METHODS.md.
"""
import numpy as np
import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """3 conv blocks -> global average pool -> 1 logit.

    Each block is Conv(3x3) -> BatchNorm -> ReLU -> MaxPool(2). The channel count
    grows (n->16->32->64) as the spatial size shrinks -- the standard CNN funnel.
    Global average pooling collapses whatever spatial map remains to one value per
    filter, which (a) summarises "how present is this learned pattern" and (b) makes
    the network accept a variable number of time frames.
    """

    def __init__(self, n_channels: int = 3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1),   # learn local time-frequency patterns
                nn.BatchNorm2d(o),               # stabilise training
                nn.ReLU(),                       # non-linearity
                nn.MaxPool2d(2))                 # downsample + small-shift tolerance

        self.net = nn.Sequential(
            block(n_channels, 16), block(16, 32), block(32, 64),
            nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(64, 1)               # 64 features -> 1 logit (log-odds)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1)).squeeze(1)


def freq_shift(batch: torch.Tensor, max_bins: int) -> torch.Tensor:
    """Translate a batch along the frequency axis (dim=2) by a random amount and
    zero-fill the exposed edge. Rehearses the site-A -> site-B band shift so the
    model learns relative spectral shape rather than absolute frequency.
    """
    if max_bins <= 0:
        return batch
    k = int(np.random.randint(-max_bins, max_bins + 1))
    if k == 0:
        return batch
    out = torch.roll(batch, shifts=k, dims=2)
    if k > 0:
        out[:, :, :k, :] = 0
    else:
        out[:, :, k:, :] = 0
    return out
