"""Bright-/Dark-Field Decomposition (BDFD): two clipped gain views of one diffraction pattern.

    I_l = clip(kappa_l I, 0, I_sat),   I_h = clip(kappa_h I, 0, I_sat),   I_sat = 4095, alpha = 0.85

kappa_l = alpha I_sat / I_max maps I_max, the 99.5th percentile of the training intensities, to alpha I_sat.
kappa_h = alpha I_sat / I_df uses instead the 99.5th percentile I_df of the training intensities outside the
bright-field disc, whose radius encloses 90 % of the energy of the mean training pattern. Both gains are computed
once from the training patterns and then fixed.
"""

import numpy as np
import torch
from torch import nn

SATURATION, HEADROOM, PERCENTILE = 4095.0, 0.85, 99.5


def bright_field_radius(patterns, energy=0.9):
    """Smallest radius (0.5 px steps) of the centred disc that holds `energy` of the mean pattern."""

    mean = np.asarray(patterns, dtype=np.float64).mean(0)
    y, x = np.indices(mean.shape)
    r = np.hypot(y - mean.shape[0] // 2, x - mean.shape[1] // 2)
    for radius in np.arange(0.5, mean.shape[0] / 2, 0.5):
        if mean[r <= radius].sum() >= energy * mean.sum():
            return float(radius)
    return float(mean.shape[0] / 2)


def bdfd_gains(max_patterns, dark_field_patterns=None):
    """(kappa_l, kappa_h) from training patterns (N, H, W).

    max_patterns gives I_max; dark_field_patterns (default: the same) give the disc radius and I_df.
    """

    max_patterns = np.asarray(max_patterns, dtype=np.float32)
    dark = max_patterns if dark_field_patterns is None else np.asarray(dark_field_patterns, dtype=np.float32)
    kappa_l = HEADROOM * SATURATION / float(np.percentile(max_patterns, PERCENTILE))
    radius = bright_field_radius(dark)
    size = dark.shape[-1]
    y, x = np.indices((size, size))
    outside = np.hypot(y - size // 2, x - size // 2) > radius
    kappa_h = HEADROOM * SATURATION / float(np.percentile(dark * outside, PERCENTILE))
    return kappa_l, kappa_h


class BDFD(nn.Module):
    """Low-gain view (strong peaks below I_sat) and high-gain view (dark-field fringes expanded, core saturated)."""

    def __init__(self, kappa_l=1.0, kappa_h=1.0):
        super().__init__()
        self.register_buffer("kappa_l", torch.tensor(float(kappa_l)))
        self.register_buffer("kappa_h", torch.tensor(float(kappa_h)))

    def forward(self, intensity):
        return (torch.clamp(self.kappa_l * intensity, 0, SATURATION),
                torch.clamp(self.kappa_h * intensity, 0, SATURATION))
