"""Amplitude-phase reconstruction loss.

    L = L_A + lambda_phi L_phi,   lambda_phi = 1.3
    L_A   = MSE(A_n, A_n*) + 0.12 G(A_n, A_n*) + 0.1 (1 - SSIM(A_n, A_n*))
    L_phi = MSE(c, cos phi*) + MSE(s, sin phi*) + 0.12 [G(c, cos phi*) + G(s, sin phi*)]
            + 0.05 [(1 - SSIM(c, cos phi*)) + (1 - SSIM(s, sin phi*))]

G is the mean absolute finite-difference error along x and y; SSIM uses an 11 x 11 Gaussian window (sigma 1.5).
(c, s) are the outputs on the unit circle, so the pointwise phase term equals 2 (1 - cos(phi - phi*)).
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def gaussian_window(size=11, sigma=1.5):
    g = torch.tensor([np.exp(-(x - size // 2) ** 2 / (2 * sigma ** 2)) for x in range(size)], dtype=torch.float32)
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_loss(pred, target, window_size=11):
    """1 - mean SSIM with constants for a unit data range."""

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    channels = pred.shape[1]
    kernel = gaussian_window(window_size).to(pred.device).repeat(channels, 1, 1, 1)

    def blur(x):
        return F.conv2d(x, kernel, padding=window_size // 2, groups=channels)

    mu_p, mu_t = blur(pred), blur(target)
    var_p, var_t, cov = blur(pred * pred) - mu_p ** 2, blur(target * target) - mu_t ** 2, blur(pred * target) - mu_p * mu_t
    ssim = (2 * mu_p * mu_t + c1) * (2 * cov + c2) / ((mu_p ** 2 + mu_t ** 2 + c1) * (var_p + var_t + c2))
    return 1.0 - torch.mean(ssim)


def gradient_loss(pred, target):
    dx = F.l1_loss(pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1])
    dy = F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :])
    return (dx + dy) / 2


class ReconstructionLoss(nn.Module):
    def __init__(self, amplitude_weight=1.0, phase_weight=1.3, gradient_weight=0.12, ssim_weight=0.1):
        super().__init__()
        self.amplitude_weight, self.phase_weight = amplitude_weight, phase_weight
        self.gradient_weight, self.ssim_weight = gradient_weight, ssim_weight

    def forward(self, outputs, amplitude, phase):
        """outputs = (A_n, c, s); amplitude = normalized label A_n*; phase = label in rad. All (N, 1, H, W)."""

        a, c, s = outputs
        loss_a = (F.mse_loss(a, amplitude) + self.gradient_weight * gradient_loss(a, amplitude)
                  + self.ssim_weight * ssim_loss(a, amplitude))
        tc, ts = torch.cos(phase), torch.sin(phase)
        loss_p = (F.mse_loss(c, tc) + F.mse_loss(s, ts)
                  + self.gradient_weight * (gradient_loss(c, tc) + gradient_loss(s, ts))
                  + self.ssim_weight * (ssim_loss(c, tc) + ssim_loss(s, ts)) / 2)
        return self.amplitude_weight * loss_a + self.phase_weight * loss_p
