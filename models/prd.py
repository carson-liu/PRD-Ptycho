"""Projection-recoupled decoding (PRD).

One PRD step takes the current patch O = A u (amplitude A > 0, unit phase vector u), its diffraction pattern I and
the probe P, and returns an updated patch:

    Psi  = F{P O},   Psi' = sqrt(I) Psi / |Psi|,   O' = F^-1{Psi'} P* / (|P|^2 + eps max|P|^2)     (projection)
    d_theta = arg(O' u*),   d_a = clip(log(|O'| / A), -2, 2)                                      (residual)
    (delta_theta, delta_a) = g_k([cos d_theta, sin d_theta, d_a, c, s, A_n])                       (update network)
    u <- u exp(i delta_theta),   A <- A exp(delta_a)                                              (rotation, rescaling)

The rotation keeps u on the unit circle and the rescaling keeps A positive. The last layer of every g_k starts at
zero, so each step is the identity update at initialization; the K steps have separate weights.
"""

import torch
from torch import nn

PROBE_EPS, OFFSET, LOG_RATIO_CLIP = 1e-3, 1e-6, 2.0


def magnitude_projection(patch, intensity, probe, dose_normalization=False):
    """Replace the Fourier magnitude of the exit wave by sqrt(I) and map it back to the object plane.

    patch (N, H, W) complex, intensity (N, H, W) counts, probe (H, W) complex. With dose_normalization the measured
    magnitude is rescaled per pattern to the predicted total intensity, so the step does not depend on the count scale
    (used for cross-scan transfer).
    """

    psi = torch.fft.fftshift(torch.fft.fft2(patch * probe), dim=(-2, -1))
    counts = intensity.clamp_min(0)
    root = torch.sqrt(counts)
    if dose_normalization:
        predicted = (torch.abs(psi) ** 2).sum((-2, -1), keepdim=True)
        root = root * torch.sqrt((predicted + OFFSET) / (counts.sum((-2, -1), keepdim=True) + OFFSET))
    psi = root * psi / (torch.abs(psi) + OFFSET)
    exit_wave = torch.fft.ifft2(torch.fft.ifftshift(psi, dim=(-2, -1)))
    return exit_wave * torch.conj(probe) / (torch.abs(probe) ** 2 + PROBE_EPS * float(torch.abs(probe).max()) ** 2)


class PRDStep(nn.Module):
    """Update network g_k: six residual and state channels -> (delta_theta, delta_a), zero-initialized output."""

    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(6, hidden, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(), nn.Conv2d(hidden, 2, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, intensity, amplitude_n, c, s, probe, amplitude_range, dose_normalization=False):
        """amplitude_n, c, s: (N, 1, H, W) with (c, s) on the unit circle; returns the updated triple."""

        low, high = amplitude_range
        amplitude = low + amplitude_n[:, 0] * (high - low)
        u = torch.complex(c[:, 0], s[:, 0])
        projected = magnitude_projection(amplitude * u, intensity[:, 0], probe, dose_normalization)
        d_theta = torch.angle(projected * torch.conj(u) + 1e-12)
        d_a = torch.log((torch.abs(projected) + OFFSET) / (amplitude + OFFSET)).clamp(-LOG_RATIO_CLIP, LOG_RATIO_CLIP)
        update = self.net(torch.stack([torch.cos(d_theta), torch.sin(d_theta), d_a, c[:, 0], s[:, 0], amplitude_n[:, 0]], 1))
        u = u * torch.exp(1j * update[:, 0])
        amplitude = amplitude * torch.exp(update[:, 1])
        return ((amplitude - low) / (high - low))[:, None], u.real[:, None].contiguous(), u.imag[:, None].contiguous()
