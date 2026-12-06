"""PRD-Ptycho: initial patch estimate from two BDFD views, angle-only phase output, and K PRD steps.

    I --BDFD--> (I_l, I_h) --E_l, E_h--> concat --1x1 fusion--> z
    z + h = skip(I) --> amplitude decoder -> A_n = sigmoid(.)
                    --> cosine decoder    -> c  \\ linear heads (free radius);
                    --> sine decoder      -> s  /  u = (c, s) / |(c, s)|
    (A_n, u) --K PRD steps with I and the probe P--> amplitude and phase of the patch

One pattern in, one object patch out; full fields are formed by stitching.
"""

from pathlib import Path

import torch
from torch import nn

from .bdfd import BDFD
from .prd import PRDStep

NCONV = 32


def conv_encoder(in_channels=1, widths=(NCONV, 2 * NCONV, 4 * NCONV)):
    """Three stride-2 5 x 5 convolutions with ReLU (H x W -> H/8 x W/8)."""

    layers, channels = [], in_channels
    for width in widths:
        layers += [nn.Conv2d(channels, width, 5, stride=2, padding=2), nn.ReLU()]
        channels = width
    return nn.Sequential(*layers)


class TaskDecoder(nn.Module):
    """Three upsampling blocks; the skip feature joins after block 1."""

    def __init__(self, channels=4 * NCONV, skip_channels=2 * NCONV, out_channels=1):
        super().__init__()
        half = channels // 2

        def conv(in_ch, out_ch):
            return nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1)

        self.block1 = nn.Sequential(conv(channels, channels), nn.ReLU(), conv(channels, channels), nn.ReLU())
        self.block2 = nn.Sequential(conv(channels + skip_channels, half), nn.ReLU(), conv(half, half), nn.ReLU())
        self.block3 = nn.Sequential(conv(half, half), nn.ReLU(), conv(half, half), nn.ReLU())
        self.out = conv(half, out_channels)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear")

    def forward(self, features, skip):
        x = self.upsample(self.block1(features))
        x = torch.cat([x, skip], dim=1)
        x = self.upsample(self.block2(x))
        x = self.upsample(self.block3(x))
        return self.out(x)


class PRDPtychoNet(nn.Module):
    """BDFD encoders, three task decoders, and K PRD steps that use the probe and the measured pattern.

    Buffers: BDFD gains, the probe used by PRD, and the amplitude range (A = low + A_n (high - low)).
    """

    def __init__(self, patch_size, steps=3, dose_normalization=False):
        super().__init__()
        self.patch_size, self.steps, self.dose_normalization = patch_size, steps, dose_normalization
        self.bdfd = BDFD()
        self.low_encoder = conv_encoder()
        self.high_encoder = conv_encoder()
        self.fusion = nn.Conv2d(8 * NCONV, 4 * NCONV, 1, bias=False)
        self.amplitude_decoder = TaskDecoder()
        self.cos_decoder = TaskDecoder()
        self.sin_decoder = TaskDecoder()
        self.skip = nn.Sequential(nn.Conv2d(1, NCONV, 3, stride=2, padding=1), nn.ReLU(),
                                  nn.Conv2d(NCONV, 2 * NCONV, 3, stride=2, padding=1))
        self.prd_steps = nn.ModuleList([PRDStep() for _ in range(steps)])
        self.register_buffer("probe", torch.ones(patch_size, patch_size, dtype=torch.complex64))
        self.register_buffer("amplitude_range", torch.tensor([0.0, 1.0]))

    def set_probe(self, probe):
        self.probe = torch.as_tensor(probe).to(device=self.probe.device, dtype=torch.complex64)

    def initial_estimate(self, intensity):
        """First stage: normalized amplitude in (0, 1) and the unit phase vector (c, s)."""

        low, high = self.bdfd(intensity)
        features = self.fusion(torch.cat([self.low_encoder(low), self.high_encoder(high)], 1))
        skip = self.skip(intensity)
        amplitude = torch.sigmoid(self.amplitude_decoder(features, skip))
        c, s = self.cos_decoder(features, skip), self.sin_decoder(features, skip)
        norm = torch.sqrt(c ** 2 + s ** 2 + 1e-8)
        return amplitude, c / norm, s / norm

    def forward(self, intensity, steps=None):
        """intensity (N, 1, H, W) counts -> normalized amplitude, cos, sin, each (N, 1, H, W)."""

        outputs = self.initial_estimate(intensity)
        amplitude_range = (float(self.amplitude_range[0]), float(self.amplitude_range[1]))
        for step in self.prd_steps[:self.steps if steps is None else steps]:
            outputs = step(intensity, *outputs, self.probe, amplitude_range, self.dose_normalization)
        return outputs

    @staticmethod
    def phase(outputs):
        _, c, s = outputs
        return torch.atan2(s, c)

    def physical(self, outputs):
        """Complex patch A exp(i phi), (N, H, W)."""

        low, high = (float(v) for v in self.amplitude_range)
        amplitude, c, s = outputs
        return ((low + amplitude[:, 0] * (high - low)) * torch.exp(1j * torch.atan2(s, c)[:, 0])).to(torch.complex64)


def save_checkpoint(model, path, phase_range=None, **info):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    patch_size=model.patch_size, steps=model.steps, dose_normalization=model.dose_normalization,
                    amplitude_range=tuple(float(v) for v in model.amplitude_range),
                    phase_range=None if phase_range is None else tuple(phase_range), **info), path)


def load_checkpoint(path, device="cpu"):
    """Return (model in eval mode, checkpoint dict)."""

    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = PRDPtychoNet(checkpoint["patch_size"], checkpoint["steps"], checkpoint["dose_normalization"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint
