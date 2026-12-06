"""Experimental X-ray scans of Vong et al. (Zenodo 10.5281/zenodo.16968020, CC BY 4.0) for cross-scan transfer.

Each file holds 64 x 64 diffraction patterns (diff3d), reference object patches from an LSQML reconstruction
(label), the scan coordinates (patch centres on the object grid), and the object field shape.

Transfer pair SRC-TGT: the network is trained on the source scan only and decodes every target pattern.
IC1 lies inside the IC2 object and TP1 inside the TP2 object. A cross-scan buffer therefore registers the target
field in the source object (phase cross-correlation) and removes exactly the source positions whose 64 x 64
footprint intersects it (none for unrelated samples). A seeded 10 % of the remaining source positions form the
validation set.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

FILES = {"FLY1": "FLY1/supervised_pinn_fly001", "IC1": "IC1/supervised_pinn_ic_1", "IC2": "IC2/supervised_pinn_ic_2",
         "TP1": "TP1/supervised_pinn_gold_tp_1", "TP2": "TP2/supervised_pinn_gold_tp_2"}
PAIRS = ("IC2-IC1", "TP2-TP1", "TP1-TP2", "TP2-FLY1", "IC2-FLY1", "FLY1-IC2")
URL = "https://zenodo.org/records/16968020/files/data.tar.gz?download=1"
PATCH, EPOCHS, DARK_FIELD_STRIDE, CORRELATION_MIN = 64, 25, 3, 0.6


@dataclass
class Scan:
    name: str
    diffraction: np.ndarray       # (N, 64, 64) counts
    label: np.ndarray             # (N, 64, 64) complex reference patches
    y0: np.ndarray                # top-left corner of every patch on the object grid
    x0: np.ndarray
    shape: tuple                  # object field shape
    probe_guess: np.ndarray       # probe of the reference reconstruction (not used by PRD-Ptycho)
    object_guess: np.ndarray

    @property
    def amplitude(self):
        return np.abs(self.label).astype(np.float32)

    @property
    def phase(self):
        return np.angle(self.label).astype(np.float32)


def load_scan(name, root="data/zenodo"):
    root = Path(root)
    candidates = [root / (FILES[name] + ".npz"), root / "data" / (FILES[name] + ".npz")]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"Missing {FILES[name]}.npz under {root}. See 'Data sources' in README.md.")
    with np.load(path, allow_pickle=False) as z:
        y0, x0 = np.round(z["ycoords"] - PATCH // 2).astype(int), np.round(z["xcoords"] - PATCH // 2).astype(int)
        return Scan(name, z["diff3d"].astype(np.float32), z["label"], y0, x0, tuple(z["objectGuess"].shape),
                    z["probeGuess"], z["objectGuess"])


def _field(scan):
    oy, ox = scan.y0.min(), scan.x0.min()
    o = scan.object_guess[oy:scan.y0.max() + PATCH, ox:scan.x0.max() + PATCH]
    covered = np.zeros(o.shape, bool)
    for a, b in zip(scan.y0 - oy, scan.x0 - ox):
        covered[a:a + PATCH, b:b + PATCH] = True
    f = np.where(covered, np.angle(o), 0.0)
    f = np.where(covered, f - f[covered].mean(), 0.0)
    return f, covered, (oy, ox)


def _register(fa, ca, fb, cb, min_overlap=0.5):
    """Shift s with a[y + s] ~ b[y] that maximizes the normalized correlation over the common covered pixels."""

    h, w = fa.shape[0] + fb.shape[0], fa.shape[1] + fb.shape[1]

    def xcorr(u, v):
        return np.fft.ifft2(np.fft.fft2(u, (h, w)) * np.conj(np.fft.fft2(v, (h, w)))).real

    ca_, cb_ = ca.astype(float), cb.astype(float)
    n = xcorr(ca_, cb_)
    r = xcorr(fa, fb) / np.sqrt(np.maximum(xcorr(fa ** 2, cb_) * xcorr(ca_, fb ** 2), 1e-12))
    r[n < min_overlap * cb.sum()] = -1
    k = np.unravel_index(r.argmax(), r.shape)
    return float(r[k]), tuple(int(v if v < s // 2 else v - s) for v, s in zip(k, r.shape))


def cross_scan_buffer(source, target):
    """Bool per source position: its footprint intersects the registered target field. Returns (mask, corr, shift)."""

    fs, cs, (oys, oxs) = _field(source)
    ft, ct, _ = _field(target)
    corr, (dy, dx) = _register(fs, cs, ft, ct)
    mask = np.zeros(len(source.y0), bool)
    if corr < CORRELATION_MIN:
        return mask, corr, (dy, dx)
    canvas = np.zeros((cs.shape[0] + 2 * ct.shape[0] + 2 * PATCH, cs.shape[1] + 2 * ct.shape[1] + 2 * PATCH), bool)
    off = ct.shape[0] + PATCH, ct.shape[1] + PATCH
    canvas[off[0] + dy:off[0] + dy + ct.shape[0], off[1] + dx:off[1] + dx + ct.shape[1]] = ct
    for i, (a, b) in enumerate(zip(source.y0 - oys, source.x0 - oxs)):
        mask[i] = canvas[off[0] + a:off[0] + a + PATCH, off[1] + b:off[1] + b + PATCH].any()
    return mask, corr, (dy, dx)


@dataclass
class TransferData:
    source: Scan
    target: Scan
    train_index: np.ndarray
    validation_index: np.ndarray
    amplitude_range: tuple
    gains: tuple
    buffer_size: int
    epochs: int = EPOCHS

    def subset(self, index):
        amp_n = ((self.source.amplitude[index] - self.amplitude_range[0])
                 / (self.amplitude_range[1] - self.amplitude_range[0])).astype(np.float32)
        return TensorDataset(torch.from_numpy(self.source.diffraction[index][:, None]), torch.from_numpy(amp_n[:, None]),
                             torch.from_numpy(self.source.phase[index][:, None]))

    @property
    def train_dataset(self):
        return self.subset(self.train_index)

    @property
    def validation_dataset(self):
        return self.subset(self.validation_index)


def prepare_transfer(pair, root="data/zenodo", seed=0, log=print):
    src, tgt = pair.split("-")
    source, target = load_scan(src, root), load_scan(tgt, root)
    buffer, corr, shift = cross_scan_buffer(source, target)
    log(f"cross-scan buffer {pair}: correlation {corr:.3f}, shift {shift}, {int(buffer.sum())} of {len(buffer)} source positions removed")
    train = np.flatnonzero(~buffer)
    rng = np.random.default_rng(seed)
    index = train.copy()
    rng.shuffle(index)
    n_val = len(index) // 10
    validation, train_index = index[:n_val], index[n_val:]
    amp = source.amplitude[train]
    from models.bdfd import bdfd_gains
    gains = bdfd_gains(source.diffraction[train], source.diffraction[train_index][::DARK_FIELD_STRIDE])
    return TransferData(source, target, train_index, validation, (float(amp.min()), float(amp.max())), gains, int(buffer.sum()))
