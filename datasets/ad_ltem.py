"""Simulated datasets: 61 x 61 scan, 32 x 32 patterns, scan step 8 px.

AD-LTEM: test = the bottom-right 12 x 12 scan positions (rows and columns 49-60, 144 patterns).
USAF-1951: test = the top-right 12 x 12 scan positions (rows 0-11, columns 49-60), which hold the group label, bars,
    and digits of group -1.
Training: every position whose patch shares no object pixel with the test block, i.e. outside the test block grown by
three scan steps (3,496 positions in both cases); a seeded random 100 of them form the validation set.
"""

from pathlib import Path

import numpy as np

from .common import PreparedData, ReconstructionTestSet, shuffled, train_validation_split

FILES = {"amplitude": "75_amp.npy", "phase": "75_ph.npy", "diffraction": "75_diff.npy"}
SCAN, GRID, BUFFER_START, VALIDATION, EPOCHS = 61, 12, 46, 100, 40


BLOCKS = {"ad_ltem": (SCAN - GRID, SCAN - GRID), "usaf1951": (0, SCAN - GRID)}   # first test row and column


def load_arrays(root="data", dataset="ad_ltem"):
    root = Path(root)
    missing = [name for name in FILES.values() if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {dataset} files in {root}: {missing}. "
                                f"Run `python main.py --dataset {dataset} --mode generate` first.")
    return {key: np.load(root / name).astype(np.float32).reshape(SCAN, SCAN, 32, 32) for key, name in FILES.items()}


def train_mask(dataset="ad_ltem"):
    """False on the test block and on the 3-step band whose patches share object pixels with it."""

    r0, c0 = BLOCKS[dataset]
    band = (SCAN - GRID) - BUFFER_START
    mask = np.ones((SCAN, SCAN), bool)
    mask[max(r0 - band, 0):r0 + GRID + band, max(c0 - band, 0):c0 + GRID + band] = False
    return mask


def test_ids(dataset="ad_ltem"):
    r0, c0 = BLOCKS[dataset]
    rows, cols = np.indices((SCAN, SCAN))
    return np.flatnonzero(((rows >= r0) & (rows < r0 + GRID) & (cols >= c0) & (cols < c0 + GRID)).ravel())


def prepare_ad_ltem(root="data", seed=0):
    return prepare_simulated(root, seed, "ad_ltem")


def prepare_usaf(root="data/usaf1951", seed=0):
    return prepare_simulated(root, seed, "usaf1951")


def prepare_simulated(root, seed=0, dataset="ad_ltem"):
    a = load_arrays(root, dataset)
    mask = train_mask(dataset)
    x, amp, ph = a["diffraction"][mask], a["amplitude"][mask], a["phase"][mask]
    low, high = float(amp.min()), float(amp.max())
    from models.bdfd import bdfd_gains
    gains = bdfd_gains(x)
    amp_n = ((amp - low) / (high - low)).astype(np.float32)
    train, validation = train_validation_split(*shuffled(x, amp_n, ph), VALIDATION, seed)
    ids = test_ids(dataset)
    flat = {k: v.reshape(-1, 32, 32) for k, v in a.items()}
    return PreparedData(train, validation,
                        ReconstructionTestSet(flat["diffraction"][ids], flat["amplitude"][ids], flat["phase"][ids], GRID),
                        (low, high), (float(ph.min()), float(ph.max())), gains,
                        probe_patterns=x, probe_objects=(amp * np.exp(1j * ph)).astype(np.complex64),
                        probe_method="adam", epochs=EPOCHS)
