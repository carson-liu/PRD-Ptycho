"""Experimental X-ray ptychography (APS sector 26, tungsten test pattern, PtychoNN data).

161 x 161 scan, 64 x 64 patterns, scan step 3 object pixels. Labels are the iterative reconstruction released with
the data.
Test: scan rows and columns >= 101 (bottom-right 60 x 60 block, 3,600 patterns).
Training: all positions outside rows >= 80 and columns >= 80, i.e. every patch that shares no object pixel with the
test block (22,960 positions); a seeded random 805 of them form the validation set.
The source probe used by PRD is fitted by probe-only ePIE to 3,000 training (pattern, object) pairs.
"""

from pathlib import Path

import numpy as np

from .common import PreparedData, ReconstructionTestSet, shuffled, train_validation_split

DIFFRACTION = "20191008_39_diff_reduced.npz"
OBJECT = "20191008_39_amp_pha_10nm_full.npy"
URL = "https://huggingface.co/datasets/mcherukara/PtychoNN_data/resolve/main/{}?download=true"
SCAN, GRID, TEST_START, BUFFER_START, VALIDATION, EPOCHS = 161, 60, 101, 80, 805, 25
ROLL = TEST_START   # training order of the paper: scan columns rolled so that the test columns come first
DARK_FIELD_STRIDE, PROBE_PAIRS = 7, 3000


def load_arrays(root="data"):
    root = Path(root)
    missing = [name for name in (DIFFRACTION, OBJECT) if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing experimental files in {root}: {missing}. See 'Data sources' in README.md.")
    with np.load(root / DIFFRACTION) as f:
        diffraction = f["arr_0"].astype(np.float32)
    return diffraction, np.load(root / OBJECT, mmap_mode="r")


def train_mask():
    rows, cols = np.indices((SCAN, SCAN))
    return ~((rows >= BUFFER_START) & (cols >= BUFFER_START))


def prepare_experimental(root="data", seed=0):
    diffraction, obj = load_arrays(root)
    mask = train_mask()
    rows, rolled_cols = np.nonzero(np.roll(mask, -ROLL, axis=1))
    cols = (rolled_cols + ROLL) % SCAN
    x = diffraction[rows, cols]
    o = np.asarray(obj[rows, cols])
    amp, ph = np.abs(o).astype(np.float32), np.angle(o).astype(np.float32)
    del o
    low, high = float(amp.min()), float(amp.max())
    from models.bdfd import bdfd_gains
    x, amp, ph = shuffled(x, amp, ph)
    gains = bdfd_gains(x, x[::DARK_FIELD_STRIDE])
    amp_n = ((amp - low) / (high - low)).astype(np.float32)
    train, validation = train_validation_split(x, amp_n, ph, VALIDATION, seed)
    positions = np.argwhere(mask)
    positions = positions[np.sort(np.random.default_rng(0).choice(len(positions), PROBE_PAIRS, replace=False))]
    probe_patterns = diffraction[positions[:, 0], positions[:, 1]]
    probe_objects = np.stack([np.asarray(obj[i, j]) for i, j in positions]).astype(np.complex64)
    test = (slice(TEST_START, None), slice(TEST_START, None))
    t = np.asarray(obj[test])
    return PreparedData(train, validation,
                        ReconstructionTestSet(diffraction[test].reshape(-1, 64, 64), np.abs(t).astype(np.float32).reshape(-1, 64, 64),
                                              np.angle(t).astype(np.float32).reshape(-1, 64, 64), GRID),
                        (low, high), (float(ph.min()), float(ph.max())), gains,
                        probe_patterns=probe_patterns, probe_objects=probe_objects, probe_method="epie", epochs=EPOCHS)
