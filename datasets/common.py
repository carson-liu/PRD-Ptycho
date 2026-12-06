"""Shared data containers and the training/validation split of the paper.

The test block is held out together with a buffer: every training patch whose object footprint overlaps the test
footprint is removed. The remaining positions are shuffled once (RandomState(0)) and a seeded random split forms the
validation set. Amplitude labels are min-max normalized with the training range; the BDFD gains and the probe used
by PRD come from training data only.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import Subset, TensorDataset, random_split


@dataclass(frozen=True)
class ReconstructionTestSet:
    """Diffraction inputs and physical labels of one square test region (row-major scan order)."""

    diffraction: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    grid_size: int


@dataclass(frozen=True)
class PreparedData:
    train_dataset: Subset                # (counts, normalized amplitude, phase in rad), each (1, H, W)
    validation_dataset: Subset
    test_set: ReconstructionTestSet
    amplitude_range: tuple               # training label range, A = low + A_n (high - low)
    phase_range: tuple
    gains: tuple                         # BDFD (kappa_l, kappa_h)
    probe_patterns: np.ndarray = field(repr=False)   # training (pattern, object) pairs for the source probe
    probe_objects: np.ndarray = field(repr=False)
    probe_method: str = "adam"           # 'adam' (least squares) or 'epie' (probe-only ePIE)
    epochs: int = 40


def shuffled(*arrays):
    """Same permutation of every array (RandomState(0)), as sklearn.utils.shuffle(..., random_state=0)."""

    index = np.arange(len(arrays[0]))
    np.random.RandomState(0).shuffle(index)
    return [a[index] for a in arrays]


def train_validation_split(diffraction, amplitude_n, phase, validation_size, seed):
    """Seeded random split of the shuffled training positions (torch.utils.data.random_split)."""

    dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(diffraction[:, None], dtype=np.float32)),
                            torch.from_numpy(np.ascontiguousarray(amplitude_n[:, None], dtype=np.float32)),
                            torch.from_numpy(np.ascontiguousarray(phase[:, None], dtype=np.float32)))
    return random_split(dataset, [len(dataset) - validation_size, validation_size],
                        generator=torch.Generator().manual_seed(seed))
