"""BDFD views, PRD steps, patch comparisons, and stitched reconstructions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .metrics import format_metrics


def _save(figure, save_path):
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, dpi=200, bbox_inches="tight")


def _panel(figure, ax, image, cmap, title=None):
    shown = ax.imshow(image, cmap=cmap)
    figure.colorbar(shown, ax=ax, fraction=0.046)
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10)


@torch.no_grad()
def plot_bdfd_views(model, pattern, save_path=None):
    """Measured pattern and the bright-field and dark-field views of BDFD."""

    device = next(model.parameters()).device
    x = torch.as_tensor(np.asarray(pattern, dtype=np.float32))[None, None].to(device)
    low, high = (v[0, 0].cpu().numpy() for v in model.bdfd(x))
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    _panel(figure, axes[0], np.log10(np.asarray(pattern, float) + 1), "magma", "Measured $\\log_{10}(1+I)$")
    _panel(figure, axes[1], low, "magma", f"Bright-field view, $\\kappa_l$ = {float(model.bdfd.kappa_l):.3g}")
    _panel(figure, axes[2], high, "magma", f"Dark-field view, $\\kappa_h$ = {float(model.bdfd.kappa_h):.3g}")
    _save(figure, save_path)
    return figure


@torch.no_grad()
def plot_prd_steps(model, pattern, save_path=None):
    """Amplitude and phase of one pattern after the backbone (k = 0) and after every PRD step."""

    device = next(model.parameters()).device
    x = torch.as_tensor(np.asarray(pattern, dtype=np.float32))[None, None].to(device)
    steps = len(model.prd_steps)
    figure, axes = plt.subplots(2, steps + 1, figsize=(3.2 * (steps + 1), 6), squeeze=False, constrained_layout=True)
    for k in range(steps + 1):
        z = model.physical(model(x, steps=k))[0].cpu().numpy()
        _panel(figure, axes[0, k], np.abs(z), "gray", "Backbone" if k == 0 else f"PRD step {k}")
        _panel(figure, axes[1, k], np.angle(z), "viridis")
    axes[0, 0].set_ylabel("Amplitude"), axes[1, 0].set_ylabel("Phase (rad)")
    _save(figure, save_path)
    return figure


def plot_patch_comparison(test_set, amp_pred, phase_pred, indices, save_path=None):
    """Diffraction, reference and reconstructed amplitude and phase of selected test patches."""

    figure, axes = plt.subplots(len(indices), 5, figsize=(14, 2.9 * len(indices)), squeeze=False, constrained_layout=True)
    titles = ("Diffraction $\\log_{10}(1+I)$", "Amplitude (label)", "Amplitude (PRD-Ptycho)", "Phase (label)", "Phase (PRD-Ptycho)")
    for row, i in enumerate(indices):
        panels = ((np.log10(test_set.diffraction[i] + 1), "magma"), (test_set.amplitude[i], "gray"),
                  (amp_pred[i], "gray"), (test_set.phase[i], "viridis"), (phase_pred[i], "viridis"))
        for col, (image, cmap) in enumerate(panels):
            _panel(figure, axes[row, col], image, cmap, titles[col] if row == 0 else None)
        axes[row, 0].set_ylabel(f"test patch {i}")
    _save(figure, save_path)
    return figure


def plot_stitched(images, metrics, save_path=None, title=None):
    """Stitched reference and reconstruction of the test field, amplitude and phase."""

    figure, axes = plt.subplots(2, 2, figsize=(8.4, 8), constrained_layout=True)
    for row, (name, cmap) in enumerate((("amplitude", "gray"), ("phase", "viridis"))):
        for col, label in enumerate(("reference", "PRD-Ptycho")):
            image = images[f"{name}_true" if col == 0 else f"{name}_pred"]
            _panel(figure, axes[row, col], image, cmap, f"Stitched {name}, {label}")
        axes[row, 1].set_xlabel(format_metrics(metrics[name]), fontsize=9)
    if title:
        figure.suptitle(title)
    _save(figure, save_path)
    return figure
