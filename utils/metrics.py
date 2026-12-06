"""Evaluation protocol of the paper (patch-level and stitched-field metrics).

All SSIM and PSNR values use the range of the reference (label) data.

AD-LTEM: patch metrics over the 144 test patches after min-max normalization with the training range, data range =
    range of the normalized test labels; the stitched field uses
    the center-weighted stitcher (step 8 px, 96 x 96 output). USAF-1951: the same, but the stitched field is the whole
    119 x 119 test region, so that the group label and digits stay in view. The phase is compared in the label frame,
    phi_label + wrap(phi_pred - phi_label), with the fixed reference of the training labels (no alignment).
APS (experimental): the predicted phase is placed on the 2 pi interval centered on the training-label range; patch
    metrics use physical values and the range of the test labels; the stitched field uses the central 18 x 18 pixels of every patch
    (step 3 px), resized to 60 x 60.
Cross-scan transfer: the predictions are assembled as in PtychoPINN-torch (complex average of the central 32 x 32 of every
    patch at its scan position, without the reference). Patch metrics use the 64 x 64 patches cut from this field;
    one global amplitude gain and one global phase offset relative to the reference are then removed. Stitched
    metrics stitch the central 32 x 32 regions; SSIM is averaged over the covered pixels.
"""

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .stitching import stitcher_for


def wrap(x):
    return np.angle(np.exp(1j * np.asarray(x)))


def reconstruction_metrics(target, prediction, data_range=None):
    """MSE, MAE, SSIM, and PSNR of two images; data_range defaults to the range of the target."""

    if target.shape != prediction.shape:
        raise ValueError(f"Target and prediction shapes differ: {target.shape} != {prediction.shape}")
    if data_range is None:
        data_range = float(target.max() - target.min()) or 1.0
    return {"MSE": float(np.mean((target - prediction) ** 2)), "MAE": float(np.mean(np.abs(target - prediction))),
            "SSIM": float(structural_similarity(target, prediction, data_range=data_range)),
            "PSNR": float(peak_signal_noise_ratio(target, prediction, data_range=data_range))}


def patch_metrics(targets, predictions, value_range=None):
    """Per-patch metrics; SSIM and PSNR use the range of the test labels.

    value_range: min-max normalization applied to labels and predictions first (AD-LTEM: the dataset range, as in the
    paper), or None for physical values (APS). PSNR does not depend on it; SSIM does, through its luminance term.
    """

    targets, predictions = np.asarray(targets, float), np.asarray(predictions, float)
    if value_range is not None:
        low, high = value_range
        targets, predictions = (targets - low) / (high - low), (predictions - low) / (high - low)
    label_range = float(targets.max() - targets.min())
    per_patch = [reconstruction_metrics(t, p, label_range) for t, p in zip(targets, predictions)]
    return {k: {"mean": float(np.mean([m[k] for m in per_patch])), "std": float(np.std([m[k] for m in per_patch]))}
            for k in per_patch[0]}


def aps_phase_frame(phase, phase_range):
    """Place the branch cut outside the training-label range (span < 2 pi), centered."""

    low, high = phase_range
    start = low - (2 * np.pi - (high - low)) / 2
    return start + np.mod(phase - start, 2 * np.pi)


def evaluate(dataset, test_set, amplitude, phase, amplitude_range, phase_range):
    """Patch and stitched metrics of one reconstruction of the test region of `dataset` ('ad_ltem', 'usaf1951', or 'experimental')."""

    amp_true, phase_true = np.asarray(test_set.amplitude, float), np.asarray(test_set.phase, float)
    simulated = dataset in ("ad_ltem", "usaf1951")
    if simulated:
        phase = phase_true + wrap(phase - phase_true)
    else:
        phase = aps_phase_frame(phase, phase_range)
    stitcher, grid = stitcher_for(dataset), test_set.grid_size
    images = {"amplitude_true": stitcher.stitch(amp_true, grid), "amplitude_pred": stitcher.stitch(amplitude, grid),
              "phase_true": stitcher.stitch(phase_true, grid), "phase_pred": stitcher.stitch(phase, grid)}
    normalize = simulated
    return {"patch": {"amplitude": patch_metrics(amp_true, amplitude, amplitude_range if normalize else None),
                      "phase": patch_metrics(phase_true, phase, phase_range if normalize else None)},
            "stitched": {"amplitude": reconstruction_metrics(images["amplitude_true"], images["amplitude_pred"]),
                         "phase": reconstruction_metrics(images["phase_true"], images["phase_pred"])},
            "images": images, "phase": phase}


# ----------------------------------------------------------------------------------------------------------------------
# Cross-scan transfer (Zenodo scans)

def assemble(z, y0, x0, shape, center=16):
    """PtychoPINN-torch assembly: complex average of the central (64 - 2 center)^2 of every patch, then the 64 x 64 patches cut
    back from the field (pixels the field does not cover keep the patch's own values)."""

    field, count = np.zeros(shape, complex), np.zeros(shape)
    h = z.shape[-1]
    for p, y, x in zip(z, y0, x0):
        field[y + center:y + h - center, x + center:x + h - center] += p[center:h - center, center:h - center]
        count[y + center:y + h - center, x + center:x + h - center] += 1
    field = field / np.maximum(count, 1)
    return np.stack([np.where(count[y:y + h, x:x + h] > 0, field[y:y + h, x:x + h], p) for p, y, x in zip(z, y0, x0)])


def _stitch_center(z, y0, x0, shape, c=16):
    acc, cnt = np.zeros(shape, complex), np.zeros(shape)
    h = z.shape[-1] // 2
    for p, y, x in zip(z, y0, x0):
        acc[y + h - c:y + h + c, x + h - c:x + h + c] += p[h - c:h + c, h - c:h + c]
        cnt[y + h - c:y + h + c, x + h - c:x + h + c] += 1
    return acc, cnt


def transfer_metrics(amplitude, phase, amp_true, phase_true, y0, x0, shape):
    """Patch and stitched metrics of assembled, gain- and offset-corrected transfer predictions."""

    pa = phase_true + wrap(phase - phase_true)
    ra, rp = float(np.ptp(amp_true)), float(np.ptp(phase_true))
    m = {"patch": {"amplitude": {"SSIM": float(np.mean([structural_similarity(t, q, data_range=ra) for t, q in zip(amp_true, amplitude)])),
                                 "PSNR": float(10 * np.log10(ra ** 2 / np.mean((amp_true - amplitude) ** 2)))},
                   "phase": {"SSIM": float(np.mean([structural_similarity(t, q, data_range=rp) for t, q in zip(phase_true, pa)])),
                             "PSNR": float(10 * np.log10(rp ** 2 / np.mean((phase_true - pa) ** 2)))}},
         "stitched": {}}
    zp, cnt = _stitch_center(amplitude * np.exp(1j * phase), y0, x0, shape)
    zt, _ = _stitch_center(amp_true * np.exp(1j * phase_true), y0, x0, shape)
    covered = cnt > 0
    yy, xx = np.where(covered)
    box = (slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
    cv = covered[box]
    sa, ga = (np.abs(zp) / np.maximum(cnt, 1))[box], (np.abs(zt) / np.maximum(cnt, 1))[box]
    gp = np.angle(zt)[box]
    sp = gp + wrap(np.angle(zp)[box] - gp)
    images = {}
    for name, g, s in (("amplitude", ga, sa), ("phase", gp, sp)):
        r = float(np.ptp(g[cv]))
        _, ssim_map = structural_similarity(g, s, data_range=r, full=True)
        m["stitched"][name] = {"SSIM": float(ssim_map[cv].mean()), "PSNR": float(10 * np.log10(r ** 2 / np.mean((g[cv] - s[cv]) ** 2)))}
        images[f"{name}_true"] = np.where(cv, g, np.nan)
        images[f"{name}_pred"] = np.where(cv, s, np.nan)
    m["images"] = images
    return m


def evaluate_transfer(z, target, index):
    """z: complex predictions (N, 64, 64) of the target positions `index`. PtychoPINN-torch assembly, then one global gain and
    phase offset removed relative to the reference, then transfer_metrics."""

    y0, x0 = target.y0[index], target.x0[index]
    za = assemble(z, y0, x0, target.shape)
    ta, tp = target.amplitude[index].astype(float), target.phase[index].astype(float)
    a, p = np.abs(za), np.angle(za)
    offset = np.angle(np.sum(np.exp(1j * (p - tp))))
    gain = np.sum(a * ta) / np.sum(a * a)
    return transfer_metrics(a * gain, wrap(p - offset), ta, tp, y0, x0, target.shape)


# ----------------------------------------------------------------------------------------------------------------------

def format_metrics(metrics):
    keys = [k for k in ("MSE", "MAE", "SSIM", "PSNR") if k in metrics]
    fmt = {"MSE": ".3e", "MAE": ".3e", "SSIM": ".4f", "PSNR": ".2f"}
    return " | ".join(f"{k} {metrics[k]:{fmt[k]}}" + (" dB" if k == "PSNR" else "") for k in keys)


def format_average_metrics(summary):
    fmt = {"MSE": ".3e", "MAE": ".3e", "SSIM": ".4f", "PSNR": ".2f"}
    return " | ".join(f"{k} {summary[k]['mean']:{fmt[k]}} +- {summary[k]['std']:{fmt[k]}}" + (" dB" if k == "PSNR" else "")
                      for k in ("MSE", "MAE", "SSIM", "PSNR"))
