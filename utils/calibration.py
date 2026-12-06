"""Source probe, label-free probe calibration on a new scan, the BOD trigger, and blind overlap distillation (BOD).

Source probe (training data only, fixed afterwards):
    least squares   min_P mean_j (|F{O_j P}| - sqrt(I_j))^2 over training (pattern, object) pairs (Adam), or
    probe-only ePIE on training pairs (experimental APS data).
Calibration on a target scan (no labels):
    min_{O, P} mean_j (|F{O[r_j] P}| - sqrt(I_j))^2, the object O shared by overlapping positions r_j, initialized from
    the decoder output with the source probe; 3,000 Adam steps of 256 positions.
Trigger: rho_j = 1 - <|F{P O_j}|, sqrt(I_j)>^2 / (||F{P O_j}||^2 ||sqrt(I_j)||^2) with the source probe; BOD runs when
    the median of rho over the target scan exceeds the 95th percentile of rho over the source validation patterns.
BOD: the calibrated object at the calibration positions, after removing one global gain and phase offset relative
    to the decoder output, supplies pseudo-labels; all weights are fine-tuned for 200 Adam steps (lr 1e-4, batch 64).
"""

import time

import numpy as np
import torch

CALIBRATION_STEPS, CALIBRATION_BATCH, BOD_STEPS, BOD_LR, BOD_BATCH = 3000, 256, 200, 1e-4, 64


def _fft_magnitude(patch, probe):
    return torch.abs(torch.fft.fftshift(torch.fft.fft2(patch * probe), dim=(-2, -1)))


def fit_probe_least_squares(patterns, objects, iterations=1500, batch_size=512, device="cuda"):
    """Probe from (pattern, object) pairs, initialized from the mean pattern (zero phase, centred)."""

    intensity = torch.as_tensor(np.asarray(patterns), dtype=torch.float32, device=device).clamp_min(0)
    objects = torch.as_tensor(np.asarray(objects), dtype=torch.complex64, device=device)
    magnitude = torch.sqrt(intensity.mean(0))
    probe = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(magnitude))) / float(torch.abs(objects).mean())
    re, im = probe.real.clone().requires_grad_(), probe.imag.clone().requires_grad_()
    optimizer = torch.optim.Adam([re, im], lr=1e-2 * float(torch.abs(probe).max()))
    generator = torch.Generator(device="cpu").manual_seed(0)
    for _ in range(iterations):
        index = torch.randint(0, len(intensity), (min(batch_size, len(intensity)),), generator=generator).to(device)
        loss = torch.mean((_fft_magnitude(objects[index], torch.complex(re, im)) - torch.sqrt(intensity[index])) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return torch.complex(re, im).detach().to(torch.complex64)


def fit_probe_epie(patterns, objects, iterations=200, device="cuda"):
    """Probe-only ePIE (closed-form probe update over all pairs), returned for I = |fftshift(fft2(P O))|^2."""

    intensity = torch.as_tensor(np.asarray(patterns), dtype=torch.float32, device=device)
    objects = torch.as_tensor(np.asarray(objects), dtype=torch.complex64, device=device)
    n = intensity.shape[-1]
    magnitude = torch.fft.ifftshift(intensity.clamp_min(0).sqrt(), dim=(-2, -1))
    scale = (magnitude ** 2).sum((-2, -1)).mean() / (n * n) / (objects.abs() ** 2).mean() / (n * n)
    probe = torch.full((n, n), complex(float(scale.sqrt()), 0), dtype=torch.complex64, device=device)
    weight = (objects.abs() ** 2).sum(0)
    denominator = weight + 1e-3 * weight.max()
    for _ in range(iterations):
        far_field = torch.fft.fft2(probe * objects, norm="ortho")
        probe = (objects.conj() * torch.fft.ifft2(magnitude * torch.exp(1j * torch.angle(far_field)), norm="ortho")).sum(0) / denominator
    return (probe / n).to(torch.complex64)


def estimate_source_probe(data, device="cuda"):
    if data.probe_method == "epie":
        return fit_probe_epie(data.probe_patterns, data.probe_objects, device=device)
    return fit_probe_least_squares(data.probe_patterns, data.probe_objects, device=device)


@torch.no_grad()
def decode(model, diffraction, batch_size=200):
    """Complex patches A exp(i phi) of every pattern (N, H, W), with the probe currently set in the model."""

    device = next(model.parameters()).device
    model.eval()
    return torch.cat([model.physical(model(torch.as_tensor(diffraction[k:k + batch_size][:, None], device=device)))
                      for k in range(0, len(diffraction), batch_size)])


@torch.no_grad()
def scale_free_residual(model, diffraction, batch_size=200):
    """rho_j of every pattern with the model's current probe (Eq. resid of the paper)."""

    patches, probe, out = decode(model, diffraction, batch_size), model.probe, []
    for k in range(0, len(diffraction), batch_size):
        f = _fft_magnitude(patches[k:k + batch_size], probe)
        root = torch.sqrt(torch.as_tensor(diffraction[k:k + batch_size], device=f.device).clamp_min(0))
        out.append(1 - (f * root).sum((-2, -1)) ** 2 / ((f ** 2).sum((-2, -1)) * (root ** 2).sum((-2, -1))))
    return torch.cat(out).cpu().numpy()


def bod_trigger(model, target_diffraction, source_validation_diffraction):
    """(trigger, median target rho, 95th percentile of source-validation rho), all with the source probe."""

    target = float(np.median(scale_free_residual(model, target_diffraction)))
    threshold = float(np.percentile(scale_free_residual(model, source_validation_diffraction), 95))
    return target > threshold, target, threshold


def calibrate_probe(diffraction, initial_patches, y0, x0, shape, probe, iterations=CALIBRATION_STEPS, batch_size=CALIBRATION_BATCH):
    """Joint object-probe fit to the target patterns and scan positions only.

    Returns (probe, object patches at the given positions (N, H, W) complex).
    """

    device = initial_patches.device
    ny, nx = shape
    h = diffraction.shape[-1]
    iy, ix = np.indices((h, h))
    index = torch.tensor((y0[:, None, None] + iy) * nx + (x0[:, None, None] + ix), dtype=torch.long, device=device)
    acc = torch.zeros(ny * nx, dtype=torch.complex64, device=device)
    cnt = torch.zeros(ny * nx, device=device)
    acc.index_add_(0, index.reshape(-1), initial_patches.reshape(-1))
    cnt.index_add_(0, index.reshape(-1), torch.ones(index.numel(), device=device))
    obj0 = torch.where(cnt > 0, acc / cnt.clamp_min(1), torch.ones_like(acc))
    o_re, o_im = obj0.real.clone().requires_grad_(), obj0.imag.clone().requires_grad_()
    p_re, p_im = probe.real.clone().requires_grad_(), probe.imag.clone().requires_grad_()
    optimizer = torch.optim.Adam([{"params": [o_re, o_im], "lr": 1e-2 * float(torch.abs(obj0).mean())},
                                  {"params": [p_re, p_im], "lr": 1e-2 * float(torch.abs(probe).max())}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations)
    root = torch.sqrt(torch.as_tensor(diffraction).clamp_min(0)).to(device)
    generator = torch.Generator(device="cpu").manual_seed(0)
    for _ in range(iterations):
        b = torch.randint(0, len(diffraction), (batch_size,), generator=generator).to(device)
        loss = torch.mean((_fft_magnitude(torch.complex(o_re, o_im)[index[b]], torch.complex(p_re, p_im)) - root[b]) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return torch.complex(p_re, p_im).detach().to(torch.complex64), torch.complex(o_re, o_im).detach()[index]


def blind_overlap_distillation(model, loss_fn, diffraction, fitted_patches, steps=BOD_STEPS, lr=BOD_LR, batch_size=BOD_BATCH, seed=0):
    """Fine-tune all weights on the calibration positions with pseudo-labels from the calibrated object."""

    device = next(model.parameters()).device
    decoded = decode(model, diffraction)
    gain = float(torch.sum(torch.abs(decoded) * torch.abs(fitted_patches)) / torch.sum(torch.abs(fitted_patches) ** 2))
    offset = torch.angle(torch.sum(fitted_patches * torch.conj(decoded)))
    labels = fitted_patches * gain * torch.exp(-1j * offset)
    low, high = (float(v) for v in model.amplitude_range)
    amplitude = ((torch.abs(labels) - low) / (high - low)).float()[:, None]
    phase = torch.angle(labels).float()[:, None]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        b = torch.randint(0, len(diffraction), (batch_size,), generator=generator)
        x = torch.as_tensor(diffraction[b.numpy()][:, None], device=device)
        loss = loss_fn(model(x), amplitude[b.to(device)], phase[b.to(device)])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return gain


def adapt_to_target(model, loss_fn, target, source_validation, calibration_fraction=None, bod="auto", seed=0, log=print):
    """Calibrate the probe on the target scan and, if triggered (or forced), run BOD.

    calibration_fraction None: calibrate on every target position. f in (0, 1): on the contiguous block of the first
    f of the positions (smallest y, then x); returns the held-out positions for scoring.
    Returns dict(held_out, triggered, rho_target, rho_threshold, seconds_calibration).
    """

    n = len(target.diffraction)
    calibration = np.arange(n)
    if calibration_fraction:
        order = np.lexsort((target.x0, target.y0))
        calibration = np.sort(order[:int(round(calibration_fraction * n))])
    held_out = np.setdiff1d(np.arange(n), calibration) if calibration_fraction else np.arange(n)
    triggered, rho_t, rho_thr = bod_trigger(model, target.diffraction, source_validation)
    run_bod = bod == "on" or (bod == "auto" and triggered and calibration_fraction)
    log(f"BOD trigger: median target rho {rho_t:.4f} vs source-validation 95th percentile {rho_thr:.4f} -> "
        f"{'fires' if triggered else 'off'}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    initial = decode(model, target.diffraction[calibration])
    probe, fitted = calibrate_probe(target.diffraction[calibration], initial, target.y0[calibration], target.x0[calibration],
                                    target.shape, model.probe)
    model.set_probe(probe)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    log(f"probe calibrated on {len(calibration)} target positions in {seconds:.1f}s")
    if run_bod:
        if not calibration_fraction:
            raise ValueError("BOD needs a calibration block (--calibration-fraction), held out from scoring.")
        gain = blind_overlap_distillation(model, loss_fn, target.diffraction[calibration], fitted, seed=seed)
        log(f"BOD: {BOD_STEPS} steps on {len(calibration)} calibration positions (pseudo-label gain {gain:.3f})")
    return dict(held_out=held_out, triggered=bool(triggered), bod=bool(run_bod), rho_target=rho_t, rho_threshold=rho_thr,
                seconds_calibration=seconds)
