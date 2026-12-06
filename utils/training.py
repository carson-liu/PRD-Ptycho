"""Training protocol of the paper.

Adam (learning rate 1e-3) with a triangular-2 cyclic schedule between 1e-4 and 1e-3 (half cycle of six epochs),
batch size 64, gradient-norm clipping at 1, and the last-epoch checkpoint. 40 epochs on simulated data and 25 on
experimental data. The probe used by PRD is estimated once from the training data and then fixed.
"""

import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models import PRDPtychoNet, ReconstructionLoss, save_checkpoint

from .calibration import estimate_source_probe, fit_probe_least_squares

BATCH_SIZE, LEARNING_RATE, STEPS = 64, 1e-3, 3


def build_model(patch_size, gains, amplitude_range, probe, seed=0, steps=STEPS, dose_normalization=False, device="cuda"):
    torch.manual_seed(seed)
    model = PRDPtychoNet(patch_size, steps, dose_normalization)
    model.bdfd.kappa_l.fill_(gains[0])
    model.bdfd.kappa_h.fill_(gains[1])
    model.amplitude_range.copy_(torch.tensor(amplitude_range, dtype=torch.float32))
    model = model.to(device)
    model.set_probe(probe)
    return model


@torch.no_grad()
def validation_loss(model, loss_fn, dataset, device, batch_size=BATCH_SIZE):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size)
    total = sum(float(loss_fn(model(x.to(device)), a.to(device), p.to(device))) * len(x) for x, a, p in loader)
    model.train()
    return total / len(dataset)


def fit(model, train_dataset, validation_dataset, epochs, seed=0, device="cuda", loss_fn=None, log=print):
    """Train with the paper's protocol and keep the last epoch; return the history."""

    device = torch.device(device)
    loss_fn = ReconstructionLoss() if loss_fn is None else loss_fn
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(seed))
    scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=LEARNING_RATE / 10, max_lr=LEARNING_RATE,
                                                  step_size_up=6 * len(loader), cycle_momentum=False, mode="triangular2")
    log(f"{len(train_dataset)} training, {len(validation_dataset)} validation patterns | "
        f"parameters {sum(p.numel() for p in model.parameters()):,} | device {device}")
    history, start = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, a, p in loader:
            x, a, p = x.to(device), a.to(device), p.to(device)
            loss = loss_fn(model(x), a, p)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach()) * len(x)
        val = validation_loss(model, loss_fn, validation_dataset, device)
        history.append(dict(epoch=epoch, train_loss=total / len(train_dataset), val_loss=val))
        log(f"epoch {epoch:02d}/{epochs} | train {history[-1]['train_loss']:.5f} | validation {val:.5f} | "
            f"{time.perf_counter() - start:.0f}s")
    model.eval()
    return history


def train_model(data, checkpoint_path, seed=0, epochs=None, device="cuda", dataset_name="", log=print):
    """Within-scan benchmark (AD-LTEM or APS): source probe from training pairs, then PRD-Ptycho training."""

    probe = estimate_source_probe(data, device=device)
    model = build_model(data.test_set.diffraction.shape[-1], data.gains, data.amplitude_range, probe, seed, device=device)
    epochs = epochs or data.epochs
    history = fit(model, data.train_dataset, data.validation_dataset, epochs, seed, device, log=log)
    save_checkpoint(model, checkpoint_path, data.phase_range, dataset=dataset_name, seed=seed, epochs=epochs)
    Path(checkpoint_path).with_name("history.json").write_text(json.dumps(history, indent=1))
    log(f"checkpoint {checkpoint_path}")
    return model


def train_transfer_model(data, checkpoint_path, seed=0, epochs=None, device="cuda", pair="", log=print):
    """Cross-scan transfer: train on the source scan; PRD normalizes the measured counts per pattern."""

    source = data.source
    probe = fit_probe_least_squares(source.diffraction[data.train_index], source.label[data.train_index], device=device)
    model = build_model(source.diffraction.shape[-1], data.gains, data.amplitude_range, probe, seed,
                        dose_normalization=True, device=device)
    epochs = epochs or data.epochs
    history = fit(model, data.train_dataset, data.validation_dataset, epochs, seed, device, log=log)
    save_checkpoint(model, checkpoint_path, pair=pair, seed=seed, epochs=epochs)
    Path(checkpoint_path).with_name("history.json").write_text(json.dumps(history, indent=1))
    log(f"checkpoint {checkpoint_path}")
    return model
