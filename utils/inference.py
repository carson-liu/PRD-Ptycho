"""Device selection and batched single-pattern inference."""

import numpy as np
import torch


def select_device():
    """CUDA, Apple MPS, or CPU, in that order."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def disable_tf32():
    """Use exact float32 convolutions and matrix products (cuDNN otherwise uses TF32)."""

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


@torch.no_grad()
def reconstruct_patches(model, diffraction, batch_size=200):
    """Reconstruct each pattern independently with the probe currently set in the model.

    diffraction: (N, H, W) counts. Returns the physical amplitude and the phase atan2(s, c) in (-pi, pi],
    both float64 (N, H, W).
    """

    device = next(model.parameters()).device
    model.eval()
    amplitude, phase = [], []
    for start in range(0, len(diffraction), batch_size):
        x = torch.as_tensor(np.asarray(diffraction[start:start + batch_size])[:, None], dtype=torch.float32, device=device)
        z = model.physical(model(x))
        amplitude.append(torch.abs(z).cpu().numpy())
        phase.append(torch.angle(z).cpu().numpy())
    amplitude, phase = np.concatenate(amplitude).astype(float), np.concatenate(phase).astype(float)
    if not (np.isfinite(amplitude).all() and np.isfinite(phase).all()):
        raise FloatingPointError("Nonfinite predictions")
    return amplitude, phase
