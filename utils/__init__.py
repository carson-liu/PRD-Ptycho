"""Inference, training, calibration, evaluation, stitching, and plotting utilities."""

from .calibration import adapt_to_target, bod_trigger, calibrate_probe, decode, fit_probe_epie, fit_probe_least_squares
from .inference import disable_tf32, reconstruct_patches, select_device
from .metrics import evaluate, evaluate_transfer, format_average_metrics, format_metrics
from .stitching import AdaptiveImageStitcher, ExperimentalImageStitcher, stitcher_for
from .training import build_model, fit, train_model, train_transfer_model
from .visualization import plot_bdfd_views, plot_patch_comparison, plot_prd_steps, plot_stitched

__all__ = [
    "AdaptiveImageStitcher", "ExperimentalImageStitcher", "adapt_to_target", "bod_trigger", "build_model", "calibrate_probe",
    "decode", "disable_tf32", "evaluate", "evaluate_transfer", "fit", "fit_probe_epie", "fit_probe_least_squares",
    "format_average_metrics", "format_metrics", "plot_bdfd_views", "plot_patch_comparison", "plot_prd_steps",
    "plot_stitched", "reconstruct_patches", "select_device", "stitcher_for", "train_model", "train_transfer_model",
]
