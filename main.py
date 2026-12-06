"""Generate data, train, or test PRD-Ptycho; cross-scan transfer with label-free probe calibration and BOD.

    python main.py --mode generate                                  # simulated AD-LTEM data -> data/
    python main.py --dataset usaf1951 --mode generate               # simulated USAF-1951 data -> data/usaf1951/
    python main.py --dataset ad_ltem --mode test                    # model in checkpoints/, within-scan test region
    python main.py --dataset usaf1951 --mode test
    python main.py --dataset experimental --mode test
    python main.py --dataset ad_ltem --mode train

    python main.py --mode transfer --pair TP2-FLY1                  # zero-shot transfer, probe calibrated on the full target scan
    python main.py --mode transfer --pair TP2-TP1 --calibration-fraction 0.1      # calibration block + BOD if triggered
    python main.py --mode transfer --pair TP2-FLY1 --train          # train on the source scan first
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from datasets import PAIRS, prepare_ad_ltem, prepare_experimental, prepare_transfer, prepare_usaf  # noqa: E402
from models import ReconstructionLoss, load_checkpoint  # noqa: E402
from simulation import generate_ad_ltem_dataset  # noqa: E402
from utils import (  # noqa: E402
    adapt_to_target, decode, disable_tf32, evaluate, evaluate_transfer, format_average_metrics, format_metrics,
    plot_bdfd_views, plot_patch_comparison, plot_prd_steps, plot_stitched, reconstruct_patches, select_device,
    train_model, train_transfer_model,
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "simulation" / "assets"
SEED = 0  # data split, initialization, and batch order
DATASETS = {"ad_ltem": dict(prepare=prepare_ad_ltem, patches=(0, 77, 140)),
            "usaf1951": dict(prepare=prepare_usaf, patches=(0, 77, 140), data="usaf1951",
                             assets=("usaf1951_amplitude.tiff", "usaf1951_phase.tiff", "usaf1951_counts.npz")),
            "experimental": dict(prepare=prepare_experimental, patches=(0, 1830, 3599))}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="ad_ltem")
    parser.add_argument("--mode", choices=("test", "train", "generate", "transfer"), default="test")
    parser.add_argument("--data-root", type=Path, default=None, help="default: data/ (data/usaf1951/ for USAF-1951)")
    parser.add_argument("--checkpoint", type=Path, nargs="+", default=None,
                        help="checkpoint(s) to test; several are reported as mean +- std")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="default: 40 (simulated), 25 (experimental, transfer)")
    parser.add_argument("--device", default=None)
    transfer = parser.add_argument_group("transfer")
    transfer.add_argument("--pair", choices=PAIRS, default="TP2-FLY1", help="SOURCE-TARGET scan pair")
    transfer.add_argument("--zenodo-root", type=Path, default=ROOT / "data" / "zenodo")
    transfer.add_argument("--train", action="store_true", help="train on the source scan instead of loading the checkpoint")
    transfer.add_argument("--calibration-fraction", type=float, default=None,
                          help="calibrate the probe on this fraction of the target positions and score the rest")
    transfer.add_argument("--bod", choices=("auto", "on", "off"), default="auto",
                          help="blind overlap distillation on the calibration block: by the trigger (auto), always, or never")
    transfer.add_argument("--save-patches", action="store_true", help="also save every decoded target patch (large)")
    return parser.parse_args()


def mean_std(values, digits):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():{digits}} +- {values.std(ddof=1):{digits}}"


def print_results(dataset, results):
    n = len(results)
    for scope, title in (("patch", "Per-patch metrics"), ("stitched", "Stitched-field metrics")):
        print(f"{title}, {dataset} test region" + (f" (mean +- std over {n} models)" if n > 1 else ""))
        for name in ("amplitude", "phase"):
            if n == 1:
                text = format_average_metrics(results[0][scope][name]) if scope == "patch" else format_metrics(results[0][scope][name])
            else:
                get = (lambda r, k: r[scope][name][k]["mean"]) if scope == "patch" else (lambda r, k: r[scope][name][k])
                text = " | ".join(f"{k} {mean_std([get(r, k) for r in results], {'SSIM': '.4f', 'PSNR': '.2f'}.get(k, '.3e'))}"
                                  for k in ("MSE", "MAE", "SSIM", "PSNR"))
            print(f"  {name.capitalize():10s} {text}")


def run_test(args, device):
    settings = DATASETS[args.dataset]
    checkpoints = args.checkpoint or [ROOT / "checkpoints" / f"{args.dataset}.pth"]
    out = args.output_dir or ROOT / "results" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    data = settings["prepare"](args.data_root)
    test_set = data.test_set
    results = []
    for path in checkpoints:
        model, ck = load_checkpoint(path, device)
        amp, phase = reconstruct_patches(model, test_set.diffraction)
        results.append(evaluate(args.dataset, test_set, amp, phase, ck["amplitude_range"], ck["phase_range"]))
        print(f"{path}: PRD-Ptycho, {model.steps} PRD steps")
        if len(checkpoints) == 1:
            r = results[0]
            images = r["images"]
            np.savez_compressed(out / "reconstruction.npz", amplitude=amp.astype(np.float32), phase=r["phase"].astype(np.float32),
                                stitched_amplitude=images["amplitude_pred"], stitched_phase=images["phase_pred"])
            plt.close(plot_patch_comparison(test_set, amp, r["phase"], settings["patches"], out / "patch_comparison.png"))
            plt.close(plot_stitched(images, r["stitched"], out / "stitched_reconstruction.png"))
            plt.close(plot_bdfd_views(model, test_set.diffraction[settings["patches"][1]], out / "bdfd_views.png"))
            plt.close(plot_prd_steps(model, test_set.diffraction[settings["patches"][1]], out / "prd_steps.png"))
    print_results(args.dataset, results)
    if len(checkpoints) == 1:
        print(f"Patch and stitched reconstructions saved to {out}")


def run_train(args, device):
    settings = DATASETS[args.dataset]
    data = settings["prepare"](args.data_root, seed=SEED)
    checkpoint = args.checkpoint[0] if args.checkpoint else ROOT / "runs" / args.dataset / "model.pth"
    model = train_model(data, checkpoint, seed=SEED, epochs=args.epochs, device=device, dataset_name=args.dataset)
    amp, phase = reconstruct_patches(model, data.test_set.diffraction)
    print_results(args.dataset, [evaluate(args.dataset, data.test_set, amp, phase, data.amplitude_range, data.phase_range)])


def print_transfer(label, m):
    print(f"{label}")
    for scope in ("patch", "stitched"):
        print(f"  {scope:8s} " + " | ".join(f"{n} SSIM {m[scope][n]['SSIM']:.4f}  PSNR {m[scope][n]['PSNR']:.2f} dB"
                                          for n in ("amplitude", "phase")))


def run_transfer(args, device):
    pair = args.pair
    out = args.output_dir or ROOT / "results" / "transfer" / pair
    out.mkdir(parents=True, exist_ok=True)
    if args.train:
        data = prepare_transfer(pair, args.zenodo_root, seed=SEED)
        checkpoint = args.checkpoint[0] if args.checkpoint else ROOT / "runs" / "transfer" / pair / "model.pth"
        model = train_transfer_model(data, checkpoint, seed=SEED, epochs=args.epochs, device=device, pair=pair)
        seed = SEED
    else:
        path = args.checkpoint[0] if args.checkpoint else ROOT / "checkpoints" / "transfer" / f"{pair}.pth"
        model, ck = load_checkpoint(path, device)
        seed = int(ck.get("seed", SEED))
        data = prepare_transfer(pair, args.zenodo_root, seed=seed)
    target = data.target
    source_validation = data.source.diffraction[data.validation_index]
    print(f"{pair}: {len(data.train_index)} source training patterns, {len(target.diffraction)} target patterns")

    index = np.arange(len(target.diffraction))
    if args.calibration_fraction:
        order = np.lexsort((target.x0, target.y0))
        calibration = np.sort(order[:int(round(args.calibration_fraction * len(index)))])
        index = np.setdiff1d(index, calibration)
    results = {}
    z = decode(model, target.diffraction[index]).cpu().numpy()
    results["source probe"] = evaluate_transfer(z, target, index)
    print_transfer("Zero-shot, source probe (no calibration)", results["source probe"])

    info = adapt_to_target(model, ReconstructionLoss(), target, source_validation,
                           calibration_fraction=args.calibration_fraction, bod=args.bod, seed=seed)
    assert np.array_equal(info["held_out"], index)
    z = decode(model, target.diffraction[index]).cpu().numpy()
    label = "calibrated probe" + (" + BOD" if info["bod"] else "")
    results[label] = evaluate_transfer(z, target, index)
    scored = "all target positions" if not args.calibration_fraction else f"{len(index)} held-out target positions"
    print_transfer(f"Label-free calibration{' + BOD' if info['bod'] else ''} ({scored})", results[label])

    m = results[label]
    np.save(out / "probe_calibrated.npy", model.probe.cpu().numpy())
    np.savez_compressed(out / "reconstruction.npz", index=index, **{f"stitched_{k}": v for k, v in m["images"].items()},
                        **({"prediction": z.astype(np.complex64)} if args.save_patches else {}))
    plt.close(plot_stitched(m["images"], {n: m["stitched"][n] for n in ("amplitude", "phase")}, out / "stitched_reconstruction.png",
                            title=f"{pair}, {label}"))
    summary = {k: {s: v[s] for s in ("patch", "stitched")} for k, v in results.items()}
    summary["trigger"] = {k: info[k] for k in ("triggered", "bod", "rho_target", "rho_threshold", "seconds_calibration")}
    (out / "metrics.json").write_text(json.dumps(summary, indent=1))
    print(f"Results saved to {out}")


def run_generate(args, device):
    if args.dataset == "experimental":
        raise ValueError("Data generation is only available for the simulated sets; see README.md for the experimental data.")
    amplitude, phase, counts = DATASETS[args.dataset].get("assets", ("amplitude.tiff", "phase.tiff", "ad_ltem_counts.npz"))
    generate_ad_ltem_dataset(ASSETS / amplitude, ASSETS / phase, ASSETS / "probe.npy", args.data_root,
                             seed=None, paper_counts=ASSETS / counts)


def main():
    args = parse_args()
    if args.data_root is None:
        args.data_root = ROOT / "data" / DATASETS[args.dataset].get("data", "")
    disable_tf32()
    if args.mode in ("train", "transfer"):
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device) if args.device else select_device()
    {"test": run_test, "train": run_train, "generate": run_generate, "transfer": run_transfer}[args.mode](args, device)


if __name__ == "__main__":
    main()
