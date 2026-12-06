# PRD-Ptycho: Measurement-Aware Decoding Enables Cross-Scan Generalization in Deep Ptychography

<p align="center">
  <img src="assets/architecture.png" alt="PRD-Ptycho framework" width="100%">
</p>

Official PyTorch implementation of **PRD-Ptycho** for single-pattern neural ptychography.
A bright-/dark-field decomposition (BDFD) splits each diffraction pattern into two clipped gain
views. Circular heads predict the amplitude and a unit phase vector, and K projection-recoupled
decoding (PRD) steps refine both through the measured pattern and the probe. On a new scan, the
probe is calibrated from the target patterns and scan positions alone, without labels or
fine-tuning. When a residual trigger fires, blind overlap distillation (BOD) fine-tunes the network
on pseudo-labels from the fitted object.

Carson Yu Liu, Jun Cheng, Chien-Chun Chen, and Steve F. Shu

## Quick start

```bash
git clone https://github.com/carson-liu/PRD-Ptycho.git
cd PRD-Ptycho
pip install -r requirements.txt

python main.py --dataset ad_ltem --mode test
```

This evaluates the AD-LTEM model in `checkpoints/` and writes the reconstructions and figures to
`results/ad_ltem/`. For an interactive walkthrough, including zero-shot transfer
to a scan with a different probe, open `demo.ipynb`.

## Data sources

**Simulated AD-LTEM** (included in `data/`). The object is the modified USAF chart from
[AD_LTEM](https://github.com/danielzt12/AD_LTEM), scanned with a 32 × 32 probe at 75% overlap,
with Gaussian and Poisson noise. To regenerate the data:

```bash
python main.py --mode generate
```

**Simulated USAF-1951** (generated into `data/usaf1951/`). The object is a full USAF-1951 resolution chart
(`simulation/assets/usaf1951_*.tiff`), simulated with the same probe, scan, and noise model. The test region is the
top-right 12 × 12 block of scan positions, which holds the group label, bars, and digits of group −1. Generate the data
once (about a minute); `simulation/assets/usaf1951_counts.npz` holds the noise realization of the paper, so the
patterns are identical to those used for the paper:

```bash
python main.py --dataset usaf1951 --mode generate
```

**Experimental X-ray (APS).** This is the tungsten test-pattern scan from
[PtychoNN](https://github.com/mcherukara/PtychoNN) (APS sector 26). Download it from
[Hugging Face](https://huggingface.co/datasets/mcherukara/PtychoNN_data) into `data/`:

```bash
for f in 20191008_39_diff_reduced.npz 20191008_39_amp_pha_10nm_full.npy; do
  curl -L "https://huggingface.co/datasets/mcherukara/PtychoNN_data/resolve/main/$f?download=true" -o data/$f
done
```

**Cross-scan transfer.** These are the experimental X-ray scans FLY1, IC1, IC2, TP1, and TP2 of
Vong *et al.*, released on [Zenodo](https://doi.org/10.5281/zenodo.16968020) (CC BY 4.0). Download
`data.tar.gz` (2.4 GB) and extract it into `data/zenodo/`:

```bash
mkdir -p data/zenodo
curl -L "https://zenodo.org/records/16968020/files/data.tar.gz?download=1" -o data/zenodo/data.tar.gz
tar -xzf data/zenodo/data.tar.gz -C data/zenodo
```

The loader expects, for example, `data/zenodo/data/TP2/supervised_pinn_gold_tp_2.npz`. Pass another
location with `--zenodo-root`.

## Training and testing

```bash
python main.py --dataset {ad_ltem,usaf1951,experimental} --mode test
python main.py --dataset {ad_ltem,usaf1951,experimental} --mode train
```

Testing uses the checkpoints in `checkpoints/` and prints patch-level and stitched metrics.
Training runs for 40 epochs (simulated data) or 25 epochs (APS) and keeps the last epoch. The probe used by
PRD is fitted once to training (pattern, object) pairs, and the BDFD gains come from the training
patterns. Both stay fixed afterwards. Output goes to `runs/<dataset>/`. One AD-LTEM run
takes about 6 minutes on an RTX 5080. Test regions are held out with a buffer, so no training patch
overlaps them (`datasets/`). The USAF-1951 stitched scores use the whole 119 × 119 test region; AD-LTEM
uses the 96 × 96 interior. The evaluation protocol is in `utils/metrics.py`.

## Cross-scan transfer

```bash
# zero-shot: weights frozen, probe calibrated on the whole target scan
python main.py --mode transfer --pair TP2-FLY1

# probe calibrated on a block of 10% of the target positions, scored on the other 90%;
# BOD runs on the calibration block when the residual trigger fires (--bod auto|on|off)
python main.py --mode transfer --pair TP2-TP1 --calibration-fraction 0.1

# train on the source scan first (25 epochs) instead of loading checkpoints/transfer/<pair>.pth
python main.py --mode transfer --pair TP2-FLY1 --train
```

The pairs are `IC2-IC1`, `TP2-TP1`, `TP1-TP2`, `TP2-FLY1`, `IC2-FLY1`, and `FLY1-IC2` (source-target).
The network is trained on the source scan only. Where the two scans image the same sample, every
source position whose footprint overlaps the registered target field is removed from training.
Each run prints the metrics with the source probe and after calibration, and writes them to
`results/transfer/<pair>/`. The predictions of every method are assembled as in PtychoPINN-torch before
scoring (`utils/metrics.py`).

BOD fine-tunes the network for 200 steps on about a hundred patterns. On a GPU the result varies
from run to run by about ±0.02 SSIM, because some cuDNN kernels are not deterministic.

## Repository structure

```text
├── main.py             # generate / train / test / transfer
├── demo.ipynb          # demo (PRD steps, AD-LTEM, USAF-1951, probe calibration)
├── checkpoints/        # model weights (within-scan and six transfer pairs)
├── data/               # simulated AD-LTEM data (USAF-1951 and experimental data generated or downloaded here)
├── results/            # reference outputs of the checkpoints
├── datasets/           # loaders, train/val/test splits, cross-scan buffer
├── models/             # BDFD, network with PRD steps, loss
├── simulation/         # forward model and simulation assets
└── utils/              # training, calibration and BOD, inference, stitching, metrics, plots
```

Tested with Python 3.11, PyTorch 2.11 (CUDA 12.8), NumPy 1.26, and scikit-image 0.26.

## Citation

Citation information will be added after publication.

## License

MIT License. See [LICENSE](LICENSE).
