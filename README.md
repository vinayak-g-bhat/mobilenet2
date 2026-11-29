# MobileNet-v2 on CIFAR-10: training and compression

CS6886W Systems Engineering for Deep Learning, Assignment 2.
MobileNet-v2 is trained on CIFAR-10 (95.34 % test top-1) and then compressed with a
configurable **N-bit quantization of weights and activations**, written from scratch
(no compression libraries). Compression is evaluated on **in-memory size**, including
storage overheads (scales, biases).

## Repository layout

| File | Purpose |
|---|---|
| `mobilenetv2.py`, `residual.py` | MobileNet-v2 (torchvision structure, stride-1 stem for 32x32 inputs) |
| `dataloader.py` | CIFAR-10 loaders: augmented train, test, calibration subset |
| `train.py` | trains the FP32 baseline, writes loss/accuracy curves |
| `quantize.py` | generic quantizers (weights, activations) and in-memory size accounting |
| `compress_mobilenetv2.py` | applies the quantizers to MobileNet-v2 (BN folding, per-layer bits, activation placement) |
| `test.py` | one compression run (template interface `--weight_quant_bits / --activation_quant_bits`) |
| `sweep.py` | sweep over compression settings, logs to MLflow + CSV, draws the parallel-coordinates chart |
| `plot_parallel.py` | parallel-coordinates plot from the sweep CSV |
| `utils.py` | evaluation, seeding, device selection |
| `quatization_mobilenet.ipynb` | interactive version of `test.py` |
| `mobilenet2_quant.ipynb` | original training notebook |
| `mobilenetv2_cifar10_v4.pth` | trained FP32 checkpoint |

## Environment

- Python 3.13 / 3.14, PyTorch 2.15.0, torchvision 0.29.2 (full pinned list in `requirements.txt`,
  CUDA packages in `nvidia-requirements.txt`)
- `pip install -r requirements.txt` (adds matplotlib and mlflow for plots and tracking)
- Seed: every script calls `utils.set_seed(42)` (python, numpy, torch, CUDA, deterministic cuDNN);
  change with `--seed`. The calibration subset is drawn with the same seed.

## Reproduce

```bash
# 1. FP32 baseline (skip if using the provided checkpoint)
python train.py --download                      # 200 epochs -> mobilenetv2_cifar10_v4.pth, results/train_curves.png

# 2. One compression run (template interface)
python test.py --weight_quant_bits 8 --activation_quant_bits 8
python test.py --weight_quant_bits 4 --activation_quant_bits 6 --per_channel --fold_bn \
               --calib percentile --first_last_bits 8 --dw_bits 8

# 3. Sweep (>= 8 runs) -> results/sweep_results.csv, results/parallel_coordinates.png, MLflow runs
python sweep.py --grid quick      # 8 runs
python sweep.py --grid default    # 25 runs
python sweep.py --grid full       # 33 runs incl. ablations

# 4. Interactive parallel coordinates in MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
#    -> experiment "mobilenetv2-compression" -> select runs -> Compare -> Parallel Coordinates Plot
```

Add `--download` on the first run if `./data` does not contain CIFAR-10.
(W&B account was not available, so the parallel-coordinates chart is produced with MLflow and with `plot_parallel.py`.)


## Results 
Run `python sweep.py --grid default` and copy from `results/sweep_results.csv`:
