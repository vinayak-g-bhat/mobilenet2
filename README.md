## Environment

- Python 3.13 / 3.14, PyTorch 2.15.0, torchvision 0.29.2 (full pinned list in `requirements.txt`,
  CUDA packages in `nvidia-requirements.txt`)
- `pip install -r requirements.txt` (adds matplotlib and mlflow for plots and tracking)
- Seed: every script calls `utils.set_seed(42)` (python, numpy, torch, CUDA, deterministic cuDNN);
  change with `--seed`. The calibration subset is drawn with the same seed.

## Run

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
python sweep.py --grid full       # 33 runs 

# 4. Interactive parallel coordinates in MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
#    -> experiment "mobilenetv2-compression" -> select runs -> Compare -> Parallel Coordinates Plot
```

Add `--download` on the first run if `./data` does not contain CIFAR-10.
(W&B account was not available, so the parallel-coordinates chart is produced with MLflow and with `plot_parallel.py`.)


## Results 
Run `python sweep.py --grid default` and copy from `results/sweep_results.csv`:
