"""
Compression sweep for MobileNet-v2 on CIFAR-10.

Runs every configuration of a grid (calibrate -> evaluate -> size report),
logs each run to MLflow (if installed), writes results/sweep_results.csv,
draws results/parallel_coordinates.png and prints the best configurations.

Examples:
  python sweep.py                              # default grid, 25 runs
  python sweep.py --grid quick                 # 8 runs (assignment minimum)
  python sweep.py --grid full --no-mlflow
  mlflow ui --backend-store-uri sqlite:///mlflow.db   # interactive parallel coordinates:
                                                      # select runs -> Compare -> Parallel Coordinates Plot
"""
import argparse
import csv
import os
import time

import torch

from compress_mobilenetv2 import CompressionConfig, load_baseline, run_compression
from dataloader import GetCifar10Calib, GetCifar10Test
from plot_parallel import plot_parallel
from quantize import fp32_model_bytes
from utils import evaluate, get_device, set_seed

C = CompressionConfig


def grid_quick():
    """8 runs: template-style per-tensor quantization, then the improved quantizer."""
    return [
        C(8, 8), C(6, 6), C(4, 8),                                                   # per-tensor (template)
        C(8, 8, per_channel=True, fold_bn=True),
        C(4, 8, per_channel=True, fold_bn=True),
        C(4, 6, per_channel=True, fold_bn=True, calib="percentile"),
        C(4, 6, per_channel=True, fold_bn=True, calib="percentile", first_last_bits=8, dw_bits=8),
        C(3, 6, per_channel=True, fold_bn=True, calib="percentile", first_last_bits=8, dw_bits=8),
    ]


def grid_default():
    runs = [C(8, 8), C(6, 6), C(4, 8), C(4, 4)]                                      # per-tensor (template)
    for w in (8, 6, 5, 4, 3):                                                        # uniform, improved quantizer
        for a in (8, 6, 4):
            runs.append(C(w, a, per_channel=True, fold_bn=True, calib="percentile"))
    for w in (4, 3, 2):                                                              # mixed precision
        for a in (6, 4):
            runs.append(C(w, a, per_channel=True, fold_bn=True, calib="percentile",
                          first_last_bits=8, dw_bits=8))
    return runs


def grid_full():
    """default + ablations (folding, calibration, MSE clipping, 5-bit activations)."""
    runs = grid_default()
    runs += [
        C(8, 8, fold_bn=True),                                                       # folding without per-channel
        C(4, 8, per_channel=True),                                                   # per-channel without folding
        C(4, 4, per_channel=True, fold_bn=True),                                     # min/max calibration
        C(4, 4, per_channel=True, fold_bn=True, calib="percentile", percentile=99.9),
        C(4, 8, per_channel=True, fold_bn=True, weight_clip="mse"),                  # MSE weight clipping
        C(3, 8, per_channel=True, fold_bn=True, weight_clip="mse"),
    ]
    for w in (4, 3):
        runs.append(C(w, 5, per_channel=True, fold_bn=True, calib="percentile", first_last_bits=8, dw_bits=8))
    return runs


GRIDS = {"quick": grid_quick, "default": grid_default, "full": grid_full}

CSV_KEYS = ["run_name", "weight_bits", "act_bits", "dw_bits", "first_last_bits", "input_bits",
            "per_channel", "fold_bn", "weight_clip", "calib", "percentile", "calib_batches",
            "quantized_acc", "acc_drop", "compression_ratio", "model_size_mb", "weights_mb",
            "overhead_kb", "weight_scales_kb", "bias_kb", "other_fp32_kb",
            "weight_compression_ratio", "act_compression_ratio", "act_fp32_mb", "act_quant_mb",
            "act_peak_fp32_kb", "act_peak_quant_kb", "act_overhead_kb", "n_act_tensors",
            "fp32_model_mb", "baseline_acc", "seconds"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="mobilenetv2_cifar10_v4.pth")
    p.add_argument("--grid", choices=GRIDS, default="default")
    p.add_argument("--data", default="./data")
    p.add_argument("--download", action="store_true", help="download CIFAR-10 if missing")
    p.add_argument("--calib_images", type=int, default=2560, help="training images used for calibration")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    p.add_argument("--max_acc_drop", type=float, default=1.0,
                   help="accuracy budget (points below FP32) for picking the best compression")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--mlflow_uri", default="sqlite:///mlflow.db")
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    os.makedirs(args.out, exist_ok=True)

    test_loader = GetCifar10Test(256, args.download, args.data)
    calib_loader = GetCifar10Calib(args.calib_images, 128, args.download, args.data, seed=args.seed)
    base = load_baseline(args.checkpoint, device)
    fp32_bytes = fp32_model_bytes(base)
    baseline_acc = evaluate(base, test_loader, device)
    print(f"FP32 baseline: acc {baseline_acc:.2f}%  size {fp32_bytes / 2**20:.3f} MB  device {device}")

    mlflow = None
    if not args.no_mlflow:
        try:
            import mlflow
            mlflow.set_tracking_uri(args.mlflow_uri)
            mlflow.set_experiment("mobilenetv2-compression")
        except ImportError:
            print("mlflow not installed -> logging to CSV only")
            mlflow = None

    calib_batches = (args.calib_images + 127) // 128
    rows = []
    csv_path = os.path.join(args.out, "sweep_results.csv")
    for i, cfg in enumerate(GRIDS[args.grid]()):
        cfg.calib_batches = calib_batches
        set_seed(args.seed)
        t0 = time.time()
        _, s = run_compression(cfg, base, fp32_bytes, calib_loader, test_loader, device)
        row = {"run_name": cfg.run_name(), **cfg.as_dict(), **s,
               "acc_drop": baseline_acc - s["quantized_acc"], "baseline_acc": baseline_acc,
               "seconds": time.time() - t0}
        rows.append(row)
        print(f"[{i + 1:2d}] {row['run_name']:34s} acc {s['quantized_acc']:6.2f}  "
              f"model {s['model_size_mb']:.3f} MB ({s['compression_ratio']:.2f}x)  "
              f"weights {s['weight_compression_ratio']:.2f}x  acts {s['act_compression_ratio']:.2f}x", flush=True)

        if mlflow is not None:
            with mlflow.start_run(run_name=row["run_name"]):
                mlflow.log_params(cfg.as_dict())
                mlflow.log_metrics({k: float(v) for k, v in s.items()})
                mlflow.log_metric("acc_drop", row["acc_drop"])

        with open(csv_path, "w", newline="") as f:  # rewrite after every run (safe to interrupt)
            w = csv.DictWriter(f, fieldnames=CSV_KEYS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    png = os.path.join(args.out, "parallel_coordinates.png")
    with open(csv_path) as f:
        plot_parallel(list(csv.DictReader(f)), png)
    print(f"\nSaved {csv_path} and {png}")

    ok = [r for r in rows if r["acc_drop"] <= args.max_acc_drop]
    print(f"\nBest configurations within {args.max_acc_drop:.1f} points of FP32 ({baseline_acc:.2f}%):")
    for key, label in [("compression_ratio", "model"), ("weight_compression_ratio", "weights"),
                       ("act_compression_ratio", "activations")]:
        if ok:
            b = max(ok, key=lambda r: (r[key], r["quantized_acc"]))
            print(f"  best {label:11s} ratio: {b[key]:.2f}x  ({b['run_name']}, acc {b['quantized_acc']:.2f}%, "
                  f"model {b['model_size_mb']:.3f} MB)")
        else:
            print("  no run within the accuracy budget")


if __name__ == "__main__":
    main()
