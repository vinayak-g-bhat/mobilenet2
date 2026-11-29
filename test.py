"""
Single compression run on the trained MobileNet-v2 (same interface as the template):

  python test.py --weight_quant_bits 8 --activation_quant_bits 8
  python test.py --weight_quant_bits 4 --activation_quant_bits 6 --per_channel --fold_bn \
                 --calib percentile --first_last_bits 8 --dw_bits 8

Prints FP32 accuracy, compressed accuracy and the in-memory size report
(weights, activations, storage overheads). --save stores the compressed model.
"""
import argparse

import torch

from compress_mobilenetv2 import CompressionConfig, load_baseline, run_compression
from dataloader import GetCifar10Calib, GetCifar10Test
from quantize import fp32_model_bytes, print_compression
from utils import evaluate, get_device, set_seed


def main():
    parser = argparse.ArgumentParser(description="MobileNet-v2 compression")
    parser.add_argument("--weight_quant_bits", type=int, default=8, help="Bits to Quantize the weights")
    parser.add_argument("--activation_quant_bits", type=int, default=8, help="Activation quantization bits")
    parser.add_argument("--per_channel", action="store_true", help="per-output-channel weight scales")
    parser.add_argument("--fold_bn", action="store_true", help="fold BatchNorm into conv weights first")
    parser.add_argument("--weight_clip", choices=["minmax", "mse"], default="minmax")
    parser.add_argument("--calib", choices=["minmax", "percentile"], default="minmax",
                        help="activation range calibration")
    parser.add_argument("--percentile", type=float, default=99.99)
    parser.add_argument("--first_last_bits", type=int, default=None, help="bits for stem conv + classifier")
    parser.add_argument("--dw_bits", type=int, default=None, help="bits for depthwise conv weights")
    parser.add_argument("--calib_images", type=int, default=2560)
    parser.add_argument("--checkpoint", default="mobilenetv2_cifar10_v4.pth")
    parser.add_argument("--data", default="./data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", default=None, help="path to save the compressed model (state_dict)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    test_loader = GetCifar10Test(256, args.download, args.data)
    calib_loader = GetCifar10Calib(args.calib_images, 128, args.download, args.data, seed=args.seed)

    model = load_baseline(args.checkpoint, device)
    test_acc = evaluate(model, test_loader, device)
    print(f"Test Acc={test_acc:.2f}%")

    cfg = CompressionConfig(
        weight_bits=args.weight_quant_bits, act_bits=args.activation_quant_bits,
        per_channel=args.per_channel, fold_bn=args.fold_bn, weight_clip=args.weight_clip,
        calib=args.calib, percentile=args.percentile, first_last_bits=args.first_last_bits,
        dw_bits=args.dw_bits, calib_batches=(args.calib_images + 127) // 128,
    )
    qmodel, summary = run_compression(cfg, model, fp32_model_bytes(model), calib_loader, test_loader, device)
    print(f"Config: {cfg.run_name()}")
    print(f"Quantized Test Acc={summary['quantized_acc']:.2f}%")
    print_compression(summary)
    if args.save:
        torch.save(qmodel.state_dict(), args.save)
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
