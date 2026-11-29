# compress_mobilenetv2.py
"""
Applies the quantization from quantize.py to MobileNet-v2.

Pipeline (apply_compression):
  1. (optional) fold BatchNorm into the preceding conv  -> what an integer kernel runs
  2. replace every Conv2d / Linear with QuantConv2d / QuantLinear, choosing bits per layer:
        stem conv + classifier  -> cfg.first_last_bits (if set)   [mixed precision]
        depthwise 3x3 convs     -> cfg.dw_bits (if set)          [mixed precision]
        everything else         -> cfg.weight_bits
     with per-tensor or per-channel scales and min/max or MSE-searched clipping
  3. insert ActFakeQuant on every tensor that is passed between layers:
        input image              signed,   8 bit (raw pixels are 8-bit anyway)
        after every ReLU6        unsigned, cfg.act_bits
        projection output of every inverted-residual block   signed, cfg.act_bits
        residual sum (blocks with skip connection)           signed, cfg.act_bits
        pooled features -> classifier                          unsigned, first_last_bits or act_bits
  The logits are left in float (they are the output, not stored activations).

Usage:
  model = load_baseline(ckpt, device)
  fp32_bytes = fp32_model_bytes(model)
  apply_compression(model, cfg)
  calibrate(model, calib_loader, device, cfg.calib_batches)
  freeze_all_quant(model)
"""
from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn as nn

from mobilenetv2 import MobileNetV2
from residual import InvertedResidual
from quantize import ActFakeQuant, make_quant_conv, make_quant_linear


@dataclass
class CompressionConfig:
    weight_bits: int = 8                    # default bits for weights
    act_bits: int = 8                       # default bits for activations
    per_channel: bool = False               # per-output-channel weight scales
    weight_clip: str = "minmax"             # weight range: "minmax" | "mse" (searched clipping)
    fold_bn: bool = False                   # fold BN into conv before quantizing
    calib: str = "minmax"                   # activation range: "minmax" | "percentile"
    percentile: float = 99.99               # used when calib == "percentile"
    first_last_bits: Optional[int] = None   # bits for stem conv + classifier (weights & their inputs)
    dw_bits: Optional[int] = None           # bits for depthwise conv weights
    input_bits: int = 8                     # bits for the input image
    calib_batches: int = 20                 # calibration batches (x calib batch size images)

    def as_dict(self):
        d = asdict(self)
        # MLflow / CSV friendly: None -> same as default bits
        d["first_last_bits"] = self.first_last_bits or self.weight_bits
        d["dw_bits"] = self.dw_bits or self.weight_bits
        return d

    def run_name(self):
        name = f"w{self.weight_bits}_a{self.act_bits}"
        name += "_pc" if self.per_channel else "_pt"
        if self.fold_bn:
            name += "_fold"
        if self.weight_clip == "mse":
            name += "_mse"
        if self.calib == "percentile":
            name += f"_p{self.percentile:g}"
        if self.first_last_bits:
            name += f"_fl{self.first_last_bits}"
        if self.dw_bits:
            name += f"_dw{self.dw_bits}"
        return name


def load_baseline(ckpt_path, device):
    """FP32 MobileNet-v2 for CIFAR-10 with the trained weights (dropout is inactive in eval)."""
    model = MobileNetV2(num_classes=10, dropout=0.0)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


# ---------- 1. BatchNorm folding ----------
@torch.no_grad()
def fold_bn(module):
    """
    Fold every (Conv2d -> BatchNorm2d) pair inside nn.Sequential containers:
        y = gamma * (conv(x) - mean) / sqrt(var + eps) + beta
          = conv'(x)   with  W' = W * gamma / sqrt(var + eps)      (per output channel)
                             b' = beta + (b - mean) * gamma / sqrt(var + eps)
    The BN is replaced by Identity. Only valid in eval mode (uses running stats).
    In MobileNet-v2 every conv is followed by a BN, so all BNs disappear and each
    conv gains a bias (C floats instead of 4C for gamma, beta, mean, var).
    """
    for child in module.children():
        fold_bn(child)
    if not isinstance(module, nn.Sequential):
        return
    mods = list(module.children())
    for i in range(len(mods) - 1):
        conv, bn = mods[i], mods[i + 1]
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            std = torch.sqrt(bn.running_var + bn.eps)
            factor = bn.weight / std
            new = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                            conv.padding, conv.dilation, conv.groups, bias=True).to(conv.weight.device)
            new.weight.copy_(conv.weight * factor.view(-1, 1, 1, 1))
            b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
            new.bias.copy_(bn.bias + (b - bn.running_mean) * factor)
            module[i] = new
            module[i + 1] = nn.Identity()


# ---------- 2 + 3. weight and activation quantizers ----------
def _is_depthwise(m):
    return isinstance(m, nn.Conv2d) and m.groups > 1 and m.groups == m.in_channels


def _swap_weights(module, cfg, skip_ids):
    for name, m in list(module.named_children()):
        if id(m) in skip_ids:
            continue
        if isinstance(m, nn.Conv2d):
            bits = cfg.dw_bits if (cfg.dw_bits and _is_depthwise(m)) else cfg.weight_bits
            setattr(module, name, make_quant_conv(m, bits, cfg.per_channel, cfg.weight_clip))
        elif isinstance(m, nn.Linear):
            setattr(module, name, make_quant_linear(m, cfg.weight_bits, cfg.per_channel, cfg.weight_clip))
        else:
            _swap_weights(m, cfg, skip_ids)


def _wrap_relu6(module, cfg, prefix=""):
    for name, m in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(m, (nn.ReLU6, nn.ReLU)):
            aq = ActFakeQuant(cfg.act_bits, signed=False, calib=cfg.calib,
                              percentile=cfg.percentile, name=full)
            setattr(module, name, nn.Sequential(m, aq))
        else:
            _wrap_relu6(m, cfg, full)


def _aq(cfg, bits, signed, name):
    return ActFakeQuant(bits, signed=signed, calib=cfg.calib, percentile=cfg.percentile, name=name)


def apply_compression(model, cfg: CompressionConfig):
    """Modifies the model in place. Call calibrate() and freeze_all_quant() afterwards."""
    model.eval()
    if cfg.fold_bn:
        fold_bn(model)

    # --- weights ---
    stem_conv = model.features[0][0]
    classifier = model.classifier[1]
    fl_bits = cfg.first_last_bits or cfg.weight_bits
    model.features[0][0] = make_quant_conv(stem_conv, fl_bits, cfg.per_channel, cfg.weight_clip)
    model.classifier[1] = make_quant_linear(classifier, fl_bits, cfg.per_channel, cfg.weight_clip)
    _swap_weights(model, cfg, skip_ids={id(model.features[0][0]), id(model.classifier[1])})

    # --- activations ---
    _wrap_relu6(model, cfg, "features")
    for i, blk in enumerate(list(model.features)):
        if isinstance(blk, InvertedResidual):
            # projection (pw-linear) output: last op of blk.conv (BN, or Identity after folding)
            blk.conv.append(_aq(cfg, cfg.act_bits, True, f"features.{i}.project"))
            if blk.use_res_connect:  # x + conv(x): the sum is a new tensor
                model.features[i] = nn.Sequential(blk, _aq(cfg, cfg.act_bits, True, f"features.{i}.residual_sum"))
    model.features = nn.Sequential(_aq(cfg, cfg.input_bits, True, "input"), *model.features)
    act_fl = cfg.first_last_bits or cfg.act_bits
    model.classifier = nn.Sequential(model.classifier[0],
                                     _aq(cfg, act_fl, False, "classifier.input"),
                                     model.classifier[1])
    return model


def run_compression(cfg, base_model, fp32_bytes, calib_loader, test_loader, device):
    """One full experiment: copy -> compress -> calibrate -> freeze -> evaluate -> size report."""
    import copy
    from quantize import calibrate, freeze_all_quant, compression_summary
    from utils import evaluate

    model = copy.deepcopy(base_model)
    apply_compression(model, cfg)
    calibrate(model, calib_loader, device, cfg.calib_batches)
    freeze_all_quant(model)
    acc = evaluate(model, test_loader, device)
    summary = compression_summary(fp32_bytes, model)
    summary["quantized_acc"] = acc
    return model, summary
