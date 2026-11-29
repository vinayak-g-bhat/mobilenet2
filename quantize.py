# quantize.py
"""
Uniform N-bit fake quantization (own implementation, no compression libraries).

Fake quantization ("simulated quantization"): values are rounded onto an N-bit
integer grid and immediately mapped back to float. The network still runs in
FP32, but it carries exactly the rounding/clipping error of an N-bit integer
representation, so accuracy is what an integer deployment would get.
Memory sizes are therefore *computed* from bit widths (see the accounting
section at the bottom), which is the "approximated model size" the assignment asks for.

Building blocks
  qparams_from_minmax  : range -> (scale, zero_point, qmin, qmax), per-tensor or per-channel
  ActFakeQuant         : activation quantizer (calibrate -> freeze -> fake-quant),
                         min/max or percentile calibration, signed or unsigned
  QuantConv2d / QuantLinear : weight quantizers, per-tensor or per-output-channel
  swap_to_quant_modules / freeze_all_quant : generic model surgery (kept for the notebook)
  weight_memory_report / activation_memory_report : in-memory size accounting incl. overheads
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

# Bytes used to store one piece of metadata (an FP32 scale, an int32 bias, ...)
FP32_BYTES = 4


# ---------- core helpers (uniform quant) ----------
def qparams_from_minmax(xmin, xmax, n_bits=8, unsigned=False, eps=1e-12):
    """
    Returns (scale, zero_point, qmin, qmax) for uniform quant.
    Works element-wise, so xmin/xmax can be scalars (per-tensor) or vectors (per-channel).
    - unsigned=True  -> [0, 2^b - 1], range starts at 0 (used after ReLU6)
    - unsigned=False -> symmetric int range [-2^(b-1)+1, 2^(b-1)-1], zero_point = 0
    """
    if unsigned:
        qmin, qmax = 0, (1 << n_bits) - 1
        # (common for post-ReLU) ensure non-negative min for tighter range
        xmin = torch.zeros_like(xmin)
        scale = (xmax - xmin).clamp_min(eps) / float(qmax - qmin)
        zp = torch.round(-xmin / scale).clamp(qmin, qmax)
    else:
        qmax = (1 << (n_bits - 1)) - 1
        qmin = -qmax
        max_abs = torch.max(xmin.abs(), xmax.abs()).clamp_min(eps)
        scale = max_abs / float(qmax)
        zp = torch.zeros_like(scale)
    return scale, zp, int(qmin), int(qmax)


def quantize(x, scale, zp, qmin, qmax):
    q = torch.round(x / scale + zp)
    return q.clamp(qmin, qmax)


def dequantize(q, scale, zp):
    return (q - zp) * scale


# ---------- activation fake-quant (with calibration then freeze) ----------
class ActFakeQuant(nn.Module):
    """
    Per-tensor activation fake-quant with configurable bits.

    signed=False : for post-ReLU6 tensors (all values >= 0), range [0, max]
    signed=True  : for tensors that can be negative (input image, block outputs,
                   residual sums), symmetric range [-max|x|, max|x|]
    calib="minmax"     : range = observed min/max (sensitive to rare outliers)
    calib="percentile" : range = mean over calibration batches of the given
                         percentile of |x|, which clips outliers so the
                         remaining 2^b levels are spent on the bulk of the values
    Also records the per-sample size of the tensor it sees, which is how the
    activation memory is measured (see activation_memory_report).
    """
    def __init__(self, n_bits=8, signed=False, calib="minmax", percentile=99.99, name=""):
        super().__init__()
        self.n_bits = n_bits
        self.signed = signed
        self.calib = calib
        self.percentile = percentile
        self.name = name
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("zp", torch.tensor(0.0))
        self._pct_sum, self._pct_count = 0.0, 0
        self.numel_per_sample = 0       # elements per image, filled during calibration
        self.shape_per_sample = None
        self.frozen = False
        self.qmin, self.qmax = None, None

    @torch.no_grad()
    def observe(self, x):
        self.numel_per_sample = x[0].numel()
        self.shape_per_sample = tuple(x.shape[1:])
        self.min_val = torch.minimum(self.min_val, x.min())
        self.max_val = torch.maximum(self.max_val, x.max())
        if self.calib == "percentile":
            v = x.detach().flatten().abs().float()
            if v.numel() > 1_000_000:  # torch.quantile has an input-size limit; subsample
                idx = torch.randint(0, v.numel(), (1_000_000,), device=v.device)
                v = v[idx]
            self._pct_sum += torch.quantile(v, self.percentile / 100.0).item()
            self._pct_count += 1

    @torch.no_grad()
    def freeze(self):
        if self.calib == "percentile" and self._pct_count > 0:
            hi = torch.tensor(self._pct_sum / self._pct_count, device=self.max_val.device)
            hi = torch.minimum(hi, torch.max(self.min_val.abs(), self.max_val.abs()))
            lo = -hi if self.signed else torch.zeros_like(hi)
        else:
            lo, hi = self.min_val, self.max_val
        scale, zp, qmin, qmax = qparams_from_minmax(
            lo, hi, n_bits=self.n_bits, unsigned=not self.signed
        )
        self.scale.copy_(scale)
        self.zp.copy_(zp)
        self.qmin, self.qmax = qmin, qmax
        self.frozen = True

    def forward(self, x):
        if not self.frozen:
            self.observe(x)
            return x
        q = quantize(x, self.scale, self.zp, self.qmin, self.qmax)
        return dequantize(q, self.scale, self.zp)

    def extra_repr(self):
        return f"name={self.name}, bits={self.n_bits}, signed={self.signed}, calib={self.calib}"


# ---------- weight fake-quant wrappers (freeze-from-weights) ----------
class _WeightQuantMixin:
    """
    Symmetric int quantization of the weights (zero_point = 0, so it is never stored).
    per_channel=False : one scale for the whole tensor
    per_channel=True  : one scale per output channel (row of the weight matrix).
                        Channels with small weights then get a fine grid instead of
                        sharing the grid of the largest channel; this matters most for
                        depthwise convs and after BN folding.
    clip="minmax" : range = largest |w| (no clipping)
    clip="mse"    : search a clipping factor alpha in [0.3, 1] (per channel if
                    per_channel) that minimizes the squared rounding+clipping error
                    ||w - Q(w)||^2. At 2-4 bits it pays to clip a few large
                    weights so that the many small ones get a finer grid.
    PTQ: scales are computed once from the trained weights in freeze().
    """
    def _init_quant(self, weight_bits, per_channel, clip="minmax"):
        self.weight_bits = weight_bits
        self.per_channel = per_channel
        self.clip = clip
        self.register_buffer("w_scale", torch.tensor(1.0))
        self.register_buffer("w_dq", None)  # cached de-quantized weight after freeze
        self.frozen = False
        self.qmin = None
        self.qmax = None

    @torch.no_grad()
    def freeze(self):
        w = self.weight.detach()
        if self.per_channel:
            w2d = w.flatten(1)                           # [out_channels, rest]
            w_min, w_max = w2d.min(dim=1).values, w2d.max(dim=1).values
        else:
            w_min, w_max = w.min(), w.max()
        scale, zp, qmin, qmax = qparams_from_minmax(
            w_min, w_max, n_bits=self.weight_bits, unsigned=False
        )
        if self.per_channel:
            scale = scale.view(-1, *([1] * (w.dim() - 1)))  # broadcast over each channel
            zp = zp.view_as(scale)
        if self.clip == "mse":
            scale = self._mse_scale(w, scale, qmin, qmax)
        self.w_scale = scale
        self.qmin, self.qmax = qmin, qmax
        q = quantize(w, scale, zp, qmin, qmax)               # integers in [qmin, qmax]
        self.w_dq = dequantize(q, scale, zp)
        self.frozen = True

    @torch.no_grad()
    def _mse_scale(self, w, scale, qmin, qmax, grid=50):
        """Grid search over clipping factors; keeps the best one per channel (or per tensor)."""
        def sq_err(s):
            err = (dequantize(quantize(w, s, 0.0, qmin, qmax), s, 0.0) - w).pow(2)
            return err.flatten(1).sum(1).view_as(s) if self.per_channel else err.sum()

        best_scale, best_err = scale.clone(), sq_err(scale)  # alpha = 1 (no clipping)
        for alpha in torch.linspace(0.3, 1.0, grid)[:-1]:
            s = scale * alpha
            err = sq_err(s)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, s, best_scale)
        return best_scale

    def num_scales(self):
        return self.weight.shape[0] if self.per_channel else 1


class QuantConv2d(_WeightQuantMixin, nn.Conv2d):
    def __init__(self, *args, weight_bits=8, per_channel=False, clip="minmax", **kwargs):
        super().__init__(*args, **kwargs)
        self._init_quant(weight_bits, per_channel, clip)

    def forward(self, x):
        w = self.w_dq if self.frozen else self.weight
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)

    def extra_repr(self):
        return super().extra_repr() + f", w_bits={self.weight_bits}, per_channel={self.per_channel}, clip={self.clip}"


class QuantLinear(_WeightQuantMixin, nn.Linear):
    def __init__(self, *args, weight_bits=8, per_channel=False, clip="minmax", **kwargs):
        super().__init__(*args, **kwargs)
        self._init_quant(weight_bits, per_channel, clip)

    def forward(self, x):
        w = self.w_dq if self.frozen else self.weight
        return F.linear(x, w, self.bias)

    def extra_repr(self):
        return super().extra_repr() + f", w_bits={self.weight_bits}, per_channel={self.per_channel}, clip={self.clip}"


def make_quant_conv(m, weight_bits, per_channel=False, clip="minmax"):
    q = QuantConv2d(
        m.in_channels, m.out_channels, m.kernel_size,
        stride=m.stride, padding=m.padding, dilation=m.dilation,
        groups=m.groups, bias=(m.bias is not None),
        weight_bits=weight_bits, per_channel=per_channel, clip=clip,
    ).to(m.weight.device)
    q.weight.data.copy_(m.weight.data)
    if m.bias is not None:
        q.bias.data.copy_(m.bias.data)
    return q


def make_quant_linear(m, weight_bits, per_channel=False, clip="minmax"):
    q = QuantLinear(m.in_features, m.out_features, bias=(m.bias is not None),
                    weight_bits=weight_bits, per_channel=per_channel, clip=clip).to(m.weight.device)
    q.weight.data.copy_(m.weight.data)
    if m.bias is not None:
        q.bias.data.copy_(m.bias.data)
    return q


# ---------- generic model surgery (used by the original notebook) ----------
def swap_to_quant_modules(model, weight_bits=8, act_bits=8, activations_unsigned=True,
                          per_channel=False, calib="minmax"):
    """
    - Replace every Conv2d/Linear with Quant* using weight_bits.
    - Replace every ReLU / ReLU6 with Sequential(act, ActFakeQuant(act_bits)).
      (nn.ReLU6 is NOT a subclass of nn.ReLU, so it has to be matched explicitly;
       MobileNetV2 only uses ReLU6.)
    For MobileNetV2 prefer compress_mobilenetv2.apply_compression, which also
    quantizes the signed tensors (input, block outputs, residual sums).
    """
    for name, m in list(model.named_children()):
        swap_to_quant_modules(m, weight_bits, act_bits, activations_unsigned, per_channel, calib)

        if isinstance(m, (QuantConv2d, QuantLinear)):
            continue
        if isinstance(m, nn.Conv2d):
            setattr(model, name, make_quant_conv(m, weight_bits, per_channel))
        elif isinstance(m, nn.Linear):
            setattr(model, name, make_quant_linear(m, weight_bits, per_channel))
        elif isinstance(m, (nn.ReLU, nn.ReLU6)):
            seq = nn.Sequential(OrderedDict([
                ("relu", m),
                ("aq", ActFakeQuant(n_bits=act_bits, signed=not activations_unsigned, calib=calib)),
            ]))
            setattr(model, name, seq)


def freeze_all_quant(model):
    """
    Freeze weights and activations (finalize scales/ZPs) after calibration.
    """
    for mod in model.modules():
        if isinstance(mod, (QuantConv2d, QuantLinear, ActFakeQuant)):
            mod.freeze()


@torch.no_grad()
def calibrate(model, loader, device, num_batches):
    """Run calibration images through the model so every ActFakeQuant records its range."""
    model.eval()
    for i, (x, _) in enumerate(loader):
        if i >= num_batches:
            break
        model(x.to(device))


# ---------- in-memory size accounting ----------
def fp32_model_bytes(model):
    """
    Size of the uncompressed model in memory: every parameter plus the BatchNorm
    running statistics (buffers), all FP32. num_batches_tracked is a training-only counter.
    """
    n = sum(p.numel() for p in model.parameters())
    n += sum(b.numel() for name, b in model.named_buffers()
             if name.endswith(("running_mean", "running_var")))
    return n * FP32_BYTES


def weight_memory_report(model):
    """
    In-memory size of a compressed model, split into what is stored:
      weights        : numel * weight_bits / 8 for every QuantConv2d / QuantLinear
      weight_scales  : one FP32 scale per tensor (per-tensor) or per output channel
                       (per-channel); symmetric quant -> zero_point = 0 is not stored
      biases         : FP32 (an int32 accumulator bias in a real integer kernel is
                       also 4 bytes), incl. biases created by BN folding
      other_fp32     : anything left unquantized (BN gamma/beta + running stats if
                       BN was not folded)
    Bits are counted exactly (sub-byte weights assumed bit-packed).
    """
    r = dict(weights=0.0, weight_scales=0, biases=0, other_fp32=0, n_weights=0)
    quant_params = set()
    for mod in model.modules():
        if isinstance(mod, (QuantConv2d, QuantLinear)):
            r["weights"] += mod.weight.numel() * mod.weight_bits / 8
            r["n_weights"] += mod.weight.numel()
            r["weight_scales"] += mod.num_scales() * FP32_BYTES
            quant_params.add(id(mod.weight))
            if mod.bias is not None:
                r["biases"] += mod.bias.numel() * FP32_BYTES
                quant_params.add(id(mod.bias))
    for p in model.parameters():
        if id(p) not in quant_params:
            r["other_fp32"] += p.numel() * FP32_BYTES
    for name, b in model.named_buffers():
        if name.endswith(("running_mean", "running_var")):
            r["other_fp32"] += b.numel() * FP32_BYTES
    r["overhead"] = r["weight_scales"] + r["biases"] + r["other_fp32"]
    r["total"] = r["weights"] + r["overhead"]
    return r


def activation_memory_report(model):
    """
    Activation memory for ONE image (batch size 1), measured with the ActFakeQuant
    modules: during calibration each records the size of the tensor it quantizes.
    Those are exactly the tensors passed between layers in an integer deployment
    (conv outputs after ReLU6, block outputs / residual sums, input image, pooled
    features). Conv->BN->ReLU6 intermediate results are not counted because BN and
    ReLU6 are fused into the conv in deployment.
      total : sum over all those tensors (memory if every activation is kept)
      peak  : largest single activation tensor
      overhead : FP32 scale + zero point per quantizer (8 bytes each)
    The FP32 baseline counts the same tensors at 4 bytes per element.
    """
    aqs = [m for m in model.modules() if isinstance(m, ActFakeQuant)]
    if any(a.numel_per_sample == 0 for a in aqs):
        raise RuntimeError("Run calibrate() before measuring activations")
    fp32_total = sum(a.numel_per_sample * FP32_BYTES for a in aqs)
    q_total = sum(a.numel_per_sample * a.n_bits / 8 for a in aqs)
    overhead = len(aqs) * 2 * FP32_BYTES
    fp32_peak = max(a.numel_per_sample * FP32_BYTES for a in aqs)
    q_peak = max(a.numel_per_sample * a.n_bits / 8 for a in aqs)
    return dict(n_tensors=len(aqs), n_values=sum(a.numel_per_sample for a in aqs),
                fp32_total=fp32_total, quant_total=q_total, overhead=overhead,
                fp32_peak=fp32_peak, quant_peak=q_peak,
                ratio_total=fp32_total / (q_total + overhead),
                ratio_peak=fp32_peak / q_peak)


def compression_summary(fp32_bytes, model):
    """All numbers the report needs, in MB (1 MB = 1024*1024 bytes)."""
    MB = 1024 * 1024
    w = weight_memory_report(model)
    a = activation_memory_report(model)
    fp32_weight_bytes = w["n_weights"] * FP32_BYTES
    return {
        "fp32_model_mb": fp32_bytes / MB,
        "model_size_mb": w["total"] / MB,
        "compression_ratio": fp32_bytes / w["total"],
        "weights_mb": w["weights"] / MB,
        "weight_compression_ratio": fp32_weight_bytes / (w["weights"] + w["weight_scales"]),
        "overhead_kb": w["overhead"] / 1024,
        "weight_scales_kb": w["weight_scales"] / 1024,
        "bias_kb": w["biases"] / 1024,
        "other_fp32_kb": w["other_fp32"] / 1024,
        "act_fp32_mb": a["fp32_total"] / MB,
        "act_quant_mb": (a["quant_total"] + a["overhead"]) / MB,
        "act_compression_ratio": a["ratio_total"],
        "act_peak_fp32_kb": a["fp32_peak"] / 1024,
        "act_peak_quant_kb": a["quant_peak"] / 1024,
        "act_overhead_kb": a["overhead"] / 1024,
        "n_act_tensors": a["n_tensors"],
    }


def print_compression(summary):
    s = summary
    print("=== Compression Summary (in-memory, batch size 1) ===")
    print(f"FP32 model size:        {s['fp32_model_mb']:.3f} MB")
    print(f"Compressed model size:  {s['model_size_mb']:.3f} MB  "
          f"(weights {s['weights_mb']:.3f} MB + overhead {s['overhead_kb']:.1f} KB)")
    print(f"  overhead: scales {s['weight_scales_kb']:.1f} KB, biases {s['bias_kb']:.1f} KB, "
          f"other FP32 {s['other_fp32_kb']:.1f} KB")
    print(f"Model compression ratio:      {s['compression_ratio']:.2f}x")
    print(f"Weight compression ratio:     {s['weight_compression_ratio']:.2f}x (incl. scales)")
    print(f"Activations ({s['n_act_tensors']} tensors): {s['act_fp32_mb']:.3f} MB -> "
          f"{s['act_quant_mb']:.3f} MB, ratio {s['act_compression_ratio']:.2f}x; "
          f"peak tensor {s['act_peak_fp32_kb']:.0f} KB -> {s['act_peak_quant_kb']:.0f} KB")
    print("=====================================================")
