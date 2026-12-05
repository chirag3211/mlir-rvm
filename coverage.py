#!/usr/bin/env python3
"""coverage.py MODEL.mlir OUTDIR/model.c  -- how much of a lowered model runs on the matrix unit?

MACs: counted from the linalg ops in the MLIR (matmul / batch_matmul / conv_2d_*).
  matrix  = ops that lower_to_c.py maps to rvm.* GEMM calls (matmul, batch_matmul, conv_2d, conv_1d)
  (batch_matmul is mapped to one GEMM call per batch element)
Scalar element visits: from the `/* #i loops[..] -> shape */` / `copy shape` markers in model.c.
Everything is a static proxy -- the real number is the spike instruction count (attribute_trace.py)."""
import re, sys, math, collections

mlir, csrc = sys.argv[1], sys.argv[2]
text = open(mlir).read()
P = lambda s: [int(x) for x in re.findall(r"(\d+)", s)]


def dims(t):                      # "tensor<2x3x4xf32>" -> [2,3,4]
    m = re.match(r"tensor<((?:\d+x)+)", t)
    return [int(x) for x in m.group(1).rstrip("x").split("x")] if m else []


mac = collections.Counter(); n_ops = collections.Counter()
for m in re.finditer(r"linalg\.(matmul|batch_matmul|conv_2d_nchw_fchw|conv_1d_ncw_fcw)[^\n]*?ins\(([^)]*)\)\s*outs\(([^)]*)\)", text):
    kind, ins, outs = m.groups()
    tys = re.findall(r"tensor<[^>]*>", ins) + re.findall(r"tensor<[^>]*>", outs)
    a, b, c = (dims(t) for t in tys[:3])
    if kind == "matmul":
        v = a[0] * a[1] * b[1]; key = "matmul"
    elif kind == "batch_matmul":
        v = a[0] * a[1] * a[2] * b[2]; key = "batch_matmul"
    elif kind == "conv_1d_ncw_fcw":
        v = c[1] * c[2] * b[1] * b[2]; key = "conv"
    else:
        v = c[1] * c[2] * c[3] * b[1] * b[2] * b[3]; key = "conv"
    mac[key] += v; n_ops[key] += 1

vis = collections.Counter(); nv = collections.Counter()
for m in re.finditer(r"/\* #\d+ (loops\[([^\]]*)\] -> ([\dx]+)|copy ([\dx]+))", open(csrc).read()):
    shape = m.group(3) or m.group(4)
    n = math.prod(P(shape))
    kind = m.group(2) or "copy"
    if kind == "addf,mulf" and False:
        continue
    cat = ("copy/fill/transposes" if kind in ("copy", "copy/fill") else
           "softmax/norm/GELU math" if any(k in kind for k in ("exp", "rsqrt", "erf", "tanh", "maximumf", "divf")) else
           "bias/residual/elementwise")
    vis[cat] += n; nv[cat] += 1

# per-call fp32->fp16 operand conversions done by scalar code in rvm_matmul / rvm_conv2d_*  (A always; B unless it is an fp16 global)
conv_elems = 0; nbatch = 1
for ln in open(csrc):
    mb = re.match(r"\s*for \(long bb = 0; bb < (\d+);", ln)
    if mb:
        nbatch = int(mb.group(1)); continue
    mm = re.match(r"\s*(rvm_matmul(?:_bh|_ah_bh)?)\(.*, (\d+), (\d+), (\d+)\);", ln)
    if mm:
        fn, M, N, K = mm.group(1), int(mm.group(2)), int(mm.group(3)), int(mm.group(4))
        conv_elems += nbatch * (M * K + (0 if fn.endswith("_bh") else K * N))
        nbatch = 1
vis["fp32->fp16 operand conversion"] += conv_elems; nv["fp32->fp16 operand conversion"] += 1

tot = sum(mac.values())
onm = mac["matmul"] + mac["conv"] + mac["batch_matmul"]
print(f"{mlir}")
for k in ("conv", "matmul", "batch_matmul"):
    if mac[k]:
        print(f"  {k:<13}{n_ops[k]:>5} ops {mac[k] / 1e9:9.3f} GMAC  {'-> matrix unit'}")
print(f"  MACs on matrix unit: {100 * onm / tot:.1f}%   (total {tot / 1e9:.2f} GMAC)")
for k, v in vis.most_common():
    print(f"  scalar element visits  {k:<26}{nv[k]:>5} loops {v / 1e6:9.2f} M")
sc = sum(vis.values())
print(f"  => scalar element visits / matrix MACs = {sc / max(onm, 1):.3f}")
