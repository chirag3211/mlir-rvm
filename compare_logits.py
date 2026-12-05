#!/usr/bin/env python3
"""compare_logits.py RUN_STDOUT.log REF.bin  -- parse 'LOGIT i hex' (+ 'ARGMAX n') lines printed by the generated main()
and compare to PyTorch.  Large outputs are printed with a stride (lower_to_c.py --print-stride); the comparison is then
done on the printed indices and the argmax is the one computed over the full output on the device."""
import sys, re, struct
import numpy as np
t = open(sys.argv[1], errors="replace").read()
ref = np.fromfile(sys.argv[2], np.float32)
g = {int(i): struct.unpack("<f", struct.pack("<I", int(h, 16)))[0] for i, h in re.findall(r"LOGIT (\d+) ([0-9a-fA-F]+)", t)}
am = re.search(r"ARGMAX (\d+)", t)
if not g or "DONE" not in t:
    print(f"FAIL: got {len(g)} logits and no DONE marker (spike crashed or did not finish?)"); sys.exit(1)
idx = np.array(sorted(g)); o = np.array([g[i] for i in idx], np.float32); r = ref[idx]
if len(g) == len(ref):
    am_got = int(o.argmax())
elif am:
    am_got = int(am.group(1))
else:
    print(f"FAIL: only {len(g)} of {len(ref)} logits and no ARGMAX line"); sys.exit(1)
err = float(np.abs(o - r).max())
cos = float(o @ r / (np.linalg.norm(o) * np.linalg.norm(r) + 1e-30))
ok = int(ref.argmax()) == am_got
sub = "" if len(g) == len(ref) else f"  [compared {len(g)} of {len(ref)} values, stride {idx[1] - idx[0]}]"
print(f"max abs err {err:.3e}  ref range [{ref.min():.3f}, {ref.max():.3f}]  rel err {err / max(np.abs(ref).max(), 1e-9):.3e}  "
      f"cosine {cos:.6f}  argmax ref/got {int(ref.argmax())}/{am_got}  -> {'MATCH' if ok else 'ARGMAX DIFFERS'}{sub}")
