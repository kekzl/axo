import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Args: <weights.bin> [out.png]
path = sys.argv[1] if len(sys.argv) > 1 else "weights_phase3.bin"
out = sys.argv[2] if len(sys.argv) > 2 else "viz/out/receptive_fields.png"

with open(path, "rb") as f:
    n_post, n_pre = np.fromfile(f, dtype=np.int32, count=2)
    W = np.fromfile(f, dtype=np.float32, count=n_post * n_pre).reshape(n_post, n_pre)

side = int(round(n_pre ** 0.5))          # 784 -> 28
cols = int(np.ceil(n_post ** 0.5))
rows = int(np.ceil(n_post / cols))
os.makedirs(os.path.dirname(out), exist_ok=True)
fig, axes = plt.subplots(rows, cols, figsize=(cols, rows))
for k, ax in enumerate(np.array(axes).ravel()):
    ax.axis("off")
    if k < n_post:
        ax.imshow(W[k].reshape(side, side), cmap="hot")
fig.suptitle(f"Rezeptive Felder ({n_post} Neuronen)")
plt.tight_layout(); plt.savefig(out, dpi=150)
print(f"wrote {out}")
