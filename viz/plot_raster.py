import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Args: <spikes.bin> <n_post> [out.png]
path = sys.argv[1] if len(sys.argv) > 1 else "spikes_phase1.bin"
n_post = int(sys.argv[2]) if len(sys.argv) > 2 else 20
out = sys.argv[3] if len(sys.argv) > 3 else "viz/out/raster.png"

raw = np.fromfile(path, dtype=np.uint8)
steps = raw.size // n_post
frames = raw[: steps * n_post].reshape(steps, n_post)

ts, ns = np.nonzero(frames)
import os
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.figure(figsize=(10, 4))
plt.scatter(ts, ns, s=4, marker="|")
plt.xlabel("Zeitschritt"); plt.ylabel("post-Neuron")
plt.title(f"Spike-Raster ({steps} Schritte, {n_post} Neuronen)")
plt.tight_layout(); plt.savefig(out, dpi=120)
print(f"wrote {out} ({ts.size} spikes)")
