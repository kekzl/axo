import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "selectivity_phaseC.bin"
out = sys.argv[2] if len(sys.argv) > 2 else "viz/out/selectivity.png"

with open(path, "rb") as f:
    M, K = np.fromfile(f, dtype=np.int32, count=2)
    R = np.fromfile(f, dtype=np.float32, count=M * K).reshape(M, K)

os.makedirs(os.path.dirname(out), exist_ok=True)
plt.figure(figsize=(K, M * 0.5 + 1))
plt.imshow(R, cmap="hot", aspect="auto")
plt.colorbar(label="Spikes")
plt.xlabel("pattern"); plt.ylabel("neuron")
plt.title("Response matrix (Phase C)")
plt.tight_layout(); plt.savefig(out, dpi=120)
print(f"wrote {out}")
