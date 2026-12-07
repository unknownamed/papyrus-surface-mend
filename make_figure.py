"""Optional plot for the paired benchmark (requires matplotlib)."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent / "results"
with (root / "holdout.csv").open() as f:
    records = list(csv.DictReader(f))
colors = {"PHerc0139":"#05796b","PHerc1667":"#273d81","PHerc0172":"#bd5824"}
fig,ax = plt.subplots(figsize=(7.8,5.2), layout="constrained")
x = [float(r["harmonic"]) for r in records]
y = [float(r["thin"]) for r in records]
lo,hi = min(x+y)*.75,max(x+y)*1.23
ax.plot([lo,hi],[lo,hi],ls="--",color="#717783",linewidth=1,label="Equal error")
for scroll,color in colors.items():
    ids = [i for i,r in enumerate(records) if r["scroll"] == scroll]
    ax.scatter([x[i] for i in ids],[y[i] for i in ids],s=28,alpha=.73,color=color,
               label=scroll,edgecolors="white",linewidths=.35)
ax.set(xscale="log",yscale="log",xlim=(lo,hi),ylim=(lo,hi),
       xlabel="Harmonic fill · patch RMSE (scan voxels)",
       ylabel="Surface Mend · patch RMSE (scan voxels)")
ax.set_aspect("equal",adjustable="box")
fig.suptitle("Restoring withheld papyrus coordinates",fontsize=16,fontweight="bold")
ax.set_title("Each point is one gap. Below the line, Surface Mend has less error.",fontsize=9)
ax.grid(alpha=.15,which="both");ax.set_axisbelow(True)
ax.legend(frameon=False,fontsize=8)
fig.savefig(root / "paired-errors.png", dpi=160)
