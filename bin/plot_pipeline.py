import sys
import matplotlib as mpl
from pathlib import Path
from matplotlib.patches import FancyArrowPatch
from matplotlib.pyplot import *
from numpy import newaxis

root = Path(__file__).resolve().parents[1]
sys.path.append(str(root))
from ImageEpicycle import ImageEpicycle

fn = root / "assets" / "test.png"
try:
    assert type(ie) == ImageEpicycle
    print("using cached data")
except Exception:
    print(f"loading {fn}")
    ie = ImageEpicycle(fn)
    print("running tsp solver and extracting epicycle data")
    ie.epidata()

figure(1).clf()
f, ax = subplots(ncols=4, num=1, sharex="all", sharey="all")
color = "#742c85"
mpl.rcParams["text.color"] = color

ax[0].set_title("Image")
ax[1].set_title("Contours")
ax[2].set_title("Outline")
ax[3].set_title("Fourier")
for a in ax:
    a.set_aspect("equal")
    a.axis("off")

ax[0].imshow(ie.img)
ax[1].plot(ie.trace[0], -ie.trace[1], color)
ax[2].plot(ie.sorted_trace[0], - ie.sorted_trace[1], color)

ec = ie.epicycle(N=300)[0]
ec += ie.trace.mean(1)[:, newaxis]  # un-center epicycle to match img
ax[3].plot(ec[0], -ec[1], color)

# https://stackoverflow.com/questions/5021663/how-to-draw-a-line-outside-of-an-axis-in-matplotlib-in-figure-coordinates
# ax2 = axes([0,0,1,1], facecolor=(1,1,1,0))
kwargs = dict(xycoords="figure fraction", arrowprops=dict(width=4))
ycoord = 0.5
xlen = 0.05
annotate("", (0.28 + xlen, ycoord), xytext=(0.28, ycoord), **kwargs)
annotate("", (0.5 + xlen, ycoord), xytext=(0.5, ycoord), **kwargs)
annotate("", (0.7 + xlen, ycoord), xytext=(0.7, ycoord), **kwargs)

f.set_figheight(2)
f.set_figwidth(8)
f.savefig(str(root / "assets" / "pipeline.png"), transparent=True)
show()
