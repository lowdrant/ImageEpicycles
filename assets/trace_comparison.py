import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib.patches import FancyArrowPatch
from matplotlib.pyplot import *
from numpy import newaxis

root = Path(__file__).resolve().parents[1]
sys.path.append(str(root))
from ImageEpicycle import ImageEpicycle  # nopep8

fn = root / "assets" / "test.png"
color = "#742c85"
mpl.rcParams["text.color"] = color

try:
    assert type(ie) == ImageEpicycle
    print("using cached data")
except Exception:
    print(f"loading {fn}")
    ie = ImageEpicycle(fn)
    print("running tsp solver and extracting epicycle data")
    ie.epidata()

figure(1).clf()
f, ax = subplots(ncols=2, num=1, sharex="all", sharey="all")
for a in ax:
    a.set_aspect("equal")
    a.axis("off")

dkw = dict(color=color, ms=3)
lkw = dict(color=color, alpha=0.5)
ax[0].plot(*ie.trace, ".", **dkw)
ax[1].plot(*ie.sorted_trace, ".", **dkw)
ax[0].plot(*ie.trace, **lkw)
ax[1].plot(*ie.sorted_trace, **lkw)

f.set_figheight(3)
f.savefig(str(root / "assets" / "trace_comparison.png"), transparent=True)
show()
