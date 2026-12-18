import sys
from pathlib import Path

import cv2
import matplotlib as mpl
from matplotlib.patches import FancyArrowPatch
from matplotlib.pyplot import *
from numpy import zeros_like

root = Path(__file__).resolve().parents[1]
sys.path.append(str(root))
from ImageEpicycle import ImageEpicycle  # nopep8

color = "#742c85"
mpl.rcParams["text.color"] = color
# https://stackoverflow.com/questions/29643352/converting-hex-to-rgb-value-in-python
rgb = tuple(int(color[i+1:i+3], 16) for i in (0, 2, 4))

fn = root / "assets" / "test.png"
try:
    assert type(ie) == ImageEpicycle
    print("using cached data")
except Exception:
    print(f"loading {fn}")
    ie = ImageEpicycle(fn)

figure(1).clf()
f, ax = subplots(ncols=5, num=1, sharex="all", sharey="all")
for a in ax:
    a.set_aspect("equal")
    a.axis("off")

ax[0].set_title("Input")
ax[1].set_title("1. Grayscale")
ax[2].set_title("2. Edges")
ax[3].set_title("3. Contours")
ax[4].set_title("4. Trace")

ax[0].imshow(ie.img)
ax[1].imshow(ie.gray, cmap="gray")
ax[2].imshow(ie.edges, cmap="gray")
ax[3].imshow(cv2.drawContours(
    255 + zeros_like(ie.img), ie.contours, -1, rgb
))
ax[4].plot(ie.trace[0], -ie.trace[1], color=color)

f.set_figheight(2)
f.set_figwidth(8)
f.savefig(str(root / "assets" / "contours.png"), transparent=True)
show()
