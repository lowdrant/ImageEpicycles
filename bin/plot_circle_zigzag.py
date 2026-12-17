from pathlib import Path

from matplotlib.pyplot import *
from numpy import cos, linspace, pi, sin
from numpy.random import default_rng

color = "#742c85"

# clean circle
th = linspace(0, 2 * pi, num=50)
x1 = cos(th)
y1 = sin(th)

# zig-zag circle
default_rng(10).shuffle(th)
x2 = cos(th)
y2 = sin(th)

# plotting
figure(1).clf()
f, ax = subplots(ncols=2, num=1, sharex="all", sharey="all")
ax[0].plot(x1, y1, ".-", c=color, lw=2)
ax[1].plot(x2, y2, ".-", c=color)
for a in ax:
    a.set_aspect("equal")
    a.axis("off")

path = Path(__file__).resolve().parents[1] / "assets" / "circle_zigzag.png"
f.set_figheight(3)
f.savefig(path, transparent=True)

show()
