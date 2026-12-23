import sys
from pathlib import Path

import cv2
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from numpy import cos, linspace, pi, sin
from ortools.constraint_solver import routing_enums_pb2

root = Path(__file__).resolve().parents[1]
sys.path.append(str(root))
from ImageEpicycle import ImageEpicycle  # nopep8

# Configuration and processing

fn = root / "assets" / "kyogre.jpg"
Narr = [5, 50, 500]
fps = 20
tanim = 10
frames = fps * tanim

try:
    assert ie.sorted_trace.shape == (2, 5243)
    print("using cached epicycle")
except Exception as e:
    print("computing epicycle")
    ie = ImageEpicycle(fn)
    ie.canny_args = (231, 255)
    ie.contour_args = (cv2.RETR_TREE, cv2.CHAIN_APPROX_TC89_KCOS)
    ie.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.AUTOMATIC)
    ie.decimation = 1
    ie.retrace()
    ie.epidata()

# Animation

plt.figure(1).clf()
fig, ax = plt.subplots(ncols=2, nrows=2, sharex="all", sharey="all", num=1)
for a in ax.flatten():
    a.axis("off")
    a.set_aspect("equal")

ax[0, 0].imshow(ie.img)

updates = []
for (i, n) in enumerate(Narr):
    a = ax.flatten()[i + 1]
    a.set_title(f"N={n}")
    updates.append(ie.animfun(
        a, n, frames, img_align=True, include_trace=True,
        ptrkwargs={"color": "black", "marker": "s"},
        tracekwargs={"color": "tab:blue"}, circkwargs={"color": "red"},
        linekwargs={"color": "red"}
    ))

# pre-scale axes by plotting a big circle
r = sum(abs(w) for w in ie.epicycle(N=2)[1]) / ie.trace.shape[1]
th = linspace(0, 2*pi)
ax[0, 1].plot(r * cos(th) + ie.trace[0].mean(),
              r * sin(th) - ie.trace[1].mean())[0].remove()

ani = animation.FuncAnimation(
    fig=fig, frames=frames, interval=1000/fps,
    func=lambda frame: [fun(frame) for fun in updates]
)
fig.tight_layout()

path = root / "assets" / "demo.gif"
ani.save(path, dpi=150, writer=animation.PillowWriter(fps=20))

plt.show()
