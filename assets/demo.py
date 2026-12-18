import sys
from pathlib import Path

import cv2
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from numpy import (argwhere, c_, cos, cumsum, exp, flip, imag, linspace,
                   newaxis, pi, real, repeat, sin, stack)
from ortools.constraint_solver import routing_enums_pb2

root = Path(__file__).resolve().parents[1]
sys.path.append(str(root))
from ImageEpicycle import ImageEpicycle  # nopep8

# Configuration and processing

fn = root / "assets" / "kyogre.jpg"
Narr = [5, 50, 500]
frames = 100
interval = 50

try:
    assert ie.sorted_trace.shape == (2, 5243)
    print("using cached epicycle")
except Exception as e:
    print("computing epicycle")
    ie = ImageEpicycle(fn)
    ie.canny_args = (231, 255)
    ie.contour_args = (cv2.RETR_TREE, cv2.CHAIN_APPROX_TC89_KCOS)
    ie.tsp_args["local_search_metaheuristic"] = (
        routing_enums_pb2.LocalSearchMetaheuristic.AUTOMATIC)
    ie.decimation = 1
    ie.retrace()
    ie.epidata()


# Plot boilderplate

plt.figure(1).clf()
fig, ax = plt.subplots(ncols=2, nrows=2, sharex="all", sharey="all", num=1)
for a in ax.flatten():
    a.axis("off")
    a.set_aspect("equal")

# Animation setup
# TODO: preplot all frames to get axis bounds?

ofs = ie.sorted_trace.mean(1)[newaxis, :, newaxis]  # match trace center
scalar = c_[1, -1][..., newaxis]  # match image axes
arr, carr = [], []
lines, circs = [], []
for (i, M) in enumerate(Narr):
    a = ax.flatten()[i + 1]
    line_pts, circ_pts = ie.animdata(M, frames)
    
    line_pts += ofs
    line_pts *= scalar
    arr.append(line_pts)
    lines.append(a.plot(*arr[i][0], color="red")[0])

    circ_pts += ofs[..., newaxis]
    circ_pts *= scalar[..., newaxis]
    carr.append(circ_pts)
    subcircs = []
    for j in range(carr[i].shape[-2]):
        subcircs.append(a.plot(*carr[i][0, :, j, ...], color="red")[0])
    circs.append(subcircs)

# Plot traces on top of animation

ax[0, 0].imshow(cv2.cvtColor(ie.img, cv2.COLOR_BGR2RGB))
for (i, n) in enumerate(Narr):
    a = ax.flatten()[i + 1]
    a.set_title(f"N={n}")
    ec = ie.epicycle(N=int(n))[0] + ie.trace.mean(1)[:, newaxis]  # match image
    a.plot(ec[0], -ec[1])


# Animate

def update(frame):
    for (i, ln) in enumerate(lines):
        ln.set_data(*arr[i][frame])
    for (i, c) in enumerate(circs):
        for (j, sc) in enumerate(c):
            sc.set_data(*carr[i][frame, :, j])


ani = animation.FuncAnimation(
    fig=fig, func=update, frames=frames, interval=interval,
)

path = root / "assets" / "demo.gif"
ani.save(path, dpi=150, writer=animation.PillowWriter(fps=20))

plt.show()
