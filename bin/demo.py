from pathlib import Path
import sys
import cv2
import matplotlib.pyplot as plt
from ortools.constraint_solver import routing_enums_pb2
import matplotlib.animation as animation
from numpy import (newaxis, argwhere, cumsum, cos, sin, real, imag, pi,
                   linspace, exp, c_)
# import matplotlib.animation as animation
root = Path(__file__).resolve().parents[1]
sys.path.append(str(root))
from ImageEpicycle import ImageEpicycle

# Generate Epicycle
fn = root / "assets" / "kyogre.jpg"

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


# Sanity Plotting

plt.figure(1).clf()
fig, ax = plt.subplots(ncols=2, nrows=2, sharex="all", sharey="all", num=1)
for a in ax.flatten():
    a.axis("off")
    a.set_aspect("equal")

ax[0, 0].imshow(cv2.cvtColor(ie.img, cv2.COLOR_BGR2RGB))
for (i, n) in enumerate([5, 50, 900]):
    ec = ie.epicycle(N=int(n))[0] + ie.trace.mean(1)[:, newaxis]
    a = ax.flatten()[i + 1]
    a.plot(ec[0], -ec[1])
    a.set_title(f"N={n}")

fig.tight_layout()

# Animate

_, coeffs = ie.epicycle(N=5)
frames = 40
k = argwhere(abs(coeffs) > 0.1).flatten()
ofs = ie.trace.mean(1)
arr = []
N = len(coeffs)
for n in range(0, N, 10):
    w = 2 * pi / len(coeffs) * n
    d = sum([coeffs[i] * (cos(i * w) - 1j * sin(i * w)) for i in k])
    arr.append(d)
pts = c_[real(arr), imag(arr)] / N + ie.trace.mean(1)[newaxis]
ax[0, 1].plot(pts[:, 0], -pts[:, 1], ".")


# def update(frame):
# pass


# ani = animation.FuncAnimation(fig=fig, func=update, frames=frames, interval=1)

plt.show()
