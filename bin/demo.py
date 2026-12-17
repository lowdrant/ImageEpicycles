import sys
from pathlib import Path

import cv2
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from numpy import (argwhere, c_, cos, cumsum, exp, flip, imag, linspace,
                   newaxis, pi, real, sin)
from ortools.constraint_solver import routing_enums_pb2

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

Narr = [5, 50, 900]

plt.figure(1).clf()
fig, ax = plt.subplots(ncols=2, nrows=2, sharex="all", sharey="all", num=1)
for a in ax.flatten():
    a.axis("off")
    a.set_aspect("equal")

ax[0, 0].imshow(cv2.cvtColor(ie.img, cv2.COLOR_BGR2RGB))
for (i, n) in enumerate(Narr):
    ec = ie.epicycle(N=int(n))[0] + ie.trace.mean(1)[:, newaxis]
    a = ax.flatten()[i + 1]
    a.plot(ec[0], -ec[1])
    a.set_title(f"N={n}")

fig.tight_layout()

# Animate

N = ie.sorted_trace.shape[1]
ofs = ie.trace.mean(1)
frames = 100

Ws = [ie.epicycle(N=n)[1] for n in Narr]
ks = [argwhere(abs(W) > 0.1).flatten() for W in Ws]
ks = [sorted(ks[i], key=lambda x:abs(Ws[i][x])) for i in range(len(ks))]

lines = []
for (i, (k, W)) in enumerate(zip(ks, Ws)):
    d = cumsum([0] + W[k].tolist()) / N
    a = ax.flatten()[i + 1]
    lines.append(a.plot(real(d) + ofs[0], -imag(d) - ofs[1], color="red")[0])


def update(frame):

    n = int(linspace(0, N, frames)[frame])
    w = 2 * pi / N * n

    for (ln, k, W) in zip(lines, ks, Ws):
        d = cumsum(
            [0] + [W[i] * (cos(i * w) - 1j * sin(i * w)) for i in flip(k)]
        ) / N
        ln.set_xdata(real(d) + ofs[0])
        ln.set_ydata(-imag(d) - ofs[1])


ani = animation.FuncAnimation(
    fig=fig, func=update, frames=frames, interval=40, repeat=True)

path = root / "assets" / "demo.gif"
ani.save(path, dpi=150, writer=animation.PillowWriter(fps=25))

# plt.show()
