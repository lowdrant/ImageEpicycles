"""
Generate an epicycle animation of an image's countor

TODO:
- plot circles
- GUI to choose the amount of frequencies
- GUI to upload new image
- Image previewing
"""
import matplotlib
matplotlib.use('TkAgg')  # for ipython3

import cv2 as cv
from numpy import concatenate
from scipy.fft import ifft, fft, fftfreq


###############################################################################
# Data Processing
###############################################################################


class ImageEpicycle:
    canny_args = (50, 200)  # pokemon have nice edges, so not very complex
    contour_args = (cv.RETR_TREE, cv.CHAIN_APPROX_NONE)
    def __init__(self, fn):
        self.load(fn)
        self.redraw()

    def load(self, fn, doepi=False):
        self.img = cv.imread(fn)

    def redraw(self):
        self._contour()
        self._trace()

    def _contour(self):
        self.gray = cv.cvtColor(self.img, cv.COLOR_BGR2GRAY)
        self.edges = cv.Canny(self.gray, *self.canny_args)
        self.contours, self.hierarchy = cv.findContours(
            self.edges, *self.contour_args
        )

    def _trace(self):
        self.trace = concatenate(self.contours)[:, 0, :].T  # represent as single line
        self.trace[1] *= -1  # flip y to have same orientation as image
        # TODO: sort so that the contour is very smooth (likely TSP implementation)

    def _epidata(self):
        self.sig = self.trace[0] + 1j * self.trace[1]
        self.sig -= self.sig.mean()  # zero mean to avoid annoying DC offsets in anim
        self.coeffs = fft(self.sig)
        self.sorted_k = sorted(  # argsort
            range(len(self.coeffs)),
            key=lambda i: abs(self.coeffs[i]),
            reverse=True
        )


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np

    try:
        type(ie) == ImageEpicycle
        print("using cached data")
    except Exception:
        print("loading data")
        ie = ImageEpicycle("../assets/test.png")
    try:
        fig.clf()
    except Exception:
        fig = plt.figure()

    print("plotting...")

    ax = (fig.add_subplot(121), fig.add_subplot(122))
    ax[0].sharey(ax[1])
    ax[0].sharex(ax[1])

    ax[0].set_title("traces")
    ax[1].set_title("point cloud")

    ax[0].plot(*ie.trace, ls="dotted", alpha=0.5)
    ax[0].set_aspect("equal")
    ax[1].plot(*ie.trace, ".", ms=0.5)
    ax[1].set_aspect("equal")

    plt.show()


############################################################################
# Animation/Plotting
############################################################################

#fig, axs = plt.subplots(ncols=2, nrows=2)
#axs = axs.flatten()
#axs[0].imshow(gray, cmap="gray")
#axs[2].plot(*trace, ".-")
#axs[2].plot(*sorted_trace)
#
#ci = np.zeros_like(gray)
#cv.drawContours(ci, contours, -1, 255)
#axs[3].imshow(ci, cmap="gray")
#
#Nplot = 1000
#N = len(coeffs)
#Nframes = len(coeffs)
#
#
#def get_data(n):
#    t = n / Nframes * 2 * np.pi
#    x, y = [0.], [0.]
#    for k in sorted_k[:Nplot]:  # TODO: this can be a lookup table
#        arg = k * t
#        d = coeffs[k] * (np.cos(arg) + 1j * np.sin(arg)) / N
#        x.append(x[-1] + np.real(d))
#        y.append(y[-1] + np.imag(d))
#    return x, y
#
# precompute outline
#anim_trace = []
#for n in range(Nframes):
#    x, y = get_data(n)
#    anim_trace.append((x[-1], y[-1]))
#anim_trace = np.asarray(anim_trace)
#
# get limits
#tmp = ifft(coeffs)
#axs[1].plot(np.real(tmp), np.imag(tmp))
#axs[1].set_aspect("equal")
#xl = axs[1].get_xlim()
#yl = axs[1].get_ylim()
#
# initial plot
#axs[1].cla()
#axs[1].set_xlim(*xl)
#axs[1].set_ylim(*yl)
#line, = axs[1].plot(*get_data(0), ".-")
#line2, = axs[1].plot(0, 0, "r-")
#axs[1].set_aspect("equal")
#
#
# animation
#def update(frame):
#    x, y = get_data(frame)
#    line.set_xdata(x)
#    line.set_ydata(y)
#    line2.set_data(anim_trace[:max(frame, 1)].T)
#    return (line, line2)
#
#
#ani = animation.FuncAnimation(fig=fig, func=update, frames=Nframes, interval=1)
#plt.show()
