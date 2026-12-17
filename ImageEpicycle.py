"""
Generate an epicycle animation of an image's countor

TODO:
- plot circles
- GUI to choose the amount of frequencies
- GUI to upload new image
- Image previewing
"""
# import matplotlib
# matplotlib.use('TkAgg')  # for ipython3

import cv2 as cv
from numpy import c_, concatenate, imag, newaxis, real, zeros_like
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from scipy.fft import fft, fftfreq, fftshift, ifft
from scipy.spatial.distance import pdist, squareform


def contour(gray, canny_args=[], contour_args=[]):
    "Contour a grayscale image using the cv.Canny -> cv.findContours pipeline"
    edges = cv.Canny(gray, *canny_args)
    contours, hierarchy = cv.findContours(edges, *contour_args)
    return edges, contours, hierarchy


def trace(contours):
    "Get pixel coordinates of OpenCV contours as a 2xN array"
    # TODO: this is not technically the original pixel coordinates
    trace = concatenate(contours)[:, 0, :].T  # represent as single line
    trace[1] *= -1  # flip y to have same orientation as image
    # trace -= trace.mean(axis=1).astype(int)[:, newaxis]
    return trace


def sort_trace(
    trace,
    first_solution_strategy=routing_enums_pb2.FirstSolutionStrategy.CHRISTOFIDES,
    local_search_metaheuristic=routing_enums_pb2.LocalSearchMetaheuristic.SIMULATED_ANNEALING,
    time_limit_seconds=60
    # TODO: provide an initial route
):

    # Configure the routing problem: distance matrix for a single vehicle
    distace_mtx = (squareform(pdist(trace.T)) * 10).astype(int)
    manager = pywrapcp.RoutingIndexManager(len(distace_mtx), 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_cb(i, j):
        return distace_mtx[manager.IndexToNode(j)][manager.IndexToNode(i)]
    transit_callback_index = routing.RegisterTransitCallback(distance_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # Configure algorithm
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = first_solution_strategy
    search_parameters.local_search_metaheuristic = local_search_metaheuristic
    search_parameters.time_limit.seconds = time_limit_seconds

    # Solve and return
    solution = routing.SolveWithParameters(search_parameters)
    if solution:
        index = routing.Start(0)
        idxs = [index]
        while not routing.IsEnd(index):
            index = solution.Value(routing.NextVar(index))
            idxs.append(index)
        idxs.pop(-1)  # there's a one-too-many index in the output?
        return trace[:, idxs]
    return


def epidata(trace):
    "Create epicycle data for a 2xN array representing N 2D points"
    sig = trace[0] + 1j * trace[1]
    sig -= sig.mean()
    coeffs = fft(sig)
    sorted_k = sorted(  # sort coeffs in descending size
        range(len(coeffs)),
        key=lambda i: abs(coeffs[i]),
        reverse=True
    )
    return coeffs, sorted_k


class ImageEpicycle:
    canny_args = (50, 200)  # pokemon have nice edges, so not very complex
    contour_args = (cv.RETR_TREE, cv.CHAIN_APPROX_NONE)  # TODO: setters
    tsp_args = {
        "first_solution_strategy": routing_enums_pb2.FirstSolutionStrategy.CHRISTOFIDES,
        "local_search_metaheuristic": routing_enums_pb2.LocalSearchMetaheuristic.SIMULATED_ANNEALING,
        "time_limit_seconds": 60
    }

    def __init__(self, fn):
        self.load(fn)
        self.retrace()
        # self.epidata()

    def load(self, fn):
        self.img = cv.imread(fn)

    def retrace(self):
        self.gray = cv.cvtColor(self.img, cv.COLOR_BGR2GRAY)
        self.edges, self.contours, self.hierarchy = contour(
            self.gray, self.canny_args, self.contour_args
        )
        self.trace = trace(self.contours)

    def epidata(self):
        self.sorted_trace = sort_trace(self.trace, **self.tsp_args)
        self.coeffs, self.sorted_k = epidata(self.sorted_trace)

    def epicycle(self, N=None):
        if N is None:
            N = len(self.sorted_k) + 1  # default to get everything
        c = zeros_like(self.coeffs)
        idxs = self.sorted_k[:N]
        c[idxs] = self.coeffs[idxs]
        t2 = ifft(c)
        return c_[real(t2), imag(t2)].T, c


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np

    try:
        type(ie) == ImageEpicycle
        print("using cached data")
    except Exception:
        print("loading data")
        ie = ImageEpicycle("../assets/test.jpg")
        print("generating epicycle")
        ie.epidata()
    try:
        fig.clf()
    except Exception:
        fig = plt.figure()

    print("plotting...")

    # , fig.add_subplot(133))
    ax = (fig.add_subplot(121), fig.add_subplot(122))
    ax[0].sharey(ax[1])
    ax[0].sharex(ax[1])

    ax[0].set_title("traces")
    ax[0].plot(*ie.trace, ls="dotted", alpha=0.5, label="OpenCV Trace")
    ax[0].plot(*ie.sorted_trace, label="TSP Trace")
    ax[0].legend()

    ax[1].set_title("epicycle")

    for a in ax:
        a.set_aspect("equal")

    fig.subplots_adjust(left=0.25, bottom=0.25)
    axamp = fig.add_axes((0.1, 0.25, 0.0225, 0.63))
    amp_slider = Slider(
        ax=axamp,
        label="Amplitude",
        valmin=1,
        valmax=len(ie.coeffs) // 30,
        valinit=1,
        orientation="vertical",
        valstep=1
    )

    line, = ax[1].plot(0, 0)

    def update(val):
        line.set_data(*ie.epicycle(amp_slider.val)
                      [0] + ie.trace.mean(1)[:, newaxis])
        fig.canvas.draw_idle()
    amp_slider.on_changed(update)

    plt.show()
