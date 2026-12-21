"""
    Exports ImageEpicycle, a class for computing epicycles that follow image
    contours in an aesthetically pleasing way. 

    Provides a GUI for tuning metaparameters when run as a script.
"""
import cv2 as cv
from numpy import (c_, concatenate, cos, cumsum, dstack, flip, imag, linspace,
                   newaxis, pi, real, repeat, sin, stack, zeros_like)
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from scipy.fft import fft, fftfreq, fftshift, ifft
from scipy.spatial.distance import pdist, squareform

__all__ = ["ImageEpicycle"]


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
    decimation = 1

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
        tr = self.trace[:, ::self.decimation]
        self.sorted_trace = sort_trace(tr, **self.tsp_args)
        self.coeffs, self.sorted_k = epidata(self.sorted_trace)

    def epicycle(self, N=None):
        if N is None:
            N = len(self.sorted_k) + 1  # default to get everything
        c = zeros_like(self.coeffs)  # preserve array size
        idxs = self.sorted_k[:N]
        c[idxs] = self.coeffs[idxs]
        t2 = ifft(c)  # TODO: re-center line up with self.trace?
        return c_[real(t2), imag(t2)].T, c, idxs

    def animdata(self, M, frames):
        "Generate line data of M-term epicycle animation for frames frames"
        _, W, k = self.epicycle(N=M)
        N = len(W)
        ns = linspace(0, N, frames).astype(int)

        # line data
        arr = []
        for i in range(frames):
            w = 2 * pi / N * ns[i]
            arr.append(cumsum(
                [0] + [W[i] * (cos(i * w) - 1j * sin(i * w)) for i in k]
            ))
        arr2 = c_[arr] / N
        line_pts = dstack((real(arr2), imag(arr2))).transpose(0, 2, 1)

        # circle data
        # TODO: align circ arr moreso with how it would be plotted
        th = linspace(0, 2*pi)
        r = stack([abs(W[ki]) / N for ki in k])[:, newaxis, newaxis]
        c = stack((cos(th), sin(th))) * r
        c2 = repeat(c[newaxis], 100, axis=0).transpose(0, 2, 1, 3)
        circ_pts = line_pts[..., :-1, newaxis] + c2

        return line_pts, circ_pts

    def animfun(self, ax, N, frames, img_align=False, include_trace=False):
        """
            Return the animating function for matplotlib animations, e.g.,
            `ani = matplotlib.animation.FuncAnimation(func=ie.animfun(...), ...)`.

            `img_align` aligns the animation with the image for demonstration


            TODO: desired interface flags:
                1. center over trace
                2. align with image (flip y axis)
                3. have follow-along revealed trace
                4. (?) plot solid, non-animated trace over the circles?
                5. line colors and kwargs?
        """

        ofs = self.sorted_trace.mean(1)[newaxis, :, newaxis]  # center w/trace
        trace = self.epicycle(N=N)[0] + ofs.flatten()[:, newaxis]
        scalar = c_[1]
        if img_align:
            scalar = c_[1, -1][..., newaxis]  # match image axes
            trace = flip(trace, 1)  # TODO: does this work when unaligned?
            trace[1] *= -1

        line_pts, circ_pts = self.animdata(N, frames)
        line_pts += ofs
        line_pts *= scalar
        circ_pts += ofs[..., newaxis]
        circ_pts *= scalar[..., newaxis]

        # plot initial data
        # TODO: how to scale axes so that all parts of the animation are clear?
        line = ax.plot(*line_pts[0][0], color="red")[0]
        circs = []
        for j in range(N):
            circs.append(ax.plot(*circ_pts[0, :, j], color="red")[0])
        traceline = ax.plot(*trace, c="tab:blue")[0]  # plot trace over circles
        ptr = ax.plot(*line_pts[0, :, -1], "ks")[0]

        Ns = linspace(0, trace.shape[1], frames).astype(int)

        def update(frame):
            line.set_data(*line_pts[frame])
            for (i, c) in enumerate(circs):
                c.set_data(*circ_pts[frame, :, i])
            n = Ns[frame]
            traceline.set_data(*trace[:, :n])
            ptr.set_data(*line_pts[frame, :, newaxis, -1])

        return update


if __name__ == "__main__":
    from argparse import ArgumentParser

    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, RadioButtons, Slider

    parser = ArgumentParser()
    parser.add_argument("fn", type=str)
    args = parser.parse_args()

    # TODO: require that file exist
    ie = ImageEpicycle(args.fn)

    plt.figure(1).clf()
    fig, ax = plt.subplots(ncols=2, num=1, sharex="all", sharey="all")
    for a in ax.flatten():
        a.axis("off")
        a.set_aspect("equal")
    fig.subplots_adjust(left=0.1, bottom=0.3)

    # Contour settings
    t1ax = fig.add_axes((0.02, 0.3, 0.0225, 0.6))
    t2ax = fig.add_axes((0.07, 0.3, 0.0225, 0.6))
    tkwargs = dict(valmin=0, valmax=255, orientation="vertical", valstep=1)
    t1slider = Slider(ax=t1ax, valinit=ie.canny_args[0], **tkwargs, label="t1")
    t2slider = Slider(ax=t2ax, valinit=ie.canny_args[1], **tkwargs, label="t2")

    radioax = fig.add_axes((0.02, 0.025, 0.45, 0.2))
    radio3 = RadioButtons(
        radioax, (
            "CHAIN_APPROX_NONE", "CHAIN_APPROX_SIMPLE",
            "CHAIN_APPROX_TC89_L1", "CHAIN_APPROX_TC89_KCOS"
        )
    )

    def update_contour():
        print(ie.canny_args, ie.contour_args)
        ie.retrace()
        traceline.set_data(ie.trace[0], -ie.trace[1])
        ax[1].set_title(
            f"N0={ie.trace.shape[1]}\nN={ie.trace[:, ::ie.decimation].shape[1]}"
        )
        tr2 = ie.trace[:, ::ie.decimation]
        trace2line.set_data(tr2[0], -tr2[1])
        fig.canvas.draw()

    def update_canny_args(val):
        ie.canny_args = (t1slider.val, t2slider.val)
        update_contour()

    def update_contour_args(val):
        ie.contour_args = (ie.contour_args[0], getattr(cv, val))
        ie.retrace()
        update_contour()

    radio3.on_clicked(update_contour_args)
    t1slider.on_changed(update_canny_args)
    t2slider.on_changed(update_canny_args)

    # TSP settings
    radio4ax = fig.add_axes((0.5, 0.025, 0.45, 0.2))
    tspax = fig.add_axes((0.63, 0.25, 0.15, 0.04))
    Nax = fig.add_axes((0.6, 0.3, 0.2, 0.05))
    Max = fig.add_axes((0.6, 0.35, 0.2, 0.05))
    radio4 = RadioButtons(
        radio4ax, (
            "AUTOMATIC", "GREEDY_DESCENT", "GUIDED_LOCAL_SEARCH",
            "SIMULATED_ANNEALING", "TABU_SEARCH", "GENERIC_TABU_SEARCH"
        )
    )
    tspbutton = Button(tspax, 'Solve TSP', hovercolor='0.975')
    Nslider = Slider(
        ax=Nax, valinit=1, valmin=1, valmax=100, valstep=1, label="N"
    )
    Mslider = Slider(
        ax=Max, valinit=1, valmin=1, valmax=100, valstep=1, label="M"
    )

    def update_decimation(val):
        ie.decimation = Nslider.val
        update_contour()
    Nslider.on_changed(update_decimation)

    def update_epicycle(val):
        if hasattr(ie, "sorted_trace"):
            ec = ie.epicycle(Mslider.val)[0] + ie.trace.mean(1)[:, newaxis]
            epiline.set_data(ec[0], -ec[1])
            fig.canvas.draw()
    Mslider.on_changed(update_epicycle)

    def update_lsmh(val):
        ie.tsp_args["local_search_metaheuristic"] = getattr(
            routing_enums_pb2.LocalSearchMetaheuristic, val
        )

    def run_tsp(event):
        print(ie.tsp_args)
        ie.epidata()
        outline.set_data(ie.sorted_trace[0], -ie.sorted_trace[1])
        # https://stackoverflow.com/questions/13493340/matplotlib-updating-slider-widget-range
        Mslider.valmax = ie.sorted_trace.shape[1]
        Mslider.ax.set_xlim(Mslider.valmin, Mslider.valmax)
        update_epicycle(None)
        fig.canvas.draw()

    radio4.on_clicked(update_lsmh)
    tspbutton.on_clicked(run_tsp)

    # Initial plotting
    ax[0].imshow(ie.img)  # TODO: handle different color orderings (jpg v png)
    traceline, = ax[1].plot(0, 0, ",", c="tab:blue")
    trace2line, = ax[1].plot(0, 0, ".", c="tab:orange")
    outline, = ax[1].plot(0, 0, c="tab:orange")
    epiline, = ax[1].plot(0, 0, c="tab:green", lw=3)
    update_contour()

    plt.show()
