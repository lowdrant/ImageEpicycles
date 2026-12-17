import cv2 as cv
from numpy import c_, concatenate, imag, newaxis, real, zeros_like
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
    t2ax = fig.add_axes((0.06, 0.3, 0.0225, 0.6))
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
    radio4 = RadioButtons(
        radio4ax, (
            "AUTOMATIC", "GREEDY_DESCENT", "GUIDED_LOCAL_SEARCH",
            "SIMULATED_ANNEALING", "TABU_SEARCH", "GENERIC_TABU_SEARCH"
        )
    )
    tspax = fig.add_axes((0.63, 0.25, 0.15, 0.04))
    tspbutton = Button(tspax, 'Solve TSP', hovercolor='0.975')

    def update_lsmh(val):
        ie.tsp_args["local_search_metaheuristic"] = getattr(
            routing_enums_pb2.LocalSearchMetaheuristic, val
        )

    def run_tsp(event):
        ie.epidata()
        outline.set_data(ie.sorted_trace[0], -ie.sorted_trace[1])
        fig.canvas.draw()
    radio4.on_clicked(update_lsmh)
    tspbutton.on_clicked(run_tsp)

    # Initial plotting
    ax[0].imshow(ie.img)
    traceline, = ax[1].plot(0, 0, ".")
    outline, = ax[1].plot(0, 0, ",-")
    update_contour()

    plt.show()
