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

    def __init__(self, fn=None):
        if fn is not None:
            self.load(fn)
            self.retrace()
        # self.epidata()

    def load(self, fn):
        self.img = cv.cvtColor(
            cv.imread(fn, cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)

    def retrace(self):
        self.gray = cv.cvtColor(self.img, cv.COLOR_RGB2GRAY)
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

    def animdata(self, nterms, frames, img_align=False):
        "Generate line data of M-term epicycle animation for frames frames"
        trc, W, k = self.epicycle(N=nterms)
        N = len(W)
        ns = linspace(0, N, frames).astype(int)

        # TODO: would combining the line and circle into one position series
        # make animation faster?
        # line data - idft
        arr = []
        for i in range(frames):
            w = 2 * pi / N * ns[i]
            arr.append(cumsum(
                [0] + [W[i] * (cos(i * w) - 1j * sin(i * w)) for i in k]
            ))
        arr2 = c_[arr] / N
        line_pts = dstack((real(arr2), imag(arr2))).transpose(0, 2, 1)

        # circle data - represent dft terms as circles
        th = linspace(0, 2*pi)  # TODO: shrink the points per circle?
        r = stack([abs(W[ki]) / N for ki in k])[:, newaxis, newaxis]
        c = stack((cos(th), sin(th))) * r
        c2 = repeat(c[newaxis], frames, axis=0).transpose(0, 2, 1, 3)
        circ_pts = line_pts[..., :-1, newaxis] + c2

        # align it
        # TODO: include as part of anim data
        ofs = self.sorted_trace.mean(1)
        trace = trc + ofs[:, newaxis]
        trace = flip(trace, 1)  # for some reason we are tracing out backwards

        line_pts += ofs[newaxis, :, newaxis]
        circ_pts += ofs[newaxis, :, newaxis, newaxis]
        if img_align:
            line_pts[:, 1] *= -1
            circ_pts[:, 1] *= -1
            trace[1] *= -1

        return line_pts, circ_pts, trace

    def animfun(self, ax, N, frames, img_align=False, include_trace=False,
                circkwargs={}, tracekwargs={}, linekwargs={}, ptrkwargs={}):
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

            TODO: return data as one line?
        """
        line_pts, circ_pts, trace = self.animdata(
            N, frames, img_align=img_align)

        # plot initial data
        # TODO: implement include_trace
        # TODO: how to scale axes so that all parts of the animation are clear?
        line = ax.plot(*line_pts[0][0], **linekwargs)[0]
        circs = []
        for j in range(N):
            circs.append(ax.plot(*circ_pts[0, :, j], **circkwargs)[0])
        traceline = ax.plot(*trace, **tracekwargs)[0]
        ptr = ax.plot(*line_pts[0, :, -1], **ptrkwargs)[0]

        # TODO: implement Ns[frame] using an explicit equation
        Ns = linspace(0, trace.shape[1], frames).astype(int)

        def update(frame):
            line.set_data(*line_pts[frame])
            for (i, c) in enumerate(circs):
                c.set_data(*circ_pts[frame, :, i])
            traceline.set_data(*trace[:, :Ns[frame]])
            ptr.set_data(*line_pts[frame, :, newaxis, -1])

        return update


if __name__ == "__main__":
    from tkinter.filedialog import askopenfilename, asksaveasfilename

    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.backend_bases import key_press_handler
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.widgets import Button, RadioButtons, Slider

    """
    Global Variables

    image epicycle object
    axes for plotting 
    data in those axes
    """

    class MyInterface:
        """
            Convenience class to avoid routing a bunch of global variables
            TODO: tidyup placement
            TODO: gray out buttons and sliders when not available
            TODO: tsp allowed runtime args 
            TODO: warning/error pop ups
            TODO: start/stop animation
            TODO: handle fps/frame count
            TODO: reset epicycle display if a new image is loaded
        """
        frames = 100  # TODO: frames slider
        interval = 30  # TODO: control interval with FPS slider

        def __init__(self):
            self.fig = plt.figure()
            self.fig.set_figwidth(10)
            self.ie = ImageEpicycle()
            self._arrange_axes()
            self._setup_widgets()
            self._preplot()
            self.ani = animation.FuncAnimation(
                fig=self.fig, frames=self.frames, interval=self.interval,
                func=self._animfun
            )
            self.ani.pause()
            plt.show()  # TODO: is this the way?

        def _arrange_axes(self):

            # plots
            self.ax_img = self.fig.add_subplot(131)
            self.ax_trace = self.fig.add_subplot(132)
            self.ax_anim = self.fig.add_subplot(133)
            for (i, ax) in enumerate(self.fig.axes):
                # ax.axis("off")
                ax.set_aspect("equal")
                if i > 0:
                    ax.sharex(self.ax_img)
                    ax.sharey(self.ax_img)

            # widgets
            y = 0.8
            self.ax_btn_load = self.fig.add_axes((0.15, y, 0.16, 0.04))
            self.ax_btn_tsp = self.fig.add_axes((0.5-0.08, y, 0.16, 0.04))
            self.ax_btn_save = self.fig.add_axes((0.7, y, 0.16, 0.04))

            self.ax_contour_radio = self.fig.add_axes((0.02, 0.025, 0.3, 0.2))
            self.ax_lsmh_radio = self.fig.add_axes((0.34, 0.025, 0.3, 0.2))

            self.ax_thresh1 = self.fig.add_axes((0.7, 0.15, 0.2, 0.0225))
            self.ax_thresh2 = self.fig.add_axes((0.7, 0.05, 0.2, 0.0225))
            # self.ax_decimation = self.fig.add_axes((0.12, 0.3, 0.0225, 0.6))
            self.ax_terms = self.fig.add_axes((0.92, 0.3, 0.0225, 0.4))

        def _setup_widgets(self):

            # action buttons
            self.btn_load = Button(self.ax_btn_load, "Load Image")
            self.btn_load.on_clicked(self._load_image)

            self.btn_save = Button(self.ax_btn_save, "Save")
            self.btn_save.on_clicked(self._save_animation)

            self.btn_tsp = Button(self.ax_btn_tsp, "Render")
            self.btn_tsp.on_clicked(self._solve_tsp)

            # contour configuration
            tkwargs = dict(valmin=0, valmax=255,
                           orientation="horizontal", valstep=1)
            self.t1slider = Slider(
                ax=self.ax_thresh1, **tkwargs, label="t1", valinit=self.ie.canny_args[0])
            self.t2slider = Slider(
                ax=self.ax_thresh2, **tkwargs, label="t2", valinit=self.ie.canny_args[1])
            self.t1slider.on_changed(self._update_canny_args)
            self.t2slider.on_changed(self._update_canny_args)

            self.contour_radio = RadioButtons(self.ax_contour_radio, (
                "CHAIN_APPROX_NONE", "CHAIN_APPROX_SIMPLE",
                "CHAIN_APPROX_TC89_L1", "CHAIN_APPROX_TC89_KCOS"
            ))
            self.contour_radio.on_clicked(self._update_contour_args)

            # TSP configuration
            # self.slider_decimation = Slider(
            #     ax=self.ax_decimation, valinit=1, valmin=1, valmax=100, valstep=1,
            #     label="decimation"
            # )  # TODO: update values dynamically
            # self.slider_decimation.on_changed(self._update_decimation)

            self.lsmh_radio = RadioButtons(self.ax_lsmh_radio, (
                "AUTOMATIC", "GREEDY_DESCENT", "GUIDED_LOCAL_SEARCH",
                "SIMULATED_ANNEALING", "TABU_SEARCH", "GENERIC_TABU_SEARCH"
            ))
            self.lsmh_radio.on_clicked(self._update_lsmh)

            # Epicycle configuration
            self.slider_terms = Slider(
                ax=self.ax_terms, valinit=1, valmin=1, valmax=100, valstep=1,
                label="terms", orientation="vertical"
            )  # TODO: update values dynamically
            self.slider_terms.on_changed(self._replot_epicycle)

        def _preplot(self):
            ed = ([], [])
            self.line_trace, = self.ax_trace.plot(*ed, ",", color="tab:blue")
            self.line_tsp, = self.ax_trace.plot(*ed, ".", color="tab:orange")
            # TODO: how to plot all the circles?
            self.line_epicycle, = self.ax_anim.plot(*ed, "k", ls="dotted")
            self.anim_arm, = self.ax_anim.plot(*ed, "r")
            self.anim_trace, = self.ax_anim.plot(*ed, c="tab:blue")

        def _update_canny_args(self, val):
            self.ie.canny_args = (self.t1slider.val, self.t2slider.val)
            self._replot_traces()

        def _update_contour_args(self, val):
            self.ie.contour_args = (self.ie.contour_args[0], getattr(cv, val))
            self._replot_traces()

        def _replot_traces(self):
            if hasattr(self.ie, "img"):
                self.ie.retrace()
                self.line_trace.set_data(self.ie.trace[0], -self.ie.trace[1])
                self.ax_trace.set_title(f"N={self.ie.trace.shape[1]}")
                self.ani.pause()
                self.fig.canvas.draw()

        def _replot_epicycle(self, val=None):
            if not hasattr(self.ie, "trace"):
                return
            # TODO: functionalize and share with ImageEpicycle
            N = int(self.slider_terms.val)
            self.line_pts, self.circ_pts, self.trace = self.ie.animdata(
                N, self.frames, img_align=True)
            self.line_epicycle.set_data(*self.trace)
            self.fig.canvas.draw()

        def _animfun(self, frame):
            if not hasattr(self, "line_pts"):
                self.anim_arm.set_data([], [])
                self.anim_trace.set_data([], [])
                return
            self.anim_arm.set_data(*self.line_pts[frame])
            n = linspace(  # TODO: use explicit equation for better performance
                0, self.trace.shape[1], self.frames
            ).astype(int)[frame]
            self.anim_trace.set_data(*self.trace[:, :n])

        def _update_decimation(self, val):
            pass  # TODO

        def _update_lsmh(self, val):
            self.ie.tsp_args["local_search_metaheuristic"] = getattr(
                routing_enums_pb2.LocalSearchMetaheuristic, val
            )

        def _load_image(self, val):
            fn = askopenfilename()  # TODO: restrict extension types
            if type(fn) is str:
                self.ie.load(fn)  # TODO: handle image loading errors
                self.ani.pause()
                # TODO: is this enough to refresh?
                self.ax_img.imshow(self.ie.img)
                self._replot_traces()

        def _solve_tsp(self, val):
            # TODO: loading/waiting popup
            # TODO: reject trace with too many points
            # TODO: handle TSP failure
            self.ie.epidata()
            self.slider_terms.valmax = self.ie.sorted_trace.shape[1]
            self.ax_terms.set_ylim(
                self.slider_terms.valmin, self.slider_terms.valmax
            )
            self._replot_epicycle()
            self.ani.resume()

        def _save_animation(self, val):
            fn = asksaveasfilename()  # TODO: restrict extension types
            anikwargs = dict(dpi=150, writer=PillowWriter(fps=25))
            # TODO: fps slider
            # TODO: sync animation with fps
            fn = tk.filedialog.asksaveasfilename()
            self.ani.save(out, **anikwargs)  # TODO

    MyInterface()
