"""
Implement and demo the two-opt swap heuristic for the traveling salesman
problem: https://en.wikipedia.org/wiki/2-opt. This version is specialized for
the case of finding the shortest hamiltonian cycle through a set of points in
the plane.
"""
from numpy import finfo, ravel
from scipy.spatial.distance import pdist, squareform

__all__ = ["tsp2opt"]


def tsp2opt(pts, eps=finfo(float).resolution):
    """
        Run two-opt swap heuristic on Nx2 points.
        https://stackoverflow.com/a/53977320
    """
    
    cm = squareform(pdist(pts))
    cm /= max(abs(ravel(cm)))  # normalizing distance speeds things up
    route = list(range(pts.shape[0])) 
    route += [0]  # end where we started
    N = len(route)
    
    go = True
    while go:
        go = False
        for i in range(0, N - 2):
            n1 = route[i]
            n2 = route[i + 1]
            for j in range(i + 1, N - 1):
                n3 = route[j]
                n4 = route[j + 1]
                change = cm[n1, n3] + cm[n2, n4] - cm[n1, n2] - cm[n3, n4]
                if change < -eps:
                    route[i + 1:j + 1] = route[j:i:-1]
                    go = True
        
    return route



if __name__ == "__main__":
    from argparse import ArgumentParser
    from time import time

    import matplotlib.pyplot as plt
    from numpy import c_, cos, linspace, pi, sin, vstack
    from numpy.random import default_rng

    parser = ArgumentParser("Demo 2opt swap on a grouping of contours")
    parser.add_argument("--N", default=10, type=int, 
    help="Number of points per countour (total: 2N)")
    args = parser.parse_args()

    # Generate dataset
    # - sample a four leaf clover and a spiral, then shuffle their points
    N = args.N
    th = linspace(0, 2 * pi, N)
    r1 = th
    r2 = cos(2 * th)
    x1 = r1 * cos(th)
    y1 = r1 * sin(th)
    x2 = r2 * cos(th)
    y2 = r2 * sin(th)
    pts = vstack((c_[x1, y1], c_[x2, y2]))
    rng = default_rng(10)
    rng.shuffle(pts)
    print("Generated dataset")

    # Run two-opt swap
    t0 = time()
    route = tsp2opt(pts)
    t1 = time()
    print(f"Ran two-opt swap in {t1-t0:.2f} seconds for {N} points")
    pts2 = pts[route]

    # Plot
    fig = plt.figure(1)
    fig.clf()
    plt.plot(*pts.T, ".-", lw=0.3)
    plt.plot(*pts2.T, ".-")
    plt.gca().set_aspect("equal")
    plt.show()
