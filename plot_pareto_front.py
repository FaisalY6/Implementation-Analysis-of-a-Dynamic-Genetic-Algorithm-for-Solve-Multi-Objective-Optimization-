import os
import sys
import numpy as np
import matplotlib
if len(sys.argv) > 2:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def non_dominated(p):
    keep = [not any((q <= x).all() and (q < x).any() for q in p) for x in p]
    return p[keep]


def plot_front(points, labels=None, out=None):
    points = np.asarray(points, dtype=float)
    m = points.shape[1]
    if m not in (2, 3):
        raise ValueError("Only 2 or 3 objectives can be plotted directly.")
    labels = labels or [f"f{i + 1}" for i in range(m)]
    front = non_dominated(points)
    front = front[np.argsort(front[:, 0])]
    is_front = np.array([any((r == f).all() for f in front) for r in points])
    dominated = points[~is_front]

    if m == 2:
        fig, ax = plt.subplots(figsize=(7, 5))
        if len(dominated):
            ax.scatter(*dominated.T, color="lightgray", label="dominated")
        ax.plot(*front.T, "-o", color="#1f6f8b", mfc="#c0392b", mec="#c0392b",
                label="Pareto front")
        ax.set_xlabel(labels[0]); ax.set_ylabel(labels[1])
        ax.grid(alpha=.3)
    else:
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(projection="3d")
        if len(dominated):
            ax.scatter(*dominated.T, color="lightgray", label="dominated")
        ax.scatter(*front.T, color="#c0392b", s=40, label="Pareto front")
        ax.set_xlabel(labels[0]); ax.set_ylabel(labels[1]); ax.set_zlabel(labels[2])
    ax.set_title(f"Pareto front ({len(front)} of {len(points)} points)")
    ax.legend()
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
        print("saved", out)
    else:
        plt.show()


DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pareto_eps_objectives.csv")
OUTPUT_PNG = None

if __name__ == "__main__":
    data_file = sys.argv[1] if len(sys.argv) > 1 else DATA_FILE
    out = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_PNG
    data = np.loadtxt(data_file, delimiter=",", ndmin=2)
    plot_front(data, out=out)
