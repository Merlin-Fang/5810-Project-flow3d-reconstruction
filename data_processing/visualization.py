"""Shared-axis point-cloud inspection and spacing summaries."""

import numpy as np


def spacing_summary(points):
    """Distance to each point's nearest other point; uses a KD-tree, not an N x N matrix."""
    from scipy.spatial import cKDTree
    points = np.asarray(points)
    if len(points) < 2:
        raise ValueError("spacing_summary needs at least two points")
    distance = cKDTree(points).query(points, k=2)[0][:, 1]
    return {"count": len(points), "min_xyz": points.min(axis=0).tolist(),
            "max_xyz": points.max(axis=0).tolist(),
            "spacing_p10": float(np.quantile(distance, .1)),
            "spacing_median": float(np.median(distance)),
            "spacing_p90": float(np.quantile(distance, .9))}


def plot_clouds(clouds, *, views=((25, 45), (15, 135)), point_size=1, title=None,
                vertical_axis="y"):
    """Shared limits and views; ShapeNet's canonical Y axis is vertical by default."""
    import matplotlib.pyplot as plt
    clouds = {name: np.asarray(points) for name, points in clouds.items()}
    if not clouds or not views:
        raise ValueError("provide clouds and at least one camera view")
    extent = max(.05, max(float(np.abs(x).max()) for x in clouds.values()) * 1.05)
    fig, axes = plt.subplots(len(views), len(clouds), figsize=(4 * len(clouds), 4 * len(views)),
                             subplot_kw={"projection": "3d"}, squeeze=False)
    for row, (elevation, azimuth) in enumerate(views):
        for col, (name, points) in enumerate(clouds.items()):
            ax = axes[row, col]
            ax.scatter(*points.T, s=point_size, alpha=.7, depthshade=False)
            ax.set(xlim=(-extent, extent), ylim=(-extent, extent), zlim=(-extent, extent),
                   xlabel="x", ylabel="y", zlabel="z", title=f"{name} ({len(points):,} points)")
            ax.set_title(ax.get_title(), fontsize=10)
            ax.set_box_aspect((1, 1, 1))
            ticks = np.linspace(-extent, extent, 5)
            ax.set(xticks=ticks, yticks=ticks, zticks=ticks)
            ax.tick_params(labelsize=8)
            ax.view_init(elev=elevation, azim=azimuth, vertical_axis=vertical_axis)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    # 3D tick labels extend beyond their axes; leave room between camera rows.
    top = .82 if title and len(views) == 1 else .90 if title else .93
    fig.subplots_adjust(left=.03, right=.94, bottom=.10, top=top, hspace=.35, wspace=.12)
    return fig
