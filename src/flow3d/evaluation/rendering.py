"""Save input / generated output / desired target as one local PNG."""

from pathlib import Path
import numpy as np


def save_cascade(example, source, refined, destination, *, step, chamfer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data_processing.visualization import plot_clouds

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure = plot_clouds(
        {"Input (official partial)": example.observation,
         "Stage one": source, "Refined": refined, "Desired": example.target},
        views=((25, 45),), point_size=.7,
        title=f"{example.object_id} | view {example.view:02d} | step {step:,} | refined CD {chamfer:.6f}")
    try:
        figure.savefig(destination, dpi=160)
    finally:
        plt.close(figure)
    return destination


def save_triptych(example, prediction, destination, *, step, chamfer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data_processing.visualization import plot_clouds

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure = plot_clouds(
        {"Input (official partial)": example.observation,
         "Output (FM generated)": prediction,
         "Desired (official complete)": example.target},
        views=((25, 45),), point_size=.7,
        title=f"{example.object_id} | view {example.view:02d} | step {step:,} | CD {chamfer:.6f}")
    # An early, diffuse prediction must not shrink the reference car to a dot.
    # Keep input/target axes identical and draw every prediction on full axes.
    native_extent = max(.05, float(np.abs(example.observation).max()) * 1.05,
                        float(np.abs(example.target).max()) * 1.05)
    output_extent = max(native_extent, float(np.abs(prediction).max()) * 1.05)
    for index, extent in ((0, native_extent), (1, output_extent), (2, native_extent)):
        axis = figure.axes[index]
        ticks = np.linspace(-extent, extent, 5)
        axis.set(xlim=(-extent, extent), ylim=(-extent, extent), zlim=(-extent, extent),
                 xticks=ticks, yticks=ticks, zticks=ticks)
    if output_extent > native_extent * 1.001:
        figure.axes[1].set_title(
            f"Output (FM generated) ({len(prediction):,} points)\n"
            f"Wider axes: {output_extent / native_extent:.1f}× input/target range", fontsize=10)
    try:
        figure.savefig(destination, dpi=160)
    finally:
        plt.close(figure)
    return destination
