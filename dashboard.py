from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.metrics import confusion_matrix

OUTPUT = Path(__file__).parent / "results" / "dashboard.png"
INK = "#0A3323"
PAPER = "#FAF9F1"
MUTED = "#45645B"


def plot_results(results, scores):
    actual = results["actual_anomaly"]
    predicted = (results["prediction"] == -1).astype(int)
    counts = confusion_matrix(actual, predicted, labels=[0, 1])

    fig = plt.figure(figsize=(12, 6.6), facecolor=PAPER)
    fig.add_artist(Rectangle((0, 0.81), 1, 0.19, transform=fig.transFigure,
                             color=INK, zorder=-1))
    fig.text(0.055, 0.9, "Anomaly Hunter", size=26, weight="bold",
             family="serif", color="#F5F1D8")
    fig.text(0.055, 0.85, "Temperature analysis   /   Synthetic test data",
             size=11, color="#D8E5C5")
    fig.text(0.95, 0.89, "ISOLATION FOREST", ha="right", color="#D8E5C5",
             weight="bold", size=11)

    precision, recall, f1 = scores
    metrics = [
        ("Test samples", len(results)),
        ("Flagged samples", predicted.sum()),
        ("Precision", f"{precision:.2%}"),
        ("Recall", f"{recall:.2%}"),
        ("F1 score", f"{f1:.2%}")
    ]
    for i, (label, value) in enumerate(metrics):
        x = 0.055 + i * 0.19
        fig.text(x, 0.748, label, size=11, color=MUTED)
        fig.text(x, 0.685, str(value), size=20, weight="bold",
                 color="#A11F52" if label == "F1 score" else INK)

    # Each group uses the same color in both charts.
    groups = [
        (0, 0, "Correct normal", "#20755C", "o"),
        (0, 1, "False alarm", "#CB660B", "^"),
        (1, 0, "Missed anomaly", "#7546AA", "X"),
        (1, 1, "Detected anomaly", "#BE284E", "D")
    ]

    ax = fig.add_axes([0.075, 0.225, 0.535, 0.335], facecolor=PAPER)
    matrix = fig.add_axes([0.745, 0.225, 0.21, 0.335], facecolor=PAPER)

    for row, col, label, color, marker in groups:
        points = results[(actual == row) & (predicted == col)]
        ax.scatter(points.index, points["temperature"], label=label,
                   color=color, marker=marker, s=17 if row == col == 0 else 52,
                   alpha=0.75 if row == col == 0 else 1, linewidths=0)

        matrix.add_patch(Rectangle((col, row), 1, 1, facecolor=color,
                                   alpha=0.14, edgecolor="none"))
        matrix.text(col + 0.5, row + 0.5, str(counts[row, col]),
                    ha="center", va="center", size=21, weight="bold", color=INK)

    ax.set_title("Temperature by sample", loc="left", pad=18, color=INK,
                 weight="bold", size=13)
    ax.set_xlabel("Sample ID", color=MUTED)
    ax.set_ylabel("Temperature (°C)", color=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9DFD6")
    ax.margins(y=0.1)

    matrix.set_title("Confusion matrix", pad=18, color=INK, weight="bold", size=13)
    matrix.set_xlim(0, 2)
    matrix.set_ylim(2, 0)
    matrix.axhline(1, color=PAPER, linewidth=4)
    matrix.axvline(1, color=PAPER, linewidth=4)
    matrix.set_xticks([0.5, 1.5], ["Normal", "Anomaly"])
    matrix.set_yticks([0.5, 1.5], ["Normal", "Anomaly"])
    matrix.set_xlabel("Predicted", color=MUTED)
    matrix.set_ylabel("Actual", color=MUTED)

    for chart in (ax, matrix):
        chart.tick_params(length=0, colors=MUTED, pad=6, labelsize=9)
        for spine in chart.spines.values():
            spine.set_visible(False)

    fig.legend(loc="lower center", ncol=4, frameon=False, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.035), columnspacing=3, handletextpad=0.3)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)
    print(f"\nDashboard saved to {OUTPUT}")
    plt.show()