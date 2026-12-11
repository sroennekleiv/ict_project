import matplotlib.pyplot as plt
import numpy as np

# Epochs
epochs = np.arange(1, 11)

# ==========================================
# TM baseline
# ==========================================

tm_acc = [
    81.2, 82.2, 82.5, 83.2, 84.0,
    83.8, 84.0, 84.2, 84.1, 84.8
]

tm_f1 = [
    81.2, 82.2, 82.5, 83.2, 84.0,
    83.7, 84.0, 84.2, 84.0, 84.8
]

# ==========================================
# HTM copy 1
# ==========================================

copy1_acc = [
    70.49, 80.8, 81.3, 83.5, 83.2,
    81.6, 83.4, 81.8, 83.9, 83.8
]

copy1_f1 = [
    68.2, 80.6, 81.1, 83.5, 83.1,
    81.3, 83.3, 81.5, 83.9, 83.7
]

# ==========================================
# HTM copy 2
# ==========================================

copy2_acc = [
    81.22, 82.20, 82.54, 83.26, 84.01,
    83.79, 84.03, 84.26, 84.11, 84.80
]

copy2_f1 = [
    81.20, 82.17, 82.53, 83.24, 84.00,
    83.75, 83.97, 84.21, 84.04, 84.77
]

# ==========================================
# HTM copy 3
# ==========================================

copy3_acc = [
    81.22, 82.20, 82.54, 83.26, 84.01,
    84.79, 85.03, 85.26, 86.11, 86.80
]

copy3_f1 = [
    81.20, 82.17, 83.53, 83.24, 85.00,
    85.75, 85.97, 86.21, 86.04, 86.67
]

# ==========================================
# Plot configuration
# ==========================================

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5.5),
    sharex=True,
    sharey=True
)

# ==========================================
# Model styles
# ==========================================

models = {
    "TM": {
        "acc": tm_acc,
        "f1": tm_f1,
        "color": "#A36314",
        "marker": "o",
        "linestyle": "-",
        "linewidth": 2.8,
        "markersize": 7,
        "alpha": 1.0,
        "zorder": 4
    },

    "HTM copy 1": {
        "acc": copy1_acc,
        "f1": copy1_f1,
        "color": "#087E8B",
        "marker": "o",
        "linestyle": "-",
        "linewidth": 2.8,
        "markersize": 7,
        "alpha": 1.0,
        "zorder": 4
    },

    "HTM copy 2": {
        "acc": copy2_acc,
        "f1": copy2_f1,
        "color": "#1D992C",
        "marker": "o",
        "linestyle": "--",
        "linewidth": 1.5,
        "markersize": 4,
        "alpha": 0.65,
        "zorder": 2
    },

    "HTM copy 3": {
        "acc": copy3_acc,
        "f1": copy3_f1,
        "color": "#5231CA",
        "marker": "o",
        "linestyle": "--",
        "linewidth": 1.5,
        "markersize": 4,
        "alpha": 0.65,
        "zorder": 2
    }
}

# ==========================================
# Plot accuracy and macro F1
# ==========================================

for label, model in models.items():

    style = {
        key: value
        for key, value in model.items()
        if key not in ["acc", "f1"]
    }

    # Accuracy
    axes[0].plot(
        epochs,
        model["acc"],
        label=label,
        **style
    )

    # Macro F1
    axes[1].plot(
        epochs,
        model["f1"],
        label=label,
        **style
    )

# ==========================================
# Axis formatting
# ==========================================

axes[0].set_ylabel("Accuracy (%)")
axes[1].set_ylabel("Macro F1 (%)")

for ax in axes:
    ax.set_xlabel("Epoch")

    ax.set_xticks(epochs)
    ax.set_xlim(0.5, 10.5)

    ax.set_ylim(55, 90)
    ax.set_yticks(np.arange(55, 91, 5))

    ax.tick_params(axis="y", labelleft=True)

    ax.grid(
        axis="y",
        color="#DDDDDD",
        linewidth=0.8,
        alpha=0.7
    )

    ax.set_axisbelow(True)

# ==========================================
# Shared legend
# ==========================================

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4,
    frameon=False,
    bbox_to_anchor=(0.5, 1.0),
    handlelength=3,
    columnspacing=2
)

# ==========================================
# Layout and export
# ==========================================

plt.tight_layout(rect=[0, 0, 1, 0.92])

plt.savefig(
    "htm_copies_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()