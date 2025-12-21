# ==============================
# Helper functions
# ==============================
def running_average(x, window):
    return x.rolling(window, min_periods=1).mean().values

def block_stats(x, block_size):
    idx = np.arange(len(x)) // block_size
    blocks = x.groupby(idx).mean().values
    x_block = np.arange(len(blocks)) * block_size + block_size / 2
    mean = pd.Series(blocks).rolling(3, min_periods=1).mean().values
    std = pd.Series(blocks).rolling(3, min_periods=1).std().fillna(0).values
    return x_block, mean, std




"""
Unified plotting script for adaptive RAF control

PART I   : Training-side learning dynamics (RL diagnostics)
PART II  : RAF emergence (time series)
PART III : Thermodynamics
PART IV  : Information & irreversibility
PART V   : Phase-space structure (NESS manifolds)

Produces:
Figure 1 — Learning dynamics
Figure 2 — RAF emergence
Figure 3 — Thermodynamics
Figure 4 — Information & irreversibility
Figure 5 — Phase-space diagram
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager
from matplotlib.ticker import AutoMinorLocator


# ============================================================
# ROBUST CSV READER (handles metadata headers)
# ============================================================

def read_metrics_csv(path):
    """Read metrics CSV with leading '#' metadata lines."""
    with open(path) as f:
        header_line = next(
            i for i, l in enumerate(f) if not l.startswith("#")
        )
    return pd.read_csv(path, skiprows=header_line)


# ============================================================
# GLOBAL STYLE (journal-safe)
# ============================================================

preferred_fonts = [
    "Times New Roman", "Times", "TeX Gyre Termes",
    "Nimbus Roman", "DejaVu Serif"
]

available_fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT_TEXT = next((f for f in preferred_fonts if f in available_fonts),
                 "DejaVu Serif")

rcParams.update({
    "font.family": "serif",
    "font.serif": [FONT_TEXT],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,

    "font.size": 16,
    "axes.titlesize": 28,
    "axes.titleweight": "bold",
    "axes.labelsize": 28,
    "axes.labelweight": "bold",
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,

    "axes.linewidth": 1.4,
    "figure.dpi": 600,
    "savefig.dpi": 600,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "blue":   "#1f77b4",
    "orange": "#ff7f0e",
    "green":  "#2ca02c",
    "red":    "#d62728",
    "purple": "#9467bd",
    "brown":  "#8c564b",
}

ALPHA  = 0.30
LW     = 2.8
WINDOW = 50


# ============================================================
# HELPERS
# ============================================================

def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=6, width=1.3)
    ax.tick_params(which="minor", length=3, width=1.0)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.xaxis.labelpad = 8
    ax.yaxis.labelpad = 8


def rolling_mean_std(series, window):
    mean = series.rolling(window, min_periods=5).mean()
    std  = series.rolling(window, min_periods=5).std()
    return mean, std


def plot_panel(ax, x, y, title, color, ylabel=None):
    m, s = rolling_mean_std(y, WINDOW)
    ax.plot(x, m, lw=LW, color=color)
    ax.fill_between(x, m - s, m + s,
                    color=color, alpha=ALPHA, linewidth=0)
    ax.set_title(title)
    ax.set_xlabel("Episode")
    if ylabel:
        ax.set_ylabel(ylabel)
    style_axes(ax)



# ============================================================
# LOAD RAF + NESS METRICS
# ============================================================

df = read_metrics_csv("raf_ness_evaluation_metrics.csv")
episodes = np.arange(len(df))


# ============================================================
# PART II — RAF EMERGENCE
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True)

plot_panel(axes[0], episodes, df["net_flux_rate"],
           "(A) Net RAF flux rate", COLORS["red"], r"$J$")

plot_panel(axes[1], episodes, df["raf_symmetry_parameter"],
           "(B) RAF symmetry breaking", COLORS["purple"], r"$\varphi$")

plot_panel(axes[2], episodes, df["mean_X"],
           r"(C) Mean population $\langle X \rangle$",
           COLORS["brown"], r"$\langle X \rangle$")

plt.tight_layout()
plt.savefig("figure2_raf_emergence.png", bbox_inches="tight")
plt.close()


# ============================================================
# PART III — THERMODYNAMICS
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True)

plot_panel(axes[0], episodes, df["entropy_production_rate"],
           "(A) Entropy production rate",
           COLORS["blue"], r"$\dot{\Sigma}$")

plot_panel(axes[1], episodes, df["chemical_work_rate"],
           "(B) Chemical work rate",
           COLORS["orange"], r"$\dot{W}_{\mathrm{chem}}$")

plot_panel(axes[2], episodes, df["thermodynamic_efficiency"],
           "(C) Thermodynamic efficiency",
           COLORS["green"], r"$\eta$")

plt.tight_layout()
plt.savefig("figure3_thermodynamics.png", bbox_inches="tight")
plt.close()


# ============================================================
# PART IV — INFORMATION & IRREVERSIBILITY
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True)

plot_panel(axes[0], episodes, df["mutual_information_state_action"],
           "(A) Mutual information",
           COLORS["purple"], r"$I(E;X,Y)$")

plot_panel(axes[1], episodes, df["log_flux_irreversibility"],
           "(B) Log flux irreversibility",
           COLORS["red"], r"$\log(J^+/J^-)$")

plot_panel(axes[2], episodes, df["trajectory_entropy"],
           "(C) Trajectory entropy",
           COLORS["brown"], r"$S_{\mathrm{traj}}$")

plt.tight_layout()
plt.savefig("figure4_information_irreversibility.png", bbox_inches="tight")
plt.close()


# ============================================================
# PART V — PHASE-SPACE STRUCTURE
# ============================================================

x = df["entropy_production_rate"]
y = df["net_flux_rate"]

fig, axes = plt.subplots(2, 2, figsize=(14, 10),
                         sharex=True, sharey=True)

scatter_kw = dict(
    s=18, alpha=0.75, edgecolor="none", rasterized=True
)

panels = [
    ("thermodynamic_efficiency", "viridis",
     "(A) Efficiency", "Efficiency"),
    ("chemical_work_rate", "plasma",
     "(B) Chemical work", "Work rate"),
    ("mutual_information_state_action", "cividis",
     "(C) Mutual information", "Mutual information"),
    ("raf_symmetry_parameter", "magma",
     "(D) RAF symmetry", "Symmetry parameter"),
]

for ax, (col, cmap, title, label) in zip(axes.flat, panels):
    sc = ax.scatter(x, y, c=df[col], cmap=cmap, **scatter_kw)
    ax.set_title(title)
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label(label)
    style_axes(ax)

for ax in axes[:, 0]:
    ax.set_ylabel("Net flux rate")

for ax in axes[1, :]:
    ax.set_xlabel("Entropy production rate")

plt.tight_layout()
plt.savefig("figure5_phase_space.png", bbox_inches="tight")
plt.close()


print("All figures generated successfully.")
