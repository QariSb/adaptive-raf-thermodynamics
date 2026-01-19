import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from cycler import cycler

# ============================================================
# GLOBAL JOURNAL STYLE (consistent across all figures)
# ============================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "legend.fontsize": 14,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "axes.linewidth": 1.2,
    "lines.linewidth": 2.2,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "axes.prop_cycle": cycler(color=plt.cm.tab10.colors),
})

# ============================================================
# PARAMETERS (paper-aligned)
# ============================================================
ROLLING_WINDOW = 50        # local smoothing (episodes)
BLOCK_SIZE = 20            # block averaging (training curves)

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def style_axis(ax, grid=True):
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=5, width=1.1)

def running_average(x, window):
    return x.rolling(window, min_periods=1).mean()

def block_stats(series, block_size):
    idx = np.arange(len(series)) // block_size
    blocks = series.groupby(idx).mean()
    mean = blocks.rolling(3, min_periods=1).mean()
    std = blocks.rolling(3, min_periods=1).std().fillna(0)
    x_block = np.arange(len(mean)) * block_size + block_size / 2
    return x_block, mean.values, std.values

def plot_training_panel(ax, raw, smooth, bx, bmean, bstd, ylabel):
    RAW_COLOR = "0.75"
    MAIN_COLOR = "#0072B2"
    SHADE_COLOR = "#56B4E9"

    ax.plot(raw.values, color=RAW_COLOR, alpha=0.35, label="Raw")
    ax.plot(smooth.values, color=MAIN_COLOR, label="Running mean (w=50)")
    ax.fill_between(
        bx, bmean - bstd, bmean + bstd,
        color=SHADE_COLOR, alpha=0.30,
        label="Block mean ±1σ"
    )
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="upper left")
    style_axis(ax, grid=False)

def rolling_stats(series, window):
    mean = series.rolling(window, center=True).mean()
    std = series.rolling(window, center=True).std()
    return mean, std

def plot_with_uncertainty(ax, series):
    mean, std = rolling_stats(series, ROLLING_WINDOW)
    ax.plot(series, alpha=0.35, linewidth=1.0)
    ax.plot(mean, linewidth=2.6)
    ax.fill_between(series.index, mean - std, mean + std, alpha=0.22)
    style_axis(ax)

def big_bold_suptitle(fig, text, y=1.05, size=24):
    fig.suptitle(text, y=y, fontsize=size, fontweight="bold")

# ============================================================
# FIGURE 0 — PPO TRAINING CONVERGENCE
# ============================================================
ppo = pd.read_csv("progress.csv")

reward = ppo["rollout/ep_rew_mean"].astype(float)
kl = ppo["train/approx_kl"].astype(float)
value_loss = ppo["train/value_loss"].astype(float)

reward_s = running_average(reward, ROLLING_WINDOW)
kl_s = running_average(kl, ROLLING_WINDOW)
vl_s = running_average(value_loss, ROLLING_WINDOW)

rx, rmean, rstd = block_stats(reward, BLOCK_SIZE)
kx, kmean, kstd = block_stats(kl, BLOCK_SIZE)
vx, vmean, vstd = block_stats(value_loss, BLOCK_SIZE)

fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, constrained_layout=True)

plot_training_panel(axes[0], reward, reward_s, rx, rmean, rstd, "Reward")
plot_training_panel(axes[1], kl, kl_s, kx, kmean, kstd, "Approx. KL")
plot_training_panel(axes[2], value_loss, vl_s, vx, vmean, vstd, "Value loss")
axes[2].set_xlabel("Episode")

big_bold_suptitle(fig, "PPO Training Convergence", y=1.02, size=24)

fig.savefig("Fig0_PPO_Convergence.png")
plt.show()

# ============================================================
# LOAD TYPE-II EMERGENCE METRICS
# ============================================================
df = pd.read_csv("typeII_metrics.csv")

# ============================================================
# FIGURE 1 — CHEMISTRY DYNAMICS
# ============================================================
chemistry_metrics = [
    "mean_Y",
    "autocatalytic_closure",
    "reaction_bias",
]

fig1, axes1 = plt.subplots(1, 3, figsize=(15, 4), sharex=True)

for ax, m in zip(axes1, chemistry_metrics):
    if m in df.columns:
        plot_with_uncertainty(ax, df[m])
        ax.set_title(m.replace("_", " ").title())
        ax.set_xlabel("Episode")

axes1[0].set_ylabel("Chemical scale")
big_bold_suptitle(fig1, "Chemical Population and Reaction Dynamics", y=1.05, size=22)

fig1.tight_layout()
fig1.savefig("Fig1_Chemistry_Dynamics.png")
plt.show()

# ============================================================
# FIGURE 2 — NONEQUILIBRIUM PHYSICS
# ============================================================
physics_metrics = [
    "entropy_rate",
    "work_rate",
    "net_assembly_flux",
    "persistence_time",
]

fig2, axes2 = plt.subplots(1, 4, figsize=(18, 4), sharex=True)

for ax, m in zip(axes2, physics_metrics):
    if m in df.columns:
        plot_with_uncertainty(ax, df[m])
        ax.set_title(m.replace("_", " ").title())
        ax.set_xlabel("Episode")

axes2[0].set_ylabel("Physical scale")
big_bold_suptitle(fig2, "Nonequilibrium Physical Constraints", y=1.05, size=22)

fig2.tight_layout()
fig2.savefig("Fig2_Physics_Constraints.png")
plt.show()

# ============================================================
# FIGURE 3 — EMERGENCE PHASE DIAGRAMS (NO SMOOTHING)
# ============================================================
phase_pairs = [
    ("depth_diversity", "mean_AI"),
    ("entropy_rate", "net_assembly_flux"),
    ("net_assembly_flux", "persistence_time"),
]

fig3, axes3 = plt.subplots(1, 3, figsize=(18, 4))

for ax, (x, y) in zip(axes3, phase_pairs):
    if x in df.columns and y in df.columns:
        ax.scatter(df[x], df[y], s=18, alpha=0.65)
        ax.set_xlabel(x.replace("_", " ").title())
        label_map = {"mean_AI": r"$\langle A \rangle$"}
        ax.set_ylabel(label_map.get(y, y.replace("_", " ").title()))
        style_axis(ax)

big_bold_suptitle(fig3, "Assembly Structure and Emergence Phase Diagrams", y=1.05, size=22)

fig3.tight_layout()
fig3.savefig("Fig3_Emergence_Phase_Diagrams.png")
plt.show()
