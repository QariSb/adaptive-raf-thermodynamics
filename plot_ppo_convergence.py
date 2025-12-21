import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# Global style (journal-ready)
# ==============================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "axes.titlesize": 20,
    "legend.fontsize": 11,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.linewidth": 1.2,
    "lines.linewidth": 2.2,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "figure.dpi": 300
})

# ==============================
# Load PPO training log
# ==============================
df = pd.read_csv("progress.csv")

reward = df["rollout/ep_rew_mean"].astype(float)
kl = df["train/approx_kl"].astype(float)
value_loss = df["train/value_loss"].astype(float)

# ==============================
# Parameters (paper-aligned)
# ==============================
RUNNING_WINDOW = 50
BLOCK_SIZE = 20
CONVERGENCE_ITER = 200

# ==============================
# Helper functions
# ==============================
def running_average(x, window):
    return x.rolling(window, min_periods=1).mean().values

def block_stats(x, block_size):
    idx = np.arange(len(x)) // block_size
    blocks = x.groupby(idx).mean()
    mean = blocks.rolling(3, min_periods=1).mean().values
    std = blocks.rolling(3, min_periods=1).std().fillna(0).values
    x_block = np.arange(len(mean)) * block_size + block_size / 2
    return x_block, mean, std

# ==============================
# Smoothed signals
# ==============================
reward_s = running_average(reward, RUNNING_WINDOW)
kl_s = running_average(kl, RUNNING_WINDOW)
vl_s = running_average(value_loss, RUNNING_WINDOW)

rx, rmean, rstd = block_stats(reward, BLOCK_SIZE)
kx, kmean, kstd = block_stats(kl, BLOCK_SIZE)
vx, vmean, vstd = block_stats(value_loss, BLOCK_SIZE)

# ==============================
# Colors (colorblind-safe)
# ==============================
RAW_COLOR = "0.75"
MAIN_COLOR = "#0072B2"   # blue
SHADE_COLOR = "#56B4E9"  # light blue
VLINE_COLOR = "#D55E00"  # red/orange

# ==============================
# Plot
# ==============================
fig, axes = plt.subplots(
    3, 1, figsize=(10, 9), sharex=True, constrained_layout=True
)

# ---- Panel 1: Reward ----
ax = axes[0]
ax.plot(reward.values, color=RAW_COLOR, alpha=0.35, label="Raw")
ax.plot(reward_s, color=MAIN_COLOR, label="Running mean (w=50)")
ax.fill_between(rx, rmean - rstd, rmean + rstd,
                color=SHADE_COLOR, alpha=0.30, label="Block mean ±1σ")
ax.set_ylabel("Reward")
ax.set_title("PPO Training Convergence")
ax.legend(frameon=False, loc="upper left")

# ---- Panel 2: KL ----
ax = axes[1]
ax.plot(kl.values, color=RAW_COLOR, alpha=0.35, label="Raw")
ax.plot(kl_s, color=MAIN_COLOR, label="Running mean (w=50)")
ax.fill_between(kx, kmean - kstd, kmean + kstd,
                color=SHADE_COLOR, alpha=0.30, label="Block mean ±1σ")
ax.set_ylabel("Approx. KL")
ax.legend(frameon=False, loc="upper left")

# ---- Panel 3: Value loss ----
ax = axes[2]
ax.plot(value_loss.values, color=RAW_COLOR, alpha=0.35, label="Raw")
ax.plot(vl_s, color=MAIN_COLOR, label="Running mean (w=50)")
ax.fill_between(vx, vmean - vstd, vmean + vstd,
                color=SHADE_COLOR, alpha=0.30, label="Block mean ±1σ")
ax.set_ylabel("Value loss")
ax.set_xlabel("Episode")
ax.legend(frameon=False, loc="upper left")

# ==============================
# Axes polish
# ==============================
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=5, width=1.1)

# ==============================
# Save (journal-friendly)
# ==============================
plt.savefig("ppo_convergence.png", dpi=600, bbox_inches="tight")
plt.show()
