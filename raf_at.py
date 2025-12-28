"""
Origin-of-metabolism RAF under NESS control
Exact stochastic thermodynamics + explicit information theory

TRAINING:
- Logs ONLY PPO return (algorithmic learning signal)
- Saved under logs/training/

EVALUATION:
- Frozen policy
- Independent trajectories
- Full thermodynamic + information observables
- Saved under logs/evaluation/
"""

import os
import csv
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure

from sklearn.metrics import mutual_info_score


# ============================================================
# THERMODYNAMIC RAF ENVIRONMENT
# ============================================================

class RAFEnvNESS(gym.Env):

    def __init__(
        self,
        alpha0=0.1,
        delta_x=0.05,
        delta_y=0.05,
        beta=1.0,
        mu0=1.0,
        E_max=2.0,
        lam=0.3,
        Tmax=100.0,
        seed=None,
    ):
        super().__init__()

        self.alpha0 = alpha0
        self.delta_x = delta_x
        self.delta_y = delta_y
        self.beta = beta
        self.mu0 = mu0
        self.E_max = E_max
        self.lam = lam
        self.Tmax = Tmax

        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([E_max], dtype=np.float32),
        )

        self.observation_space = spaces.Box(
            low=np.array([1, 1], dtype=np.float32),
            high=np.array([np.inf, np.inf], dtype=np.float32),
        )

        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    # --------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.nx = 5
        self.ny = 5
        self.t = 0.0

        # Thermodynamics
        self.sigma = 0.0
        self.chemical_work = 0.0

        # Flux bookkeeping
        self.forward_flux = 0
        self.backward_flux = 0
        self.flux_xy_to_yy = 0
        self.flux_xy_to_xx = 0

        # Information logging (evaluation only)
        self.state_action_log = []

        # Assembly Theory logging
        self.reaction_log = []   # stores reaction indices r


        return self._obs(), {}

    # --------------------------------------------------------

    def step(self, action):
        E = float(np.clip(action[0], 0.0, self.E_max))
        Delta_mu = self.mu0 * E

        # log state-action (for evaluation)
        self.state_action_log.append((self.nx, self.ny, E))

        kf = self.alpha0 * np.exp(+0.5 * self.beta * Delta_mu)
        kr = self.alpha0 * np.exp(-0.5 * self.beta * Delta_mu)

        a_f1 = kf * self.nx * self.ny
        a_r1 = kr * self.ny * (self.ny - 1) / 2
        a_f2 = kf * self.nx * self.ny
        a_r2 = kr * self.nx * (self.nx - 1) / 2
        a_dx = self.delta_x * self.nx
        a_dy = self.delta_y * self.ny

        rates = np.array([a_f1, a_r1, a_f2, a_r2, a_dx, a_dy])
        R = rates.sum()

        dt = self.rng.exponential(1.0 / (R + 1e-12))
        self.t += dt

        r = self.rng.choice(len(rates), p=rates / (R + 1e-12))
        self.reaction_log.append(r)

        nx0, ny0 = self.nx, self.ny
        rate_forward = rates[r]

        if r == 0:
            self.nx -= 1; self.ny += 1
            self.forward_flux += 1
            self.flux_xy_to_yy += 1
            self.chemical_work += Delta_mu

        elif r == 1:
            self.nx += 1; self.ny -= 1
            self.backward_flux += 1

        elif r == 2:
            self.nx += 1; self.ny -= 1
            self.forward_flux += 1
            self.flux_xy_to_xx += 1
            self.chemical_work += Delta_mu

        elif r == 3:
            self.nx -= 1; self.ny += 1
            self.backward_flux += 1

        elif r == 4:
            self.nx = max(1, self.nx - 1)

        elif r == 5:
            self.ny = max(1, self.ny - 1)

        rate_backward = self._reverse_rate(r, nx0, ny0, kf, kr)
        if rate_backward > 0:
            self.sigma += np.log((rate_forward + 1e-12) /
                                 (rate_backward + 1e-12))

        flux_rate = (self.forward_flux - self.backward_flux) / (self.t + 1e-12)
        epr = self.sigma / (self.t + 1e-12)
        reward = flux_rate - self.lam * epr

        truncated = self.t >= self.Tmax
        return self._obs(), reward, False, truncated, {}

    # --------------------------------------------------------

    def _reverse_rate(self, r, nx, ny, kf, kr):
        if r == 0:
            return kr * ny * (ny - 1) / 2
        if r == 1:
            return kf * nx * ny
        if r == 2:
            return kr * nx * (nx - 1) / 2
        if r == 3:
            return kf * nx * ny
        return 0.0

    def _obs(self):
        return np.array([self.nx, self.ny], dtype=np.float32)

# ============================================================
# ASSEMBLY THEORY METRICS
# ============================================================

def assembly_index_AT(
    state_action_log,
    reaction_log,
    bins_x=3,
    bins_y=3,
    bins_E=4,
):
    """
    Assembly Index based on unique reaction motifs.
    Motif = (reaction_id, coarse_x, coarse_y, coarse_E)
    """
    motifs = set()

    for (nx, ny, E), r in zip(state_action_log, reaction_log):
        motif = (
            int(r),
            int(nx // bins_x),
            int(ny // bins_y),
            int(E  // (1.0 / bins_E)),
        )
        motifs.add(motif)

    return len(motifs)

# ============================================================
# TRAINING
# ============================================================

def train_agent(total_steps=400_000):
    os.makedirs("logs/training", exist_ok=True)

    env = RAFEnvNESS()
    check_env(env)
    env = Monitor(env)

    logger = configure("logs/training", ["stdout", "csv"])

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
    )

    model.set_logger(logger)
    model.learn(total_timesteps=total_steps)
    model.save("ppo_raf_exact_thermo")

    return model


# ============================================================
# INFORMATION METRIC
# ============================================================

def estimate_state_action_mi(log, bins=10):
    data = np.array(log)
    X = np.digitize(data[:, :2], np.histogram_bin_edges(data[:, :2], bins))
    A = np.digitize(data[:, 2], np.histogram_bin_edges(data[:, 2], bins))

    return (
        mutual_info_score(X[:, 0], A) +
        mutual_info_score(X[:, 1], A)
    )



# ============================================================
# EVALUATION (FROZEN POLICY)
# ============================================================

def evaluate_and_log(
    model,
    episodes=200,
    filename="logs/evaluation/raf_ness_evaluation_metrics.csv",
    eps=1e-12,
):
    os.makedirs("logs/evaluation", exist_ok=True)

    header = [
        "# evaluation_mode=frozen_policy",
        "# metrics=time_intensive",
        "# efficiency_definition=chemical_work_rate / entropy_production_rate (kBT=1)",
        "# mutual_information=I(nX;E)+I(nY;E)  (lower bound)",
    ]

    columns = [
        "mean_X", "mean_Y", "mean_E",
        "net_flux_rate",
        "entropy_production_rate",
        "chemical_work_rate",
        "thermodynamic_efficiency",
        "log_flux_irreversibility",
        "raf_symmetry_parameter",
        "mutual_information_state_action",
        "assembly_index",
    "assembly_rate",
    "assembly_per_entropy",
    "assembly_per_work",
        "trajectory_entropy",
        "return_rate",
        "episode_time",
    ]

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(columns)

        for _ in range(episodes):
            env = RAFEnvNESS()
            obs, _ = env.reset()

            rewards, Xs, Ys, Es = [], [], [], []
            done = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, _, truncated, _ = env.step(action)
                done = truncated

                rewards.append(reward)
                Xs.append(obs[0])
                Ys.append(obs[1])
                Es.append(action[0])

            # Fluxes
            Jp = env.forward_flux / (env.t + eps)
            Jm = env.backward_flux / (env.t + eps)
            Jnet = Jp - Jm
            log_irrev = np.log(Jp + eps) - np.log(Jm + eps)

            # Thermodynamics
            epr = env.sigma / (env.t + eps)                 # Σ̇
            work_rate = env.chemical_work / (env.t + eps)  # Ẇ_chem

            # FIX: correct thermodynamic efficiency
            efficiency = work_rate / (epr + eps)

            return_rate = np.sum(rewards) / (env.t + eps)

            raf_sym = (
                (env.flux_xy_to_yy - env.flux_xy_to_xx) /
                (env.flux_xy_to_yy + env.flux_xy_to_xx + eps)
            )

            # Mutual information lower bound
            mi = estimate_state_action_mi(env.state_action_log)
            # Assembly Theory
            AI = assembly_index_AT(
            env.state_action_log,
            env.reaction_log
            )

            assembly_rate = AI / (env.t + eps)
            assembly_per_entropy = AI / (env.sigma + eps)
            assembly_per_work = AI / (env.chemical_work + eps)


            writer.writerow([
                np.mean(Xs), np.mean(Ys), np.mean(Es),
                Jnet, epr, work_rate, efficiency,
                log_irrev, raf_sym, mi,
                AI, assembly_rate,
                assembly_per_entropy,
                assembly_per_work,

                env.sigma, return_rate, env.t,
            ])

    print(f"[OK] Evaluation written to {filename}")

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    model = train_agent()
    evaluate_and_log(model)
