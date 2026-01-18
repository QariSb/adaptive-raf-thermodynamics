# ============================================================
# TYPE-II AUTOCATALYTIC RL ENVIRONMENT
# Assembly Theory + Information Thermodynamics
# ============================================================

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
import itertools


# ============================================================
# MOLECULE OBJECT (Assembly Theory)
# ============================================================

class Molecule:
    _ids = itertools.count()

    def __init__(self, assembly_depth=0, parent_ids=None):
        self.id = next(Molecule._ids)
        self.depth = assembly_depth
        self.parents = parent_ids if parent_ids else []


# ============================================================
# ENVIRONMENT
# ============================================================

class TypeIIAutocatalyticEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        alpha0=0.2,
        delta_x=0.01,
        delta_y=0.01,
        epsilon=1e-5,
        beta=1.0,
        mu0=2.0,
        E_max=3.0,
        lam=0.2,
        Tmax=100.0,
        seed=None,
    ):
        super().__init__()

        self.alpha0 = alpha0
        self.delta_x = delta_x
        self.delta_y = delta_y
        self.epsilon = epsilon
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
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([np.inf, np.inf], dtype=np.float32),
        )

        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    # --------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Molecule pools
        self.X = [Molecule() for _ in range(5)]
        self.Y = [Molecule() for _ in range(3)]

        self.t = 0.0
        self.t_drive = 0.0

        self.sigma = 0.0
        self.chemical_work = 0.0

        self.forward_flux = 0
        self.backward_flux = 0

        self.extinction_time = None

        return self._obs(), {}

    # --------------------------------------------------------

    def step(self, action):
        eps = 1e-12

        nx = len(self.X)
        ny = len(self.Y)

        E = float(np.clip(action[0], 0.0, self.E_max))
        Delta_mu = self.mu0 * (0.2 + E)

        kf = self.alpha0 * np.exp(+0.5 * self.beta * Delta_mu)
        kr = self.alpha0 * np.exp(-0.5 * self.beta * Delta_mu)

        rates = np.array([
            self.alpha0 * ny,                    # Y -> X
            kf * nx * ny,                        # X + Y -> 2Y
            kr * ny * (ny - 1) / 2,              # reverse
            self.delta_x * nx,                   # X decay
            self.delta_y * ny,                   # Y decay
            self.epsilon,                        # feed X
        ])

        R = rates.sum()
        if R < eps:
            return self._obs(), 0.0, True, False, {}

        dt = self.rng.exponential(1.0 / R)
        self.t += dt

        r = self.rng.choice(len(rates), p=rates / R)

        # -------------------------------
        # Apply reactions
        # -------------------------------

        if r == 0 and ny > 0:
            y = self.Y.pop()
            self.X.append(Molecule(assembly_depth=y.depth))

        elif r == 1 and nx > 0 and ny > 0:
            x = self.X.pop()
            y = self.Y.pop()

            new_depth = max(x.depth, y.depth) + 1
            new_y = Molecule(
                assembly_depth=new_depth,
                parent_ids=[x.id, y.id],
            )

            self.Y.append(y)       # original catalyst survives
            self.Y.append(new_y)   # new assembled Y

            self.forward_flux += 1
            self.chemical_work += Delta_mu
            self.sigma += self.beta * Delta_mu
            self.t_drive += dt

        elif r == 2 and ny > 1:
            y = self.Y.pop()
            self.X.append(Molecule(assembly_depth=y.depth))
            self.backward_flux += 1
            self.sigma -= self.beta * Delta_mu
            self.t_drive += dt

        elif r == 3 and nx > 0:
            self.X.pop()

        elif r == 4 and ny > 0:
            self.Y.pop()

        elif r == 5:
            self.X.append(Molecule())

        if len(self.Y) == 0 and self.extinction_time is None:
            self.extinction_time = self.t

        reward = len(self.Y) - self.lam * self.sigma

        truncated = self.t >= self.Tmax
        return self._obs(), reward, False, truncated, {}

    # --------------------------------------------------------

    def _obs(self):
        return np.array([len(self.X), len(self.Y)], dtype=np.float32)


# ============================================================
# TRAINING
# ============================================================

def train_agent(steps=400_000):

    os.makedirs("logs/training", exist_ok=True)

    env = Monitor(TypeIIAutocatalyticEnv())
    check_env(env)

    logger = configure(
        "logs/training/",
        ["stdout", "csv", "tensorboard"]
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        verbose=1,
    )

    model.set_logger(logger)
    model.learn(total_timesteps=steps)
    model.save("ppo_typeII_autocatalysis")

    return model


# ============================================================
# EVALUATION (Assembly + MI)
# ============================================================

def evaluate(model, episodes=200):

    os.makedirs("logs/evaluation", exist_ok=True)

    with open("logs/evaluation/typeII_assembly_metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "mean_Y",
            "mean_AI",
            "max_AI",
            "assembly_mass",
            "assembly_rate",
            "entropy_rate",
            "work_rate",
            "assembly_per_entropy",
            "assembly_per_work",
            "I_action_Y",
            "episode_time",
        ])

        for _ in range(episodes):
            env = TypeIIAutocatalyticEnv()
            obs, _ = env.reset()

            Ys, As = [], []

            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, trunc, _ = env.step(action)
                done = done or trunc

                Ys.append(obs[1])
                As.append(action[0])

            depths = [y.depth for y in env.Y] if env.Y else [0]

            eps = 1e-12

            mean_AI = np.mean(depths)
            max_AI = np.max(depths)
            assembly_mass = np.sum(depths)

            epr = env.sigma / (env.t_drive + eps)
            work = env.chemical_work / (env.t_drive + eps)

            A_rate = assembly_mass / (env.t + eps)

            Y_bins = np.histogram_bin_edges(Ys, bins=10)
            A_bins = np.histogram_bin_edges(As, bins=10)
            I_AY = mutual_info_score(
                np.digitize(Ys, Y_bins),
                np.digitize(As, A_bins)
            )


            writer.writerow([
                np.mean(Ys),
                mean_AI,
                max_AI,
                assembly_mass,
                A_rate,
                epr,
                work,
                assembly_mass / (env.sigma + eps),
                assembly_mass / (env.chemical_work + eps),
                I_AY,
                env.t,
            ])

    print("[OK] Assembly Theory + thermodynamics evaluation complete.")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    model = train_agent()
    evaluate(model)

