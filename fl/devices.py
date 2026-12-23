"""Simulated heterogeneous devices. The environment is exogenous and seeded per (seed, round),
so every method sees exactly the same battery / network / failure trajectory."""
import numpy as np

TIERS = {"weak": ["S3", "S2", "S1"], "medium": ["M3", "M2", "M1"], "strong": ["L1"]}
CPU = {"weak": (0.15, 0.45), "medium": (0.4, 0.75), "strong": (0.7, 1.0)}
TIME = {"weak": 3.0, "medium": 1.6, "strong": 1.0}
BATTERY_MIN, NETWORK_MIN = 20.0, 0.35


class Env:
    def __init__(self, n, ratios, seed):
        rng = np.random.default_rng([seed, 1])
        counts = [int(n * r / sum(ratios)) for r in ratios[:2]]
        self.tier = np.array(["weak"] * counts[0] + ["medium"] * counts[1] + ["strong"] * (n - sum(counts)))
        self.max_model = np.array([rng.choice(TIERS[t]) for t in self.tier])
        self.cpu = np.array([rng.uniform(*CPU[t]) for t in self.tier])
        self.battery, self.network = rng.uniform(30, 100, n), rng.uniform(0.3, 1.0, n)
        self.seed, self.n = seed, n

    def step(self, r):
        rng = np.random.default_rng([self.seed, r, 2])
        self.battery = np.maximum(0.0, self.battery - rng.uniform(3, 12, self.n))
        self.battery[rng.random(self.n) < 0.15] = 100.0
        self.network = np.clip(self.network + rng.normal(0, 0.08, self.n), 0.05, 1.0)
        self.fail_draw, self.noise = rng.random(self.n), rng.uniform(0.8, 1.3, self.n)

    def readiness(self):
        return np.clip(np.clip(self.battery / BATTERY_MIN, 0, 1) * np.clip(self.network / NETWORK_MIN, 0, 1), 0.05, 1)

    def fails(self, c, dropout):
        healthy = self.battery[c] >= BATTERY_MIN and self.network[c] >= NETWORK_MIN
        return dropout and self.fail_draw[c] < (0.02 if healthy else 0.5)

    def train_time(self, c, cost_frac):
        return TIME[self.tier[c]] * cost_frac * self.noise[c]

    def energy(self, c, t, params_moved):
        return self.cpu[c] ** 2 * t + 1e-6 * params_moved

    def state_dict(self):
        return {"battery": self.battery, "network": self.network}

    def load_state_dict(self, s):
        self.battery, self.network = s["battery"], s["network"]
