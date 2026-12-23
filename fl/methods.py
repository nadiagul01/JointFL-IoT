"""Who trains which submodel each round. Baselines follow their papers; only RAFL uses the
resource-aware selection, energy-aware sizing, in-place distillation and server momentum."""
import numpy as np

from .devices import TIME
from . import model as M
from .model import ORDER, nested


def cap(model, max_model):
    return ORDER[min(ORDER.index(model), ORDER.index(max_model))]


class Method:
    groups, beta = ("all",), 0.0

    @property
    def heads(self):
        return (M.FINAL,)

    def __init__(self, cfg, specs, env):
        self.cfg, self.specs, self.env = cfg, specs, env

    def group(self, m):
        return "all"

    def arch(self, m):
        return self.specs[m], M.FINAL + 1, (M.FINAL,)

    def students(self, m):
        return []

    def plan(self, counts, rng):
        """-> [(client, sent_model, trained_model)]. Default: random clients, own capacity."""
        return [(c, self.env.max_model[c], self.env.max_model[c])
                for c in rng.choice(self.env.n, self.cfg.k, replace=False)]

    def feedback(self, c, sent, trained):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, s):
        pass


class FedAvg(Method):          # All-Large reference: ignores device capacity
    def plan(self, counts, rng):
        return [(c, "L1", "L1") for c in rng.choice(self.env.n, self.cfg.k, replace=False)]


class HeteroFL(Method):
    pass


class Decoupled(Method):       # one independent global model per size tier
    groups = ("S", "M", "L")

    def group(self, m):
        return m[0]


class ScaleFL(Method):         # width + depth scaling with early exits and self-distillation
    @property
    def heads(self):
        return M.EXITS + (M.FINAL,)

    def arch(self, m):
        return (self.specs[m], M.EXITS[-1] + 1, M.EXITS) if m[0] == "S" else (self.specs[m], M.FINAL + 1, self.heads)


class FedCS(Method):          # Nishio & Yonetani 2019, adapted to fixed k: from a random pool of 2k clients,
    def plan(self, counts, rng):  # pick the k with the shortest estimated update time (own max model)
        env = self.env
        pool = rng.choice(env.n, min(env.n, 2 * self.cfg.k), replace=False)
        est = [TIME[env.tier[c]] * self.size[env.max_model[c]] / self.size["L1"] / env.network[c] for c in pool]
        return [(c, env.max_model[c], env.max_model[c]) for c in pool[np.argsort(est)[:self.cfg.k]]]


class AdaptiveFL(Method):      # Jia et al. DAC'24: random model dispatch, RL client selection, local pruning
    def __init__(self, cfg, specs, env):
        super().__init__(cfg, specs, env)
        self.res, self.cur = np.ones((env.n, len(ORDER))), np.ones((env.n, 3))

    def plan(self, counts, rng):
        avail, out = list(range(self.env.n)), []
        for m in rng.choice(ORDER, self.cfg.k):
            r = np.minimum(0.5, self.res[avail, ORDER.index(m)]) / np.sqrt(self.cur[avail, "SML".index(m[0])])
            r = np.maximum(r, 1e-8)
            c = avail.pop(rng.choice(len(avail), p=r / r.sum()))
            out.append((c, m, cap(m, self.env.max_model[c])))
        return out

    def feedback(self, c, sent, trained):
        s, t = ORDER.index(sent), ORDER.index(trained)
        self.cur[c, "SML".index(sent[0])] += 1
        self.cur[c, "SML".index(trained[0])] += 1
        if s == t:
            self.res[c, :s + 1] += 0.2
            if s != len(ORDER) - 1:
                self.res[c, -1] += 0.2
        else:
            self.res[c, t] += 1.2
            for i in range(t + 1, len(ORDER)):
                self.res[c, i] = max(0.0, self.res[c, i] - 0.1 * (i - t))

    def state_dict(self):
        return {"res": self.res, "cur": self.cur}

    def load_state_dict(self, s):
        self.res, self.cur = s["res"], s["cur"]


class RAFL(Method):
    def __init__(self, cfg, specs, env):
        super().__init__(cfg, specs, env)
        self.beta = cfg.server_momentum
        tiers = "SML"
        self._students = {m: [specs[next(s for s in reversed(ORDER) if s[0] == t and nested(specs[s], specs[m]))]
                              for t in tiers[:tiers.index(m[0])]] for m in ORDER}

    def students(self, m):
        return self._students[m] if self.cfg.kd > 0 else []

    def plan(self, counts, rng):
        n, k, cfg, env = self.env.n, self.cfg.k, self.cfg, self.env
        pool = np.arange(n)
        if cfg.gate:           # capability gate first: only devices currently above battery/network minimum
            healthy = np.flatnonzero(env.readiness() >= 1.0)
            pool = healthy if len(healthy) >= k else pool
        if cfg.window > 0:     # participation floor inside the healthy pool: least-selected first
            pool = pool[np.lexsort((rng.random(len(pool)), counts[pool]))][:max(k, int(np.ceil(cfg.window * n)))]
        out = self.size_models(rng.choice(pool, k, replace=False))
        if cfg.size_mode == "random":   # AdaptiveFL-style size draw, capped at the budgeted size (sent already capped)
            out = [(c, *[ORDER[min(ORDER.index(m), int(rng.integers(0, len(ORDER))))]] * 2) for c, m, _ in out]
        if cfg.share > 0:   # cross-tier sharing: medium/strong devices sometimes train a small model
            for i, (c, _, _) in enumerate(out):
                if env.tier[c] != "weak" and rng.random() < cfg.share:
                    m = ORDER[int(rng.integers(0, 3))]
                    out[i] = (c, m, m)
        return out

    def est_energy(self, c, i):
        """Server-side estimate (expected time, no noise) of client c training ORDER[i]."""
        frac = self.size[ORDER[i]] / self.size["L1"]
        return self.env.cpu[c] ** 2 * TIME[self.env.tier[c]] * frac + 2e-6 * self.size[ORDER[i]]

    def size_models(self, chosen):
        """Energy-budgeted sizing: start every client at its tier floor, then upgrade one level at a time,
        highest battery first, while the round's energy stays within budget x (energy if all trained max)."""
        env, cfg = self.env, self.cfg
        cap = {c: ORDER.index(env.max_model[c]) for c in chosen}
        for c in chosen:
            if env.battery[c] < cfg.low_battery and cap[c] > 0:
                cap[c] -= 1
        cur = {c: min(ORDER.index("S3" if env.tier[c] == "weak" else "M3"), cap[c]) for c in chosen}
        budget = cfg.budget * sum(self.est_energy(c, cap[c]) for c in chosen)
        used = sum(self.est_energy(c, cur[c]) for c in chosen)
        order = sorted(chosen, key=lambda c: -env.battery[c])
        grew = True
        while grew:
            grew = False
            for c in (c for c in order if cur[c] < cap[c]):
                extra = self.est_energy(c, cur[c] + 1) - self.est_energy(c, cur[c])
                if used + extra <= budget + 1e-9:
                    cur[c], used, grew = cur[c] + 1, used + extra, True
        return [(c, ORDER[cur[c]], ORDER[cur[c]]) for c in chosen]


METHODS = {"fedavg": FedAvg, "heterofl": HeteroFL, "decoupled": Decoupled,
           "scalefl": ScaleFL, "fedcs": FedCS, "adaptivefl": AdaptiveFL, "rafl": RAFL}
