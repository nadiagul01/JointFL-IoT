"""Aggregation (AdaptiveFL Alg. 2: per-parameter sample-weighted mean over the clients that
hold that parameter) with optional normalised server momentum, plus evaluation."""
import torch

from .model import forward, view


class Server:
    def __init__(self, params, beta=0.0, masked=False):
        self.p, self.beta, self.t = params, beta, {g: 0 for g in params}   # params: {group: {name: tensor}}
        zeros = lambda: {g: {k: torch.zeros_like(v) for k, v in d.items()} for g, d in params.items()}
        self.buf = zeros() if beta else None
        self.n = zeros() if beta and masked else None   # masked: per-entry count of rounds that entry was trained

    @torch.no_grad()
    def apply(self, updates, scale=1.0):
        """updates: list of (group, delta, weight). Untouched entries keep their value. scale < 1 = async mixing."""
        for g in {u[0] for u in updates}:
            s, c = {}, {}
            self.t[g] += 1
            for _, delta, w in (u for u in updates if u[0] == g):
                for k, d in delta.items():
                    sl = tuple(slice(0, n) for n in d.shape)
                    s.setdefault(k, torch.zeros_like(self.p[g][k]))[sl] += w * d
                    c.setdefault(k, torch.zeros_like(self.p[g][k]))[sl] += w
            for k in s:
                step = s[k] / c[k].clamp_min(1e-12)
                if self.n is not None:   # EMA only over rounds in which this entry was trained
                    cov = c[k] > 0
                    buf, n = self.buf[g][k], self.n[g][k]
                    buf[cov] = self.beta * buf[cov] + (1 - self.beta) * step[cov]
                    n[cov] += 1
                    step = torch.where(cov, buf / (1 - self.beta ** n).clamp_min(1e-12), torch.zeros_like(buf))
                elif self.beta:   # bias-corrected EMA of steps: FedAvg step size, less round-to-round noise
                    ema = self.buf[g][k].mul_(self.beta).add_(step, alpha=1 - self.beta)
                    step = ema / (1 - self.beta ** self.t[g]) * (c[k] > 0)
                self.p[g][k] += step * scale

    def state_dict(self):
        return {"p": self.p, "buf": self.buf, "t": self.t, "n": self.n}

    def load_state_dict(self, s):
        self.p, self.buf, self.t, self.n = s["p"], s["buf"], s["t"], s.get("n")


@torch.no_grad()
def class_stats(p, arch, data):
    """Per-class recall (= class accuracy) and precision on the test set."""
    nc = data.num_classes
    correct, predicted = (torch.zeros(nc, device=data.yte.device) for _ in range(2))
    for x, y in data.test_batches():
        pred = forward(view(p, arch), x, arch)[-1].argmax(1)
        correct += torch.bincount(y[pred == y], minlength=nc)
        predicted += torch.bincount(pred, minlength=nc)
    return correct / torch.bincount(data.yte, minlength=nc), correct / predicted.clamp_min(1)
