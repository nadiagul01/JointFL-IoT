"""Local client training. Returns the weight delta (local - received) for the trained slice."""
import torch
import torch.nn.functional as F

from .model import forward, view


def kd(student, teacher, T=1.0):
    return F.kl_div(F.log_softmax(student / T, 1), F.softmax(teacher / T, 1), reduction="batchmean") * T * T


def local_train(full, arch, students, data, idx, cfg):
    """arch heads > 1 -> ScaleFL early exits (CE on every exit + KD from the last).
    students -> RAFL in-place distillation: nested smaller slices learn from the trained model."""
    base = view(full, arch)
    p = {k: v.clone().requires_grad_() for k, v in base.items()}
    opt = torch.optim.SGD(p.values(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.wd)
    for _ in range(cfg.epochs):
        for b in torch.randperm(len(idx), device=idx.device).split(cfg.batch):
            x, y = data.train_batch(idx[b])
            outs = forward(p, x, arch)
            soft = outs[-1].detach()
            loss = F.cross_entropy(outs[-1], y)
            for o in outs[:-1]:
                loss = loss + F.cross_entropy(o, y) + kd(o, soft)
            for s in students:
                s_arch = (s, len(s), (len(s) - 1,))
                loss = loss + cfg.kd * kd(forward(view(p, s_arch), x, s_arch)[-1], soft)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return {k: p[k].detach() - base[k] for k in p}
