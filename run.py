#!/usr/bin/env python3
"""Federated training loop for RAFL and baselines. Resumes automatically from <out>/<run>/ckpt.pt."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from fl.data import Data, dirichlet_split
from fl.devices import Env
from fl.methods import METHODS
from fl.model import ORDER, build_specs, init_params, num_params, set_arch
from fl.server import Server, class_stats
from fl.train import local_train


def parse():
    a = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add = a.add_argument
    add("--method", choices=list(METHODS), default="rafl")
    add("--dataset", choices=["cifar10", "cifar100", "widar", "uthar"], default="cifar10")
    add("--alpha", type=float, default=0.3)
    add("--seed", type=int, default=42)
    add("--rounds", type=int, default=1000)
    add("--clients", type=int, default=100)
    add("--frac", type=float, default=0.1)
    add("--epochs", type=int, default=5)
    add("--batch", type=int, default=50)
    add("--lr", type=float, default=0.01)
    add("--momentum", type=float, default=0.5)
    add("--wd", type=float, default=5e-4)
    add("--model", choices=["litenet", "resnet20"], default="litenet", help="lightweight model")
    add("--width", type=int, help="channel multiplier (default 1 for cifar10, widar and uthar, 2 for cifar100)")
    add("--dropout", action="store_true", help="battery/network-driven client failures (same for all methods)")
    add("--agg", choices=["sync", "hybrid", "async", "hybrid-tier"], default="sync",
        help="hybrid-tier: hybrid with one deadline per device tier (weak/medium/strong), RQ-3 part 2")
    add("--deadline-q", type=float, default=0.8, help="hybrid: fraction of clients aggregated on time")
    add("--stale-lambda", type=float, default=0.3, help="hybrid: late weight = n / (1 + lambda)")
    add("--async-mix", type=float, default=0.6, help="async: k-th arrival applied with weight mix / sqrt(1 + k)")
    add("--costs-only", action="store_true", help="replay selection/failures/costs without training (fills comm_waste)")
    g = a.add_argument_group("RAFL components (ablate by setting to 0 / --no-gate)")
    g.add_argument("--window", type=float, default=0.3, help="participation floor: pick from least-selected fraction")
    g.add_argument("--no-gate", dest="gate", action="store_false", help="disable readiness-weighted selection")
    g.add_argument("--low-battery", type=float, default=50.0, help="battery %% below which model is one size smaller")
    g.add_argument("--kd", type=float, default=0.0, help="in-place distillation weight (pilot: hurt, so off)")
    g.add_argument("--budget", type=float, default=1.0, help="round energy budget as fraction of all-max-model energy")
    g.add_argument("--server-momentum", type=float, default=0.7)
    g.add_argument("--share", type=float, default=0.0, help="prob. a medium/strong device trains a small (S) model")
    g.add_argument("--size-mode", choices=["budget", "random"], default="budget",
                   help="random: draw a size uniformly over all 7 models, capped at the budgeted size")
    g.add_argument("--masked-momentum", action="store_true", help="momentum per entry only over rounds it was trained")
    add("--eval-every", type=int, default=10)
    add("--ckpt-every", type=int, default=20)
    add("--tail", type=float, default=0.3, help="summary = mean over evals in the last fraction of rounds")
    add("--tag", default="")
    add("--data", default="./data")
    add("--out", help="default ./results (litenet), ./results_<model> otherwise")
    add("--fold", type=int, choices=range(5), help="5-fold cross-validation: test on this fold of the training set")
    add("--synthetic", action="store_true", help="random data, no download (tests only)")
    cfg = a.parse_args()
    cfg.width = cfg.width or (2 if cfg.dataset == "cifar100" else 1)
    cfg.k = max(1, int(cfg.clients * cfg.frac))
    cfg.out = cfg.out or ("./results" if cfg.model == "litenet" else f"./results_{cfg.model}")
    set_arch(cfg.model)
    return cfg


def tier_deadlines(times, tiers, q):
    """hybrid-tier: deadline = q-quantile of the update times within each device tier; the round lasts until
    the slowest tier's deadline. Returns ({tier: deadline}, round time)."""
    dl = {tr: float(np.quantile([t for t, x in zip(times, tiers) if x == tr], q)) for tr in set(tiers)}
    return dl, max(dl.values(), default=0.0)


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def evaluate(method, server, data, env, dist):
    stats = {m: [t.cpu().numpy() for t in class_stats(server.p[method.group(m)], method.arch(m), data)] for m in ORDER}
    acc = {m: rec for m, (rec, _) in stats.items()}
    f1 = {m: float(np.mean(np.where(r + p > 0, 2 * r * p / np.maximum(r + p, 1e-12), 0))) for m, (r, p) in stats.items()}
    model_acc = {m: float(v.mean()) for m, v in acc.items()}
    client = np.array([dist[c] @ acc[env.max_model[c]] for c in range(env.n)])
    worst = np.sort(client)[:max(1, env.n // 10)].mean()
    return {"acc_L1": model_acc["L1"], "acc_avg3": np.mean([model_acc[m] for m in ("L1", "M1", "S1")]),
            "f1_L1": f1["L1"], "f1_avg3": np.mean([f1[m] for m in ("L1", "M1", "S1")]),
            "client_mean": client.mean(), "client_worst10": worst, "client_std": client.std(),
            **{f"acc_{m}": v for m, v in model_acc.items()}}


def main():
    cfg = parse()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = f"{cfg.dataset}_a{cfg.alpha}_{cfg.method}{'_drop' if cfg.dropout else ''}_{cfg.agg}" \
          f"{'_' + cfg.tag if cfg.tag else ''}{'' if cfg.fold is None else f'_f{cfg.fold}'}_s{cfg.seed}"
    out = Path(cfg.out) / run
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    data = Data(cfg.dataset, cfg.data, dev, cfg.synthetic, cfg.fold)
    labels = data.ytr.cpu().numpy()
    parts = dirichlet_split(labels, cfg.clients, cfg.alpha, cfg.seed)
    idx = [torch.as_tensor(p, device=dev) for p in parts]
    dist = np.stack([np.bincount(labels[p], minlength=data.num_classes) / len(p) for p in parts])
    env = Env(cfg.clients, (4, 3, 3), cfg.seed)
    specs = build_specs(cfg.width)
    method = METHODS[cfg.method](cfg, specs, env)
    gen = torch.Generator().manual_seed(cfg.seed)
    server = Server({g: {k: v.to(dev) for k, v in init_params(specs["L1"], data.num_classes, method.heads, gen, data.in_ch).items()}
                     for g in method.groups}, method.beta, cfg.method == "rafl" and cfg.masked_momentum)
    any_p = next(iter(server.p.values()))
    size = {m: num_params(any_p, method.arch(m)) for m in ORDER}
    method.size = size
    cost = {m: (size[m] + sum(num_params(any_p, (s, len(s), (len(s) - 1,))) for s in method.students(m)))
            / size["L1"] for m in ORDER}
    rng = np.random.default_rng([cfg.seed, 3])
    st = {"round": 0, "counts": np.zeros(cfg.clients), "late": [], "history": [],
          "energy": 0.0, "wasted_energy": 0.0, "comm": 0.0, "sim_time": 0.0, "failures": 0, "l1_trained": 0,
          "trained": 0, "comm_waste": 0.0}

    ckpt = out / "ckpt.pt"
    if ckpt.exists() and not cfg.costs_only:
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        st, rng.bit_generator.state = c["st"], c["np_rng"]
        st.setdefault("comm_waste", float("nan"))   # runs from before comm_waste existed: fill via --costs-only
        server.load_state_dict(c["server"])
        method.load_state_dict(c["method"])
        env.load_state_dict(c["env"])
        torch.set_rng_state(c["torch_rng"].cpu())   # map_location moved it to the GPU
        if dev.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in c["cuda_rng"]])
        print(f"resumed {run} at round {st['round']}", flush=True)
    elif not cfg.costs_only:
        (out / "config.json").write_text(json.dumps(vars(cfg), indent=1))

    t0 = time.time()
    for r in range(st["round"] + 1, cfg.rounds + 1):
        env.step(r)
        updates, times, sel_tier, upd_tier = [], [], [], []
        for c, sent, trained in method.plan(st["counts"], rng):
            st["counts"][c] += 1
            t = env.train_time(c, cost[trained])
            times.append(t)
            sel_tier.append(env.tier[c])
            if env.fails(c, cfg.dropout):
                e = env.energy(c, t, size[sent])
                st["energy"] += e; st["wasted_energy"] += e; st["comm"] += size[sent]; st["failures"] += 1
                st["comm_waste"] += size[sent]   # model sent, nothing came back
                continue
            delta = None if cfg.costs_only else local_train(server.p[method.group(trained)], method.arch(trained), method.students(trained),
                                data, idx[c], cfg)
            method.feedback(c, sent, trained)
            st["energy"] += env.energy(c, t, size[sent] + size[trained])
            st["comm"] += size[sent] + size[trained]
            st["comm_waste"] += size[sent] - size[trained]   # part of the sent model the client pruned away
            st["l1_trained"] += trained == "L1"; st["trained"] += 1
            updates.append((method.group(trained), delta, float(len(parts[c])), t))
            upd_tier.append(env.tier[c])

        if cfg.costs_only:
            st["sim_time"] += (tier_deadlines(times, sel_tier, cfg.deadline_q)[1] if cfg.agg == "hybrid-tier" else
                               float(np.quantile(times, cfg.deadline_q)) if cfg.agg == "hybrid" else
                               float(np.mean(times)) if cfg.agg == "async" else max(times, default=0.0))
            st["round"] = r
            continue
        if cfg.agg == "async":   # FedAsync-style: apply each update on arrival, staleness-discounted
            for k, (g, d, w, _) in enumerate(sorted(updates, key=lambda u: u[3])):
                server.apply([(g, d, w)], scale=cfg.async_mix / (1 + k) ** 0.5)
            st["sim_time"] += float(np.mean(times)) if times else 0.0   # no barrier: server never waits for the slowest
            batch = []
        elif cfg.agg == "hybrid" and times:
            deadline = float(np.quantile(times, cfg.deadline_q))
            batch = [(g, d, w) for g, d, w, t in updates if t <= deadline]
            batch += [(g, d, w / (1 + cfg.stale_lambda)) for g, d, w in st["late"]]
            st["late"] = [(g, d, w) for g, d, w, t in updates if t > deadline]
            st["sim_time"] += deadline
        elif cfg.agg == "hybrid-tier" and times:   # each tier closes at its own deadline quantile
            dl, wait = tier_deadlines(times, sel_tier, cfg.deadline_q)
            on_time = [t <= dl[tr] for (_, _, _, t), tr in zip(updates, upd_tier)]
            batch = [(g, d, w) for (g, d, w, _), ok in zip(updates, on_time) if ok]
            batch += [(g, d, w / (1 + cfg.stale_lambda)) for g, d, w in st["late"]]
            st["late"] = [(g, d, w) for (g, d, w, _), ok in zip(updates, on_time) if not ok]
            plain = float(np.quantile(times, cfg.deadline_q))   # what plain hybrid would have marked late
            for tr, ok, (_, _, _, t) in zip(upd_tier, on_time, updates):
                for k, v in (("n_", 1), ("late_", not ok), ("hlate_", t > plain)):
                    st[k + tr] = st.get(k + tr, 0) + v
            st["sim_time"] += wait
        else:
            batch = [(g, d, w) for g, d, w, _ in updates]
            st["sim_time"] += max(times, default=0.0)
        if batch:
            server.apply(batch)
        st["round"] = r

        if r % cfg.eval_every == 0 or r == cfg.rounds:
            n = st["counts"]
            row = {"round": r, **evaluate(method, server, data, env, dist),
                   "jain_select": float(n.sum() ** 2 / (len(n) * (n ** 2).sum())),
                   "l1_share": st["l1_trained"] / max(1, st["trained"]),
                   **{k: st[k] for k in ("energy", "wasted_energy", "comm", "comm_waste", "sim_time", "failures")},
                   **{k: st[k] for k in sorted(st) if k.startswith(("n_", "late_", "hlate_"))},
                   "wall_s": time.time() - t0}
            st["history"].append({k: float(v) for k, v in row.items()})
            print(" | ".join(f"{k}={v:.4g}" for k, v in row.items() if not k.startswith(("acc_", "f1_")) or k in
                             ("acc_L1", "acc_avg3", "f1_avg3")), flush=True)
        if r % cfg.ckpt_every == 0 or r == cfg.rounds:
            save({"st": st, "np_rng": rng.bit_generator.state, "server": server.state_dict(),
                  "method": method.state_dict(), "env": env.state_dict(), "torch_rng": torch.get_rng_state(),
                  "cuda_rng": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None}, ckpt)

    if cfg.costs_only:   # verify the replay matches the trained run, then add comm_waste to its summary
        costs = {k: st[k] for k in ("energy", "comm", "comm_waste", "failures", "sim_time")}
        sp = out / "summary.json"
        old = json.loads(sp.read_text()) if sp.exists() else {}
        ok = bool(old) and all(abs(old[k] - costs[k]) <= 1e-6 * max(1.0, abs(old[k])) for k in ("energy", "comm", "failures"))
        if ok:
            old["comm_waste"] = costs["comm_waste"]
            sp.write_text(json.dumps(old, indent=1))
        print(f"{run}: replay {'MATCHES' if ok else 'DOES NOT MATCH'} the trained run; comm_waste={costs['comm_waste']:.4g}")
        return
    h = st["history"]
    tail = [x for x in h if x["round"] > (1 - cfg.tail) * cfg.rounds] or h[-1:]
    summary = {k: {"mean": float(np.mean([x[k] for x in tail])), "std": float(np.std([x[k] for x in tail]))}
               for k in h[-1] if k.startswith(("acc_", "f1_", "client_"))}
    summary.update({k: h[-1].get(k, st.get(k, float("nan"))) for k in ("jain_select", "l1_share", "energy",
                    "wasted_energy", "comm", "comm_waste", "sim_time", "failures")})   # .get: runs older than a metric
    (out / "history.json").write_text(json.dumps(h))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
