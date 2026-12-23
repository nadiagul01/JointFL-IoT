#!/usr/bin/env python3
"""Fast checks (no download): model invariants, aggregation, every method, exact resume."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from fl.model import ORDER, build_specs, init_params, nested, num_params
from fl.server import Server


def check_model():
    for width in (1, 2):
        specs = build_specs(width)
        p = init_params(specs["L1"], 10, (7,), torch.Generator().manual_seed(0))
        sizes = [num_params(p, (specs[m], 8, (7,))) for m in ORDER]
        assert sizes == sorted(set(sizes)), f"model sizes not increasing: {dict(zip(ORDER, sizes))}"
        assert all(c % 4 == 0 for ch in specs.values() for c in ch), "widths must be multiples of 4"
        for t in "SM":
            assert nested(specs[f"{t}1"], specs["L1"]) and nested(specs["S3"], specs["M3"])
        print("sizes", dict(zip(ORDER, sizes)))


def check_aggregation():
    s = Server({"all": {"w": torch.zeros(4, 4)}})
    s.apply([("all", {"w": torch.ones(2, 2)}, 1.0), ("all", {"w": 3 * torch.ones(4, 4)}, 1.0)])
    w = s.p["all"]["w"]
    assert torch.allclose(w[:2, :2], torch.full((2, 2), 2.0)) and torch.allclose(w[3, 3], torch.tensor(3.0))


def run(out, *args):
    cmd = [sys.executable, "run.py", "--synthetic", "--clients", "10", "--frac", "0.3", "--epochs", "1",
           "--eval-every", "1", "--ckpt-every", "1", "--out", out, *args]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(next(Path(out).glob("*/summary.json")).read_text())


if __name__ == "__main__":
    check_model()
    check_aggregation()
    for m in ["fedavg", "heterofl", "decoupled", "scalefl", "fedcs", "adaptivefl", "rafl"]:
        for extra in ([], ["--dropout", "--agg", "hybrid"], ["--dropout", "--agg", "async"]):
            with tempfile.TemporaryDirectory() as d:
                print(m, *extra, "acc_L1=%.3f" % run(d, "--method", m, "--rounds", "2", *extra)["acc_L1"]["mean"])
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        full = run(a, "--rounds", "3", "--dropout", "--agg", "hybrid")
        run(b, "--rounds", "2", "--dropout", "--agg", "hybrid")
        resumed = run(b, "--rounds", "3", "--dropout", "--agg", "hybrid")
        assert all(full[k] == resumed[k] for k in ("acc_L1", "energy", "comm")), "resume mismatch"
    with tempfile.TemporaryDirectory() as d:
        learned = run(d, "--rounds", "6", "--epochs", "3", "--frac", "1", "--alpha", "100")["acc_L1"]["mean"]
        assert learned > 0.3, f"not learning: {learned}"
    # Widar (22x20x20 inputs, 9 classes): every method runs, both model widths, and the model learns
    for m in ["fedavg", "heterofl", "decoupled", "scalefl", "fedcs", "adaptivefl", "rafl"]:
        for w in ("1", "2"):
            with tempfile.TemporaryDirectory() as d:
                r = run(d, "--dataset", "widar", "--width", w, "--method", m, "--rounds", "2", "--dropout", "--agg",
                        "hybrid" if m == "rafl" else "sync")
                print("widar", m, "width", w, "acc_L1=%.3f" % r["acc_L1"]["mean"])
    with tempfile.TemporaryDirectory() as d:
        learned = run(d, "--dataset", "widar", "--rounds", "6", "--epochs", "3", "--frac", "1",
                      "--alpha", "100")["acc_L1"]["mean"]
        assert learned > 0.3, f"widar: not learning: {learned}"
        print("widar learning check acc_L1=%.3f" % learned)
    # UT-HAR (1x250x90 inputs, 7 classes): every method runs, both model widths, and the model learns
    for m in ["fedavg", "heterofl", "decoupled", "scalefl", "fedcs", "adaptivefl", "rafl"]:
        for w in ("1", "2"):
            with tempfile.TemporaryDirectory() as d:
                r = run(d, "--dataset", "uthar", "--width", w, "--method", m, "--rounds", "2", "--dropout", "--agg",
                        "hybrid" if m == "rafl" else "sync")
                print("uthar", m, "width", w, "acc_L1=%.3f" % r["acc_L1"]["mean"])
    with tempfile.TemporaryDirectory() as d:
        learned = run(d, "--dataset", "uthar", "--rounds", "6", "--epochs", "3", "--frac", "1",
                      "--alpha", "100")["acc_L1"]["mean"]
        assert learned > 0.3, f"uthar: not learning: {learned}"
        print("uthar learning check acc_L1=%.3f" % learned)
    print("ALL TESTS PASSED")
