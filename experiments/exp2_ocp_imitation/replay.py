"""Repeat scalar gradients at common frozen policies. Run one backend per process."""
import argparse
import csv
import json
import platform
from pathlib import Path
from types import SimpleNamespace

import imitation_learning as il
import numpy as np


def batch(ev, data, adapter, theta, args):
    if args.command == "closed-loop":
        return il.closed_loop_rollout(ev, data, adapter, theta, args, True)
    samples = [il.evaluate(ev, adapter, theta, x, ev.guess(x), data["X"][i], data["U"][i], args)
               for i, x in enumerate(data["initial"][:32])]
    loss, gradient, _, records = zip(*samples)
    return dict(loss=np.mean(loss), gradient=np.mean(gradient, axis=0), records=records)


def run(problem, mode, method, out, points=5):
    closed = mode == "closed_loop"
    args = SimpleNamespace(command="closed-loop" if closed else "run", N=40, dt=0.05,
                           forward_tolerance=1e-8, forward_max_iterations=500, tolerance=1e-6,
                           max_iterations=200, casadi_active_tolerance=1e-6, closed_loop_steps=50)
    ev = il.Evaluator(il.models.build(problem), args)
    source = il.ROOT/"results"/mode/problem/"Ours"/"seed_002"/"history.csv"
    with source.open() as f:
        rows = list(csv.DictReader(f))
    path = il.ROOT/"data"/(problem+("_closed_loop_50" if closed else "")+".npz")
    with np.load(path) as archive:
        data = {k: archive[k] for k in ("initial", "X", "U")}
    adapter = il.make_adapter(method, ev, args)
    output = out/f"{mode}_{problem}_{method}.json"
    observations = []
    meta = dict(protocol=il.TIMING_PROTOCOL, task=problem, mode=mode, method=method,
                data_sha256=il.digest(path), history_sha256=il.digest(source),
                python=platform.python_version(), casadi=il.ca.__version__, numpy=np.__version__,
                acados_version=getattr(adapter, "runtime_details", {}).get("acados_version"),
                library_sha256=getattr(adapter, "runtime_details", {}).get("library_sha256"),
                observations=observations)
    try:
        # Warm up a full rollout/batch. Every timed replay restarts from the same guesses.
        batch(ev, data, adapter, np.array(json.loads(rows[0]["theta"])), args)
        for i in np.linspace(0, 500 if closed else 800, points, dtype=int):
            theta = np.array(json.loads(rows[i]["theta"]))
            obs = dict(epoch=int(i), theta=theta.tolist())
            observations.append(obs)
            try:
                result = batch(ev, data, adapter, theta, args)
                records = result["records"]
                obs.update(loss=float(result["loss"]), gradient=result["gradient"].tolist(),
                           steps=len(records), min_margin=float(min(r["min_margin"] for r in records)))
                for key in ("forward_ms", "backward_ms", "total_ms"):
                    obs[key] = float(np.mean([r[key] for r in records]))
                if method == "Ours":
                    obs["max_residual"] = float(max(r["max_relative_residual"] for r in records))
                print(mode, problem, method, i, obs["loss"], obs["total_ms"], flush=True)
            except Exception as exc:
                obs["error"] = str(exc)
                print("FAILED", problem, method, i, str(exc), flush=True)
            output.write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    finally:
        adapter.close()
    return not any("error" in row for row in observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=il.DEFAULT_METHODS)
    parser.add_argument("--problems", nargs="+", default=il.models.NAMES, choices=il.models.NAMES)
    parser.add_argument("--modes", nargs="+", default=["closed_loop", "open_loop"],
                        choices=["closed_loop", "open_loop"])
    parser.add_argument("--output", type=Path, default=il.ROOT/"regenerated"/"single_adjoint")
    opt = parser.parse_args()
    il._pin_to_single_p_core()
    opt.output.mkdir(parents=True, exist_ok=True)
    success = True
    for mode in opt.modes:
        for name in opt.problems:
            success &= run(name, mode, opt.method, opt.output)
    raise SystemExit(0 if success else 1)
