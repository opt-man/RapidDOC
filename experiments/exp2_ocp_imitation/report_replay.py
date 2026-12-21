"""Validate matched policies and summarize three complete passes without pooling steps."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import imitation_learning as il

KEYS = ("forward_ms", "backward_ms", "total_ms")
ROOT = il.ROOT/"results"/"single_adjoint"


def observations(root, mode, task, method):
    passes = []
    for rep in (1, 2, 3):
        path = root/f"pass{rep}"/f"{mode}_{task}_{method}.json"
        rec = json.loads(path.read_text())
        if (rec["protocol"], rec["mode"], rec["task"], rec["method"]) != (
                il.TIMING_PROTOCOL, mode, task, method):
            raise ValueError(f"unexpected metadata in {path}")
        if method == "acados" and rec.get("acados_version") != "0.5.1":
            raise ValueError(f"wrong acados release in {path}")
        rows = rec["observations"]
        closed = mode == "closed_loop"
        epochs = list(range(0, 501, 125) if closed else range(0, 801, 200))
        if [r["epoch"] for r in rows] != epochs:
            raise ValueError(f"incomplete replay {path}")
        source = il.ROOT/"results"/mode/task/"Ours"/"seed_002"/"history.csv"
        data = il.ROOT/"data"/(task+("_closed_loop_50" if closed else "")+".npz")
        if il.digest(source) != rec["history_sha256"] or il.digest(data) != rec["data_sha256"]:
            raise ValueError(f"input checksum mismatch in {path}")
        with source.open() as f:
            expected = list(csv.DictReader(f))
        for r in rows:
            if "error" in r or r["steps"] != (50 if closed else 32):
                raise ValueError(f"incomplete pass {path} epoch {r['epoch']}")
            if r["theta"] != json.loads(expected[r["epoch"]]["theta"]):
                raise ValueError(f"policy mismatch {path}")
            if not np.isfinite(r["gradient"]).all() or not all(
                    np.isfinite(r[k]) and r[k] > 0 for k in KEYS):
                raise ValueError(f"invalid observation {path}")
            np.testing.assert_allclose(r["total_ms"], r["forward_ms"]+r["backward_ms"])
            if method == "Ours" and not 0 <= r["max_residual"] <= 1e-6:
                raise ValueError(f"invalid residual {path}")
        passes.append(rows)
    return passes


def times(passes):
    return {k: np.median([[r[k] for r in rows] for rows in passes], axis=0) for k in KEYS}


def summarize(root):
    for mode in ("closed_loop", "open_loop"):
        for task in il.models.NAMES:
            ref = observations(root, mode, task, "acados")
            for method in il.DEFAULT_METHODS:
                passes = observations(root, mode, task, method)
                errors = []
                for a, b in zip(passes, ref):
                    for x, y in zip(a, b):
                        errors.append(np.linalg.norm(np.subtract(x["gradient"], y["gradient"])) /
                                      max(np.linalg.norm(y["gradient"]), 1e-15))
                row = dict(mode=mode, task=task, method=method, max_rel_grad_vs_acados=max(errors))
                for k, values in times(passes).items():
                    row[k], row[k+"_q25"], row[k+"_q75"] = np.percentile(values, [50, 25, 75])
                yield row


def plot(rows, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.65), sharey=True)
    fig.subplots_adjust(left=.102, right=.955, top=.72, bottom=.23, wspace=.18)
    fig.text(.02, .91, "Closed-loop MPC   /   Time per step", fontsize=15, weight="bold")
    fig.text(.02, .82, "Five shared policies per task, three passes each. Lines span the middle 50% of policy times.", color="#42556b")
    for ax, key, title in zip(axes, KEYS, ("Forward", "Backward", "Total")):
        for i, method in enumerate(il.DEFAULT_METHODS):
            data = [r for r in rows if r["mode"] == "closed_loop" and r["method"] == method]
            color = il.METHOD_COLORS[method]
            y = np.arange(3)*5+i
            x = np.array([r[key] for r in data])
            ax.hlines(y, [r[key+"_q25"] for r in data], [r[key+"_q75"] for r in data],
                      color=color, lw=2)
            ax.scatter(x, y, color=color, s=30, label=il.method_display_name(method), zorder=3)
            for ix, iy, r in zip(x, y, data):
                ax.annotate(f"{ix:.2f}", (r[key+"_q75"], iy), xytext=(6, -3),
                            textcoords="offset points", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(.15, 110)
        ax.set_xticks([.2, .5, 1, 2, 5, 10, 20, 50])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
        ax.set_title(title+" (ms)", fontsize=11)
        ax.set_yticks([1.5, 6.5, 11.5], ["CartPole","Quadrotor","Robot Arm"])
        ax.set_ylim(13.7, -.8)
        ax.grid(axis="x", color="#e7ebef")
        ax.tick_params(which="both", length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=4, frameon=False, bbox_to_anchor=(.5, .015))
    for ext in ("png","svg","pdf"):
        fig.savefig(root/f"closed_loop_timing.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=il.ROOT/"regenerated")
    args = parser.parse_args()
    records = list(summarize(args.input))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/"timing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    plot(records, args.output)
