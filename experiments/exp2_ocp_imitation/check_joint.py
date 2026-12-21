"""Untimed reference derivatives and paired acados backward timing with identical initial conditions."""
import json
from types import SimpleNamespace

import imitation_learning as il
import numpy as np


def reference_vjp(s, ev, checkpoint, seed):
    theta, initial, it = checkpoint
    m = ev.model
    s.set_p_global_and_precompute_dependencies(theta)
    for field in ("lbx", "ubx"):
        s.constraints_set(0, field, initial)
    s.load_iterate_from_flat_obj(it)
    if s.setup_qp_matrices_and_factorize():
        raise RuntimeError("reference factorization failed")
    x, u = il.unpack(seed[:ev.N*(m.nx+m.nu)+m.nx], m, ev.N)
    (gt,) = s.eval_adjoint_solution_sensitivity(
        [(k, v[:, None]) for k, v in enumerate(x)], [(k, v[:, None]) for k, v in enumerate(u)])
    full = s.eval_solution_sensitivity(list(range(ev.N+1)), with_respect_to="initial_state")
    gx = np.einsum("ki,kij->j", x, full["sens_x"]) + np.einsum("ki,kij->j", u, full["sens_u"])
    return gt, gx


def check(name):
    args = SimpleNamespace(N=40, dt=.05, forward_tolerance=1e-8, forward_max_iterations=500,
                           command="closed-loop", closed_loop_steps=50)
    ev = il.Evaluator(il.models.build(name), args)
    joint = il.make_adapter("acados", ev, args)
    other = il.make_adapter("acados", ev, SimpleNamespace(**{**vars(args), "command": "run"}))
    theta = np.load(il.ROOT/"results"/"closed_loop"/name/"Ours"/"seed_002"/"initial_theta.npy")
    with np.load(il.ROOT/"data"/(name+"_closed_loop_50.npz")) as f:
        data = {k: f[k] for k in ("initial", "X", "U")}
    try:
        single = joint.adjoint_vjp
        def ref(it, rhs):
            return reference_vjp(other.sensitivity_solver, ev, it, rhs)
        # Same reverse chain for both. Only the local VJP changes.
        times = {"single": [], "columns": []}
        results = {}
        for rep in range(6):
            order = [("single", single), ("columns", ref)]
            for key, action in (order if rep % 2 == 0 else reversed(order)):
                joint.adjoint_vjp = action
                r = il.closed_loop_rollout(ev, data, joint, theta, args, True)
                results[key] = r["gradient"]
                if rep:
                    times[key].append(float(np.mean([v["backward_ms"] for v in r["records"]])))
            np.testing.assert_allclose(results["single"], results["columns"], rtol=1e-7, atol=1e-9)
        joint.adjoint_vjp = single
        direction = np.arange(1., theta.size+1)
        direction /= np.linalg.norm(direction)
        h = 1e-4
        def loss(t):
            return il.closed_loop_rollout(ev, data, joint, t, args, False)["loss"]
        fd = (loss(theta+h*direction)-loss(theta-h*direction))/(2*h)
        analytic = float(results["single"]@direction)
        np.testing.assert_allclose(analytic, fd, rtol=1e-4, atol=1e-7)
        return dict(acados_version=joint.runtime_details["acados_version"], task=name, epoch=0, steps=50, backward_ms_per_step=times,
                    single_gradient=results["single"].tolist(), columns_gradient=results["columns"].tolist(),
                    directional_gradient=analytic, centered_difference=fd, h=h)
    finally:
        joint.close()
        other.close()


if __name__ == "__main__":
    il._pin_to_single_p_core()
    dst = il.ROOT/"regenerated"/"single_adjoint"
    dst.mkdir(parents=True, exist_ok=True)
    for name in il.models.NAMES:
        row = check(name)
        print(row, flush=True)
        (dst/f"check_{name}.json").write_text(json.dumps(row, indent=2)+"\n")
