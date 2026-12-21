"""acados exact-Hessian sensitivity with one adjoint per scalar loss."""
from dataclasses import replace
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["OMP_DYNAMIC"] = "FALSE"

import casadi as ca
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TIMING_PROTOCOL = "wall-single-adjoint-v2"
_DLL_DIRECTORIES = []


def _runtime(args):
    filename = ("acados.dll" if os.name == "nt" else
                "libacados.dylib" if sys.platform == "darwin" else "libacados.so")
    runtime_root = (getattr(args, "acados_root", None)
                    or os.environ.get("IMITATION_ACADOS_ROOT")
                    or os.environ.get("ACADOS_SOURCE_DIR"))
    if not runtime_root:
        raise RuntimeError("Set IMITATION_ACADOS_ROOT or --acados-root to an external install")
    prefix = Path(runtime_root).expanduser().absolute()
    binary = prefix / ("bin" if os.name == "nt" else "lib")
    library_path = binary / filename
    if not library_path.is_file():
        raise RuntimeError(f"acados private runtime missing: {library_path}; "
                           "build it first or set IMITATION_ACADOS_ROOT")
    os.environ["ACADOS_SOURCE_DIR"] = str(prefix)
    if os.name == "nt":
        os.environ["PATH"] = str(binary) + os.pathsep + os.environ.get("PATH", "")
        _DLL_DIRECTORIES.append(os.add_dll_directory(str(binary)))
    library = ct.CDLL(str(library_path))
    template = (getattr(args, "acados_template_dir", None)
                or os.environ.get("IMITATION_ACADOS_TEMPLATE_DIR"))
    if template is None:
        candidate = prefix / "interfaces" / "acados_template"
        template = candidate if candidate.is_dir() else None
    if template is not None:
        template = Path(template).resolve()
        if not (template / "acados_template" / "__init__.py").is_file():
            raise RuntimeError(f"acados_template source missing: {template}")
        sys.path.insert(0, str(template))
    try:
        import acados_template
    except ImportError as error:
        raise RuntimeError("matching acados_template is required for offline source generation") from error
    return prefix, library_path, library, acados_template


def _make_ocp(ev, args, prefix, name, sensitivity, template):
    """Translate the canonical model directly; no state or cost transcription."""
    m, N = ev.model, ev.N
    ocp = template.AcadosOcp(acados_path=str(prefix))
    model = ocp.model
    model.name, model.x, model.u = name, m.x, m.u
    # All learned weights are global; dt is fixed at construction.
    theta = ca.SX.sym("theta", m.d)
    p = ca.vertcat(theta, ev.dt)
    replace = lambda expr: ca.substitute(expr, m.parameters, p)
    model.p_global = theta
    model.disc_dyn_expr = replace(m.dynamics)
    model.cost_expr_ext_cost = replace(m.running)
    model.cost_expr_ext_cost_e = replace(m.terminal)
    model.con_h_expr_0 = replace(m.margins)
    model.con_h_expr = replace(m.margins)
    model.con_h_expr_e = replace(m.terminal_margins)
    ocp.p_global_values = np.asarray(m.teacher_theta, dtype=np.float64)
    ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"
    ocp.constraints.x0 = np.asarray(m.initial_center, dtype=np.float64)
    # HPIPM represents one-sided bounds using the official infinity sentinel.
    from acados_template.utils import ACADOS_INFTY
    for suffix, count in (("_0", m.margins.numel()), ("", m.margins.numel()),
                          ("_e", m.terminal_margins.numel())):
        setattr(ocp.constraints, "lh"+suffix, np.zeros(int(count)))
        setattr(ocp.constraints, "uh"+suffix, np.full(int(count), ACADOS_INFTY))
    o = ocp.solver_options
    o.N_horizon, o.tf = N, N*ev.dt
    o.cost_scaling = np.ones(N+1)  # same sum; no additional dt scaling
    o.integrator_type, o.nlp_solver_type = "DISCRETE", "SQP"
    o.hessian_approx = "EXACT"
    o.regularize_method = "NO_REGULARIZE" if sensitivity else "MIRROR"
    o.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    o.qp_solver_cond_N = N
    o.qp_solver_ric_alg = o.qp_solver_cond_ric_alg = 0
    o.nlp_solver_max_iter = int(args.forward_max_iterations)
    o.nlp_solver_tol_stat = o.nlp_solver_tol_eq = float(args.forward_tolerance)
    o.nlp_solver_tol_ineq = o.nlp_solver_tol_comp = float(args.forward_tolerance)
    qp_tol = min(float(args.forward_tolerance)*0.01, 1e-10)
    o.qp_solver_tol_stat = o.qp_solver_tol_eq = qp_tol
    o.qp_solver_tol_ineq = o.qp_solver_tol_comp = qp_tol
    o.qp_solver_iter_max = 100
    o.globalization = "FIXED_STEP"
    o.with_solution_sens_wrt_params = sensitivity
    o.solution_sens_qp_t_lam_min = 1e-9
    if sensitivity and getattr(args, "command", "") == "closed-loop":
        # Translate all shooting states by the same x_init, keeping y_0=0.
        # The physical state is y_k+x_init, including at the terminal node.
        initial = ca.SX.sym("initial", m.nx)
        model.p_global = ca.vertcat(theta, initial)
        for field in ("disc_dyn_expr", "cost_expr_ext_cost", "cost_expr_ext_cost_e",
                      "con_h_expr_0", "con_h_expr", "con_h_expr_e"):
            setattr(model, field, ca.substitute(getattr(model, field), m.x, m.x+initial))
        model.disc_dyn_expr -= initial
        ocp.p_global_values = np.r_[m.teacher_theta, m.initial_center]
        ocp.constraints.x0 = np.zeros(m.nx)
    return ocp


class Acados:
    """SafePDP-compatible native adjoint, with complete closed-loop chain rule."""

    timing_protocol = TIMING_PROTOCOL
    derivative_backend = "acados exact HPIPM adjoint and initial-state sensitivities"

    def __init__(self, ev, args):
        self.ev, self.args = ev, args
        prefix, library_path, library, template = _runtime(args)
        manifest = prefix/"build_manifest.json"
        if manifest.is_file():
            version = json.loads(manifest.read_text()).get("acados_version")
            if version and version != "0.5.1":
                raise ValueError(f"Benchmark requires acados 0.5.1, got {version}")
        m, N = ev.model, ev.N
        self.primal_size = N*(m.nx+m.nu)+m.nx
        self.joint = getattr(args, "command", "") == "closed-loop"
        self.checkpoint = None
        cache = Path(getattr(args, "acados_cache_dir", None)
                     or Path.home()/".fatrop_factor_reuse"/"imitation_acados").resolve()
        identity = {
            "joint": self.joint, "acados_version": "0.5.1",
            "adapter": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model": hashlib.sha256((ROOT/"imitation_models.py").read_bytes()).hexdigest(),
            "library": str(library_path),
            "library_sha256": hashlib.sha256(library_path.read_bytes()).hexdigest(),
            "template": str(template.__file__), "casadi": ca.__version__,
            "problem": m.name, "N": N, "dt": ev.dt,
            "tolerance": args.forward_tolerance,
            "max_iterations": args.forward_max_iterations,
        }
        tag = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
        self.solvers = []
        for sensitivity in (False, True):
            name = f"il_ac_{m.name}_{tag}_{'sens' if sensitivity else 'fwd'}"
            folder = cache/name
            folder.mkdir(parents=True, exist_ok=True)
            ocp = _make_ocp(ev, args, prefix, name, sensitivity, template)
            ocp.code_export_directory = str(folder/"code")
            json_file = folder/(name+".json")
            builder = None
            if os.name == "nt":
                builder = template.ocp_get_default_cmake_builder()
                builder.generator, builder.host = "Visual Studio 17 2022", "x64"
                builder.build_dir = str(folder/"build")
            from acados_template.utils import get_shared_lib_ext, get_shared_lib_prefix
            generated = Path(ocp.code_export_directory)/(
                f"{get_shared_lib_prefix()}acados_ocp_solver_{name}{get_shared_lib_ext()}")
            build = not (generated.is_file() and json_file.is_file())
            solver = template.AcadosOcpSolver(
                ocp, json_file=str(json_file), generate=build, build=build,
                cmake_builder=builder, verbose=False)
            if solver.acados_lib._handle != library._handle:
                raise RuntimeError("acados capsule and requested runtime loaded different libraries")
            self.solvers.append(solver)
        self.forward_solver, self.sensitivity_solver = self.solvers
        self.runtime_details = dict(identity, derivative_backend=self.derivative_backend)

    def forward(self, theta, initial, guess):
        from imitation_learning import pack, unpack
        f, m = self.forward_solver, self.ev.model
        self.checkpoint = None
        f.set_p_global_and_precompute_dependencies(theta)
        f.constraints_set(0, "lbx", initial)
        f.constraints_set(0, "ubx", initial)
        f.reset()
        X, U = unpack(guess, m, self.ev.N)
        f.set_flat("x", X.ravel())
        f.set_flat("u", U.ravel())
        status = f.solve()
        if status:
            raise RuntimeError(f"acados forward failed (status={status})")
        it = f.store_iterate_to_flat_obj()
        self.checkpoint = (theta.copy(), initial.copy(), it)
        return pack(it.x.reshape(-1, m.nx), it.u.reshape(-1, m.nu))

    def adjoint_vjp(self, checkpoint, rhs):
        from imitation_learning import unpack
        theta, initial, it = checkpoint
        s, m = self.sensitivity_solver, self.ev.model
        if self.joint:
            it = replace(it, x=(it.x.reshape(-1, m.nx)-initial).ravel())
        s.set_p_global_and_precompute_dependencies(np.r_[theta, initial] if self.joint else theta)
        s.load_iterate_from_flat_obj(it)
        status = s.setup_qp_matrices_and_factorize()
        if status:
            raise RuntimeError(f"acados sensitivity factorization failed (status={status})")
        gx, gu = unpack(rhs[:self.primal_size], m, self.ev.N)
        sx = [(k, v[:, None]) for k, v in enumerate(gx)]
        su = [(k, v[:, None]) for k, v in enumerate(gu)]
        (grad,) = s.eval_adjoint_solution_sensitivity(sx, su)
        # Pull back the explicit x_init in x_k = y_k + x_init as well.
        return grad[:m.d], grad[m.d:]+gx.sum(axis=0) if self.joint else None

    def gradient(self, rhs):
        grad, _ = self.adjoint_vjp(self.checkpoint, rhs)
        return grad, np.nan, np.nan, np.nan

    def close(self):
        self.checkpoint = None
        self.solvers.clear()
        self.forward_solver = self.sensitivity_solver = None
