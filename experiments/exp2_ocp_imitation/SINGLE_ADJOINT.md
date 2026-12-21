# Scalar-loss timing correction

[Issue 1](https://github.com/opt-man/RapidDOC/issues/1) identified extra initial-state solves in the acados comparison. The release keeps **acados v0.5.1**. The frozen seed-2 histories record the earlier implementation. Use [timing.csv](results/single_adjoint/timing.csv) for the revised times.

## One seed per MPC step

The old closed-loop driver propagated a state Jacobian. At each step it requested one loss seed and one seed per control component. acados also computed one initial-state sensitivity per state component. The revised driver saves the forward solutions and differentiates the sum of losses in reverse time. It divides by the number of steps once at the end.

Let the OCP trajectory be w(x, theta), the applied control be u = E w, and the plant be f(x,u,theta). With incoming plant adjoint v, the trajectory seed is the local loss gradient plus E transpose times f_u transpose times v. One vector-Jacobian product returns both parameter and state contributions. Add the direct plant contributions f_theta transpose times v and f_x transpose times v. The terminal plant adjoint is zero.

The acados forward OCP retains the original initial-state bounds. In the exact sensitivity solver, y_k = x_k - x_init, y_0 = 0 and the global parameters are [theta, x_init]. The translated dynamics subtract x_init from their output. The pullback adds the sum of the state seeds because x_k = y_k + x_init. The implementation transfers the primal and dual iterate, factors once and calls the adjoint API with one column. Only [check_joint.py](check_joint.py) forms the old initial-state Jacobian for validation.

RapidDOC retains a separate native solver per step to preserve the last factorization. This increases memory with rollout length. CasADi keeps reverse inputs. SafePDP uses its native full sensitivities.

## Paired acados check

At epoch 0 we compared the same reverse chain with two local derivative implementations. Each number is the median over five timed 50-step rollouts after warm-up, in ms per MPC step. The order alternated. The reference uses one adjoint plus the explicit state columns. It isolates the state-column overhead and differs from the original multi-seed training driver.

| Task | With state columns | Joint adjoint | Relative gradient difference |
|---|---:|---:|---:|
| CartPole | 2.922 | 0.981 | 5.90e-16 |
| Quadrotor | 3.947 | 1.018 | 1.31e-16 |
| Robot Arm | 1.965 | 0.956 | 8.39e-12 |

The joint gradient also passed a centered directional difference check with step 1e-4 on each task. The largest relative discrepancy was 6.55e-8. Raw gradients and repetitions are in the three check files under [results/single_adjoint](results/single_adjoint).

## Timing replay

![Forward, backward and total time](figures/closed_loop_timing.png)

Use the five equally spaced policies from the original RapidDOC histories, including the initial and final policies. Each method sees the same weights and demonstrations. Each open-loop batch starts from the common initial guesses for the 32 training examples. Each closed-loop batch starts from the supplied initial state and shifts the last plan for 50 steps. Different solvers can produce slightly different realized states.

For each of three passes, warm up with one complete batch per task and method. Average elapsed time per step within a batch. Take the median of the three passes for each policy and the median across the five policies. Quartiles describe variation over policies. Compute the total before taking medians. The results describe these policies on a single desktop CPU thread, with no significance claim for small differences.

The forward timer covers the adapter call, retaining the iterate, unpacking and the loss seed. Backward includes iterate restore, exact sensitivity setup and factorization where required, cache extraction, linear solves, residual checks, gradient contraction and plant chain rule. One-time construction, simulation, margin checks, shifting the guess, training updates and file I/O are excluded. Figure 3 combines archived losses with replay timings. Figure 4 contains only archived learning curves and policy traces.

Differences between backends include nonlinear solution and derivative-model differences. Across the closed-loop replay, the largest relative gradient difference against acados was below 7e-6. In open loop the largest was 2.92% for CasADi on Robot Arm. The CSV records these differences. This is a separate comparison from the paired check above.

## Reproduction

Configure the external libraries in [EXPERIMENT.md](EXPERIMENT.md). Use separate processes for the four backends, especially when their BLASFEO builds differ. Run from this directory with Python 3.13, CasADi 3.8.0 and the matching acados v0.5.1 template. The measurements used MSVC Release x64, GENERIC BLASFEO and HPIPM, OpenMP disabled for acados, and logical CPU 0 on an Intel Core i5-14600KF.

```powershell
python check_joint.py
foreach ($i in 1..3) {
    foreach ($method in "Ours","SafePDP","CasADi","acados") {
        python replay.py $method --output "regenerated/single_adjoint/pass$i"
        if ($LASTEXITCODE -ne 0) { throw "Incomplete replay" }
    }
}
python report_replay.py --input regenerated/single_adjoint
python imitation_learning.py plot --replay-dir regenerated/single_adjoint
```

To regenerate the published plots from the stored passes, run `python report_replay.py` and `python imitation_learning.py plot`. Originals remain under results. The replay uses full batches at five checkpoints and does not rerun the 800 or 500 training updates.

## Separate residual check

During development, the independent RapidDOC check rejected Robot Arm residuals of 4.2060e-5 and 3.7968e-5 in two preliminary runs. A repeated Quadrotor run reported an internal zero with an independent 1.2118e-6. A diagnostic build that filled new packed buffers with NaNs reproduced a false zero on Robot Arm (independent residual 5.1081e-5). This demonstrates a failure mechanism without identifying the precise contents of earlier allocations.

The native code initializes packed storage and rejects nonfinite residual norms before taking a maximum. The tolerance stayed at 1e-6. The independent check remained enabled. [Ten additional fresh processes](results/single_adjoint/residual_checks.csv) covered 7,500 closed-loop steps with maximum relative residual 9.88e-7. These development checks are separate from the three final timing passes.
