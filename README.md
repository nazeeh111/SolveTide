# SolveTide

**Change a design. Recompute the field. Check the equations.**

An installable CPU runtime for sparse heat and linear-elasticity solves, implicit objective gradients and bounded memory reuse across design edits. A local field editor and a separately installed inverse-design application use the same public API.

This is a numerical research preview. The trained joint-memory policy is **disabled by development validation**; ordinary warm starts are the default. Recycling, implicit differentiation and residual checking are established methods. SolveTide does not establish a general acceleration or real-time breakthrough.

<picture>
  <source media="(max-width: 640px)" srcset="docs/presentation/field-edit-mobile.svg">
  <img src="docs/presentation/field-edit.svg" alt="Actual heat-editor exports before and after a top-right conductivity contrast edit from 2.00 to 2.10, with shared temperature limits and a separately scaled signed field difference. Both fields retain 441 nodes and 800 triangles.">
</picture>

**The changed coefficient is local. The solve is global.** A real +5% edit in the
field editor recomputes the temperature and implicit sensitivities. These actual
exports preserve the mesh, field values and sparse equations. A separate
standard-library reader recomputes the stored forward residual; the richer CLI
artifact also carries its adjoint and parameter derivatives.

[Check a design](#check-a-design) · [Follow this edit and inspect the data](docs/presentation/README.md) · [Reopen the evidence bundle](docs/presentation/field-evidence.zip) · [Current desktop workspace](docs/presentation/workspace-current.png) · [Phone workspace](docs/presentation/workspace-mobile.png)

<details><summary>Earlier field-editor capture</summary>

![Earlier actual field editor capture](docs/studio.jpg)

</details>

[Watch the 15-second browser replay](https://github.com/nazeeh111/SolveTide/releases/download/v0.1.0/solvetide-0.1.0-demo.mp4). Pauses are edited; it is not a real-time benchmark.

## Run locally

Python 3.12+. No account, API key or network access is needed after installing dependencies.

```sh
git clone https://github.com/nazeeh111/SolveTide.git
cd SolveTide
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
solvetide studio
```

Open `http://127.0.0.1:8765`. The server binds only to loopback and loads no external assets. Adjust the conductivity/elastic modulus, local material contrast, source/load or supported boundary value, then compute. Inspect true residuals, backward error, gradients, memory and cache events. Changing controls marks the old picture stale and disables export. The editor includes an invalidating mesh edit, a one-iteration failure and a fresh sparse-direct fallback.

The [v0.1.0 release](https://github.com/nazeeh111/SolveTide/releases/tag/v0.1.0) is a historical snapshot; its wheel does not contain the later checker changes described here. Release assets and source are described in [the reproduction guide](docs/reproducibility.md).

## Use the runtime

A gradient describes how the objective changes with a parameter. The adjoint is an auxiliary transpose-system solve used to compute those sensitivities.

```python
from solvetide import assemble, Runtime, SolverConfig

runtime = Runtime(SolverConfig(strategy="joint", memory_budget=12))
for contrast in (2.0, 2.1):
    system = assemble("heat", n=24, parameters={"contrast": contrast})
    forward = runtime.solve(system)
    sensitivity = runtime.gradient(system, forward, target=0.12)
    if not sensitivity.accepted:
        raise RuntimeError(sensitivity.status)
    print(sensitivity.objective, sensitivity.gradient)
```

`assemble("elasticity", ...)` uses the same solver and gradient interfaces. The supported assemblers establish positive definiteness using positive materials and prescribed boundaries. External matrices require a caller-established SPD contract. SPD means symmetric positive definite, the mathematical condition required by the conjugate-gradient method.

```sh
solvetide solve --family heat --n 24 --contrast 2 --output result.json
solvetide verify result.json
# A separate standard-library implementation can check the stored equations:
python solvetide/checker.py result.json
```

## Check a design

**Does the field match your design?** These two saved heat problems differ
only in their top-right conductivity contrast. Both satisfy their own equations. Try the same
[design file](examples/heat-design.json) against each from the repository root
using the installed development version.

```sh
solvetide verify examples/results-v0.1.0/heat-contrast-2.0.json --expect examples/heat-design.json --portable
solvetide verify examples/results-v0.1.0/heat-contrast-2.1.json --expect examples/heat-design.json --portable
```

The archived examples use `--portable` because finite-element assembly can
round differently across machines. The default check requires exact agreement.
Portable mode reports each section with numerical differences and requires the
saved hashes to match the original arrays.

The first result passes for **156 free degrees of freedom**. The second returns
**3**. Its `stored_status` still reads `checked`, but `reassembly.mismatches`
identifies `input.parameters.contrast`, `equations.A` and the affected identities
and derivatives. The second field belongs to the **2.1** edit.

| What you have | What to run | What you learn |
| --- | --- | --- |
| A CLI export and your own complete inputs | `solvetide verify result.json --expect design.json` | Do the saved equations, field, objective and gradient fit those inputs? |
| A CLI export alone | `solvetide verify result.json --reassemble` | Do those quantities fit the design declared in the file? |
| Only Python and the [standalone reader](solvetide/checker.py) | `python checker.py result.json` | Do the stored residuals and adjoint contractions pass? This is also the default `solvetide verify` check. |

Both rebuild options repeat the arithmetic check and assemble the discrete
problem without another solve. Neither establishes authorship, bounds solution
error or validates the physical model. The [API guide](docs/api.md#verify-a-saved-design)
details the tolerance and compatibility limits. Studio exports have a separate
[forward-only reader](docs/presentation/README.md).

Read the top-level `status` first. Exit **0** means checked, **3** means rejected
and **2** means invalid input. For a mismatch, check the original input file,
target, package versions and selected run before comparing edits. Keep a copy
of your intended inputs separate from the result.

Existing outputs are never overwritten. A complete result is staged beside the
destination and published by hard link. Large exports switch to compact JSON
to fit the 32 MiB reader limit. If they still exceed it, reduce the mesh size
or keep the solve in memory. An ordinary write failure permits a retry.
A forced termination may leave a staging file.

## What is implemented

| Capability | Scope |
| --- | --- |
| Heat | Scalar diffusion on bounded unit-square P1 triangle meshes |
| Elasticity | Plane-strain isotropic linear elasticity, fixed Poisson ratio 0.3 |
| Parameters | Global positive material, top-right-quadrant contrast, uniform source/vertical body load, prescribed temperature/vertical displacement |
| Boundaries | Left, right, both vertical edges, or all edges prescribed; remaining edges have zero natural flux/traction |
| Gradients | Original constrained-system implicit adjoints for all four parameters |
| Reuse | Warm starts; orthogonal shared correction space; fixed, drift, joint and trained paired quota/refresh policies |
| Controls | Exact-operator LU reuse, fixed SciPy GCROT, rebuilt/reused symmetric AMG, fixed shared and separate 6+6 memory |
| Safety | Original residual and normwise backward-error checks, byte identities, rank checks, mapping invalidation, finite inputs, explicit failure/cancel/work states |

The correction memory supplies a **projected initial guess followed by ordinary classical iterations**. It is not a full augmented-CG implementation. The small ridge model chooses forward/adjoint memory quotas and a refresh/skip action; it never predicts accepted fields or gradients. New operators always get fresh matrix-applied products. Unsupported mesh/constraint mappings discard state. Restart starts with empty memory.

## Evidence and limits

The frozen study executed **288 runs and 2,880 edits** across 12 methods, both families and three repeats. 28 paired adjoints refused the declared tolerance. Accepted held-out reference errors reached 5.34e-6 for fields and 7.79e-6 for gradients, illustrating why residuals alone are not solution-error bounds. The trained policy remained disabled.

The complete inverse-design study recorded 36 attempts: 30 completed; six iterative elasticity attempts stopped on an adjoint refusal. Sparse direct completed all six family/repeat cases and was the fastest successful method in this small study. Early refusals are not speedups. Use `solvetide-design --family elasticity --strategy direct` for the verified elasticity client example.

Actual changed-input editor requests at 20/32/48 edge divisions had local median complete responses of 32–479 ms, including computation and JSON transport/parse. Browser painting is excluded, only three observations were taken per row, and no hard latency or real-time guarantee follows. [Full measured tiers and qualifications](docs/measurements.md).

![Held-out complete-sequence timings and explicit failure markers](docs/benchmarks.png)

[Independent numerical checks](experiments/numerical-validation.json) compare both families with separate direct solves, decimal-residual refinement on small problems, finite differences over five step sizes and mesh-refinement studies. Rejected high-contrast cases demonstrate why a small residual alone does not imply an accurate solution.

[Research foundations](docs/research.md), [discrete equations](docs/equations.md), [runtime contracts](docs/runtime.md), [architecture](docs/architecture.md), [API/status reference](docs/api.md), [reproduction](docs/reproducibility.md) and [owner walkthrough](docs/walkthrough.md) explain implementation and limits. [Measured confirmation, optimization and memory results](docs/measurements.md) retain all failures and full traces.

No nonlinear fluids, arbitrary remeshing, universal PDE support, GPU dependence or safety-critical design certification. Solver error, spatial discretization error and physical-model error are distinct. Reported convergence concerns stored discrete equations. Large contrasts can fail; failures expose no current field or gradient. Cancellation is cooperative around opaque assembly/factor setup. Conservative factor-storage bounds are checked before allocation and actual storage afterward; opaque factorization workspace is outside that bound. These checks are not a process memory cap.

## Develop

```sh
python -m pip install -e '.[dev,study]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q
python -m studies.run train
python -m studies.run confirm
python -m studies.optimization
python -m studies.memory
python -m studies.validate
python -m build --no-isolation
```

CPU experiments use original synthetic trajectories and MIT-licensed trained weights. Dependencies retain their own [licenses](docs/licenses.md). No copied external solver implementation or pretrained data is bundled. [MIT](LICENSE).
