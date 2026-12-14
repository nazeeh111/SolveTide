# Public API and statuses

`assemble(family='heat', n=16, parameters=None, boundary='left') -> System` builds immutable float64 reduced equations. Read `A`, `b`, analytic derivative `(dA,db)` pairs, free/fixed mappings, prescribed values, node coordinates, triangle cells and version identities. `System.objective(x,target)` returns the nodal-mean objective and its derivative over free DOFs; `System.expand(x)` restores boundary DOFs.

`SolverConfig` declares numerical tolerances, classical work, time, input-byte and factor-storage limits, strategy and retained direction budget. Invalid configurations refuse. `Runtime(config,policy)` holds one chronological stream. `solve(system,rhs=None,role='primal',cancel=None) -> SolveResult` computes a candidate and checks original equations. `gradient(system,forward,target=None,cancel=None) -> GradientResult` rechecks that exact primal result and solves the original transpose equations. The supported matrices are symmetric, so the same reduced operator is used. Do not share one Runtime across threads; editor requests serialize computation.

The result's `accepted` property requires both a converged status and data. Failed solves always have `x=None`. Failed gradients have no fresh objective/gradient. Never display an intermediate candidate as an accepted new field. `summary()` excludes arrays and produces strict-JSON-safe diagnostics; `state()` reports schema1 cache metadata. `reset()` discards all process-local state. A new process also starts empty; there is no disk-cache loading API.

| Status | Meaning |
| --- | --- |
| converged | Original residual and backward-error rules met |
| max_work / work_limit | Classical iteration or matrix-vector budget exhausted |
| residual_rejected / backward_error_rejected | Independent acceptance failed |
| cancelled / time_limit | Cooperative stop; no current solution |
| resource_limit | Dimension, byte, magnitude or conservative stored-factor budget refused |
| invalid_input / numerical_failure | Unsupported data or failed numerical arithmetic/setup |
| forward_failed / forward_rejected / stale_forward | Gradient requires a current accepted primal |
| adjoint_failed / invalid_objective / invalid_derivative | No current gradient |

`SolveResult` includes true residual, relative residual, backward error, conditioning enclosure, iterations, counted matrix-vector work, total/stage times, retained memory, cache event, actual reused rank, planning features/action and exact identities. Gershgorin lower bounds often fail to provide a useful conditioning bound; null means unavailable. The independent conditioning study uses small-system eigenvalues and states its limits.

`RankPolicy.load()` reads only versioned JSON coefficients. `enabled=False` is a deployment gate: CLI/editor select a plain warm Runtime rather than invoking the model or maintaining its bank. Researchers can explicitly force the policy for the frozen comparison. The runtime still checks all fields/gradients. See [runtime contracts](runtime.md) for update formulas and policy interfaces.

The two-family API is intended as a reusable solve/sensitivity component. External applications can provide their own objective derivative as `rhs` with `role='adjoint'` and compute explicit parameter terms. External custom matrices must establish SPD and supply consistent derivatives/constraints. The public built-in objective has no explicit parameter term and excludes prescribed DOFs; it is not a universal objective/autodifferentiation system.

## Verify a saved design

```python
from solvetide.artifacts import verify_design
from solvetide.checker import load

result = load("examples/results-v0.1.0/heat-contrast-2.0.json")
design = load("examples/heat-design.json")
report = verify_design(result, expected=design)
print(report["status"], report["reassembly"]["free_dofs"])  # checked 156
```

Provide the complete input you intended to run. The [example](../examples/heat-design.json)
specifies `family`, `n`, `boundary`, `parameters` and `target`. Include all four
parameters, even defaults. A target is a finite scalar, `null` for implicit zero,
or one value per free degree of freedom in assembly order. The expected input
must use the same target representation. Keeping `expected` separate lets you
distinguish a valid export from a different run. Omitting it uses the file's own
declaration. Neither mode authenticates a result.

- **Stored arithmetic** runs first. The standard-library check recomputes
  forward and transposed residuals and contracts every stored derivative with
  the adjoint. Gradient differences may be at most `1e-10 * max(1, |computed|)`.
- **Reassembly** uses the installed [P1 equations](equations.md). It compares
  mesh geometry and connectivity, free and fixed indices, prescribed data,
  canonical sparse operator and load, all four derivative pairs and assembly
  identities. From the saved free field it reconstructs the full field, the
  nodal objective, its derivative and both solve identities. It checks the
  reported roles and converged states. No iterative solve, learned policy or
  optional study package is invoked. Use the pinned numerical versions. Exact
  comparisons can reject different arithmetic or mesh ordering.
- **Residual limits** apply the [original equation norm](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html)
  against both the file's tolerances and the installed defaults of `rtol=1e-9`
  and `atol=1e-11`. Each limit is `max(atol, rtol * ||rhs||₂) * (1 + 1e-6)`.
  The last factor allows for independent summation. The result includes both
  recomputed backward errors as diagnostics. Timing, historical residual
  summaries, work counters and the original solver execution are outside this check.

Only top-level `status == "checked"` means both checks passed.
`stored_status` identifies the original arithmetic outcome. The
`reassembly` object reports `source` (`expected` or `declared`), `matches`,
`mismatches`, `free_dofs` and default `residual_limits`. A disagreement returns
`rejected`. Invalid files, incomplete designs and unsupported inputs raise
exceptions in Python. The installed command reports invalid input as JSON on
stderr with exit code 2. All files are read-only during verification.

When exporting from Python, pass the same `target` to `Runtime.gradient` and
`solvetide.artifacts.bundle`. A NumPy target is serialized as ordinary JSON
numbers. A result paired with another operator, load or objective is refused
before publication.

### Independent numerical control

The exporter and reassembly path share a finite-element implementation.
[The small reference test](../tests/test_design_reference.py) instead assembles
dense triangles from affine shape functions, including a plane-strain
constitutive matrix. It compares fields and loads on four supported boundaries
for each family. It also follows the
[Taylor remainder test](https://www.dolfin-adjoint.org/en/latest/documentation/verification.html)
for a direction changing all four parameters. Halving the step should reduce
the gradient-corrected objective remainder about fourfold.

```sh
python -m pytest -q -s tests/test_design_reference.py
```

These checks cover specific discrete examples. They do not quantify the
error of a user's mesh or establish agreement with measured data.
