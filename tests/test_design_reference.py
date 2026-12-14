"""Small independent P1 reference for the claims made by the design checker.

The production assembler is shared by export and reassembly. Here we form each
triangle's dense stiffness directly, differentiate no stored equation, and solve
again for perturbed inputs. Even n aligns the quadrant with the mesh.
"""

import json

import numpy as np
import pytest

from solvetide import Runtime, SolverConfig, assemble
from solvetide.artifacts import bundle, verify_design

N = 4
PARAMETERS = {"material": 1.7, "contrast": 2.1, "source": -0.5, "boundary_value": 0.12}
DIRECTION = {"material": 0.13, "contrast": -0.22, "source": 0.35, "boundary_value": 0.17}


def reference(family, boundary, params):
    components = 1 if family == "heat" else 2
    stride = N + 1
    points = np.array([(i, j) for i in range(stride) for j in range(stride)]) / N
    dofs = np.arange(len(points) * components).reshape(-1, components)
    stiffness = np.zeros((dofs.size, dofs.size))
    load = np.zeros(dofs.size)
    area = 0.5 / N**2
    for i in range(N):
        for j in range(N):
            start = i * stride + j
            modulus = params["material"]
            if i >= N // 2 and j >= N // 2:
                modulus *= params["contrast"]
            for middle in (start + 1, start + stride):
                nodes = [start, middle, start + stride + 1]
                local = dofs[nodes].ravel()
                # Each column contains the affine coefficients of one nodal basis function.
                gradients = np.linalg.inv(np.column_stack((np.ones(3), points[nodes])))[1:]
                if components == 1:
                    element = gradients.T @ gradients
                else:
                    # Engineering shear convention for plane strain, E = 1.
                    nu = 0.3
                    constitutive = np.array(
                        [[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]]
                    ) / ((1 + nu) * (1 - 2 * nu))
                    strain = np.zeros((3, 6))
                    strain[0, ::2], strain[1, 1::2] = gradients
                    strain[2, 1::2], strain[2, ::2] = gradients
                    element = strain.T @ constitutive @ strain
                stiffness[np.ix_(local, local)] += area * modulus * element
                load[dofs[nodes, -1]] += params["source"] * area / 3

    x, y = points.T
    constrained = {
        "left": x == 0,
        "right": x == 1,
        "both": (x == 0) | (x == 1),
        "all": (x == 0) | (x == 1) | (y == 0) | (y == 1),
    }
    fixed = constrained[boundary]
    free = dofs[~fixed].ravel()
    field = np.zeros_like(load)
    field[dofs[fixed, -1]] = params["boundary_value"]
    operator = stiffness[np.ix_(free, free)]
    rhs = (load - stiffness @ field)[free]
    field[free] = np.linalg.solve(operator, rhs)
    target = np.linspace(-0.02, 0.08, len(free))
    mismatch = field[free] - target
    objective = float(mismatch @ mismatch / (2 * len(free)))
    return operator, rhs, field, target, objective


@pytest.mark.parametrize("family", ["heat", "elasticity"])
@pytest.mark.parametrize("boundary", ["left", "right", "both", "all"])
def test_rebuild_against_dense_triangles_and_directional_gradient(family, boundary):
    operator, rhs, field, target, objective = reference(family, boundary, PARAMETERS)
    system = assemble(family, N, PARAMETERS, boundary)
    runtime = Runtime(SolverConfig(strategy="direct"))
    forward = runtime.solve(system)
    gradient = runtime.gradient(system, forward, target=target)
    document = bundle(system, forward, gradient, runtime.config, target)
    assert verify_design(document)["status"] == "checked"
    np.testing.assert_allclose(system.A.toarray(), operator, atol=1e-13, rtol=0)
    np.testing.assert_allclose(system.b, rhs, atol=1e-13, rtol=0)
    np.testing.assert_allclose(document["field"], field, atol=1e-12, rtol=0)
    assert document["objective"] == pytest.approx(objective, abs=1e-12)

    slope = sum(document["gradient"][name] * change for name, change in DIRECTION.items())
    remainders = []
    for step in (0.02, 0.01, 0.005, 0.0025):
        edited = {name: value + step * DIRECTION[name] for name, value in PARAMETERS.items()}
        changed = reference(family, boundary, edited)[-1]
        remainders.append(abs(changed - objective - step * slope))
    orders = np.log2(np.array(remainders[:-1]) / remainders[1:])
    assert min(orders) > 1.95 and max(orders) < 2.05
    print(
        json.dumps(
            {
                "family": family,
                "boundary": boundary,
                "orders": orders.tolist(),
                "max_field_error": float(np.max(np.abs(document["field"] - field))),
            }
        )
    )
