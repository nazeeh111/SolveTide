"""Versioned solve evidence and checks against a reconstructed discrete design."""

from __future__ import annotations

import json
import os
import secrets
import warnings
from pathlib import Path

import numpy as np

from . import SolverConfig, __version__, assemble
from .assembly import DEFAULT_PARAMETERS
from .checker import MAX_JSON_BYTES, digest, finite, residual_limit, verify
from .runtime import _identities


def matrix(a):
    a = a.tocsr(copy=True)
    a.sum_duplicates()
    a.sort_indices()
    a.eliminate_zeros()
    return {
        "shape": list(a.shape),
        "indptr": a.indptr.tolist(),
        "indices": a.indices.tolist(),
        "data": a.data.tolist(),
    }


def _target(value):
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return None if value is None else finite(value)


def _mesh(system):
    return {
        name: getattr(system, name).tolist()
        for name in ("coordinates", "cells", "free", "fixed", "prescribed")
    }


def _derivatives(system):
    return {
        name: {"A": matrix(da), "b": db.tolist()} for name, (da, db) in system.derivatives.items()
    }


def _bindings(system, x, target):
    with np.errstate(over="ignore", invalid="ignore"):
        objective, dj = system.objective(x, target)
    return (
        finite(objective),
        dj,
        _identities(system, system.A, system.b),
        _identities(system, system.A, dj),
    )


def bundle(system, forward, gradient, config, target=None):
    """Capture an accepted pair for this exact system and objective target."""
    if (
        not forward.accepted
        or not gradient.accepted
        or not gradient.adjoint
        or not gradient.adjoint.accepted
    ):
        raise ValueError("accepted forward AND adjoint required")
    target = _target(target)
    objective, dj, primal_id, adjoint_id = _bindings(system, forward.x, target)
    if (
        forward.role != "primal"
        or gradient.adjoint.role != "adjoint"
        or forward.identity != primal_id
        or gradient.adjoint.identity != adjoint_id
        or gradient.objective != objective
    ):
        raise ValueError("solve pair does not match the current design and objective target")
    doc = {
        "schema_version": 1,
        "artifact": "solvetide-discrete-result",
        "package_version": __version__,
        "input": {
            "family": system.family,
            "n": system.n,
            "boundary": system.boundary,
            "parameters": dict(system.parameters),
            "target": target,
        },
        "identity": primal_id,
        "assembly_identity": dict(system.identity),
        "acceptance": {"rtol": config.rtol, "atol": config.atol},
        "objective": objective,
        "gradient": dict(gradient.gradient),
        "forward": forward.summary(),
        "adjoint": gradient.adjoint.summary(),
        "mesh": _mesh(system),
        "field": system.expand(forward.x).tolist(),
        "equations": {
            "A": matrix(system.A),
            "b": system.b.tolist(),
            "x": forward.x.tolist(),
            "dJdx": dj.tolist(),
            "adjoint": gradient.adjoint.x.tolist(),
            "derivatives": _derivatives(system),
        },
        "limits": "Normwise discrete numerical checks; no exact enclosure or physical-model validation. Memory is process-local; restart begins empty.",
    }
    doc["content_sha256"] = digest(doc)
    return doc


def _design(value):
    if not isinstance(value, dict) or value.keys() != {
        "family",
        "n",
        "boundary",
        "parameters",
        "target",
    }:
        raise ValueError("design requires family, n, boundary, parameters and target")
    params = value["parameters"]
    if not isinstance(params, dict) or params.keys() != DEFAULT_PARAMETERS.keys():
        raise ValueError("design requires material, source, contrast and boundary_value")
    if type(value["n"]) is not int or not all(
        isinstance(value[k], str) for k in ("family", "boundary")
    ):
        raise ValueError("design requires integer n and named family and boundary")
    return {
        **value,
        "parameters": {k: finite(v) for k, v in params.items()},
        "target": _target(value["target"]),
    }


def verify_design(document, *, expected=None):
    """Check arithmetic and the v1 design, optionally against independent inputs.

    Reassembly uses the installed P1 implementation. This neither solves again
    nor establishes the validity of its physical assumptions.
    """
    report = verify(document)
    declared = _design(document["input"])
    design = declared if expected is None else _design(expected)
    system = assemble(design["family"], design["n"], design["parameters"], design["boundary"])
    target = design["target"]
    if isinstance(target, list) and len(target) != system.ndofs:
        raise ValueError("target must be scalar or match the free-DOF field")

    eq = document["equations"]
    mismatches = []

    def compare(name, actual, rebuilt):
        if actual != rebuilt:
            mismatches.append(name)

    for name in ("family", "n", "boundary", "target"):
        compare("input." + name, declared[name], design[name])
    for name in DEFAULT_PARAMETERS:
        compare(
            "input.parameters." + name, declared["parameters"][name], design["parameters"][name]
        )
    compare("assembly_identity", document["assembly_identity"], dict(system.identity))
    # Preserve the distinction between integer indices, floats and JSON booleans.
    mesh = document["mesh"]
    if not isinstance(mesh, dict):
        raise TypeError("mesh must be a map")
    rebuilt_mesh = _mesh(system)
    compare("mesh", mesh.keys(), rebuilt_mesh.keys())
    for name, array in rebuilt_mesh.items():
        compare("mesh." + name, json.dumps(mesh.get(name)), json.dumps(array))
    compare("equations.A", eq["A"], matrix(system.A))
    compare("equations.b", eq["b"], system.b.tolist())
    derivatives = eq["derivatives"]
    compare("equations.derivatives", derivatives.keys(), system.derivatives.keys())
    for name, pair in _derivatives(system).items():
        compare("equations.derivatives." + name, derivatives.get(name), pair)

    if len(eq["x"]) != system.ndofs:
        mismatches.append("equations.x")
    else:
        objective, dj, primal_id, adjoint_id = _bindings(system, eq["x"], target)
        compare("objective", finite(document["objective"]), objective)
        compare("equations.dJdx", eq["dJdx"], dj.tolist())
        if not isinstance(document["field"], list):
            raise ValueError("expanded field must be an array")
        compare("field", [finite(v) for v in document["field"]], system.expand(eq["x"]).tolist())
        compare("identity", document["identity"], primal_id)
        for name, role, identity in (
            ("forward", "primal", primal_id),
            ("adjoint", "adjoint", adjoint_id),
        ):
            summary = document[name]
            compare(name + ".identity", summary["identity"], identity)
            compare(name + ".role", summary["role"], role)
            compare(name + ".status", summary["status"], "converged")

    # A file cannot relax the recipient's residual threshold. Keep the detached
    # checker's small rounding allowance for independent summation.
    defaults = SolverConfig()
    limits = {}
    for name in ("forward", "adjoint"):
        result = report[name]
        limits[name] = residual_limit(result["rhs_norm"], defaults.rtol, defaults.atol)
        if result["residual_norm"] > limits[name]:
            mismatches.append(name + ".residual_norm")

    return {
        **report,
        "stored_status": report["status"],
        "status": "checked" if report["status"] == "checked" and not mismatches else "rejected",
        "reassembly": {
            "source": "declared" if expected is None else "expected",
            "matches": not mismatches,
            "mismatches": mismatches,
            "free_dofs": system.ndofs,
            "residual_limits": limits,
        },
        "scope": "Stored algebra and installed P1 reassembly only. No authorship, solution-error bound or physical-model validation.",
    }


def save(path, document):
    path = Path(path)
    stage = path.parent / f".solvetide-{secrets.token_hex(16)}.tmp"
    fd = os.open(stage, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    published = False
    try:
        try:
            stream = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            json.dump(document, stream, indent=2, allow_nan=False)
            stream.write("\n")
            if stream.tell() > MAX_JSON_BYTES:
                # Large elasticity exports can exceed the reader limit on whitespace alone.
                stream.seek(0)
                stream.truncate()
                json.dump(document, stream, separators=(",", ":"), allow_nan=False)
                stream.write("\n")
                if stream.tell() > MAX_JSON_BYTES:
                    raise ValueError("compact result exceeds 32 MiB reader limit, reduce mesh size")
        os.link(stage, path)
        published = True
    finally:
        try:
            stage.unlink()
        except OSError as error:
            if not published:
                raise OSError(
                    f"Could not remove incomplete staging file {stage}: {error}"
                ) from error
            with warnings.catch_warnings():
                warnings.simplefilter("always", RuntimeWarning)
                warnings.warn(
                    f"Result published at {path}; staging file remains at {stage}: {error}",
                    RuntimeWarning,
                )
