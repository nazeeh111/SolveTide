"""Versioned solve evidence and checks against a reconstructed discrete design."""

from __future__ import annotations

import json
import os
import secrets
import warnings
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from . import SolverConfig, __version__
from .assembly import DEFAULT_PARAMETERS, _assemble, _hash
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
    # Different fields and targets may yield the same objective and adjoint RHS.
    # Bind each reported derivative to this field before returning a document.
    with np.errstate(over="ignore", invalid="ignore"):
        current = {
            name: finite(float(np.dot(gradient.adjoint.x, db - da @ forward.x)))
            for name, (da, db) in system.derivatives.items()
        }
    if gradient.gradient != current:
        raise ValueError("gradient does not match current field and derivative contractions")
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
        "gradient": current,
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


def _build(design, load_scales=None):
    system = _assemble(
        design["family"],
        design["n"],
        design["parameters"],
        design["boundary"],
        load_scales=load_scales,
    )
    if isinstance(design["target"], list) and len(design["target"]) != system.ndofs:
        raise ValueError("target must be scalar or match the free-DOF field")
    return system


# Compatibility budget for the supported P1 assembler. No absolute floor.
PORTABLE_SPACINGS = 8


def _compare_equation(name, actual, rebuilt, load_scale, mismatches, differences):
    """Only numerical entries may vary. Sparse indices and shapes stay exact."""
    if actual == rebuilt:
        return
    if (
        not isinstance(actual, dict)
        or actual.keys() != rebuilt.keys()
        or actual["A"].keys() != rebuilt["A"].keys()
        or any(actual["A"][k] != rebuilt["A"][k] for k in ("shape", "indices", "indptr"))
    ):
        mismatches.append(name)
        return
    for key, saved, reference in (
        ("A", actual["A"]["data"], rebuilt["A"]["data"]),
        ("b", actual["b"], rebuilt["b"]),
    ):
        if saved == reference:
            continue
        path = name + "." + key
        if load_scale is None:
            mismatches.append(path)
            continue
        scale = np.abs(reference) if key == "A" else load_scale
        delta = np.abs(np.asarray(saved, dtype=np.float64) - reference)
        unit = np.spacing(scale)
        with np.errstate(over="ignore"):
            ratio = float(np.max(delta / unit))
        accepted = bool(np.all((delta == 0) | ((scale > 0) & (delta <= PORTABLE_SPACINGS * unit))))
        differences[path] = {
            "entries": int(np.count_nonzero(delta)),
            "max_abs": float(np.max(delta)),
            "max_spacings": ratio if np.isfinite(ratio) else None,
            "accepted": accepted,
        }
        if not accepted:
            mismatches.append(path)


def _stored_system(eq):
    # verify() already checked canonical CSR structure and every numeric entry.
    a = eq["A"]
    operator = csr_matrix(
        (a["data"], a["indices"], a["indptr"]), shape=a["shape"], dtype=np.float64
    )
    return operator, np.asarray(eq["b"], dtype=np.float64)


def verify_design(document, *, expected=None, portable=False):
    """Recheck arithmetic, saved identities and the optionally independent design.

    Exact by default. Explicit portable mode admits bounded assembly differences
    without relaxing the stored residual checks or accepting a new design.
    """
    if type(portable) is not bool:
        raise TypeError("portable must be a boolean")
    report = verify(document)
    for key in ("forward", "adjoint", "identity", "assembly_identity", "mesh"):
        if not isinstance(document[key], dict):
            raise TypeError(f"{key} must be a map")
    declared = _design(document["input"])
    design = declared if expected is None else _design(expected)
    if declared != design:
        _build(declared)  # A valid external spec cannot hide malformed saved inputs.
    scales = {} if portable else None
    system = _build(design, scales)
    target = design["target"]
    differences = {}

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
    assembly_id = dict(system.identity)
    if portable:
        operator, rhs = _stored_system(eq)
        # Hash the archived arrays themselves. A nearby rebuilt operator
        # must never validate stale identities from different saved bytes.
        assembly_id["operator"] = _hash(
            operator.shape, operator.indptr, operator.indices, operator.data
        )
        assembly_id["rhs"] = _hash(rhs)
    compare("assembly_identity", document["assembly_identity"], assembly_id)
    # Preserve the distinction between integer indices, floats and JSON booleans.
    mesh = document["mesh"]
    rebuilt_mesh = _mesh(system)
    compare("mesh", mesh.keys(), rebuilt_mesh.keys())
    for name, array in rebuilt_mesh.items():
        compare("mesh." + name, json.dumps(mesh.get(name)), json.dumps(array))
    primary = {"A": matrix(system.A), "b": system.b.tolist()}
    stored = {"A": eq["A"], "b": eq["b"]}
    _compare_equation(
        "equations",
        stored,
        primary,
        scales["primary"] if portable else None,
        mismatches,
        differences,
    )
    derivatives = eq["derivatives"]
    compare("equations.derivatives", derivatives.keys(), system.derivatives.keys())
    for name, pair in _derivatives(system).items():
        _compare_equation(
            "equations.derivatives." + name,
            derivatives.get(name),
            pair,
            scales[name] if portable else None,
            mismatches,
            differences,
        )

    if len(eq["x"]) != system.ndofs:
        mismatches.append("equations.x")
    else:
        objective, dj, primal_id, adjoint_id = _bindings(system, eq["x"], target)
        if portable:
            primal_id = _identities(system, operator, rhs)
            adjoint_id = _identities(system, operator, dj)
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
            "mode": "portable" if portable else "exact",
            "spacing_limit": PORTABLE_SPACINGS if portable else 0,
            "numeric_differences": differences,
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
