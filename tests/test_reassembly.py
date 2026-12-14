"""The same discrete result should describe the design and field on disk."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from solvetide import Runtime, SolverConfig, assemble
from solvetide.artifacts import bundle, save, verify_design
from solvetide.checker import digest, load, verify
from solvetide.cli import main

FIXTURES = Path(__file__).parents[1] / "examples/results-v0.1.0"


@pytest.mark.parametrize(
    "name", ["heat-contrast-2.0", "heat-contrast-2.1", "elasticity-contrast-3.0"]
)
def test_reassemble_historical_results(name, capsys):
    path = FIXTURES / (name + ".json")
    before = path.read_bytes()
    assert main(["verify", str(path), "--portable"]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["reassembly"]["mode"] == "portable"
    changes = checked["reassembly"]["numeric_differences"]
    assert all(row["accepted"] for row in changes.values())
    assert main(["verify", str(path), "--reassemble"]) == (3 if changes else 0)
    strict = json.loads(capsys.readouterr().out)
    assert strict["reassembly"]["mode"] == "exact"
    assert checked["status"] == "checked"
    assert checked["reassembly"]["matches"] is True
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "field",
    [
        "contrast",
        "mesh",
        "field",
        "objective",
        "target",
        "assembly_identity",
        "derivatives",
        "swap",
        "wrong-role",
        "runtime-identity",
        "cancelled",
        "wrong-size",
        "boundary",
    ],
)
def test_check_goes_beyond_arithmetic_and_digest(field, tmp_path, capsys):
    doc = load(FIXTURES / "heat-contrast-2.0.json")
    if field == "contrast":
        doc["input"]["parameters"]["contrast"] *= 2
    elif field == "mesh":
        doc["mesh"]["coordinates"][0][0] += 1
    elif field == "field":
        doc["field"][0] += 1
    elif field == "objective":
        doc["objective"] += 1
    elif field == "target":
        doc["input"]["target"] += 1
    elif field == "assembly_identity":
        doc["assembly_identity"]["operator"] = "wrong"
    elif field == "derivatives":
        doc["gradient"] = {}
        doc["equations"]["derivatives"] = {}
    elif field == "swap":
        for pairs in (doc["equations"]["derivatives"], doc["gradient"]):
            pairs["contrast"], pairs["source"] = pairs["source"], pairs["contrast"]
    elif field == "wrong-role":
        doc["forward"]["role"] = "adjoint"
    elif field == "runtime-identity":
        doc["adjoint"]["identity"]["rhs"] = "wrong"
    elif field == "cancelled":
        doc["forward"]["status"] = "cancelled"
    elif field == "wrong-size":
        doc["input"]["n"] += 1
    elif field == "boundary":
        doc["input"]["boundary"] = "right"
    doc["content_sha256"] = digest(doc)
    assert verify(doc)["status"] == "checked"  # explicit original scope
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(doc))
    assert main(["verify", str(path), "--portable"]) == 3
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["status"] == "rejected"
    assert rejected["reassembly"]["mismatches"]


@pytest.mark.parametrize("family", ["heat", "elasticity"])
def test_free_target_vector_and_independent_editor_difference(family, tmp_path):
    params = {"contrast": 1.9, "boundary_value": 0.15}
    runtime = Runtime(SolverConfig(strategy="direct"))
    system = assemble(family, 6, params, "both")
    target = 0.001 * np.arange(system.ndofs)
    field = runtime.solve(system)
    gradient = runtime.gradient(system, field, target=target)
    doc = bundle(system, field, gradient, runtime.config, target=target)
    dest = tmp_path / "vector.json"
    save(dest, doc)
    reopened = load(dest)
    assert reopened["input"]["target"] == target.tolist()
    assert verify_design(reopened)["status"] == "checked"

    def loss(contrast):
        edited = assemble(family, 6, {**params, "contrast": contrast}, "both")
        fresh = Runtime(SolverConfig(strategy="direct")).solve(edited)
        return edited.objective(fresh.x, target)[0]

    step = 1e-4
    difference = (loss(1.9 + step) - loss(1.9 - step)) / (2 * step)
    assert difference == pytest.approx(gradient.gradient["contrast"], rel=1e-5, abs=1e-10)


def test_cli_bad_target_is_invalid_without_traceback(tmp_path):
    doc = load(FIXTURES / "heat-contrast-2.0.json")
    doc["input"]["target"] = True
    doc["content_sha256"] = digest(doc)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(doc))
    run = subprocess.run(
        [sys.executable, "-m", "solvetide", "verify", str(path), "--reassemble"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 2
    assert json.loads(run.stderr)["status"] == "invalid"
    assert "Traceback" not in run.stderr


def test_caller_design_distinguishes_two_genuine_results(capsys):
    expected = FIXTURES.parent / "heat-design.json"
    first = FIXTURES / "heat-contrast-2.0.json"
    other = FIXTURES / "heat-contrast-2.1.json"
    before = expected.read_bytes()
    assert main(["verify", str(first), "--expect", str(expected), "--portable"]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["reassembly"]["source"] == "expected"
    assert checked["reassembly"]["free_dofs"] == 156
    assert main(["verify", str(other), "--expect", str(expected), "--portable"]) == 3
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["stored_status"] == "checked"
    assert "input.parameters.contrast" in rejected["reassembly"]["mismatches"]
    assert "equations.A" in rejected["reassembly"]["mismatches"]
    assert expected.read_bytes() == before


def test_reassembly_cannot_rescue_a_bad_contraction():
    doc = load(FIXTURES / "heat-contrast-2.0.json")
    doc["gradient"]["contrast"] += 1
    doc["content_sha256"] = digest(doc)
    report = verify_design(doc, portable=True)
    assert report["reassembly"]["matches"]
    assert not report["gradient_algebra_matches"]
    assert report["stored_status"] == report["status"] == "rejected"


def test_artifact_cannot_relax_the_recipients_residual_limit():
    doc = load(FIXTURES / "heat-contrast-2.0.json")
    doc["acceptance"]["atol"] = 1
    doc["equations"]["adjoint"] = [0.0] * len(doc["equations"]["adjoint"])
    doc["gradient"] = {key: 0.0 for key in doc["gradient"]}
    doc["content_sha256"] = digest(doc)
    assert verify(doc)["status"] == "checked"
    report = verify_design(doc)
    assert report["status"] == "rejected"
    assert "adjoint.residual_norm" in report["reassembly"]["mismatches"]


def test_stale_pair_is_refused_before_export_and_original_can_retry():
    system = assemble("heat", 5)
    runtime = Runtime(SolverConfig(strategy="direct"))
    field = runtime.solve(system)
    gradient = runtime.gradient(system, field, target=0.2)
    for other, target in [(system, 0.0), (assemble("heat", 5, {"contrast": 2.0}), 0.2)]:
        with pytest.raises(ValueError, match="design"):
            bundle(other, field, gradient, runtime.config, target)
    assert (
        verify_design(bundle(system, field, gradient, runtime.config, 0.2))["status"] == "checked"
    )


@pytest.mark.parametrize("text", ["null", "{}", '{"family":"heat","family":"heat"}', "[" * 5000])
def test_invalid_expected_design_never_falls_back_to_declared(text, tmp_path, capsys):
    expected = tmp_path / "spec.json"
    expected.write_text(text)
    assert (
        main(["verify", str(FIXTURES / "heat-contrast-2.0.json"), "--expect", str(expected)]) == 2
    )
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err)["status"] == "invalid"


@pytest.mark.parametrize(
    "key,bad",
    [
        ("target", [0.0]),
        ("target", "0"),
        ("target", 1e308),
        ("n", True),
        ("n", 1e9),
        ("parameters", {}),
        ("parameters", {"source": True, "material": 1, "boundary_value": 0, "contrast": 2}),
    ],
)
def test_invalid_design_values_are_not_coerced(key, bad, tmp_path, capsys):
    expected = tmp_path / "spec.json"
    design = load(FIXTURES.parent / "heat-design.json")
    design[key] = bad
    expected.write_text(json.dumps(design))
    assert (
        main(["verify", str(FIXTURES / "heat-contrast-2.0.json"), "--expect", str(expected)]) == 2
    )
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err)["status"] == "invalid"


def test_publication_is_a_snapshot_of_the_supplied_gradient():
    system = assemble("heat", 4)
    runtime = Runtime(SolverConfig(strategy="direct"))
    field = runtime.solve(system)
    gradient = runtime.gradient(system, field)
    document = bundle(system, field, gradient, runtime.config)
    gradient.gradient.clear()
    assert verify_design(document)["status"] == "checked"


def test_boolean_schema_version_cannot_claim_v1():
    document = load(FIXTURES / "heat-contrast-2.0.json")
    document["schema_version"] = True
    document["content_sha256"] = digest(document)
    with pytest.raises(ValueError, match="unsupported artifact"):
        verify_design(document)


def test_different_gradients_can_share_objective_and_adjoint_identity():
    runtime = Runtime(SolverConfig(strategy="direct"))
    previous = assemble("heat", 4, {"source": 0.0})
    edited = assemble("heat", 4, {"source": 1.0})
    old = runtime.solve(previous)
    current = runtime.solve(edited)
    stale = runtime.gradient(previous, old, target=-current.x)
    fresh = runtime.gradient(edited, current, target=0.0)
    assert stale.objective == fresh.objective and stale.adjoint.identity == fresh.adjoint.identity
    assert stale.gradient["material"] != fresh.gradient["material"]
    with pytest.raises(ValueError, match="contractions"):
        bundle(edited, current, stale, runtime.config, 0.0)
    valid = bundle(edited, current, fresh, runtime.config, 0.0)
    assert verify_design(valid)["status"] == "checked"


@pytest.mark.parametrize(
    "key,bad",
    [
        ("family", "unsupported"),
        ("boundary", "unknown"),
        ("n", 1),
        ("target", [0.0]),
    ],
)
def test_expected_design_cannot_hide_invalid_declarations(key, bad, tmp_path, capsys):
    doc = load(FIXTURES / "heat-contrast-2.0.json")
    doc["input"][key] = bad
    doc["content_sha256"] = digest(doc)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(doc))
    for options in (["--reassemble"], ["--expect", str(FIXTURES.parent / "heat-design.json")]):
        assert main(["verify", str(path), *options]) == 2
        assert json.loads(capsys.readouterr().err)["status"] == "invalid"


@pytest.mark.parametrize("array", ["A", "b"])
def test_portable_still_binds_saved_bytes_exactly(array):
    system = assemble("heat", 4)
    runtime = Runtime(SolverConfig(strategy="direct"))
    forward = runtime.solve(system)
    doc = bundle(system, forward, runtime.gradient(system, forward), runtime.config)
    entries = doc["equations"][array]
    if array == "A":
        entries = entries["data"]
    entries[0] = float(np.nextafter(entries[0], np.inf))
    doc["content_sha256"] = digest(doc)
    report = verify_design(doc, portable=True)
    assert report["status"] == "rejected"
    assert "assembly_identity" in report["reassembly"]["mismatches"]
    assert "identity" in report["reassembly"]["mismatches"]


def test_portable_accepts_only_small_roundoff_in_the_rebuilt_operator(monkeypatch):
    from dataclasses import replace

    from solvetide import artifacts

    system = assemble("heat", 4)
    runtime = Runtime(SolverConfig(strategy="direct"))
    forward = runtime.solve(system)
    doc = bundle(system, forward, runtime.gradient(system, forward), runtime.config)
    native = artifacts._assemble

    def other_order(*args, **kwargs):
        assembled = native(*args, **kwargs)
        operator = assembled.A.copy()
        operator.data[0] += steps * np.spacing(operator.data[0])
        return replace(assembled, A=operator)

    monkeypatch.setattr(artifacts, "_assemble", other_order)
    for steps in (1, 16):
        assert verify_design(doc)["status"] == "rejected"
        report = verify_design(doc, portable=True)
        assert report["status"] == ("checked" if steps == 1 else "rejected")
        difference = report["reassembly"]["numeric_differences"]["equations.A"]
        assert difference["entries"] == 1
        assert difference["accepted"] == (steps == 1)


@pytest.mark.parametrize("name", ["forward", "adjoint", "assembly_identity"])
def test_missing_report_maps_raise_clear_diagnostics(name):
    doc = load(FIXTURES / "heat-contrast-2.0.json")
    doc[name] = None
    doc["content_sha256"] = digest(doc)
    with pytest.raises(TypeError, match=name):
        verify_design(doc, expected=load(FIXTURES.parent / "heat-design.json"))
