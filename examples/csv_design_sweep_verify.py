# SPDX-License-Identifier: MIT
"""Sweep heat conductivity contrast, verify each export, and write sweep.csv.

From the repository root, after installing this checkout:

    pip install -e .
    python examples/csv_design_sweep_verify.py

Assembles and solves the n=12 heat design at contrasts 2.0, 2.1, and 2.2,
computes gradients, saves each bundle, and verifies every export against
its design with:

    python -m solvetide verify EXPORT --expect DESIGN

Also cross-checks the 2.1 export against the 2.0 design (expecting rejection
on input.parameters.contrast), verifies a CLI solve with --reassemble, and
writes and reads back sweep.csv.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from solvetide import Runtime, SolverConfig, assemble
from solvetide.artifacts import bundle, save

CONTRASTS = (2.0, 2.1, 2.2)
N = 12
BOUNDARY = "left"
TARGET = 0.0
PARAMETERS = {
    "material": 1.0,
    "source": 1.0,
    "boundary_value": 0.1,
}
GRADIENT_KEYS = ("material", "contrast", "source", "boundary_value")


def design_for(contrast: float) -> dict:
    parameters = dict(PARAMETERS)
    parameters["contrast"] = contrast
    return {
        "family": "heat",
        "n": N,
        "boundary": BOUNDARY,
        "parameters": parameters,
        "target": TARGET,
    }


def run_module(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "solvetide", *args],
        check=False,
        capture_output=True,
        text=True,
    )


def load_report(proc: subprocess.CompletedProcess[str]) -> dict:
    text = proc.stdout.strip() or proc.stderr.strip()
    return json.loads(text)


def main() -> int:
    config = SolverConfig(strategy="warm")
    runtime = Runtime(config)
    rows = []
    with tempfile.TemporaryDirectory(prefix="solvetide-sweep-") as tmp:
        work = Path(tmp)
        exports = {}
        designs = {}
        for contrast in CONTRASTS:
            parameters = dict(PARAMETERS)
            parameters["contrast"] = contrast
            system = assemble("heat", N, parameters, BOUNDARY)
            forward = runtime.solve(system)
            gradient = runtime.gradient(system, forward, target=TARGET)
            if not forward.accepted or not gradient.accepted:
                raise SystemExit(f"contrast {contrast}: solve was not accepted")
            export_path = work / f"export-{contrast:.1f}.json"
            design_path = work / f"design-{contrast:.1f}.json"
            save(export_path, bundle(system, forward, gradient, config, target=TARGET))
            design_path.write_text(json.dumps(design_for(contrast), indent=2) + "\n", encoding="utf-8")
            exports[contrast] = export_path
            designs[contrast] = design_path
            rows.append(
                {
                    "contrast": f"{contrast:.1f}",
                    "forward_status": forward.status,
                    "objective": repr(gradient.objective),
                    **{f"grad_{key}": repr(gradient.gradient[key]) for key in GRADIENT_KEYS},
                }
            )

        for contrast in CONTRASTS:
            proc = run_module(
                ["verify", str(exports[contrast]), "--expect", str(designs[contrast])]
            )
            report = load_report(proc)
            if proc.returncode != 0 or report.get("status") != "checked":
                raise SystemExit(
                    f"contrast {contrast}: expected exit 0 and status checked, "
                    f"got exit {proc.returncode} and status {report.get('status')}"
                )
            mode = report.get("reassembly", {}).get("mode")
            print(
                f"contrast {contrast:.1f}: verify exit {proc.returncode}, "
                f"status {report['status']}, mode {mode}"
            )

        proc = run_module(
            ["verify", str(exports[2.1]), "--expect", str(designs[2.0])]
        )
        report = load_report(proc)
        mismatches = report.get("reassembly", {}).get("mismatches", [])
        if proc.returncode != 3 or "input.parameters.contrast" not in mismatches:
            raise SystemExit(
                "cross-check of the 2.1 export against the 2.0 design did not "
                f"reject on input.parameters.contrast: exit {proc.returncode}, "
                f"mismatches {mismatches}"
            )
        print(
            f"cross-check 2.1 export against 2.0 design: exit {proc.returncode}, "
            f"status {report.get('status')}, mismatch input.parameters.contrast"
        )

        cli_path = work / "cli.json"
        proc = run_module(
            [
                "solve",
                "--family",
                "heat",
                "--n",
                "12",
                "--contrast",
                "2",
                "--output",
                str(cli_path),
            ]
        )
        if proc.returncode != 0 or not cli_path.is_file():
            raise SystemExit(f"cli solve failed: exit {proc.returncode}")
        proc = run_module(["verify", str(cli_path), "--reassemble"])
        report = load_report(proc)
        if proc.returncode != 0 or report.get("status") != "checked":
            raise SystemExit(
                f"cli verify --reassemble failed: exit {proc.returncode}, "
                f"status {report.get('status')}"
            )
        print(
            f"cli solve contrast 2: verify --reassemble exit {proc.returncode}, "
            f"status {report['status']}"
        )

    summary = Path("sweep.csv")
    fieldnames = [
        "contrast",
        "forward_status",
        "objective",
        *[f"grad_{key}" for key in GRADIENT_KEYS],
    ]
    with summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with summary.open(newline="", encoding="utf-8") as handle:
        read_rows = list(csv.DictReader(handle))
    contrasts = [row["contrast"] for row in read_rows]
    if len(read_rows) != 3 or contrasts != ["2.0", "2.1", "2.2"]:
        raise SystemExit(f"sweep.csv readback failed: {len(read_rows)} rows, contrasts {contrasts}")
    print(f"sweep.csv: {len(read_rows)} rows read back, contrasts {', '.join(contrasts)}")
    for row in read_rows:
        grads = " ".join(f"{key}={row[f'grad_{key}']}" for key in GRADIENT_KEYS)
        print(
            f"  contrast {row['contrast']}: forward {row['forward_status']}, "
            f"objective {row['objective']}, {grads}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
