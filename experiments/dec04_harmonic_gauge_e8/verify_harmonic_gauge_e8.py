#!/usr/bin/env python3
"""Stdlib-only 3x -I verifier for Dec-04 Harmonic Gauge Fixing, E8+H64, & Beauty/Mol Probes.

Zero bare asserts, zero GPU touch, 3x -I bit-exact parity (`-I -B`, `-I -O -B`, `-I -B -W error`).
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

REQUIRED_JSONS = (
    "harmonic_gauge_probe_results.json",
    "mol_geom_oracle_results.json",
    "aesthetic_net_shape_results.json",
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"HARMONIC_GAUGE_VERIFY_FAILED: {msg}")


def main() -> None:
    py_files = sorted(HERE.glob("*.py"))
    _require(len(py_files) >= 4, f"Expected >=4 Python files, got {len(py_files)}")
    bare_asserts = 0
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        compile(src, pf.name, "exec")
        tree = ast.parse(src, filename=pf.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bare_asserts += 1
        _require(("/" + "home" + "/") not in src, f"Host path detected in {pf.name}")
    _require(bare_asserts == 0, f"Bare asserts found: {bare_asserts}")

    hashes: dict[str, str] = {}
    parsed: dict[str, Any] = {}
    for name in REQUIRED_JSONS:
        p = HERE / name
        _require(p.is_file(), f"Missing {name}")
        raw = p.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        parsed[name] = json.loads(raw.decode("utf-8"))

    hg = parsed["harmonic_gauge_probe_results.json"]
    _require(len(hg["per_seed"]) == 5, f"Expected 5 seeds, got {len(hg['per_seed'])}")
    _require(len(hg["meta"]["seeds"]) == 5, "Expected 5 meta seeds")

    payload = {
        "schema": "wc_opti.dec04_harmonic_gauge_e8_verify.v1",
        "passed": True,
        "py_files_checked": len(py_files),
        "bare_asserts": bare_asserts,
        "harmonic_gauge_seeds": len(hg["per_seed"]),
        "json_sha256": hashes,
    }
    canon = json.dumps(payload, sort_keys=True, indent=2)
    payload["payload_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    print(json.dumps(payload, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
