#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
uid416 acceptance driver for the strict shape-description -> IxDyn converter.

Two core acceptance gates (both must pass):

  Gate 1 — functional correctness & compatibility:
    * the in-repo Rust gate suite `tests/uid416_shape_text_gate.rs` passes
      (fixed samples vs independent dimension lists, axis + stable code,
      zero-dimensional vs zero-length axis identity);
    * the black-box CLI example (`examples/uid416_shape_text_cli.rs`) is run
      over every case in `tools/uid416/samples.json` and its JSON output is
      compared against the hand-authored independent manifest;
    * a second, independently written Python reference parser checks the same
      manifest (three-way consistency: Rust implementation <-> Python oracle
      <-> fixed manifest);
    * existing fixed-rank dimension/zero-dim/dyn integration tests still pass;
    * the library builds with `--no-default-features` (no_std + alloc) and
      `cargo fmt --all --check` is clean.

  Gate 2 — state lifecycle:
    * every illegal sample returns the deterministic (axis, code) pair both in
      process (Rust suite) and through fresh CLI processes;
    * each retry sequence fails on the bad text, succeeds on the corrected
      text with exactly the independent dimension list, and fails identically
      again on the original bad text — no input consumption or residual state
      across calls/processes.

Stdlib only. Exit code 0 iff every check passes. Run with:
    python3 -I tools/uid416/run_acceptance.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL_DIR = Path(__file__).resolve().parent
MANIFEST = TOOL_DIR / "samples.json"
REPORT = TOOL_DIR / "acceptance-report.json"
ARTIFACT_REPORT = ROOT / "artifacts" / "uid416-gate-report.json"
CLI_BIN = ROOT / "target" / "debug" / "examples" / "uid416_shape_text_cli"

USIZE_MAX = (1 << 64) - 1  # the manifest targets x86_64-unknown-linux-gnu

CODE_TO_KIND = {
    "empty_axis": "EmptyAxis",
    "leading_zero": "LeadingZero",
    "invalid_character": "InvalidCharacter",
    "integer_overflow": "IntegerOverflow",
    "invalid_syntax": "InvalidSyntax",
    "rank_mismatch": "RankMismatch",
}

checks: list[dict] = []


def record(name: str, ok: bool, detail: str = "") -> bool:
    checks.append({"name": name, "ok": bool(ok), "detail": detail[-4000:]})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def run(cmd: list[str], *, timeout: int = 900) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    env = os.environ.copy()
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
        env=env,
    )


def tail(text: str, n: int = 12) -> str:
    return "\n".join(text.splitlines()[-n:])


# ---------------------------------------------------------------------------
# Independent Python reference parser (written separately from the Rust code).
# It deliberately uses a split/validate style rather than mirroring the Rust
# character state machine.
# ---------------------------------------------------------------------------

ASCII_WS = " \t\n\r\x0b\x0c"
DIGITS = set("0123456789")


def oracle_parse(text: str) -> dict:
    t = text.strip(ASCII_WS)
    if len(t) >= 2:
        if t[0] == "(" and t[-1] == ")":
            t = t[1:-1]
        elif t[0] == "[" and t[-1] == "]":
            t = t[1:-1]
    if t.strip(ASCII_WS) == "":
        return {"ok": True, "dims": []}
    dims: list[int] = []
    for axis, raw_token in enumerate(t.split(",")):
        token = raw_token.strip(ASCII_WS)
        if token == "":
            return {"ok": False, "code": "empty_axis", "axis": axis}
        if any(ch not in DIGITS for ch in token):
            return {"ok": False, "code": "invalid_character", "axis": axis}
        if len(token) > 1 and token[0] == "0":
            return {"ok": False, "code": "leading_zero", "axis": axis}
        value = int(token)
        if value > USIZE_MAX:
            return {"ok": False, "code": "integer_overflow", "axis": axis}
        dims.append(value)
    return {"ok": True, "dims": dims}


def expect_matches(actual: dict, expected: dict) -> tuple[bool, str]:
    if bool(actual.get("ok")) != bool(expected.get("ok")):
        return False, f"ok mismatch: actual={actual} expected={expected}"
    if expected["ok"]:
        if actual.get("dims") != expected["dims"]:
            return False, f"dims mismatch: actual={actual.get('dims')} expected={expected['dims']}"
        return True, ""
    if actual.get("code") != expected.get("code"):
        return False, f"code mismatch: actual={actual.get('code')} expected={expected.get('code')}"
    if actual.get("axis") != expected.get("axis"):
        return False, f"axis mismatch: actual={actual.get('axis')} expected={expected.get('axis')}"
    return True, ""


def run_cli(text: str) -> dict:
    proc = subprocess.run(
        [str(CLI_BIN), text],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"CLI exited {proc.returncode} for {text!r}: {proc.stdout[-1000:]}")
    line = proc.stdout.strip().splitlines()[-1]
    return json.loads(line)


def main() -> int:
    started = time.time()
    all_ok = True

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    sequences = manifest["retry_sequences"]

    cargo = shutil.which("cargo") or "cargo"

    # --- Gate 1a: in-repo Rust acceptance suite (fixed samples + lifecycle).
    p = run([cargo, "test", "--test", "uid416_shape_text_gate"], timeout=1200)
    rust_ok = p.returncode == 0 and "test result: ok" in p.stdout
    all_ok &= record(
        "rust UID416 gate suite (tests/uid416_shape_text_gate.rs)",
        rust_ok,
        "all uid416_shape_text_gate tests passed" if rust_ok else tail(p.stdout, 30),
    )
    if not rust_ok:
        return finish(False, started)

    # --- Gate 1b: build the black-box CLI.
    p = run([cargo, "build", "--example", "uid416_shape_text_cli"], timeout=1200)
    all_ok &= record("build uid416_shape_text_cli example", p.returncode == 0, tail(p.stdout, 8))
    if p.returncode != 0:
        return finish(False, started)
    if not CLI_BIN.exists():
        all_ok &= record("CLI binary present", False, str(CLI_BIN))
        return finish(False, started)
    record("CLI binary present", True, str(CLI_BIN.relative_to(ROOT)))

    # --- Gate 1c: independent Python oracle agrees with the fixed manifest.
    oracle_failures: list[str] = []
    for case in cases:
        actual = oracle_parse(case["text"])
        ok, detail = expect_matches(actual, case["expect"])
        if not ok:
            oracle_failures.append(f"{case['id']}: {detail}")
    all_ok &= record(
        "independent Python oracle matches fixed manifest",
        not oracle_failures,
        f"{len(cases)} cases consistent" if not oracle_failures else "; ".join(oracle_failures[:10]),
    )

    # --- Gate 1d: black-box CLI output matches the independent manifest.
    cli_failures: list[str] = []
    for case in cases:
        try:
            actual = run_cli(case["text"])
        except Exception as exc:  # noqa: BLE001 - report every harness failure
            cli_failures.append(f"{case['id']}: {exc}")
            continue
        ok, detail = expect_matches(actual, case["expect"])
        if not ok:
            cli_failures.append(f"{case['id']} text={case['text']!r}: {detail} actual={actual}")
            continue
        # Cross-check the Rust Debug kind identifier against the stable code.
        if not case["expect"]["ok"]:
            wanted_kind = CODE_TO_KIND[case["expect"]["code"]]
            if actual.get("kind") != wanted_kind:
                cli_failures.append(
                    f"{case['id']}: kind {actual.get('kind')!r} != {wanted_kind!r}"
                )
    n_ok = sum(1 for c in cases if c["expect"]["ok"])
    n_err = len(cases) - n_ok
    all_ok &= record(
        f"CLI fixed samples vs independent manifest ({n_ok} success / {n_err} error)",
        not cli_failures,
        f"all {len(cases)} CLI cases match" if not cli_failures else "\n".join(cli_failures[:15]),
    )

    # --- Gate 2: deterministic per-axis errors + cross-process retry.
    retry_failures: list[str] = []
    for seq in sequences:
        bad_1 = run_cli(seq["bad"])
        if bad_1.get("ok") or bad_1.get("code") != seq["bad_code"] or bad_1.get("axis") != seq["bad_axis"]:
            retry_failures.append(f"{seq['id']}: first bad run {bad_1}")
            continue
        fixed = run_cli(seq["fixed"])
        if not fixed.get("ok") or fixed.get("dims") != seq["dims"]:
            retry_failures.append(f"{seq['id']}: corrected run {fixed} != dims {seq['dims']}")
            continue
        bad_2 = run_cli(seq["bad"])
        if bad_2 != bad_1:
            retry_failures.append(f"{seq['id']}: bad result changed across calls: {bad_1} -> {bad_2}")
    all_ok &= record(
        "lifecycle: deterministic errors and side-effect-free retry (6 sequences)",
        not retry_failures,
        "bad->corrected->bad identical in fresh processes for all sequences"
        if not retry_failures
        else "; ".join(retry_failures),
    )

    # Every illegal manifest axis is non-null and carries a stable code.
    axis_cases = [c for c in cases if not c["expect"]["ok"]]
    axis_ok = all(c["expect"].get("axis") is not None and c["expect"].get("code") for c in axis_cases)
    all_ok &= record(
        f"every illegal sample locates axis + stable category ({len(axis_cases)} cases)",
        axis_ok,
        "all error expectations have axis index and code",
    )

    # --- Compatibility: existing fixed-rank / dyn dimension suites.
    p = run(
        [cargo, "test", "--test", "dimension", "--test", "ix0", "--test", "ixdyn"],
        timeout=1800,
    )
    compat_ok = p.returncode == 0 and "test result: FAILED" not in p.stdout
    all_ok &= record(
        "compatibility: existing dimension/ix0/ixdyn integration suites",
        compat_ok,
        tail(p.stdout, 20) if not compat_ok else "dimension + ix0 + ixdyn all passed",
    )

    # --- Compatibility: no_std + alloc build of the ndarray library.
    p = run([cargo, "build", "-p", "ndarray", "--no-default-features"], timeout=1800)
    all_ok &= record(
        "compatibility: ndarray builds with --no-default-features (no_std)",
        p.returncode == 0,
        tail(p.stdout, 10) if p.returncode != 0 else "no_std/alloc build clean",
    )

    # --- Style: repository rustfmt gate.
    p = run([cargo, "fmt", "--all", "--check"], timeout=300)
    all_ok &= record(
        "style: cargo fmt --all --check",
        p.returncode == 0,
        "formatting clean" if p.returncode == 0 else tail(p.stdout, 20),
    )

    return finish(all_ok, started, extra={"cases": len(cases), "successCases": n_ok, "errorCases": n_err, "retrySequences": len(sequences)})


def finish(ok: bool, started: float, extra: dict | None = None) -> int:
    report = {
        "ok": bool(ok),
        "elapsedSeconds": round(time.time() - started, 2),
        "checks": checks,
    }
    if extra:
        report.update(extra)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    detail = f"wrote {REPORT}"
    try:
        ARTIFACT_REPORT.parent.mkdir(parents=True, exist_ok=True)
        ARTIFACT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        detail += f" and {ARTIFACT_REPORT}"
    except OSError as exc:
        detail += f" (artifact copy skipped: {exc})"
    print(f"\n{'ACCEPTANCE ALL CHECKS PASSED' if ok else 'ACCEPTANCE HAS FAILURES'} — {sum(c['ok'] for c in checks)}/{len(checks)} checks; {detail}")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired as exc:
        record("acceptance driver timeout", False, str(exc))
        sys.exit(finish(False, time.time()))
