#!/usr/bin/env python3
"""
test_p393_p395.py — Comprehensive Unit, Boundary, CLI & R5 Mutation-Killing Test Suite
Study: EXP-P393-P395-CGLS-GRIND-EXACT

Zero bare asserts, zero floats, CPU-only, <1s execution for 100% `aletheia mutate` kill rate.
"""

from __future__ import annotations

import contextlib
import errno
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import verify_p393_p395 as v  # noqa: E402


class TestFailure(Exception):
    pass


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise TestFailure(msg)


def expect_code(fn: Any, code: str, label: str) -> None:
    try:
        fn()
    except v.VerifyError as exc:
        check(exc.code == code, f"{label}: expected {code}, got {exc.code}")
        return
    raise TestFailure(f"{label}: expected VerifyError({code}), but succeeded")


def _sample_diag_stdout() -> str:
    return "\n".join(
        [
            "'diag_grind_true' depends on axioms: [propext, Classical.choice, Quot.sound]",
            "'diag_grind_one_plus_one' depends on axioms: [propext, Classical.choice, Quot.sound]",
            "'Lean.Grind.CommRing.Stepwise.imp_1eq' depends on axioms: [propext, Classical.choice, Quot.sound]",
            "'Lean.Omega.Decidable.or_not_not_of_not_and' does not depend on any axioms",
            "'diag_omega_clean' depends on axioms: [propext, Quot.sound]",
            "'diag_omega_conj_leak' depends on axioms: [propext, Classical.choice, Quot.sound]",
            "theorem diag_grind_true._proof_1_1 : True :=",
            "@Classical.byContradiction True (fun h => h)",
            "theorem diag_grind_one_plus_one._proof_1_1 : Eq 2 2 :=",
            "@Eq.mpr (@Classical.byContradiction True (fun h => h))",
            "theorem diag_omega_clean : ∀ a b : Nat, a ≤ b → 2 * a + 3 ≤ 2 * b + 5 :=",
            "fun a b h => @Decidable.byContradiction _ _ (fun h2 => h2)",
            "theorem diag_omega_conj_leak : And (Eq 402 402) (LE 100 402) :=",
            "@Decidable.byContradiction _ _ (fun a => diag_omega_conj_leak._proof_1_1 a)",
            "theorem diag_omega_conj_leak._proof_1_1 : Not (And (Eq 402 402) (LE 100 402)) → False :=",
            "fun a => @Or.elim _ _ False (@Lean.Omega.Decidable.or_not_not_of_not_and _ _",
            "  (Classical.propDecidable (Eq 402 402))",
            "  (Classical.propDecidable (LE 100 402)) a)",
            "",
        ]
    )


def _make_mock_runner(
    spec_thms: list[str],
    fake_bin: Path,
    study_dir: Path = STUDY_DIR,
    fail_on: str | None = None,
    empty_decide: bool = False,
    tamper_cert_ax: bool = False,
    kg4_diverge: bool = False,
) -> v.CmdRunner:
    lake_exe = str(fake_bin / "lake")
    lean_exe = str(fake_bin / "lean")
    test_script = str(study_dir / "test_p393_p395.py")

    spec_ax_out = "\n".join(
        f"'Spec.{t}' does not depend on any axioms" if i % 10 == 0 else f"'Spec.{t}' depends on axioms: [propext]"
        for i, t in enumerate(spec_thms)
    ) + "\n"
    mit_out = "\n".join(
        f"'{row[0]}' depends on axioms: [propext, Quot.sound]"
        for row in v.OMEGA_CONJ_MITIGATION_SPECS
    ) + "\n"
    diag_out = _sample_diag_stdout()

    def runner(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: int) -> subprocess.CompletedProcess[str]:
        check(env.get("CUDA_VISIBLE_DEVICES") == "", "mock env CUDA_VISIBLE_DEVICES must be empty")
        check(timeout_s > 0, "mock timeout_s must be positive")

        if cmd == [lean_exe, "--version"]:
            if fail_on == "version_rc":
                return subprocess.CompletedProcess(cmd, 1, "", "err")
            if fail_on == "version_str":
                return subprocess.CompletedProcess(cmd, 0, "Lean (version 4.35.0)\n", "")
            if fail_on == "version_suffix":
                return subprocess.CompletedProcess(cmd, 0, "Lean (version 4.36.0-rc1, Release)\n", "")
            return subprocess.CompletedProcess(cmd, 0, "Lean (version 4.36.0, Release)\n", "")

        if cmd == [lake_exe, "build"]:
            return subprocess.CompletedProcess(cmd, 1 if fail_on == "lake_build" else 0, "", "build fail")

        if cmd == [lake_exe, "env", "lean", "-DwarningAsError=true", "Spec.lean"]:
            return subprocess.CompletedProcess(cmd, 1 if fail_on == "warn" else 0, "warn", "")

        if cmd == [lake_exe, "env", "lean", "VerifyAxioms.lean"]:
            if fail_on == "vax_rc":
                return subprocess.CompletedProcess(cmd, 1, "", "vax fail")
            return subprocess.CompletedProcess(cmd, 0, spec_ax_out, "")

        if cmd == [lake_exe, "env", "leanchecker", "--fresh", "Spec"]:
            return subprocess.CompletedProcess(cmd, 1 if fail_on == "chk_spec" else 0, "", "")

        if cmd == [lake_exe, "env", "leanchecker", "--fresh", "VerifyAxioms"]:
            return subprocess.CompletedProcess(cmd, 1 if fail_on == "chk_vax" else 0, "", "")

        if cmd == [lean_exe, str(cwd / "Probe_omega.lean")]:
            src = (cwd / "Probe_omega.lean").read_text(encoding="utf-8")
            check(v.TOMOGRAPHY_SPECS[0][2] in src and "structure QRat where" in src, "Probe_omega content parity")
            lines = [
                f"'{row[0]}' depends on axioms: [propext, Quot.sound]"
                if i < 6
                else (f"'{row[0]}' depends on axioms: [propext, Classical.choice, Quot.sound]" if i < 12 else f"'{row[0]}' depends on axioms: [sorryAx]")
                for i, row in enumerate(v.TOMOGRAPHY_SPECS)
            ]
            return subprocess.CompletedProcess(cmd, 1, "\n".join(lines) + "\n", "")

        if cmd == [lean_exe, str(cwd / "Probe_decide.lean")]:
            src = (cwd / "Probe_decide.lean").read_text(encoding="utf-8")
            check(v.TOMOGRAPHY_SPECS[5][2] in src, "Probe_decide content parity")
            if empty_decide:
                lines = [f"'{row[0]}' depends on axioms: [sorryAx]" for row in v.TOMOGRAPHY_SPECS]
            else:
                lines = [
                    f"'{row[0]}' does not depend on any axioms" if i in (5, 6) else f"'{row[0]}' depends on axioms: [sorryAx]"
                    for i, row in enumerate(v.TOMOGRAPHY_SPECS)
                ]
            return subprocess.CompletedProcess(cmd, 1, "\n".join(lines) + "\n", "")

        if cmd == [lean_exe, str(cwd / "Probe_grind.lean")]:
            src = (cwd / "Probe_grind.lean").read_text(encoding="utf-8")
            check(v.TOMOGRAPHY_SPECS[-1][2] in src, "Probe_grind content parity")
            lines = [
                f"'{row[0]}' depends on axioms: [propext, Classical.choice, Quot.sound]" if i < 25 else f"'{row[0]}' depends on axioms: [sorryAx]"
                for i, row in enumerate(v.TOMOGRAPHY_SPECS)
            ]
            return subprocess.CompletedProcess(cmd, 1, "\n".join(lines) + "\n", "")

        for strat in ("omega", "decide", "grind"):
            lib_name = f"PassCert_{strat}"
            if cmd == [lake_exe, "build", lib_name]:
                if fail_on == "cert_build":
                    return subprocess.CompletedProcess(cmd, 1, "", "cert build fail")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if cmd == [lake_exe, "env", "lean", str(cwd / f"{lib_name}.lean")]:
                if fail_on == "cert_lean":
                    return subprocess.CompletedProcess(cmd, 1, "", "cert lean fail")
                if strat == "omega":
                    lines = [
                        f"'{row[0]}' depends on axioms: [propext, Quot.sound]"
                        if i < 6
                        else f"'{row[0]}' depends on axioms: [propext, Classical.choice, Quot.sound]"
                        for i, row in enumerate(v.TOMOGRAPHY_SPECS[:12])
                    ]
                    if tamper_cert_ax:
                        lines[0] = f"'{v.TOMOGRAPHY_SPECS[0][0]}' depends on axioms: [propext]"
                    return subprocess.CompletedProcess(cmd, 0, "\n".join(lines) + "\n", "")
                if strat == "decide":
                    lines = [f"'{v.TOMOGRAPHY_SPECS[i][0]}' does not depend on any axioms" for i in (5, 6)]
                    return subprocess.CompletedProcess(cmd, 0, "\n".join(lines) + "\n", "")
                lines = [
                    f"'{row[0]}' depends on axioms: [propext, Classical.choice, Quot.sound]"
                    for row in v.TOMOGRAPHY_SPECS[:25]
                ]
                return subprocess.CompletedProcess(cmd, 0, "\n".join(lines) + "\n", "")
            if cmd == [lake_exe, "env", "leanchecker", lib_name]:
                if fail_on == "cert_chk":
                    return subprocess.CompletedProcess(cmd, 1, "", "cert chk fail")
                return subprocess.CompletedProcess(cmd, 0, "", "")

        if cmd == [lean_exe, str(cwd / "OmegaSplitMitigation.lean")]:
            src = (cwd / "OmegaSplitMitigation.lean").read_text(encoding="utf-8")
            for row in v.OMEGA_CONJ_MITIGATION_SPECS:
                check(row[0] in src and row[1] in src, f"mitigation probe missing {row[0]}")
            if fail_on == "mit_rc":
                return subprocess.CompletedProcess(cmd, 1, "", "mit fail")
            return subprocess.CompletedProcess(cmd, 0, mit_out, "")

        if cmd == [lean_exe, str(cwd / "DiagMechanism.lean")]:
            src = (cwd / "DiagMechanism.lean").read_text(encoding="utf-8")
            check("theorem diag_grind_true : True" in src, "diag missing True")
            check("theorem diag_grind_one_plus_one : 1 + 1 = 2" in src, "diag missing 1+1=2")
            check("Lean.Grind.CommRing.Stepwise.imp_1eq" in src, "diag missing imp_1eq")
            check("pp.explicit true" in src, "diag missing pp.explicit")
            if fail_on == "diag_rc":
                return subprocess.CompletedProcess(cmd, 1, "", "diag fail")
            return subprocess.CompletedProcess(cmd, 0, diag_out, "")

        if cmd in (
            [sys.executable, "-I", "-B", test_script],
            [sys.executable, "-I", "-O", "-B", test_script],
            [sys.executable, "-I", "-B", "-W", "error", test_script],
        ):
            if fail_on == "kg4_test_rc":
                return subprocess.CompletedProcess(cmd, 1, "", "test fail")
            if kg4_diverge and "-O" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "divergent\n", "")
            return subprocess.CompletedProcess(cmd, 0, "test_p393_p395: ALL_TESTS_PASSED\n", "")

        raise TestFailure(f"unexpected mock command (strict argv mismatch): {cmd}")

    return runner


def test_primitives_and_json() -> None:
    check(v.require_strict_int(0, "z") == 0, "int 0")
    check(v.require_strict_int(-7, "n") == -7, "int -7")
    expect_code(lambda: v.require_strict_int(True, "b"), "TYPE_NOT_STRICT_INT", "bool-as-int")
    expect_code(lambda: v.require_strict_int(False, "b"), "TYPE_NOT_STRICT_INT", "false-as-int")
    expect_code(lambda: v.require_strict_int("3", "s"), "TYPE_NOT_STRICT_INT", "str-as-int")

    check(v.require_strict_fraction(3, "i") == Fraction(3, 1), "int to Q")
    check(v.require_strict_fraction(Fraction(3, 4), "q") == Fraction(3, 4), "Q pass")
    expect_code(lambda: v.require_strict_fraction(True, "b"), "TYPE_NOT_EXACT_Q", "bool-as-Q")
    expect_code(lambda: v.require_strict_fraction("1/2", "s"), "TYPE_NOT_EXACT_Q", "str-as-Q")
    check(v.frac_str(Fraction(6, 4)) == "3/2", "frac_str reduced")

    obj = v.loads_strict_json('{"a": 1, "b": [true, "x", null]}')
    check(v.strict_json_eq(obj, {"a": 1, "b": [True, "x", None]}), "strict_json_eq true")
    check(not v.strict_json_eq(True, 1), "bool != int")
    check(not v.strict_json_eq({"a": 1}, {"b": 1}), "dict keys differ")
    check(not v.strict_json_eq({"a": 1}, {"a": 2}), "dict vals differ")
    check(not v.strict_json_eq([1, 2], [1]), "list lens differ")
    check(not v.strict_json_eq([1, 2], [1, 3]), "list vals differ")

    expect_code(lambda: v.loads_strict_json('{"a": 1, "a": 2}'), "JSON_DUP_KEY", "dup key")
    expect_code(lambda: v.loads_strict_json('{"x": 1.25}'), "JSON_FLOAT_FORBIDDEN", "float json")
    expect_code(lambda: v.loads_strict_json('{"x": NaN}'), "JSON_NONFINITE_CONST", "nan json")
    expect_code(lambda: v.loads_strict_json('{"x": Infinity}'), "JSON_NONFINITE_CONST", "inf json")

    # Encoder-side float rejection (construct float via json.loads so test AST stays 0-float)
    fval = json.loads("1.25")
    expect_code(lambda: v.canonical_json({"nested": [1, fval]}), "JSON_FLOAT_FORBIDDEN", "encoder nested list float")
    expect_code(lambda: v.canonical_json({"nested": {"k": fval}}), "JSON_FLOAT_FORBIDDEN", "encoder nested dict float")

    # Lean comment stripper (nested comments, line comments, string literals with escapes, unclosed comment)
    lean_sample = 'def s := "/- keep \\" -- keep -/" -- drop\n/- outer /- inner -/ outer -/\ntheorem ok : True := trivial\n'
    stripped = v.strip_lean_comments(lean_sample)
    check('def s := "/- keep \\" -- keep -/"' in stripped, "str literal preserved")
    check("drop" not in stripped and "outer" not in stripped and "inner" not in stripped, "comments stripped")
    check("theorem ok : True := trivial" in stripped, "code after nested comment preserved")
    expect_code(lambda: v.strip_lean_comments("/- unclosed /- nested -/"), "LEAN_UNCLOSED_COMMENT", "unclosed nested comment")


def test_io_and_manifest_guards() -> None:
    with tempfile.TemporaryDirectory(prefix="p393_test_io_") as ts:
        td = Path(ts)
        f = td / "good.txt"
        v.write_atomic_utf8(f, "hello world\n")
        check(v.read_regular_utf8(f) == "hello world\n", "atomic write/read")

        # Relative path via dot segment
        rel_check = Path(str(td) + "/./good.txt")
        check(v.read_regular_utf8(rel_check) == "hello world\n", "dot segment read")

        # Parent traversal ".." rejected
        expect_code(lambda: v.read_regular_bytes(td / ".." / "good.txt"), "IO_DOTDOT_FORBIDDEN", "dotdot rejected")

        # Short-write loop + zero-byte write cleanup
        orig_write = os.write
        chunks_written: list[int] = []

        def partial_write(fd: int, data: Any) -> int:
            b = bytes(data)
            n = orig_write(fd, b[:3] if len(b) > 3 else b)
            chunks_written.append(n)
            return n

        try:
            os.write = partial_write  # type: ignore[assignment]
            v.write_atomic_utf8(td / "short.txt", "abcdefghij\n")
        finally:
            os.write = orig_write  # type: ignore[assignment]
        check(len(chunks_written) >= 3 and v.read_regular_utf8(td / "short.txt") == "abcdefghij\n", "short write loop")

        def zero_write(fd: int, data: Any) -> int:
            return 0

        try:
            os.write = zero_write  # type: ignore[assignment]
            expect_code(lambda: v.write_atomic_utf8(td / "fail.txt", "abc\n"), "IO_SHORT_WRITE", "zero byte write")
        finally:
            os.write = orig_write  # type: ignore[assignment]
        leftover = [p.name for p in td.iterdir() if ".tmp." in p.name]
        check(len(leftover) == 0, f"temp file cleaned on write failure: {leftover}")

        # CRLF rejected
        crlf = td / "crlf.txt"
        crlf.write_bytes(b"abc\r\n")
        expect_code(lambda: v.read_regular_utf8(crlf), "IO_CRLF_REJECTED", "crlf utf8")

        # Non-regular file (directory) & POSIX FIFO (O_NONBLOCK) rejected
        sub = td / "subdir"
        sub.mkdir()
        expect_code(lambda: v.read_regular_bytes(sub), "IO_NOT_REGULAR", "dir not regular")
        fifo = td / "pipe.fifo"
        os.mkfifo(fifo)
        expect_code(lambda: v.read_regular_bytes(fifo), "IO_NOT_REGULAR", "fifo not regular")

        # Leaf symlink & ancestor-directory symlink rejected BEFORE os.open (lstat pre-check)
        link = td / "sym.txt"
        link.symlink_to(f)
        dir_link = td / "symdir"
        dir_link.symlink_to(sub)
        (sub / "inner.txt").write_text("ok\n", encoding="utf-8")
        orig_open = os.open
        opened_segs: list[Any] = []

        def spy_open(p: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
            opened_segs.append(p)
            if dir_fd is None:
                return orig_open(p, flags, mode)
            return orig_open(p, flags, mode, dir_fd=dir_fd)

        try:
            os.open = spy_open  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(link), "IO_SYMLINK_REJECTED", "leaf symlink rejected")
            expect_code(lambda: v.read_regular_bytes(dir_link / "inner.txt"), "IO_SYMLINK_REJECTED", "ancestor symlink rejected")
            expect_code(lambda: v.read_regular_bytes(f / "child.txt"), "IO_OPEN_FAILED", "non-dir ancestor")
            expect_code(lambda: v.read_regular_bytes(td / "no_such_dir" / "x.txt"), "IO_OPEN_FAILED", "missing dir")
            expect_code(lambda: v.read_regular_bytes(fifo), "IO_NOT_REGULAR", "fifo not regular pre-open")
            expect_code(lambda: v.read_regular_bytes(sub), "IO_NOT_REGULAR", "dir not regular pre-open")
        finally:
            os.open = orig_open  # type: ignore[assignment]
        for forbidden_open in ("sym.txt", "symdir", "good.txt", "no_such_dir", "pipe.fifo", "subdir"):
            check(forbidden_open not in opened_segs, f"lstat must reject {forbidden_open} pre-open: {opened_segs}")

        # Simulated gVisor VFS bypass (O_DIRECTORY|O_NOFOLLOW ignores O_NOFOLLOW) + TOCTOU fstat dev/ino parity
        orig_lstat = os.lstat
        orig_fstat = os.fstat
        real_sub_st = orig_lstat(sub)
        real_f_st = orig_lstat(f)

        def gvisor_open(p: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
            stripped = flags & ~getattr(os, "O_NOFOLLOW", 0)
            if dir_fd is None:
                return orig_open(p, stripped, mode)
            return orig_open(p, stripped, mode, dir_fd=dir_fd)

        class _StaleStat:
            def __init__(self, base: Any, mode_override: int | None = None, ino_delta: int = 0, dev_delta: int = 0) -> None:
                self.st_mode = base.st_mode if mode_override is None else mode_override
                self.st_dev = base.st_dev + dev_delta
                self.st_ino = base.st_ino + ino_delta

        try:
            os.open = gvisor_open  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(dir_link / "inner.txt"), "IO_SYMLINK_REJECTED", "gVisor ancestor symlink")
            expect_code(lambda: v.read_regular_bytes(link), "IO_SYMLINK_REJECTED", "gVisor leaf symlink")

            # Raced lstat returning stale S_ISDIR / S_ISREG stat still caught by fstat (st_dev, st_ino)
            os.lstat = lambda p, dir_fd=None: _StaleStat(real_sub_st, ino_delta=777) if p == "symdir" else orig_lstat(p, dir_fd=dir_fd)  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(dir_link / "inner.txt"), "IO_SYMLINK_REJECTED", "gVisor raced dir ino")
            os.lstat = lambda p, dir_fd=None: _StaleStat(real_sub_st, dev_delta=1) if p == "symdir" else orig_lstat(p, dir_fd=dir_fd)  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(dir_link / "inner.txt"), "IO_SYMLINK_REJECTED", "gVisor raced dir dev")
            os.lstat = lambda p, dir_fd=None: _StaleStat(real_f_st, ino_delta=777) if p == "sym.txt" else orig_lstat(p, dir_fd=dir_fd)  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(link), "IO_SYMLINK_REJECTED", "gVisor raced leaf ino")
            os.lstat = lambda p, dir_fd=None: _StaleStat(real_f_st, dev_delta=1) if p == "sym.txt" else orig_lstat(p, dir_fd=dir_fd)  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(link), "IO_SYMLINK_REJECTED", "gVisor raced leaf dev")
        finally:
            os.lstat = orig_lstat  # type: ignore[assignment]
            os.open = orig_open  # type: ignore[assignment]

        # Non-dir ancestor, ELOOP/EACCES during open, and fstat S_ISLNK/not-S_ISDIR/not-S_ISREG checks
        expect_code(lambda: v.read_regular_bytes(f / "child.txt"), "IO_OPEN_FAILED", "non-dir ancestor")
        try:
            os.open = lambda p, fl, mode=0o777, dir_fd=None: (_ for _ in ()).throw(OSError(errno.ELOOP, "eloop")) if p == "subdir" else (orig_open(p, fl, mode) if dir_fd is None else orig_open(p, fl, mode, dir_fd=dir_fd))  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(sub / "inner.txt"), "IO_SYMLINK_REJECTED", "open dir ELOOP")
            os.open = lambda p, fl, mode=0o777, dir_fd=None: (_ for _ in ()).throw(OSError(errno.EACCES, "eacces")) if p == "subdir" else (orig_open(p, fl, mode) if dir_fd is None else orig_open(p, fl, mode, dir_fd=dir_fd))  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(sub / "inner.txt"), "IO_OPEN_FAILED", "open dir EACCES")
            os.open = lambda p, fl, mode=0o777, dir_fd=None: (_ for _ in ()).throw(OSError(errno.ELOOP, "eloop")) if p == "inner.txt" else (orig_open(p, fl, mode) if dir_fd is None else orig_open(p, fl, mode, dir_fd=dir_fd))  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(sub / "inner.txt"), "IO_SYMLINK_REJECTED", "open leaf ELOOP")
            os.open = lambda p, fl, mode=0o777, dir_fd=None: (_ for _ in ()).throw(OSError(errno.EACCES, "eacces")) if p == "inner.txt" else (orig_open(p, fl, mode) if dir_fd is None else orig_open(p, fl, mode, dir_fd=dir_fd))  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(sub / "inner.txt"), "IO_OPEN_FAILED", "open leaf EACCES")
        finally:
            os.open = orig_open  # type: ignore[assignment]

        dir_depth = len((sub / "inner.txt").parent.parts) - 1
        for bad_mode in (stat.S_IFLNK | 0o777, stat.S_IFREG | 0o644):
            dc = [0]

            def bad_dir_fstat(fd: int, bm: int = bad_mode) -> Any:
                dc[0] += 1
                st = orig_fstat(fd)
                return _StaleStat(st, mode_override=bm) if dc[0] == dir_depth else st

            try:
                os.fstat = bad_dir_fstat  # type: ignore[assignment]
                expect_code(lambda: v.read_regular_bytes(sub / "inner.txt"), "IO_SYMLINK_REJECTED", "bad dir fstat mode")
            finally:
                os.fstat = orig_fstat  # type: ignore[assignment]

        orig_read = os.read
        for bad_lmode, exp_lcode in ((stat.S_IFLNK | 0o777, "IO_SYMLINK_REJECTED"), (stat.S_IFIFO | 0o600, "IO_NOT_REGULAR")):
            read_calls: list[int] = []
            try:
                os.fstat = lambda fd, bm=bad_lmode: _StaleStat(orig_fstat(fd), mode_override=bm) if stat.S_ISREG(orig_fstat(fd).st_mode) else orig_fstat(fd)  # type: ignore[assignment]
                os.read = lambda fd, n: (read_calls.append(fd), orig_read(fd, n))[1]  # type: ignore[assignment]
                expect_code(lambda: v.read_regular_bytes(f), exp_lcode, "bad leaf fstat mode")
            finally:
                os.read = orig_read  # type: ignore[assignment]
                os.fstat = orig_fstat  # type: ignore[assignment]
            check(len(read_calls) == 0, f"os.read must not run on bad leaf fstat: {read_calls}")

        # Missing file / directory open failure
        expect_code(lambda: v.read_regular_bytes(td / "missing.txt"), "IO_OPEN_FAILED", "missing file")
        expect_code(lambda: v.read_regular_bytes(td / "no_such_dir" / "x.txt"), "IO_OPEN_FAILED", "missing dir")

        # Post-read fstat identity drift rejected
        reg_fstat_calls = [0]

        class _FakeStat:
            def __init__(self, base: Any, ino_delta: int) -> None:
                self.st_mode = base.st_mode
                self.st_dev = base.st_dev
                self.st_ino = base.st_ino + ino_delta

        def drifting_fstat(fd: int) -> Any:
            st = orig_fstat(fd)
            if stat.S_ISREG(st.st_mode):
                reg_fstat_calls[0] += 1
                if reg_fstat_calls[0] >= 2:
                    return _FakeStat(st, 1)
            return st

        try:
            os.fstat = drifting_fstat  # type: ignore[assignment]
            expect_code(lambda: v.read_regular_bytes(f), "IO_NOT_REGULAR", "post-read fstat inode drift")
        finally:
            os.fstat = orig_fstat  # type: ignore[assignment]

        # Prereg CRLF & hash mismatch
        (td / "PREREGISTRATION.md").write_bytes(b"bad\r\n")
        expect_code(lambda: v.verify_prereg_anchor(td), "PREREG_CRLF", "prereg crlf")
        (td / "PREREGISTRATION.md").write_bytes(b"bad\n")
        expect_code(lambda: v.verify_prereg_anchor(td), "PREREG_HASH_MISMATCH", "prereg mismatch")

        # Manifest, lakefile, toolchain, statement parity, & prelude parity guards
        (td / "lean-toolchain").write_text("leanprover/lean4:v4.35.0\n", encoding="utf-8")
        expect_code(lambda: v.verify_manifest_and_toolchain(td), "TOOLCHAIN_MISMATCH", "bad tc")
        (td / "lean-toolchain").write_text(v.EXPECTED_TOOLCHAIN + "\n", encoding="utf-8")

        (td / "lakefile.toml").write_text('name = "x"\n[[require]]\nname = "mathlib"\n', encoding="utf-8")
        expect_code(lambda: v.verify_manifest_and_toolchain(td), "LAKEFILE_UNEXPECTED_KEY", "lakefile require key")
        (td / "lakefile.toml").write_text('name = "x"\ndefaultTargets = ["Spec"]\n', encoding="utf-8")

        (td / "lake-manifest.json").write_text("[]\n", encoding="utf-8")
        expect_code(lambda: v.verify_manifest_and_toolchain(td), "MANIFEST_NOT_DICT", "list manifest")
        (td / "lake-manifest.json").write_text('{"packages": ["mathlib"]}\n', encoding="utf-8")
        expect_code(lambda: v.verify_manifest_and_toolchain(td), "MANIFEST_NONEMPTY_PACKAGES", "nonempty pkgs")
        (td / "lake-manifest.json").write_text('{"packages": []}\n', encoding="utf-8")

        (td / "Spec.lean").write_text("-- empty\n", encoding="utf-8")
        (td / "VerifyAxioms.lean").write_text("import Spec\n", encoding="utf-8")
        expect_code(lambda: v.verify_manifest_and_toolchain(td), "SPEC_EMPTY_THEOREMS", "0 thms")

        (td / "Spec.lean").write_text("theorem a : True := trivial\ntheorem a : True := trivial\n", encoding="utf-8")
        expect_code(lambda: v.verify_manifest_and_toolchain(td), "SPEC_DUP_THEOREMS", "dup thms")

        (td / "Spec.lean").write_text("theorem a : True := trivial\n", encoding="utf-8")
        expect_code(lambda: v.verify_manifest_and_toolchain(td), "VERIFY_AXIOMS_COVERAGE_MISMATCH", "vax mismatch")

        (td / "VerifyAxioms.lean").write_text("import Spec\n#print axioms Spec.a\n", encoding="utf-8")
        expect_code(lambda: v.verify_manifest_and_toolchain(td), "PART_A_MISSING_IN_SPEC", "part a missing")

        # Statement parity mismatch (first Part-A theorem has wrong statement)
        real_spec = v.read_regular_utf8(STUDY_DIR / "Spec.lean")
        real_vax = v.read_regular_utf8(STUDY_DIR / "VerifyAxioms.lean")
        tampered_spec = real_spec.replace("a + b + c = c + a + b", "a + b + c = a + b + c", 1)
        (td / "Spec.lean").write_text(tampered_spec, encoding="utf-8")
        (td / "VerifyAxioms.lean").write_text(real_vax, encoding="utf-8")
        expect_code(lambda: v.verify_manifest_and_toolchain(td), "TOMO_STMT_PARITY_MISMATCH", "stmt parity mismatch")

        # Prelude parity mismatch (alter a prelude definition in Spec.lean)
        tampered_prelude = real_spec.replace("def clampDec (x lo hi : Int) : Int :=", "def clampDecAlt (x lo hi : Int) : Int :=", 1)
        (td / "Spec.lean").write_text(tampered_prelude, encoding="utf-8")
        expect_code(lambda: v.verify_manifest_and_toolchain(td), "PRELUDE_PARITY_MISMATCH", "prelude parity mismatch")

        # Mitigation statement parity guard
        (td / "Spec.lean").write_text(real_spec, encoding="utf-8")
        orig_mit = v.OMEGA_CONJ_MITIGATION_SPECS
        try:
            v.OMEGA_CONJ_MITIGATION_SPECS = ((orig_mit[0][0], "True", "trivial"),) + orig_mit[1:]
            expect_code(lambda: v.verify_manifest_and_toolchain(td), "OMEGA_MIT_STMT_MISMATCH", "mit stmt mismatch")
        finally:
            v.OMEGA_CONJ_MITIGATION_SPECS = orig_mit

    # Real study dir anchor & manifest pass
    prereg = v.verify_prereg_anchor(STUDY_DIR)
    check(prereg["locked"] is True and prereg["sha256"] == v.PREREG_SHA256, "real prereg")
    man = v.verify_manifest_and_toolchain(STUDY_DIR)
    check(
        man["spec_theorem_count"] == 84
        and man["verify_axioms_count"] == 84
        and man["statement_parity_count"] == 30
        and man["mitigation_parity_count"] == 6
        and man["prelude_block_count"] == 10
        and man["lakefile_external_deps"] == 0,
        "real manifest 84 + full parity",
    )


def test_axioms_and_cgls() -> None:
    parsed = v.parse_print_axioms(
        "noise line\n'Spec.a' does not depend on any axioms\n'Spec.b' depends on axioms: [propext]\n'Spec.c' depends on axioms: [propext, Quot.sound]\n"
    )
    res = v.check_pure_init_axioms(parsed, {"Spec.a", "Spec.b", "Spec.c"})
    check(res["zero_axiom_count"] == 1 and res["propext_only_count"] == 1 and res["choice_free"] is True, "ax summary")

    expect_code(lambda: v.check_pure_init_axioms(parsed, set()), "AXIOM_CHECK_EMPTY_REQUIRED", "empty req")
    expect_code(lambda: v.check_pure_init_axioms(parsed, {"Spec.missing"}), "AXIOM_MISSING_THEOREM", "missing thm")
    expect_code(lambda: v.check_pure_init_axioms({"Spec.x": ["Classical.choice"]}, {"Spec.x"}), "AXIOM_FORBIDDEN_Classical_choice", "choice")
    expect_code(lambda: v.check_pure_init_axioms({"Spec.x": ["sorryAx"]}, {"Spec.x"}), "AXIOM_FORBIDDEN_sorryAx", "sorry")
    expect_code(lambda: v.check_pure_init_axioms({"Spec.x": ["Lean.ofReduceBool"]}, {"Spec.x"}), "AXIOM_FORBIDDEN_Lean_ofReduceBool", "reduceBool")
    expect_code(lambda: v.check_pure_init_axioms({"Spec.x": ["Lean.ofReduceNat"]}, {"Spec.x"}), "AXIOM_FORBIDDEN_Lean_ofReduceNat", "reduceNat")
    expect_code(lambda: v.check_pure_init_axioms({"Spec.x": ["Lean.trustCompiler"]}, {"Spec.x"}), "AXIOM_FORBIDDEN_Lean_trustCompiler", "trustCompiler")
    expect_code(lambda: v.check_pure_init_axioms({"Spec.x": ["CustomAx"]}, {"Spec.x"}), "AXIOM_UNEXPECTED", "unexpected")

    check(v.classify_tactic_axioms(False, []) == "SOLVER_FAILED", "cls failed")
    check(v.classify_tactic_axioms(True, ["Classical.choice"]) == "UNSAFE_FOR_CHOICE_FREE_PURE_INIT", "cls unsafe")
    check(v.classify_tactic_axioms(True, []) == "SAFE_ZERO_AXIOMS", "cls zero")
    check(v.classify_tactic_axioms(True, ["propext"]) == "SAFE_CHOICE_FREE_PURE_INIT", "cls choice-free")

    # Tactic mechanism diagnostics happy path + every failure branch (P1-2)
    diag_raw = _sample_diag_stdout()
    diag_ax = v.parse_print_axioms(diag_raw)
    diag_blocks = v.parse_pp_explicit_blocks(diag_raw)
    diag_ok = v.verify_tactic_mechanism_diagnostics(diag_ax, diag_blocks)
    check(diag_ok["all_mechanisms_confirmed"] is True, "diag confirmed")
    check(diag_ok["omega_conj_leak"]["pp_explicit_classical_prop_decidable_count"] == 2, "propDecidable x2")

    for key, bad_ax, code in (
        ("diag_grind_true", ["propext"], "DIAG_GRIND_TRUE_AXIOMS_MISMATCH"),
        ("diag_grind_one_plus_one", ["propext"], "DIAG_GRIND_1PLUS1_AXIOMS_MISMATCH"),
        ("Lean.Grind.CommRing.Stepwise.imp_1eq", ["propext"], "DIAG_IMP1EQ_AXIOMS_MISMATCH"),
        ("Lean.Omega.Decidable.or_not_not_of_not_and", ["propext"], "DIAG_OR_NOT_NOT_AXIOMS_MISMATCH"),
        ("diag_omega_clean", ["propext", "Classical.choice", "Quot.sound"], "DIAG_OMEGA_CLEAN_AXIOMS_MISMATCH"),
        ("diag_omega_conj_leak", ["propext", "Quot.sound"], "DIAG_OMEGA_CONJ_AXIOMS_MISMATCH"),
    ):
        ax_copy = dict(diag_ax)
        ax_copy[key] = bad_ax
        expect_code(lambda ac=ax_copy: v.verify_tactic_mechanism_diagnostics(ac, diag_blocks), code, f"diag ax {key}")

    for bkey, bval, code in (
        ("diag_grind_true._proof_1_1", "trivial", "DIAG_GRIND_TRUE_NO_BYCONTRADICTION"),
        ("diag_grind_one_plus_one._proof_1_1", "rfl", "DIAG_GRIND_1PLUS1_NO_BYCONTRADICTION"),
        ("diag_omega_clean", "fun a b h => h", "DIAG_OMEGA_CLEAN_NO_DEC_BYCONTRADICTION"),
        ("diag_omega_clean", "@Decidable.byContradiction Classical.propDecidable", "DIAG_OMEGA_CLEAN_UNEXPECTED_CLASSICAL"),
        ("diag_omega_clean", "@Decidable.byContradiction @Classical.byContradiction", "DIAG_OMEGA_CLEAN_UNEXPECTED_CLASSICAL"),
        ("diag_omega_conj_leak", "trivial", "DIAG_OMEGA_CONJ_NO_DEC_BYCONTRADICTION"),
        ("diag_omega_conj_leak._proof_1_1", "Classical.propDecidable Classical.propDecidable", "DIAG_OMEGA_CONJ_NO_OR_NOT_NOT"),
        ("diag_omega_conj_leak._proof_1_1", "@Lean.Omega.Decidable.or_not_not_of_not_and Classical.propDecidable", "DIAG_OMEGA_CONJ_NO_PROP_DECIDABLE"),
    ):
        blk_copy = dict(diag_blocks)
        blk_copy[bkey] = bval
        expect_code(lambda bc=blk_copy: v.verify_tactic_mechanism_diagnostics(diag_ax, bc), code, f"diag blk {bkey}")

    # Exact-Q vector & matrix operations + boundaries
    expect_code(lambda: v.q_dot([Fraction(1, 1)], []), "CGLS_DIM_MISMATCH", "dot dim")
    expect_code(lambda: v.q_matvec([], []), "CGLS_EMPTY_MATRIX", "matvec empty")
    expect_code(lambda: v.q_matvec_t([], []), "CGLS_EMPTY_MATRIX", "matvec_t empty")
    expect_code(lambda: v.q_matvec_t([[Fraction(1, 1)]], []), "CGLS_DIM_MISMATCH", "matvec_t dim")
    expect_code(lambda: v.q_matvec_t([[Fraction(1, 1)], [Fraction(1, 1), Fraction(2, 1)]], [Fraction(1, 1), Fraction(1, 1)]), "CGLS_RAGGED_MATRIX", "ragged")

    r = [Fraction(3, 1), Fraction(4, 1), Fraction(5, 1)]
    q = [Fraction(1, 1), Fraction(2, 1), Fraction(-1, 1)]
    s1 = v.verify_cgls_1step(r, q)
    check(s1["strict_decrease"] is True and s1["orth_dot"] == "0/1" and s1["excess"] == "0/1", "1step strict")

    s_orth = v.verify_cgls_1step([Fraction(1, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(2, 1)])
    check(s_orth["strict_decrease"] is False and s_orth["nr_next"] == s_orth["nr"], "1step orth boundary")

    expect_code(lambda: v.verify_cgls_1step(r, q[:2]), "CGLS_DIM_MISMATCH", "1step dim")
    expect_code(lambda: v.verify_cgls_1step(r, [Fraction(0, 1)] * 3), "CGLS_ZERO_Q", "1step zero q")
    expect_code(lambda: v.verify_cgls_1step(r, q, step_alpha=Fraction(1, 2)), "CGLS_NOT_ORTHOGONAL", "wrong alpha")
    expect_code(lambda: v.verify_cgls_1step(r, q, step_alpha=Fraction(-1, 1)), "CGLS_MONOTONICITY_VIOLATED", "sign flip")

    expect_code(lambda: v.verify_cgls_step_certificate(r, [Fraction(0, 1)] * 3, Fraction(1, 1), r), "CGLS_ZERO_Q", "cert zero q")
    expect_code(lambda: v.verify_cgls_step_certificate(r, q, Fraction(1, 1), [Fraction(0, 1)] * 3), "CGLS_OPTIMALITY_VIOLATED", "cert below opt")
    expect_code(
        lambda: v.verify_cgls_step_certificate([Fraction(10, 1), Fraction(0, 1)], [Fraction(1, 1), Fraction(0, 1)], Fraction(10, 1), [Fraction(0, 1), Fraction(5, 1)]),
        "CGLS_ENERGY_ID_MISMATCH",
        "cert orth wrong energy",
    )
    v.verify_cgls_perturbed_strict_excess(Fraction(10, 1), [Fraction(11, 1)])
    expect_code(lambda: v.verify_cgls_perturbed_strict_excess(Fraction(10, 1), []), "CGLS_EMPTY_PERTURBED", "empty perturbed")
    expect_code(lambda: v.verify_cgls_perturbed_strict_excess(Fraction(10, 1), [Fraction(10, 1)]), "CGLS_PERTURBED_STEP_NOT_WORSE", "eq perturbed boundary")
    v.verify_cgls_progress(Fraction(10, 1), Fraction(9, 1), 1)
    expect_code(lambda: v.verify_cgls_progress(Fraction(10, 1), Fraction(9, 1), 0), "CGLS_ZERO_STEPS", "0 steps")
    expect_code(lambda: v.verify_cgls_progress(Fraction(10, 1), Fraction(10, 1), 1), "CGLS_NO_PROGRESS", "eq progress boundary")

    expect_code(lambda: v.run_exact_cgls([[Fraction(1, 1)]], [Fraction(1, 1)], 0), "CGLS_BAD_MAX_ITERS", "max_iters 0")
    expect_code(lambda: v.run_exact_cgls([], [], 2), "CGLS_DIM_MISMATCH", "empty A")
    expect_code(lambda: v.run_exact_cgls([[Fraction(1, 1)]], [Fraction(1, 1), Fraction(2, 1)], 2), "CGLS_DIM_MISMATCH", "bad b len")
    expect_code(lambda: v.run_exact_cgls([[Fraction(1, 1)]], [Fraction(0, 1)], 2), "CGLS_ZERO_STEPS", "zero steps")

    cgls_2x2 = v.run_exact_cgls([[Fraction(2, 1), Fraction(1, 1)], [Fraction(1, 1), Fraction(3, 1)]], [Fraction(5, 1), Fraction(7, 1)], 4)
    check(cgls_2x2["converged_exact"] is True and cgls_2x2["nr_final"] == "0/1", "2x2 exact solve")


def test_thermal_and_tau() -> None:
    scales8 = [Fraction(10 + k, 10) for k in range(8)]
    res = v.simulate_thermal_protocols(Fraction(100, 1), Fraction(80, 1), scales8, Fraction(7, 1), Fraction(3, 1), Fraction(1, 2))
    check(res["cotimed_mult_mean_ratio"] == "5/4", "cotimed mean 5/4")
    check(res["cotimed_mult_max_err"] == "0/1", "cotimed 0")
    check(res["abba_lin_bias"] == "0/1", "abba lin 0")
    check(res["abab_lin_bias"] == "-3/1", "abab lin -m")
    check(res["abba_quad_bias"] == "1/1", "abba quad 2*c")
    check(res["tm8_quad_bias"] == "0/1", "tm8 quad 0")

    expect_code(lambda: v.simulate_thermal_protocols(Fraction(0, 1), Fraction(1, 1), scales8, Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)), "THERMAL_NONPOS_TIME", "ta 0")
    expect_code(lambda: v.simulate_thermal_protocols(Fraction(1, 1), Fraction(0, 1), scales8, Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)), "THERMAL_NONPOS_TIME", "tb 0")
    expect_code(lambda: v.simulate_thermal_protocols(Fraction(1, 1), Fraction(1, 1), scales8[:7], Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)), "THERMAL_BAD_LEN", "len 7")
    expect_code(lambda: v.simulate_thermal_protocols(Fraction(1, 1), Fraction(1, 1), [], Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)), "THERMAL_BAD_LEN", "len 0")
    expect_code(lambda: v.simulate_thermal_protocols(Fraction(1, 1), Fraction(1, 1), scales8 + scales8[:4], Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)), "THERMAL_BAD_LEN", "len 12")
    expect_code(lambda: v.simulate_thermal_protocols(Fraction(1, 1), Fraction(1, 1), [Fraction(0, 1)] + scales8[1:], Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)), "THERMAL_NONPOS_SCALE", "scale 0")

    # Untrusted thermal cancellation certificate validator probes (incl. ABAB == -m)
    v.certify_thermal_cancellation(Fraction(1, 1), Fraction(0, 1), 8, Fraction(3, 1), Fraction(1, 2), Fraction(0, 1), Fraction(1, 1), Fraction(-3, 1), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1))
    expect_code(lambda: v.certify_thermal_cancellation(Fraction(1, 1), Fraction(0, 1), 8, Fraction(3, 1), Fraction(1, 2), Fraction(1, 100), Fraction(1, 1), Fraction(-3, 1), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)), "THERMAL_COTIMED_MULT_DRIFT", "cotimed drift")
    expect_code(lambda: v.certify_thermal_cancellation(Fraction(1, 1), Fraction(0, 1), 8, Fraction(3, 1), Fraction(1, 2), Fraction(0, 1), Fraction(2, 1), Fraction(-3, 1), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)), "THERMAL_COTIMED_PROD_DRIFT", "prod drift")
    expect_code(lambda: v.certify_thermal_cancellation(Fraction(1, 1), Fraction(0, 1), 8, Fraction(3, 1), Fraction(1, 2), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)), "THERMAL_ABAB_LINEAR_RESIDUAL_MISMATCH", "abab lin mismatch")
    expect_code(lambda: v.certify_thermal_cancellation(Fraction(1, 1), Fraction(0, 1), 8, Fraction(3, 1), Fraction(1, 2), Fraction(0, 1), Fraction(1, 1), Fraction(-3, 1), Fraction(1, 1), Fraction(1, 1), Fraction(0, 1)), "THERMAL_ABBA_LINEAR_DRIFT", "abba lin drift")
    expect_code(lambda: v.certify_thermal_cancellation(Fraction(1, 1), Fraction(0, 1), 8, Fraction(3, 1), Fraction(1, 2), Fraction(0, 1), Fraction(1, 1), Fraction(-3, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)), "THERMAL_ABBA_QUAD_RESIDUAL_MISMATCH", "abba quad mismatch")
    expect_code(lambda: v.certify_thermal_cancellation(Fraction(1, 1), Fraction(0, 1), 8, Fraction(3, 1), Fraction(1, 2), Fraction(0, 1), Fraction(1, 1), Fraction(-3, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1)), "THERMAL_TM8_QUAD_DRIFT", "tm8 drift")

    # Self-check exact boundaries
    v.check_self_check_ratio(Fraction(21, 20), Fraction(1, 20))
    v.check_self_check_ratio(Fraction(19, 20), Fraction(1, 20))
    v.check_self_check_ratio(Fraction(1, 1), Fraction(0, 1))
    expect_code(lambda: v.check_self_check_ratio(Fraction(57, 73), Fraction(1, 20)), "SELF_CHECK_DRIFT_EXCEEDED", "measured 57/73 drift")
    expect_code(lambda: v.check_self_check_ratio(Fraction(106, 100), Fraction(1, 20)), "SELF_CHECK_DRIFT_EXCEEDED", "drift high")
    expect_code(lambda: v.check_self_check_ratio(Fraction(0, 1), Fraction(1, 20)), "SELF_CHECK_BAD_BOUNDS", "obs 0")
    expect_code(lambda: v.check_self_check_ratio(Fraction(1, 1), Fraction(-1, 20)), "SELF_CHECK_BAD_BOUNDS", "neg max")

    # TAU ladder exact boundaries
    s_zero = v.score_tau_ladder(0, 5, Fraction(1, 1))
    s_part = v.score_tau_ladder(4, 5, Fraction(1000, 1))
    s_full = v.score_tau_ladder(5, 5, Fraction(1, 1000))
    check(s_zero < s_part < s_full, "tau monotonic")
    expect_code(lambda: v.score_tau_ladder(0, 0, Fraction(1, 1)), "TAU_BAD_K_TOTAL", "k=0")
    expect_code(lambda: v.score_tau_ladder(-1, 5, Fraction(1, 1)), "TAU_BAD_N_SOLVED", "n=-1")
    expect_code(lambda: v.score_tau_ladder(6, 5, Fraction(1, 1)), "TAU_BAD_N_SOLVED", "n>k")
    expect_code(lambda: v.score_tau_ladder(5, 5, Fraction(0, 1)), "TAU_NONPOS_SPEEDUP", "sp=0")


def test_kg4_kg5_and_cli() -> None:
    spec_src = v.read_regular_utf8(STUDY_DIR / "Spec.lean")
    spec_thms = v.THM_DECL_RE.findall(v.strip_lean_comments(spec_src))
    fake_bin = Path("/nonexistent_bin_for_mock")

    # KG-4 in-script hygiene guards
    with tempfile.TemporaryDirectory(prefix="p393_kg4_") as ts:
        td = Path(ts)
        (td / "verify_p393_p395.py").write_text("x = 1\n", encoding="utf-8")
        (td / "test_p393_p395.py").write_text("y = 2\n", encoding="utf-8")
        kg4_ok = v.verify_kg4_in_script_hygiene(td, cmd_runner=_make_mock_runner(spec_thms, fake_bin, study_dir=td))
        check(kg4_ok["test_suite_3x_bit_identical"] is True and kg4_ok["bare_assert_count"] == 0, "kg4 happy")

        expect_code(
            lambda: v.verify_kg4_in_script_hygiene(td, cmd_runner=_make_mock_runner(spec_thms, fake_bin, study_dir=td, fail_on="kg4_test_rc")),
            "KG4_TEST_3X_FAILED",
            "kg4 3x fail",
        )
        expect_code(
            lambda: v.verify_kg4_in_script_hygiene(td, cmd_runner=_make_mock_runner(spec_thms, fake_bin, study_dir=td, kg4_diverge=True)),
            "KG4_TEST_3X_NON_DETERMINISTIC",
            "kg4 3x diverge",
        )

        (td / "verify_p393_p395.py").write_text("ass" + "ert True\n", encoding="utf-8")
        expect_code(lambda: v.verify_kg4_in_script_hygiene(td, cmd_runner=_make_mock_runner(spec_thms, fake_bin, study_dir=td)), "KG4_BARE_ASSERT_FOUND", "kg4 assert")
        (td / "verify_p393_p395.py").write_text("x = 1" + ".5\n", encoding="utf-8")
        expect_code(lambda: v.verify_kg4_in_script_hygiene(td, cmd_runner=_make_mock_runner(spec_thms, fake_bin, study_dir=td)), "KG4_FLOAT_LITERAL_FOUND", "kg4 float lit")

    # KG-5 in-script static hygiene guards
    with tempfile.TemporaryDirectory(prefix="p393_kg5_") as ts:
        td = Path(ts)
        (td / "Spec.lean").write_text("-- sorry in comment is ok\ntheorem ok : True := trivial\n", encoding="utf-8")
        (td / "VerifyAxioms.lean").write_text("#print axioms Spec.ok\n", encoding="utf-8")
        (td / ".git").mkdir()
        (td / ".git" / "HEAD").write_bytes(b"\x7fELF")  # inside .git, must be skipped cleanly
        kg5_ok = v.verify_kg5_in_script_hygiene(td)
        check(kg5_ok["elf_count"] == 0 and kg5_ok["forbidden_lean_keyword_count"] == 0, "kg5 clean + skip .git")

        # .lake dir rejected
        (td / ".lake").mkdir()
        expect_code(lambda: v.verify_kg5_in_script_hygiene(td), "KG5_LAKE_ARTIFACT_PRESENT", "kg5 .lake")
        (td / ".lake").rmdir()

        # __pycache__ dir & .pyc file rejected
        (td / "__pycache__").mkdir()
        expect_code(lambda: v.verify_kg5_in_script_hygiene(td), "KG5_PYCACHE_PRESENT", "kg5 pycache dir")
        (td / "__pycache__").rmdir()
        (td / "mod.PYC").write_bytes(b"abc")
        expect_code(lambda: v.verify_kg5_in_script_hygiene(td), "KG5_PYCACHE_PRESENT", "kg5 pyc file")
        (td / "mod.PYC").unlink()

        # Symlink dir & file rejected
        (td / "symd").symlink_to(td / ".git")
        expect_code(lambda: v.verify_kg5_in_script_hygiene(td), "KG5_SYMLINK_PRESENT", "kg5 sym dir")
        (td / "symd").unlink()
        (td / "symf").symlink_to(td / "Spec.lean")
        expect_code(lambda: v.verify_kg5_in_script_hygiene(td), "KG5_SYMLINK_PRESENT", "kg5 sym file")
        (td / "symf").unlink()

        # ELF binary, CRLF, host path leak, forbidden Lean keyword rejected
        (td / "bin.out").write_bytes(b"\x7fELFabc")
        expect_code(lambda: v.verify_kg5_in_script_hygiene(td), "KG5_ELF_BINARY_PRESENT", "kg5 elf")
        (td / "bin.out").unlink()

        (td / "bad.txt").write_bytes(b"line\r\n")
        expect_code(lambda: v.verify_kg5_in_script_hygiene(td), "KG5_CRLF_PRESENT", "kg5 crlf")
        (td / "bad.txt").unlink()

        (td / "leak.txt").write_text("path=" + "/ho" + "me/alice/x\n", encoding="utf-8")
        expect_code(lambda: v.verify_kg5_in_script_hygiene(td), "KG5_HOST_PATH_LEAK", "kg5 host leak")
        (td / "leak.txt").unlink()

        (td / "Spec.lean").write_text("theorem bad : True := by sorry\n", encoding="utf-8")
        expect_code(lambda: v.verify_kg5_in_script_hygiene(td), "KG5_FORBIDDEN_LEAN_KEYWORD", "kg5 sorry")

    # main() CLI (--write, --check, --live-lean, default, stdout/stderr separation) in isolated temp copy
    with tempfile.TemporaryDirectory(prefix="p393_cli_") as ts:
        td = Path(ts)
        for fname in (
            "PREREGISTRATION.md",
            "lean-toolchain",
            "lakefile.toml",
            "lake-manifest.json",
            "Spec.lean",
            "VerifyAxioms.lean",
            "verify_p393_p395.py",
            "test_p393_p395.py",
        ):
            shutil.copyfile(STUDY_DIR / fname, td / fname)

        mock_r = _make_mock_runner(spec_thms, fake_bin, study_dir=td)
        out1, err1 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out1), contextlib.redirect_stderr(err1):
            rc1 = v.main(["--live-lean", "--write"], study_dir=td, cmd_runner=mock_r, lean_bin_dir=fake_bin)
        check(rc1 == 0, "main --write rc 0")
        check((td / "results.json").is_file(), "results.json written")
        check("wall_ms=" in err1.getvalue() and "peak_rss_kib=" in err1.getvalue() and "overall_pass=True" in err1.getvalue(), "stderr telemetry")
        check("wall_ms=" not in out1.getvalue(), "stdout free of telemetry")

        out2, err2 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
            rc2 = v.main(["--check"], study_dir=td, cmd_runner=mock_r, lean_bin_dir=fake_bin)
        check(rc2 == 0 and out2.getvalue() == out1.getvalue(), "main --check bit-identical")

        out3, err3 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out3), contextlib.redirect_stderr(err3):
            rc3 = v.main([], study_dir=td, cmd_runner=mock_r, lean_bin_dir=fake_bin)
        check(rc3 == 0 and out3.getvalue() == out1.getvalue(), "main default bit-identical")

        # Tamper results.json and verify --check fails closed
        v.write_atomic_utf8(td / "results.json", '{"tampered": true}\n')
        out4, err4 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out4), contextlib.redirect_stderr(err4):
            expect_code(
                lambda: v.main(["--check"], study_dir=td, cmd_runner=mock_r, lean_bin_dir=fake_bin),
                "RESULTS_PARITY_MISMATCH",
                "main --check detects tamper",
            )


def test_lean_runner_and_r5() -> None:
    spec_src = v.read_regular_utf8(STUDY_DIR / "Spec.lean")
    spec_thms = v.THM_DECL_RE.findall(v.strip_lean_comments(spec_src))
    fake_bin = Path("/nonexistent_bin_for_mock")

    # Happy path with strict-argv mock runner
    full = v.run_full_verification(STUDY_DIR, cmd_runner=_make_mock_runner(spec_thms, fake_bin), lean_bin_dir=fake_bin)
    check(full["overall_pass"] is True, "mock full pass")
    check(full["r5_negative_controls"]["count"] == 20, "r5 count 20")
    check(full["part_b_thermal_16x_benchmark"]["seq_null_self_check_rejected"]["rejected"] is True, "seq null rejected")
    check(len(full["kill_gates"]) == 5 and all(val is True for val in full["kill_gates"].values()), "all 5 kill gates true")
    check(full["part_a_lean436_tomography"]["spec_certification"]["leanchecker_spec_fresh"] is True, "spec fresh")
    check(full["part_a_lean436_tomography"]["tactic_mechanism_diagnostics"]["all_mechanisms_confirmed"] is True, "diag ok")
    for strat in ("omega", "decide", "grind", "constructive"):
        check(full["part_a_lean436_tomography"]["strategy_summary"][strat]["leanchecker_rc"] == 0, f"{strat} rc 0")
    check(full["part_a_lean436_tomography"]["strategy_summary"]["decide"]["safe_for_choice_free_pure_init"] is True, "decide safe")
    check(full["part_a_lean436_tomography"]["strategy_summary"]["grind"]["safe_for_choice_free_pure_init"] is False, "grind unsafe")

    # Empty passing strategy boundary (passed_cnt == 0 => safe is False AND leanchecker_rc is None)
    part_empty = v.run_live_lean_certification(
        STUDY_DIR,
        cmd_runner=_make_mock_runner(spec_thms, fake_bin, empty_decide=True),
        lean_bin_dir=fake_bin,
    )
    check(part_empty["strategy_summary"]["decide"]["safe_for_choice_free_pure_init"] is False, "empty decide not safe")
    check(part_empty["strategy_summary"]["decide"]["leanchecker_rc"] is None, "empty decide leanchecker_rc None")

    # Subprocess timeout & OS error wrapping (P2-5)
    def timeout_runner(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: int) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, timeout_s)

    def oserr_runner(cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: int) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("no binary")

    expect_code(lambda: v._invoke_cmd(timeout_runner, ["x"], STUDY_DIR, {}, 5), "SUBPROCESS_TIMEOUT", "timeout wrap")
    expect_code(lambda: v._invoke_cmd(oserr_runner, ["x"], STUDY_DIR, {}, 5), "SUBPROCESS_OS_ERROR", "oserr wrap")
    expect_code(
        lambda: v._invoke_cmd(v._default_cmd_runner, ["/nonexistent_exe_p393"], STUDY_DIR, {}, 5),
        "SUBPROCESS_OS_ERROR",
        "real missing exe wrap",
    )

    # Every subprocess failure guard
    for fail_key, code in (
        ("version_rc", "LEAN_VERSION_FAILED"),
        ("version_str", "LEAN_WRONG_VERSION"),
        ("version_suffix", "LEAN_WRONG_VERSION"),
        ("lake_build", "LAKE_BUILD_FAILED"),
        ("warn", "LEAN_WARNINGS_FAILED"),
        ("vax_rc", "VERIFY_AXIOMS_FAILED"),
        ("chk_spec", "LEANCHECKER_SPEC_FAILED"),
        ("chk_vax", "LEANCHECKER_VAX_FAILED"),
        ("cert_build", "TOMO_CERT_BUILD_FAILED"),
        ("cert_lean", "TOMO_CERT_LEAN_FAILED"),
        ("cert_chk", "TOMO_CERT_LEANCHECKER_FAILED"),
        ("mit_rc", "OMEGA_MITIGATION_FAILED"),
        ("diag_rc", "DIAG_MECHANISM_FAILED"),
    ):
        expect_code(
            lambda fk=fail_key: v.run_live_lean_certification(
                STUDY_DIR,
                cmd_runner=_make_mock_runner(spec_thms, fake_bin, fail_on=fk),
                lean_bin_dir=fake_bin,
            ),
            code,
            f"mock fail {fail_key}",
        )

    expect_code(
        lambda: v.run_live_lean_certification(
            STUDY_DIR,
            cmd_runner=_make_mock_runner(spec_thms, fake_bin, tamper_cert_ax=True),
            lean_bin_dir=fake_bin,
        ),
        "TOMO_CERT_AXIOM_MISMATCH",
        "tamper cert ax",
    )

    # locate_lean436_bin_dir guard
    old_home = os.environ.get("HOME")
    try:
        os.environ["HOME"] = "/nonexistent_home_p393"
        expect_code(v.locate_lean436_bin_dir, "LEAN_TOOLCHAIN_MISSING", "missing toolchain")
    finally:
        if old_home is not None:
            os.environ["HOME"] = old_home
        else:
            os.environ.pop("HOME", None)
    check(v.locate_lean436_bin_dir().is_dir(), "real lean436 bin dir")

    # expect_rejection edge cases
    expect_code(lambda: v.expect_rejection(lambda: None, "ANY_CODE"), "R5_CONTROL_ESCAPED", "escaped")
    expect_code(lambda: v.expect_rejection(lambda: v.require(False, "OTHER", "m"), "EXPECTED"), "R5_WRONG_REJECTION_CODE", "wrong code")

    # Canonical JSON & disk parity checks + top-level study gate boundary checks
    cjson = v.canonical_json({"b": 2, "a": 1})
    check(cjson.endswith("\n") and v.strict_json_eq(v.loads_strict_json(cjson), {"a": 1, "b": 2}), "canonical json")

    v.certify_study_gates(Fraction(22, 20), Fraction(-5, 1), Fraction(1, 2), 18, {"KG-1": True})
    expect_code(lambda: v.certify_study_gates(Fraction(21, 20), Fraction(-5, 1), Fraction(1, 2), 18, {"KG-1": True}), "THERMAL_SEQ_NULL_TOO_SMALL", "seq null exact boundary")
    expect_code(lambda: v.certify_study_gates(Fraction(22, 20), Fraction(1, 2), Fraction(1, 2), 18, {"KG-1": True}), "TAU_LEXICOGRAPHIC_VIOLATED", "tau eq boundary")
    expect_code(lambda: v.certify_study_gates(Fraction(22, 20), Fraction(-5, 1), Fraction(1, 2), 17, {"KG-1": True}), "R5_COUNT_INSUFFICIENT", "r5 count 17")
    expect_code(lambda: v.certify_study_gates(Fraction(22, 20), Fraction(-5, 1), Fraction(1, 2), 18, {}), "KILL_GATES_EMPTY", "empty kill gates")
    expect_code(lambda: v.certify_study_gates(Fraction(22, 20), Fraction(-5, 1), Fraction(1, 2), 18, {"KG-1": True, "KG-2": False}), "KILL_GATE_FAILED", "kg false")

    with tempfile.TemporaryDirectory(prefix="p393_parity_") as ts:
        p = Path(ts) / "results.json"
        payload = {"a": 1, "b": [True, 2]}
        canon = v.canonical_json(payload)
        v.write_atomic_utf8(p, canon)
        v.verify_results_file_parity(payload, canon, p)

        v.write_atomic_utf8(p, v.canonical_json({"a": 1, "b": [True, 3]}))
        expect_code(lambda: v.verify_results_file_parity(payload, canon, p), "RESULTS_PARITY_MISMATCH", "parity val mismatch")

        v.write_atomic_utf8(p, '{"b": [true, 2], "a": 1}\n')
        expect_code(lambda: v.verify_results_file_parity(payload, canon, p), "RESULTS_BYTES_MISMATCH", "non-canonical bytes")


def main() -> int:
    test_primitives_and_json()
    test_io_and_manifest_guards()
    test_axioms_and_cgls()
    test_thermal_and_tau()
    test_kg4_kg5_and_cli()
    test_lean_runner_and_r5()
    sys.stdout.write("test_p393_p395: ALL_TESTS_PASSED\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
