#!/usr/bin/env python3
"""
verify_p393_p395.py — Clean-Room Exact-Q & Live Lean 4.36.0 Verifier
Study: EXP-P393-P395-CGLS-GRIND-EXACT

Part A: Live Lean 4.36.0 Pure-Init Spec/VerifyAxioms certification (lake build,
        -DwarningAsError=true, #print axioms, leanchecker --fresh) + 30x4=120
        live tactic x axiom tomography (omega, decide, grind, constructive)
        plus omega conjunction-split mitigation check.
Part B: Exact-Q (fractions.Fraction, zero floats) multi-step CGLS monotonicity
        & global optimality, synthetic 1.6x thermal-drift benchmark (sequential
        vs ABAB vs ABBA vs Thue-Morse across 1.0x null and 1.25x speedup
        regimes), lexicographic TAU ladder, and 20 domain-valid R5 controls
        (>= 18 preregistered).

Zero bare asserts, zero floats, single-thread BLAS, RSS/wall strictly to stderr.
"""

from __future__ import annotations

import argparse
import ast
import errno
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any, Callable

# Enforce CPU-only and single-thread BLAS before any numerical/subprocess work.
for _k, _v in (
    ("CUDA_VISIBLE_DEVICES", ""),
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
):
    os.environ[_k] = _v

PREREG_SHA256 = "f5f1085db4091938085b1cb1ef64722411671b1dd68f9967cc57f62d1e87c3f1"
EXPECTED_TOOLCHAIN = "leanprover/lean4:v4.36.0"
ALLOWED_SPEC_AXIOMS = frozenset({"propext", "Quot.sound"})
FORBIDDEN_AXIOMS = frozenset(
    {"Classical.choice", "sorryAx", "Lean.ofReduceBool", "Lean.ofReduceNat", "Lean.trustCompiler"}
)

# Exact-Q TAU ladder constants (P393 AutoDiscoLS lexicographic unsolved penalty)
TAU_PENALTY = Fraction(-5, 1)

# Regexes for Lean 4.36.0 #print axioms output, pp.explicit blocks, and Spec.lean declarations
LEAN_4360_VER_RE = re.compile(r"^Lean \(version 4\.36\.0(?:,|\))")
AX_DEPS_RE = re.compile(r"^'([^']+)' depends on axioms: \[(.*)\]$")
AX_NONE_RE = re.compile(r"^'([^']+)' does not depend on any axioms$")
THM_DECL_RE = re.compile(r"^theorem\s+([A-Za-z0-9_']+)\b", re.MULTILINE)
THM_STMT_RE = re.compile(r"^theorem\s+([A-Za-z0-9_']+)\s*:\s*(.*?)\s*:=", re.MULTILINE | re.DOTALL)
PRINT_AX_RE = re.compile(r"^#print\s+axioms\s+Spec\.([A-Za-z0-9_']+)\s*$", re.MULTILINE)
PP_BLOCK_HDR_RE = re.compile(r"^theorem\s+([A-Za-z0-9_'.]+)\s*:", re.MULTILINE)
LAKEFILE_ALLOWED_KEYS = frozenset({"name", "defaultTargets", "lean_lib"})
HOST_PATH_NEEDLES = ("/ho" + "me/", "/Us" + "ers/")
FORBIDDEN_LEAN_CODE_RE = re.compile(
    r"\b(?:sorry|admit|axiom|opaque|native_decide|implemented_by|unsafe)\b"
    r"|Lean\.ofReduceBool|Lean\.ofReduceNat|Lean\.trustCompiler|Classical\.choice"
)
DIAG_MECHANISM_SOURCE = "\n".join(
    [
        "theorem diag_grind_true : True := by",
        "  grind",
        "#print axioms diag_grind_true",
        "",
        "theorem diag_grind_one_plus_one : 1 + 1 = 2 := by",
        "  grind",
        "#print axioms diag_grind_one_plus_one",
        "",
        "#print axioms Lean.Grind.CommRing.Stepwise.imp_1eq",
        "#print axioms Lean.Omega.Decidable.or_not_not_of_not_and",
        "",
        "theorem diag_omega_clean : ∀ a b : Nat, a ≤ b → 2 * a + 3 ≤ 2 * b + 5 := by",
        "  intros; omega",
        "#print axioms diag_omega_clean",
        "",
        "theorem diag_omega_conj_leak : 17 * 23 + 11 = 402 ∧ 100 ≤ 402 := by",
        "  omega",
        "#print axioms diag_omega_conj_leak",
        "",
        "set_option pp.explicit true in",
        "#print diag_grind_true._proof_1_1",
        "",
        "set_option pp.explicit true in",
        "#print diag_grind_one_plus_one._proof_1_1",
        "",
        "set_option pp.explicit true in",
        "#print diag_omega_clean",
        "",
        "set_option pp.explicit true in",
        "#print diag_omega_conj_leak",
        "",
        "set_option pp.explicit true in",
        "#print diag_omega_conj_leak._proof_1_1",
        "",
    ]
)

# Preregistered 30-theorem diagnostic suite (exact statements matching PREREGISTRATION.md & Spec.lean)
TOMOGRAPHY_PRELUDE = """
structure QRat where
  num : Int
  den : Int
  den_pos : 0 < den

def qratEq (p q : QRat) : Prop :=
  p.num * q.den = q.num * p.den

def qratAdd (p q : QRat) : QRat :=
  ⟨p.num * q.den + q.num * p.den, p.den * q.den, Int.mul_pos p.den_pos q.den_pos⟩

def qratMul (p q : QRat) : QRat :=
  ⟨p.num * q.num, p.den * q.den, Int.mul_pos p.den_pos q.den_pos⟩

def gaussSum : Nat → Nat
  | 0 => 0
  | n + 1 => gaussSum n + (n + 1)

def finSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => finSum f n + f n

def det3 (a11 a12 a13 a21 a22 a23 a31 a32 a33 : Int) : Int :=
  a11 * (a22 * a33 - a23 * a32)
  - a12 * (a21 * a33 - a23 * a31)
  + a13 * (a21 * a32 - a22 * a31)

def det3Rank2 (c1 c2 u1 u2 u3 v1 v2 v3 : Int) : Int :=
  det3
    (c1 * u1 * u1 + c2 * v1 * v1) (c1 * u1 * u2 + c2 * v1 * v2) (c1 * u1 * u3 + c2 * v1 * v3)
    (c1 * u2 * u1 + c2 * v2 * v1) (c1 * u2 * u2 + c2 * v2 * v2) (c1 * u2 * u3 + c2 * v2 * v3)
    (c1 * u3 * u1 + c2 * v3 * v1) (c1 * u3 * u2 + c2 * v3 * v2) (c1 * u3 * u3 + c2 * v3 * v3)

structure IntPair where
  fst : Int
  snd : Int

def clampDec (x lo hi : Int) : Int :=
  match Int.decLe x lo with
  | isTrue _ => lo
  | isFalse _ =>
    match Int.decLe hi x with
    | isTrue _ => hi
    | isFalse _ => x
"""

# (name, tier, statement, omega_tactic, decide_tactic, grind_tactic)
TOMOGRAPHY_SPECS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("t1_nat_add_comm_assoc", "T1", "∀ a b c : Nat, a + b + c = c + a + b", "intros; omega", "decide", "grind"),
    ("t1_nat_linear_ineq", "T1", "∀ a b : Nat, a ≤ b → 2 * a + 3 ≤ 2 * b + 5", "intros; omega", "decide", "grind"),
    ("t1_int_linear_cancel", "T1", "∀ x y z : Int, x + y = z → z - y = x", "intros; omega", "decide", "grind"),
    ("t1_int_trichotomy_bound", "T1", "∀ x : Int, 0 ≤ x ∨ x < 0", "intros; omega", "decide", "grind"),
    ("t1_int_abs_nonneg", "T1", "∀ x : Int, 0 ≤ (if x ≥ 0 then x else -x)", "intros; omega", "decide", "grind"),
    ("t1_nat_dec_concrete", "T1", "17 * 23 + 11 = 402 ∧ 100 ≤ 402", "omega", "decide", "grind"),
    ("t1_int_dec_concrete", "T1", "(-13 : Int) * 7 + 100 = 9 ∧ (0 : Int) < 9", "omega", "decide", "grind"),
    ("t1_int_linear_system", "T1", "∀ x y : Int, x + y = 10 → x - y = 4 → x = 7 ∧ y = 3", "intros; omega", "decide", "grind"),
    ("t2_int_sq_nonneg", "T2", "∀ x : Int, 0 ≤ x * x", "intros; omega", "decide", "grind"),
    ("t2_int_am_gm_2", "T2", "∀ x y : Int, 2 * x * y ≤ x * x + y * y", "intros; omega", "decide", "grind"),
    ("t2_int_cauchy_2d", "T2", "∀ a b c d : Int, (a * c + b * d) * (a * c + b * d) ≤ (a * a + b * b) * (c * c + d * d)", "intros; omega", "decide", "grind"),
    ("t2_int_schur_2x2", "T2", "∀ a b c x y : Int, 0 < a → 0 ≤ a * c - b * b → 0 ≤ a * (a * x * x + 2 * b * x * y + c * y * y)", "intros; omega", "decide", "grind"),
    ("t2_nat_div_mod_id", "T2", "∀ n d : Nat, d > 0 → d * (n / d) + n % d = n", "intros; omega", "decide", "grind"),
    ("t2_int_emod_nonneg", "T2", "∀ a : Int, 0 ≤ a % 4 ∧ a % 4 < 4", "intros; omega", "decide", "grind"),
    ("t2_qrat_add_comm", "T2", "∀ p q : QRat, qratEq (qratAdd p q) (qratAdd q p)", "intro p q; dsimp only [qratEq, qratAdd]; omega", "decide", "intro p q; dsimp only [qratEq, qratAdd]; grind"),
    ("t2_qrat_mul_distrib", "T2", "∀ p q r : QRat, qratEq (qratMul p (qratAdd q r)) (qratAdd (qratMul p q) (qratMul p r))", "intro p q r; dsimp only [qratEq, qratAdd, qratMul]; omega", "decide", "intro p q r; dsimp only [qratEq, qratAdd, qratMul]; grind"),
    ("t2_nat_gauss_sum", "T2", "∀ n : Nat, 2 * gaussSum n = n * (n + 1)", "intro n; induction n with | zero => omega | succ k ih => omega", "decide", "intro n; induction n with | zero => grind [gaussSum] | succ k ih => grind [gaussSum]"),
    ("t2_nat_fin_sum_shift", "T2", "∀ n : Nat, finSum (fun k => k + 1) n = finSum (fun k => k) n + n", "intro n; induction n with | zero => omega | succ k ih => omega", "decide", "intro n; induction n with | zero => grind [finSum] | succ k ih => grind [finSum]"),
    ("t3_brahmagupta_sq", "T3", "∀ a b c d : Int, (a * a + b * b) * (c * c + d * d) = (a * c - b * d) * (a * c - b * d) + (a * d + b * c) * (a * d + b * c)", "intros; omega", "decide", "grind"),
    ("t3_rank2_det3_zero", "T3", "∀ c1 c2 u1 u2 u3 v1 v2 v3 : Int, det3Rank2 c1 c2 u1 u2 u3 v1 v2 v3 = 0", "intros; omega", "decide", "intro c1 c2 u1 u2 u3 v1 v2 v3; dsimp only [det3Rank2, det3]; grind"),
    ("t3_orthog_pythagoras", "T3", "∀ x1 x2 y1 y2 : Int, x1 * y1 + x2 * y2 = 0 → (x1 + y1) * (x1 + y1) + (x2 + y2) * (x2 + y2) = (x1 * x1 + x2 * x2) + (y1 * y1 + y2 * y2)", "intros; omega", "decide", "grind"),
    ("t3_cgls_1step_energy_2d", "T3", "∀ r1 r2 q1 q2 : Int, (q1 * q1 + q2 * q2) * ((r1 * r1 + r2 * r2) * (q1 * q1 + q2 * q2) - (r1 * q1 + r2 * q2) * (r1 * q1 + r2 * q2)) = ((q1 * q1 + q2 * q2) * r1 - (r1 * q1 + r2 * q2) * q1) * ((q1 * q1 + q2 * q2) * r1 - (r1 * q1 + r2 * q2) * q1) + ((q1 * q1 + q2 * q2) * r2 - (r1 * q1 + r2 * q2) * q2) * ((q1 * q1 + q2 * q2) * r2 - (r1 * q1 + r2 * q2) * q2)", "intros; omega", "decide", "grind"),
    ("t3_cgls_residual_orthog", "T3", "∀ r1 r2 q1 q2 : Int, ((q1 * q1 + q2 * q2) * r1 - (r1 * q1 + r2 * q2) * q1) * q1 + ((q1 * q1 + q2 * q2) * r2 - (r1 * q1 + r2 * q2) * q2) * q2 = 0", "intros; omega", "decide", "grind"),
    ("t3_mult_thermal_cancel", "T3", "∀ s tA tB : Int, 0 < s → (s * tA) * tB = (s * tB) * tA", "intros; omega", "decide", "grind"),
    ("t3_abba_linear_drift_cancel", "T3", "∀ tA tB d0 m : Int, ((tA + d0) - (tB + (d0 + m))) + ((tA + (d0 + 3 * m)) - (tB + (d0 + 2 * m))) = 2 * (tA - tB)", "intros; omega", "decide", "grind"),
    ("t4_struct_ext_pair", "T4", "∀ p q : IntPair, p.fst = q.fst → p.snd = q.snd → p = q", "intro p q h1 h2; cases p; cases q; omega", "decide", "intro p q h1 h2; cases p; cases q; grind"),
    ("t4_prop_contrapositive_dec", "T4", "∀ a b : Int, (a ≤ b → a ≤ b + 1) ∧ (¬ (a ≤ b) → b < a)", "intros; omega", "decide", "grind"),
    ("t4_int_decle_clamp_bounds", "T4", "∀ x lo hi : Int, lo ≤ hi → lo ≤ clampDec x lo hi ∧ clampDec x lo hi ≤ hi", "intro x lo hi h; unfold clampDec; split; omega; split <;> omega", "decide", "intro x lo hi h; unfold clampDec; split; · grind\n  · split <;> grind"),
    ("t4_prop_and_or_distrib", "T4", "∀ P Q R : Prop, P ∧ (Q ∨ R) ↔ (P ∧ Q) ∨ (P ∧ R)", "intros; omega", "decide", "grind"),
    ("t4_list_length_append", "T4", "∀ xs ys : List Int, (xs ++ ys).length = xs.length + ys.length", "intros; omega", "decide", "grind"),
)

# All 6 omega conjunction goals where splitting `∧` before `omega` eliminates Classical.choice
OMEGA_CONJ_MITIGATION_SPECS: tuple[tuple[str, str, str], ...] = (
    ("t1_nat_dec_concrete", "17 * 23 + 11 = 402 ∧ 100 ≤ 402", "constructor <;> omega"),
    ("t1_int_dec_concrete", "(-13 : Int) * 7 + 100 = 9 ∧ (0 : Int) < 9", "constructor <;> omega"),
    ("t1_int_linear_system", "∀ x y : Int, x + y = 10 → x - y = 4 → x = 7 ∧ y = 3", "intro x y h1 h2; constructor <;> omega"),
    ("t2_int_emod_nonneg", "∀ a : Int, 0 ≤ a % 4 ∧ a % 4 < 4", "intro a; constructor <;> omega"),
    ("t4_prop_contrapositive_dec", "∀ a b : Int, (a ≤ b → a ≤ b + 1) ∧ (¬ (a ≤ b) → b < a)", "intro a b; constructor <;> (intro h; omega)"),
    ("t4_int_decle_clamp_bounds", "∀ x lo hi : Int, lo ≤ hi → lo ≤ clampDec x lo hi ∧ clampDec x lo hi ≤ hi", "intro x lo hi h; unfold clampDec; split; · constructor <;> omega\n  · split <;> constructor <;> omega"),
)


class VerifyError(Exception):
    """Fail-closed verification exception carrying a semantic error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise VerifyError(code, message)


def require_strict_int(val: Any, name: str) -> int:
    require(type(val) is int, "TYPE_NOT_STRICT_INT", f"{name} must be strict int, got {type(val).__name__}")
    return val


def require_strict_fraction(val: Any, name: str) -> Fraction:
    if type(val) is int:
        return Fraction(val, 1)
    require(isinstance(val, Fraction), "TYPE_NOT_EXACT_Q", f"{name} must be int or Fraction, got {type(val).__name__}")
    return val


def frac_str(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}"


def _open_nofollow_dir(dir_path: Path) -> int:
    """Segment-by-segment lstat + O_DIRECTORY|O_NOFOLLOW + fstat ancestor walk from /."""
    abs_dir = dir_path if dir_path.is_absolute() else (Path.cwd() / dir_path)
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for seg in abs_dir.parts[1:]:
            require(seg != "..", "IO_DOTDOT_FORBIDDEN", f"parent traversal forbidden in {dir_path}")
            if seg == ".":
                continue
            try:
                st_l = os.lstat(seg, dir_fd=cur_fd)
            except OSError as exc:
                raise VerifyError("IO_OPEN_FAILED", f"cannot lstat directory segment {seg}: {exc}") from exc
            if stat.S_ISLNK(st_l.st_mode):
                raise VerifyError("IO_SYMLINK_REJECTED", f"symlink ancestor rejected: {seg}")
            if not stat.S_ISDIR(st_l.st_mode):
                raise VerifyError("IO_OPEN_FAILED", f"non-directory ancestor segment {seg}")
            try:
                next_fd = os.open(
                    seg,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=cur_fd,
                )
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise VerifyError("IO_SYMLINK_REJECTED", f"symlink ancestor rejected: {seg}") from exc
                raise VerifyError("IO_OPEN_FAILED", f"cannot open directory segment {seg}: {exc}") from exc
            try:
                st_f = os.fstat(next_fd)
                if (
                    stat.S_ISLNK(st_f.st_mode)
                    or (not stat.S_ISDIR(st_f.st_mode))
                    or st_f.st_dev != st_l.st_dev
                    or st_f.st_ino != st_l.st_ino
                ):
                    raise VerifyError("IO_SYMLINK_REJECTED", f"symlink/inode mismatch on ancestor: {seg}")
            except BaseException:
                os.close(next_fd)
                raise
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def read_regular_bytes(path: Path) -> bytes:
    """FIFO-safe, gVisor-safe ancestor-and-leaf symlink-safe regular file read with lstat/fstat parity."""
    dir_fd = _open_nofollow_dir(path.parent)
    fd = -1
    try:
        try:
            st_l = os.lstat(path.name, dir_fd=dir_fd)
        except OSError as exc:
            raise VerifyError("IO_OPEN_FAILED", f"cannot lstat {path.name}: {exc}") from exc
        if stat.S_ISLNK(st_l.st_mode):
            raise VerifyError("IO_SYMLINK_REJECTED", f"symlink rejected: {path.name}")
        require(stat.S_ISREG(st_l.st_mode), "IO_NOT_REGULAR", f"{path.name} is not a regular file")
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        try:
            fd = os.open(path.name, flags, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise VerifyError("IO_SYMLINK_REJECTED", f"symlink rejected: {path.name}") from exc
            raise VerifyError("IO_OPEN_FAILED", f"cannot open {path.name}: {exc}") from exc
        st0 = os.fstat(fd)
        if stat.S_ISLNK(st0.st_mode) or st0.st_dev != st_l.st_dev or st0.st_ino != st_l.st_ino:
            raise VerifyError("IO_SYMLINK_REJECTED", f"symlink/inode mismatch on {path.name}")
        require(stat.S_ISREG(st0.st_mode), "IO_NOT_REGULAR", f"{path.name} is not a regular file")
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        st1 = os.fstat(fd)
        require(
            stat.S_ISREG(st1.st_mode) and st1.st_dev == st0.st_dev and st1.st_ino == st0.st_ino,
            "IO_NOT_REGULAR",
            f"{path.name} changed identity during read",
        )
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(dir_fd)


def read_regular_utf8(path: Path) -> str:
    raw = read_regular_bytes(path)
    require(b"\r" not in raw, "IO_CRLF_REJECTED", f"{path.name} contains CR bytes")
    return raw.decode("utf-8")


def write_atomic_utf8(path: Path, text: str) -> None:
    """Ancestor-verified O_CREAT|O_EXCL|O_NOFOLLOW write-all + fsync + atomic replace + dir fsync."""
    data = text.encode("utf-8")
    dir_fd = _open_nofollow_dir(path.parent)
    tmp_name = f".{path.name}.tmp.{os.getpid()}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = -1
    created = False
    replaced = False
    try:
        fd = os.open(tmp_name, flags, 0o644, dir_fd=dir_fd)
        created = True
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            require(n > 0, "IO_SHORT_WRITE", f"zero-byte write to {path.name}")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        replaced = True
        os.fsync(dir_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        if created and not replaced:
            os.unlink(tmp_name, dir_fd=dir_fd)
        os.close(dir_fd)


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(k not in out, "JSON_DUP_KEY", f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_json_const(token: str) -> Any:
    raise VerifyError("JSON_NONFINITE_CONST", f"forbidden JSON constant {token!r}")


def _reject_json_float(token: str) -> Any:
    raise VerifyError("JSON_FLOAT_FORBIDDEN", f"forbidden JSON float literal {token!r}")


def loads_strict_json(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_no_dup_pairs,
        parse_constant=_reject_json_const,
        parse_float=_reject_json_float,
    )


def strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(strict_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _reject_floats_in_obj(obj: Any) -> None:
    require(type(obj) is not float, "JSON_FLOAT_FORBIDDEN", "cannot serialize float in exact-Q JSON")
    if isinstance(obj, dict):
        for val in obj.values():
            _reject_floats_in_obj(val)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_floats_in_obj(item)


def strip_lean_comments(src: str) -> str:
    """Character-by-character nested-comment and string-literal-aware Lean 4 lexer."""
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                out.append("  ")
                i += 2
                continue
            if ch == "-" and nxt == "/":
                depth -= 1
                out.append("  ")
                i += 2
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "-":
            depth = 1
            out.append("  ")
            i += 2
            continue
        out.append(ch)
        i += 1
    require(depth == 0, "LEAN_UNCLOSED_COMMENT", "unclosed /- block comment in Lean source")
    return "".join(out)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verify_prereg_anchor(study_dir: Path, expected_sha256: str = PREREG_SHA256) -> dict[str, Any]:
    prereg_path = study_dir / "PREREGISTRATION.md"
    raw = read_regular_bytes(prereg_path)
    require(b"\r" not in raw, "PREREG_CRLF", "PREREGISTRATION.md contains CR bytes")
    actual = hashlib.sha256(raw).hexdigest()
    require(actual == expected_sha256, "PREREG_HASH_MISMATCH", f"expected {expected_sha256}, got {actual}")
    return {"file": "PREREGISTRATION.md", "sha256": actual, "bytes": len(raw), "locked": True}


def verify_manifest_and_toolchain(study_dir: Path) -> dict[str, Any]:
    tc = read_regular_utf8(study_dir / "lean-toolchain").strip()
    require(tc == EXPECTED_TOOLCHAIN, "TOOLCHAIN_MISMATCH", f"expected {EXPECTED_TOOLCHAIN}, got {tc!r}")
    lf_data = tomllib.loads(read_regular_utf8(study_dir / "lakefile.toml"))
    require(set(lf_data.keys()).issubset(LAKEFILE_ALLOWED_KEYS), "LAKEFILE_UNEXPECTED_KEY", f"unexpected lakefile.toml keys: {sorted(lf_data.keys())}")
    manifest = loads_strict_json(read_regular_utf8(study_dir / "lake-manifest.json"))
    require(isinstance(manifest, dict), "MANIFEST_NOT_DICT", "lake-manifest.json must be dict")
    pkgs = manifest.get("packages")
    require(isinstance(pkgs, list) and len(pkgs) == 0, "MANIFEST_NONEMPTY_PACKAGES", "Pure-Init requires 0 packages")
    cleaned_spec = strip_lean_comments(read_regular_utf8(study_dir / "Spec.lean"))
    cleaned_vax = strip_lean_comments(read_regular_utf8(study_dir / "VerifyAxioms.lean"))
    spec_thms = THM_DECL_RE.findall(cleaned_spec)
    vax_thms = PRINT_AX_RE.findall(cleaned_vax)
    require(len(spec_thms) > 0, "SPEC_EMPTY_THEOREMS", "Spec.lean has 0 theorems")
    require(len(spec_thms) == len(set(spec_thms)), "SPEC_DUP_THEOREMS", "Spec.lean has duplicate theorem names")
    require(spec_thms == vax_thms, "VERIFY_AXIOMS_COVERAGE_MISMATCH", "VerifyAxioms.lean does not match Spec.lean theorems 1-to-1 in order")
    spec_stmt_map = {m.group(1): _norm_ws(m.group(2)) for m in THM_STMT_RE.finditer(cleaned_spec)}
    for name, _tier, stmt, _tac_o, _tac_d, _tac_g in TOMOGRAPHY_SPECS:
        require(name in spec_stmt_map, "PART_A_MISSING_IN_SPEC", f"Spec.lean missing preregistered Part-A theorem {name}")
        require(spec_stmt_map[name] == _norm_ws(stmt), "TOMO_STMT_PARITY_MISMATCH", f"statement mismatch on {name}")
    for name, stmt, _tac in OMEGA_CONJ_MITIGATION_SPECS:
        require(spec_stmt_map.get(name) == _norm_ws(stmt), "OMEGA_MIT_STMT_MISMATCH", f"mitigation statement mismatch on {name}")
    norm_spec = _norm_ws(cleaned_spec)
    prelude_blocks = [b.strip() for b in TOMOGRAPHY_PRELUDE.strip().split("\n\n") if b.strip()]
    for blk in prelude_blocks:
        require(_norm_ws(blk) in norm_spec, "PRELUDE_PARITY_MISMATCH", f"prelude block missing in Spec.lean: {blk[:40]}")
    return {
        "toolchain": tc,
        "manifest_packages": 0,
        "lakefile_external_deps": 0,
        "spec_theorem_count": len(spec_thms),
        "verify_axioms_count": len(vax_thms),
        "part_a_prereg_count": len(TOMOGRAPHY_SPECS),
        "statement_parity_count": len(TOMOGRAPHY_SPECS),
        "mitigation_parity_count": len(OMEGA_CONJ_MITIGATION_SPECS),
        "prelude_block_count": len(prelude_blocks),
    }


def parse_print_axioms(stdout: str) -> dict[str, list[str]]:
    parsed: dict[str, list[str]] = {}
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        m_dep = AX_DEPS_RE.match(line)
        if m_dep:
            name = m_dep.group(1)
            axs = [tok.strip() for tok in m_dep.group(2).split(",") if tok.strip()]
            parsed[name] = axs
            continue
        m_none = AX_NONE_RE.match(line)
        if m_none:
            parsed[m_none.group(1)] = []
    return parsed


def check_pure_init_axioms(axiom_map: dict[str, list[str]], required_names: set[str]) -> dict[str, Any]:
    require(len(required_names) > 0, "AXIOM_CHECK_EMPTY_REQUIRED", "required_names must be non-empty")
    missing = sorted(required_names - set(axiom_map.keys()))
    require(len(missing) == 0, "AXIOM_MISSING_THEOREM", f"missing #print axioms for {missing[:5]}")
    zero_ax_count = 0
    propext_only_count = 0
    union_axioms: set[str] = set()
    for name in sorted(required_names):
        axs = axiom_map[name]
        for ax in axs:
            require(ax not in FORBIDDEN_AXIOMS, f"AXIOM_FORBIDDEN_{ax.replace('.', '_')}", f"{name} uses forbidden axiom {ax}")
            require(ax in ALLOWED_SPEC_AXIOMS, "AXIOM_UNEXPECTED", f"{name} uses unexpected axiom {ax}")
            union_axioms.add(ax)
        if len(axs) == 0:
            zero_ax_count += 1
        elif axs == ["propext"]:
            propext_only_count += 1
    return {
        "checked_count": len(required_names),
        "zero_axiom_count": zero_ax_count,
        "propext_only_count": propext_only_count,
        "union_axioms": sorted(union_axioms),
        "choice_free": True,
    }


# ---------------------------------------------------------------------------
# Part B.1: Exact-Q CGLS 1-Step & Multi-Step Engine (Zero Floats)
# ---------------------------------------------------------------------------

def q_dot(u: list[Fraction], v: list[Fraction]) -> Fraction:
    require(len(u) == len(v), "CGLS_DIM_MISMATCH", f"dim mismatch {len(u)} != {len(v)}")
    total = Fraction(0, 1)
    for a, b in zip(u, v):
        qa = require_strict_fraction(a, "u_i")
        qb = require_strict_fraction(b, "v_i")
        total += qa * qb
    return total


def q_norm_sq(v: list[Fraction]) -> Fraction:
    return q_dot(v, v)


def q_matvec(mat: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]:
    require(len(mat) > 0, "CGLS_EMPTY_MATRIX", "matrix must be non-empty")
    return [q_dot(row, x) for row in mat]


def q_matvec_t(mat: list[list[Fraction]], y: list[Fraction]) -> list[Fraction]:
    require(len(mat) > 0, "CGLS_EMPTY_MATRIX", "matrix must be non-empty")
    require(len(mat) == len(y), "CGLS_DIM_MISMATCH", "row dim mismatch for A^T y")
    ncols = len(mat[0])
    out = [Fraction(0, 1) for _ in range(ncols)]
    for row, yi in zip(mat, y):
        require(len(row) == ncols, "CGLS_RAGGED_MATRIX", "matrix rows must have uniform width")
        qyi = require_strict_fraction(yi, "y_i")
        for j, aij in enumerate(row):
            out[j] += require_strict_fraction(aij, "A_ij") * qyi
    return out


def verify_cgls_step_certificate(
    r: list[Fraction],
    q: list[Fraction],
    alpha: Fraction,
    r_next: list[Fraction],
) -> dict[str, Any]:
    """Fail-closed verifier for an arbitrary candidate 1-step CGLS update `(alpha, r_next)`."""
    q_alpha = require_strict_fraction(alpha, "alpha")
    nr = q_norm_sq(r)
    nq = q_norm_sq(q)
    require(nq > 0, "CGLS_ZERO_Q", "search image q must have ||q||^2 > 0")
    ip = q_dot(r, q)
    nr_next = q_norm_sq(r_next)
    orth_dot = q_dot(r_next, q)
    expected_opt_nr = nr - (ip * ip) / nq
    excess = nr_next - expected_opt_nr
    require(excess >= 0, "CGLS_OPTIMALITY_VIOLATED", "residual energy below theoretical global min")
    require(nr_next <= nr, "CGLS_MONOTONICITY_VIOLATED", "step increased residual energy")
    require(orth_dot == 0, "CGLS_NOT_ORTHOGONAL", "next residual is not orthogonal to search image q")
    require(nr_next == expected_opt_nr, "CGLS_ENERGY_ID_MISMATCH", "1-step energy drop identity failed")
    strict_dec = nr_next < nr
    return {
        "nr": frac_str(nr),
        "nq": frac_str(nq),
        "ip": frac_str(ip),
        "alpha": frac_str(q_alpha),
        "nr_next": frac_str(nr_next),
        "orth_dot": frac_str(orth_dot),
        "excess": frac_str(excess),
        "strict_decrease": strict_dec,
    }


def verify_cgls_1step(
    r: list[Fraction],
    q: list[Fraction],
    step_alpha: Fraction | None = None,
) -> dict[str, Any]:
    nq = q_norm_sq(q)
    require(nq > 0, "CGLS_ZERO_Q", "search image q must have ||q||^2 > 0")
    ip = q_dot(r, q)
    alpha = (ip / nq) if step_alpha is None else require_strict_fraction(step_alpha, "step_alpha")
    r_next = [ri - alpha * qi for ri, qi in zip(r, q)]
    return verify_cgls_step_certificate(r, q, alpha, r_next)


def verify_cgls_perturbed_strict_excess(nr_opt: Fraction, perturbed_energies: list[Fraction]) -> None:
    require(len(perturbed_energies) > 0, "CGLS_EMPTY_PERTURBED", "perturbed energy list must be non-empty")
    q_opt = require_strict_fraction(nr_opt, "nr_opt")
    for nr_alt in perturbed_energies:
        require(require_strict_fraction(nr_alt, "nr_alt") > q_opt, "CGLS_PERTURBED_STEP_NOT_WORSE", "perturbed step did not strictly increase energy")


def verify_cgls_progress(nr_init: Fraction, nr_final: Fraction, n_steps: int) -> None:
    require_strict_int(n_steps, "n_steps")
    require(n_steps > 0, "CGLS_ZERO_STEPS", "CGLS executed 0 iterations")
    require(require_strict_fraction(nr_final, "nr_final") < require_strict_fraction(nr_init, "nr_init"), "CGLS_NO_PROGRESS", "CGLS did not reduce residual energy")


def run_exact_cgls(
    mat: list[list[Fraction]],
    b: list[Fraction],
    max_iters: int,
) -> dict[str, Any]:
    require_strict_int(max_iters, "max_iters")
    require(max_iters > 0, "CGLS_BAD_MAX_ITERS", "max_iters must be positive")
    m = len(mat)
    require(m > 0 and len(b) == m, "CGLS_DIM_MISMATCH", "A and b row counts must match")
    n = len(mat[0])
    x = [Fraction(0, 1) for _ in range(n)]
    r = [require_strict_fraction(bi, "b_i") for bi in b]
    s = q_matvec_t(mat, r)
    p = list(s)
    gamma = q_norm_sq(s)
    nr_init = q_norm_sq(r)
    steps: list[dict[str, Any]] = []
    for k in range(max_iters):
        if gamma == 0:
            break
        q = q_matvec(mat, p)
        step_rec = verify_cgls_1step(r, q)
        alpha = q_dot(r, q) / q_norm_sq(q)
        nr_opt = q_norm_sq([ri - alpha * qi for ri, qi in zip(r, q)])
        perturbed = [
            q_norm_sq([ri - (alpha + delta) * qi for ri, qi in zip(r, q)])
            for delta in (Fraction(-1, 2), Fraction(-1, 10), Fraction(1, 10), Fraction(1, 2))
        ]
        verify_cgls_perturbed_strict_excess(nr_opt, perturbed)
        x = [xi + alpha * pi for xi, pi in zip(x, p)]
        r = [ri - alpha * qi for ri, qi in zip(r, q)]
        s = q_matvec_t(mat, r)
        gamma_next = q_norm_sq(s)
        beta = gamma_next / gamma
        p = [si + beta * pi for si, pi in zip(s, p)]
        gamma = gamma_next
        step_rec["iter"] = k
        step_rec["normal_eq_norm_sq"] = frac_str(gamma)
        steps.append(step_rec)
    nr_final = q_norm_sq(r)
    verify_cgls_progress(nr_init, nr_final, len(steps))
    return {
        "rows": m,
        "cols": n,
        "iterations": len(steps),
        "nr_init": frac_str(nr_init),
        "nr_final": frac_str(nr_final),
        "normal_eq_final": frac_str(gamma),
        "converged_exact": gamma == 0,
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# Part B.2: Exact-Q Co-Timed 1.6x Thermal-Drift Benchmark & TAU Ladder
# ---------------------------------------------------------------------------

def certify_thermal_cancellation(
    true_ratio: Fraction,
    true_diff: Fraction,
    n_slots: int,
    slope_m: Fraction,
    quad_c: Fraction,
    cotimed_max_err: Fraction,
    cotimed_ratio_prod: Fraction,
    abab_lin_est: Fraction,
    abba_lin_est: Fraction,
    abba_quad_est: Fraction,
    tm8_quad_est: Fraction,
) -> None:
    """Fail-closed validator for measured thermal-cancellation protocol estimates."""
    require(cotimed_max_err == 0, "THERMAL_COTIMED_MULT_DRIFT", "co-timed multiplicative ratio drifted")
    require(cotimed_ratio_prod == true_ratio ** n_slots, "THERMAL_COTIMED_PROD_DRIFT", "co-timed ratio product drifted")
    require(abab_lin_est - true_diff == -slope_m, "THERMAL_ABAB_LINEAR_RESIDUAL_MISMATCH", "ABAB linear residual != -m")
    require(abba_lin_est == true_diff, "THERMAL_ABBA_LINEAR_DRIFT", "ABBA failed exact linear drift cancellation")
    require(abba_quad_est - true_diff == 2 * quad_c, "THERMAL_ABBA_QUAD_RESIDUAL_MISMATCH", "ABBA quadratic residual != 2*c")
    require(tm8_quad_est == true_diff, "THERMAL_TM8_QUAD_DRIFT", "Thue-Morse 8 failed exact quadratic drift cancellation")


def simulate_thermal_protocols(
    t_a: Fraction,
    t_b: Fraction,
    mult_scales: list[Fraction],
    d0: Fraction,
    slope_m: Fraction,
    quad_c: Fraction,
) -> dict[str, Any]:
    qa = require_strict_fraction(t_a, "t_a")
    qb = require_strict_fraction(t_b, "t_b")
    require(qa > 0 and qb > 0, "THERMAL_NONPOS_TIME", "base runtimes must be strictly positive")
    require(len(mult_scales) >= 8 and len(mult_scales) % 8 == 0, "THERMAL_BAD_LEN", "scale count must be positive multiple of 8")
    scales = [require_strict_fraction(s, "scale") for s in mult_scales]
    for s in scales:
        require(s > 0, "THERMAL_NONPOS_SCALE", "thermal scale must be strictly positive")

    n = len(scales)
    half = n // 2
    true_ratio = qa / qb
    true_diff = qa - qb

    seq_a_mean = sum((s * qa for s in scales[:half]), Fraction(0, 1)) / half
    seq_b_mean = sum((s * qb for s in scales[half:]), Fraction(0, 1)) / half
    seq_mult_ratio = seq_a_mean / seq_b_mean
    seq_mult_err = abs(seq_mult_ratio - true_ratio)

    cotimed_ratios = [(s * qa) / (s * qb) for s in scales]
    cotimed_mean_ratio = sum(cotimed_ratios, Fraction(0, 1)) / n
    cotimed_max_err = max(abs(r - true_ratio) for r in cotimed_ratios)
    cotimed_ratio_prod = Fraction(1, 1)
    for r in cotimed_ratios:
        cotimed_ratio_prod *= r

    qd0 = require_strict_fraction(d0, "d0")
    qm = require_strict_fraction(slope_m, "slope_m")
    qc = require_strict_fraction(quad_c, "quad_c")

    def d_lin(k: int) -> Fraction:
        return qd0 + qm * k

    def d_quad(k: int) -> Fraction:
        return qd0 + qm * k + qc * (k * k)

    seq_lin_est = (
        sum((qa + d_lin(k) for k in range(half)), Fraction(0, 1))
        - sum((qb + d_lin(k) for k in range(half, n)), Fraction(0, 1))
    ) / half

    abab_lin_est = sum(
        ((qa + d_lin(2 * j)) - (qb + d_lin(2 * j + 1)) for j in range(half)),
        Fraction(0, 1),
    ) / half

    n_blocks4 = n // 4
    abba_lin_sum = Fraction(0, 1)
    abba_quad_sum = Fraction(0, 1)
    for bidx in range(n_blocks4):
        k0 = 4 * bidx
        abba_lin_sum += ((qa + d_lin(k0)) - (qb + d_lin(k0 + 1))) + ((qa + d_lin(k0 + 3)) - (qb + d_lin(k0 + 2)))
        abba_quad_sum += ((qa + d_quad(k0)) - (qb + d_quad(k0 + 1))) + ((qa + d_quad(k0 + 3)) - (qb + d_quad(k0 + 2)))
    abba_lin_est = abba_lin_sum / half
    abba_quad_est = abba_quad_sum / half

    n_blocks8 = n // 8
    tm8_quad_sum = Fraction(0, 1)
    for bidx in range(n_blocks8):
        k0 = 8 * bidx
        tm8_quad_sum += (
            ((qa + d_quad(k0)) - (qb + d_quad(k0 + 1)))
            + ((qa + d_quad(k0 + 3)) - (qb + d_quad(k0 + 2)))
            + ((qa + d_quad(k0 + 5)) - (qb + d_quad(k0 + 4)))
            + ((qa + d_quad(k0 + 6)) - (qb + d_quad(k0 + 7)))
        )
    tm8_quad_est = tm8_quad_sum / half

    certify_thermal_cancellation(
        true_ratio=true_ratio,
        true_diff=true_diff,
        n_slots=n,
        slope_m=qm,
        quad_c=qc,
        cotimed_max_err=cotimed_max_err,
        cotimed_ratio_prod=cotimed_ratio_prod,
        abab_lin_est=abab_lin_est,
        abba_lin_est=abba_lin_est,
        abba_quad_est=abba_quad_est,
        tm8_quad_est=tm8_quad_est,
    )

    return {
        "n_slots": n,
        "true_ratio": frac_str(true_ratio),
        "true_diff": frac_str(true_diff),
        "seq_mult_ratio": frac_str(seq_mult_ratio),
        "seq_mult_err": frac_str(seq_mult_err),
        "cotimed_mult_mean_ratio": frac_str(cotimed_mean_ratio),
        "cotimed_mult_max_err": frac_str(cotimed_max_err),
        "seq_lin_bias": frac_str(seq_lin_est - true_diff),
        "abab_lin_bias": frac_str(abab_lin_est - true_diff),
        "abba_lin_bias": frac_str(abba_lin_est - true_diff),
        "abba_quad_bias": frac_str(abba_quad_est - true_diff),
        "tm8_quad_bias": frac_str(tm8_quad_est - true_diff),
    }


def check_self_check_ratio(observed_ratio: Fraction, max_drift: Fraction = Fraction(1, 20)) -> None:
    """P393 self-check gate: anchor-vs-anchor null ratio must stay within 1 +/- max_drift."""
    q_obs = require_strict_fraction(observed_ratio, "observed_ratio")
    q_max = require_strict_fraction(max_drift, "max_drift")
    require(q_obs > 0 and q_max >= 0, "SELF_CHECK_BAD_BOUNDS", "invalid self-check bounds")
    require(abs(q_obs - Fraction(1, 1)) <= q_max, "SELF_CHECK_DRIFT_EXCEEDED", f"null ratio {frac_str(q_obs)} drifted beyond {frac_str(q_max)}")


def score_tau_ladder(n_solved: int, k_total: int, speedup: Fraction) -> Fraction:
    """
    Exact-Q lexicographic TAU ladder (P393 AutoDiscoLS):
    - If all k instances solved (`n_solved == k_total`): returns bounded positive score in `(0, 1)`
      strictly increasing in `speedup`: `speedup / (1 + speedup)`.
    - If any instance is missed (`n_solved < k_total`): returns strictly negative score
      `TAU_PENALTY - (k_total - n_solved) + speedup / (1 + speedup) < -5`,
      guaranteeing EVERY partial solver ranks strictly below EVERY complete solver.
    """
    require_strict_int(n_solved, "n_solved")
    require_strict_int(k_total, "k_total")
    require(k_total > 0, "TAU_BAD_K_TOTAL", "k_total must be positive")
    require(0 <= n_solved <= k_total, "TAU_BAD_N_SOLVED", "n_solved out of range")
    qs = require_strict_fraction(speedup, "speedup")
    require(qs > 0, "TAU_NONPOS_SPEEDUP", "speedup must be strictly positive")
    bounded_perf = qs / (Fraction(1, 1) + qs)
    if n_solved == k_total:
        return bounded_perf
    return TAU_PENALTY - Fraction(k_total - n_solved, 1) + bounded_perf


# ---------------------------------------------------------------------------
# Part A: Live Lean 4.36.0 Execution & 30x4 Tomography Engine
# ---------------------------------------------------------------------------

CmdRunner = Callable[[list[str], Path, dict[str, str], int], subprocess.CompletedProcess[str]]


def _default_cmd_runner(
    cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: int
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout_s, check=False)


def _invoke_cmd(
    cmd_runner: CmdRunner, cmd: list[str], cwd: Path, env: dict[str, str], timeout_s: int
) -> subprocess.CompletedProcess[str]:
    try:
        return cmd_runner(cmd, cwd, env, timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise VerifyError("SUBPROCESS_TIMEOUT", f"command timed out after {timeout_s}s: {cmd[0]}") from exc
    except (subprocess.SubprocessError, OSError) as exc:
        raise VerifyError("SUBPROCESS_OS_ERROR", f"command execution failed for {cmd[0]}: {exc}") from exc


def parse_pp_explicit_blocks(stdout: str) -> dict[str, str]:
    matches = list(PP_BLOCK_HDR_RE.finditer(stdout))
    blocks: dict[str, str] = {}
    for idx, m in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(stdout)
        blocks[m.group(1)] = stdout[m.start():end].strip()
    return blocks


def verify_tactic_mechanism_diagnostics(
    ax_map: dict[str, list[str]], explicit_blocks: dict[str, str]
) -> dict[str, Any]:
    """Fail-closed verification of live Lean 4.36.0 tactic mechanism witnesses (P1-2)."""
    expected_choice_axioms = ["propext", "Classical.choice", "Quot.sound"]
    expected_omega_clean_axioms = ["propext", "Quot.sound"]

    grind_true_ax = ax_map.get("diag_grind_true")
    require(grind_true_ax == expected_choice_axioms, "DIAG_GRIND_TRUE_AXIOMS_MISMATCH", f"unexpected grind True axioms: {grind_true_ax}")
    grind_true_term = explicit_blocks.get("diag_grind_true._proof_1_1", "")
    require("@Classical.byContradiction" in grind_true_term, "DIAG_GRIND_TRUE_NO_BYCONTRADICTION", "grind True proof term missing @Classical.byContradiction")

    grind_1p1_ax = ax_map.get("diag_grind_one_plus_one")
    require(grind_1p1_ax == expected_choice_axioms, "DIAG_GRIND_1PLUS1_AXIOMS_MISMATCH", f"unexpected grind 1+1=2 axioms: {grind_1p1_ax}")
    grind_1p1_term = explicit_blocks.get("diag_grind_one_plus_one._proof_1_1", "")
    require("@Classical.byContradiction" in grind_1p1_term, "DIAG_GRIND_1PLUS1_NO_BYCONTRADICTION", "grind 1+1=2 proof term missing @Classical.byContradiction")

    imp_1eq_ax = ax_map.get("Lean.Grind.CommRing.Stepwise.imp_1eq")
    require(imp_1eq_ax == expected_choice_axioms, "DIAG_IMP1EQ_AXIOMS_MISMATCH", f"unexpected imp_1eq axioms: {imp_1eq_ax}")

    or_not_not_ax = ax_map.get("Lean.Omega.Decidable.or_not_not_of_not_and")
    require(or_not_not_ax == [], "DIAG_OR_NOT_NOT_AXIOMS_MISMATCH", f"unexpected or_not_not_of_not_and axioms: {or_not_not_ax}")

    omega_clean_ax = ax_map.get("diag_omega_clean")
    require(omega_clean_ax == expected_omega_clean_axioms, "DIAG_OMEGA_CLEAN_AXIOMS_MISMATCH", f"unexpected clean omega axioms: {omega_clean_ax}")
    omega_clean_term = explicit_blocks.get("diag_omega_clean", "")
    require("@Decidable.byContradiction" in omega_clean_term, "DIAG_OMEGA_CLEAN_NO_DEC_BYCONTRADICTION", "clean omega proof term missing @Decidable.byContradiction")
    require("Classical.propDecidable" not in omega_clean_term and "Classical.byContradiction" not in omega_clean_term, "DIAG_OMEGA_CLEAN_UNEXPECTED_CLASSICAL", "clean omega proof term unexpectedly mentions Classical")

    omega_conj_ax = ax_map.get("diag_omega_conj_leak")
    require(omega_conj_ax == expected_choice_axioms, "DIAG_OMEGA_CONJ_AXIOMS_MISMATCH", f"unexpected conj omega axioms: {omega_conj_ax}")
    omega_conj_outer = explicit_blocks.get("diag_omega_conj_leak", "")
    require("@Decidable.byContradiction" in omega_conj_outer, "DIAG_OMEGA_CONJ_NO_DEC_BYCONTRADICTION", "omega conj outer proof term missing @Decidable.byContradiction")
    omega_conj_inner = explicit_blocks.get("diag_omega_conj_leak._proof_1_1", "")
    require("@Lean.Omega.Decidable.or_not_not_of_not_and" in omega_conj_inner, "DIAG_OMEGA_CONJ_NO_OR_NOT_NOT", "omega conj inner proof term missing @Lean.Omega.Decidable.or_not_not_of_not_and")
    prop_dec_count = omega_conj_inner.count("Classical.propDecidable")
    require(prop_dec_count >= 2, "DIAG_OMEGA_CONJ_NO_PROP_DECIDABLE", f"expected >= 2 Classical.propDecidable occurrences, got {prop_dec_count}")

    conj_witness_lines = [
        ln.strip()
        for ln in omega_conj_inner.splitlines()
        if "or_not_not_of_not_and" in ln or "Classical.propDecidable" in ln
    ]
    grind_1p1_witness = [ln.strip() for ln in grind_1p1_term.splitlines() if "Classical.byContradiction" in ln]

    return {
        "grind_true": {
            "statement": "True",
            "tactic": "grind",
            "axioms": grind_true_ax,
            "has_classical_choice": True,
            "pp_explicit_has_classical_by_contradiction": True,
            "pp_explicit_term": grind_true_term,
            "pp_explicit_sha256": hashlib.sha256(grind_true_term.encode("utf-8")).hexdigest(),
        },
        "grind_one_plus_one": {
            "statement": "1 + 1 = 2",
            "tactic": "grind",
            "axioms": grind_1p1_ax,
            "has_classical_choice": True,
            "pp_explicit_has_classical_by_contradiction": True,
            "pp_explicit_witness_lines": grind_1p1_witness,
            "pp_explicit_sha256": hashlib.sha256(grind_1p1_term.encode("utf-8")).hexdigest(),
        },
        "grind_commring_stepwise_imp_1eq": {
            "constant": "Lean.Grind.CommRing.Stepwise.imp_1eq",
            "axioms": imp_1eq_ax,
            "has_classical_choice": True,
        },
        "omega_or_not_not_of_not_and_lemma": {
            "constant": "Lean.Omega.Decidable.or_not_not_of_not_and",
            "axioms": or_not_not_ax,
            "has_classical_choice": False,
        },
        "omega_clean_atomic": {
            "statement": "∀ a b : Nat, a ≤ b → 2 * a + 3 ≤ 2 * b + 5",
            "tactic": "intros; omega",
            "axioms": omega_clean_ax,
            "has_classical_choice": False,
            "pp_explicit_has_decidable_by_contradiction": True,
            "pp_explicit_has_classical_prop_decidable": False,
            "pp_explicit_sha256": hashlib.sha256(omega_clean_term.encode("utf-8")).hexdigest(),
        },
        "omega_conj_leak": {
            "statement": "17 * 23 + 11 = 402 ∧ 100 ≤ 402",
            "tactic": "omega",
            "axioms": omega_conj_ax,
            "has_classical_choice": True,
            "pp_explicit_has_decidable_by_contradiction": True,
            "pp_explicit_has_or_not_not_of_not_and": True,
            "pp_explicit_classical_prop_decidable_count": prop_dec_count,
            "pp_explicit_witness_lines": conj_witness_lines,
            "pp_explicit_outer_sha256": hashlib.sha256(omega_conj_outer.encode("utf-8")).hexdigest(),
            "pp_explicit_inner_sha256": hashlib.sha256(omega_conj_inner.encode("utf-8")).hexdigest(),
        },
        "all_mechanisms_confirmed": True,
    }


def locate_lean436_bin_dir() -> Path:
    home_str = os.environ.get("HOME", "")
    base = Path(home_str) if home_str else Path.home()
    tc_bin = base / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0" / "bin"
    require(tc_bin.is_dir(), "LEAN_TOOLCHAIN_MISSING", "Lean 4.36.0 toolchain bin directory not found")
    return tc_bin


def build_probe_source(module_specs: list[tuple[str, str, str]]) -> str:
    lines = [TOMOGRAPHY_PRELUDE.strip(), ""]
    for name, stmt, tactic in module_specs:
        lines.append(f"theorem {name} : {stmt} := by")
        lines.append(f"  {tactic}")
        lines.append(f"#print axioms {name}")
        lines.append("")
    return "\n".join(lines)


def classify_tactic_axioms(passed: bool, axioms: list[str]) -> str:
    if not passed:
        return "SOLVER_FAILED"
    if any(ax in FORBIDDEN_AXIOMS for ax in axioms):
        return "UNSAFE_FOR_CHOICE_FREE_PURE_INIT"
    if len(axioms) == 0:
        return "SAFE_ZERO_AXIOMS"
    return "SAFE_CHOICE_FREE_PURE_INIT"


def run_live_lean_certification(
    study_dir: Path,
    cmd_runner: CmdRunner = _default_cmd_runner,
    lean_bin_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Isolated temporary Lake build + leanchecker --fresh + live 30x4 tomography.
    Never creates `.lake/` inside `study_dir`.
    """
    bin_dir = locate_lean436_bin_dir() if lean_bin_dir is None else lean_bin_dir
    lake_exe = str(bin_dir / "lake")
    lean_exe = str(bin_dir / "lean")

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = ""

    spec_src = read_regular_utf8(study_dir / "Spec.lean")
    vax_src = read_regular_utf8(study_dir / "VerifyAxioms.lean")
    tc_src = read_regular_utf8(study_dir / "lean-toolchain")
    lf_src = read_regular_utf8(study_dir / "lakefile.toml")
    lm_src = read_regular_utf8(study_dir / "lake-manifest.json")
    spec_thms = set(THM_DECL_RE.findall(strip_lean_comments(spec_src)))

    with tempfile.TemporaryDirectory(prefix="p393_lean436_") as tmp_s:
        tmp_dir = Path(tmp_s)
        write_atomic_utf8(tmp_dir / "lean-toolchain", tc_src)
        write_atomic_utf8(tmp_dir / "lakefile.toml", lf_src)
        write_atomic_utf8(tmp_dir / "lake-manifest.json", lm_src)
        write_atomic_utf8(tmp_dir / "Spec.lean", spec_src)
        write_atomic_utf8(tmp_dir / "VerifyAxioms.lean", vax_src)

        r_ver = _invoke_cmd(cmd_runner, [lean_exe, "--version"], tmp_dir, env, 30)
        require(r_ver.returncode == 0, "LEAN_VERSION_FAILED", "lean --version failed")
        ver_line = r_ver.stdout.strip().splitlines()[0] if r_ver.stdout.strip() else ""
        require(LEAN_4360_VER_RE.match(ver_line) is not None, "LEAN_WRONG_VERSION", f"expected Lean 4.36.0, got {ver_line!r}")

        r_build = _invoke_cmd(cmd_runner, [lake_exe, "build"], tmp_dir, env, 180)
        require(r_build.returncode == 0, "LAKE_BUILD_FAILED", f"lake build failed: {r_build.stderr[:200]}")

        r_warn = _invoke_cmd(cmd_runner, [lake_exe, "env", "lean", "-DwarningAsError=true", "Spec.lean"], tmp_dir, env, 120)
        require(r_warn.returncode == 0, "LEAN_WARNINGS_FAILED", f"Spec.lean warnings/errors: {r_warn.stdout[:200]}")

        r_vax = _invoke_cmd(cmd_runner, [lake_exe, "env", "lean", "VerifyAxioms.lean"], tmp_dir, env, 120)
        require(r_vax.returncode == 0, "VERIFY_AXIOMS_FAILED", f"VerifyAxioms.lean failed: {r_vax.stderr[:200]}")
        spec_ax_map = parse_print_axioms(r_vax.stdout)
        required_qualified = {f"Spec.{t}" for t in spec_thms}
        spec_ax_summary = check_pure_init_axioms(spec_ax_map, required_qualified)

        r_chk_spec = _invoke_cmd(cmd_runner, [lake_exe, "env", "leanchecker", "--fresh", "Spec"], tmp_dir, env, 180)
        require(r_chk_spec.returncode == 0, "LEANCHECKER_SPEC_FAILED", "leanchecker --fresh Spec failed")
        r_chk_vax = _invoke_cmd(cmd_runner, [lake_exe, "env", "leanchecker", "--fresh", "VerifyAxioms"], tmp_dir, env, 180)
        require(r_chk_vax.returncode == 0, "LEANCHECKER_VAX_FAILED", "leanchecker --fresh VerifyAxioms failed")

        # Live 30x4 Tomography (omega, decide, grind live probes + constructive from Spec)
        strategy_idx = {"omega": 3, "decide": 4, "grind": 5}
        per_strategy: dict[str, dict[str, dict[str, Any]]] = {}
        strategy_summary: dict[str, dict[str, Any]] = {}

        for strat, col_i in strategy_idx.items():
            probe_items = [(row[0], row[2], row[col_i]) for row in TOMOGRAPHY_SPECS]
            probe_path = tmp_dir / f"Probe_{strat}.lean"
            write_atomic_utf8(probe_path, build_probe_source(probe_items))
            r_probe = _invoke_cmd(cmd_runner, [lean_exe, str(probe_path)], tmp_dir, env, 60)
            raw_ax = parse_print_axioms(r_probe.stdout)

            passing_items: list[tuple[str, str, str]] = []
            strat_cells: dict[str, dict[str, Any]] = {}
            for name, stmt, tac in probe_items:
                axs = raw_ax.get(name)
                passed = (axs is not None) and ("sorryAx" not in axs)
                if passed and axs is not None:
                    passing_items.append((name, stmt, tac))
                    strat_cells[name] = {
                        "passed": True,
                        "axioms": axs,
                        "has_classical_choice": "Classical.choice" in axs,
                        "status": classify_tactic_axioms(True, axs),
                    }
                else:
                    strat_cells[name] = {
                        "passed": False,
                        "axioms": [],
                        "has_classical_choice": False,
                        "status": "SOLVER_FAILED",
                    }

            # Independently certify passing subset with zero-error lean + leanchecker!
            leanchecker_pass_rc: int | None = None
            if passing_items:
                lib_name = f"PassCert_{strat}"
                cert_lean = tmp_dir / f"{lib_name}.lean"
                write_atomic_utf8(cert_lean, build_probe_source(passing_items))
                # Update lakefile in temp dir to add cert lib
                extra_toml = lf_src + f'\n[[lean_lib]]\nname = "{lib_name}"\n'
                write_atomic_utf8(tmp_dir / "lakefile.toml", extra_toml)
                r_cbuild = _invoke_cmd(cmd_runner, [lake_exe, "build", lib_name], tmp_dir, env, 60)
                require(r_cbuild.returncode == 0, "TOMO_CERT_BUILD_FAILED", f"{lib_name} build failed")
                r_cax = _invoke_cmd(cmd_runner, [lake_exe, "env", "lean", str(cert_lean)], tmp_dir, env, 60)
                require(r_cax.returncode == 0, "TOMO_CERT_LEAN_FAILED", f"{lib_name} lean check failed")
                cert_ax = parse_print_axioms(r_cax.stdout)
                for name, _, _ in passing_items:
                    require(
                        cert_ax.get(name) == strat_cells[name]["axioms"],
                        "TOMO_CERT_AXIOM_MISMATCH",
                        f"axiom mismatch on {strat}:{name}",
                    )
                r_cchk = _invoke_cmd(cmd_runner, [lake_exe, "env", "leanchecker", lib_name], tmp_dir, env, 60)
                require(r_cchk.returncode == 0, "TOMO_CERT_LEANCHECKER_FAILED", f"leanchecker failed on {lib_name}")
                leanchecker_pass_rc = r_cchk.returncode

            per_strategy[strat] = strat_cells
            passed_cnt = sum(1 for c in strat_cells.values() if c["passed"])
            choice_cnt = sum(1 for c in strat_cells.values() if c["passed"] and c["has_classical_choice"])
            zero_cnt = sum(1 for c in strat_cells.values() if c["passed"] and len(c["axioms"]) == 0)
            strategy_summary[strat] = {
                "total": len(TOMOGRAPHY_SPECS),
                "passed": passed_cnt,
                "failed": len(TOMOGRAPHY_SPECS) - passed_cnt,
                "classical_choice_count": choice_cnt,
                "choice_free_pass_count": passed_cnt - choice_cnt,
                "zero_axiom_pass_count": zero_cnt,
                "leanchecker_rc": leanchecker_pass_rc,
                "safe_for_choice_free_pure_init": (passed_cnt > 0 and choice_cnt == 0),
            }

        # Constructive column comes directly from certified Spec.lean!
        cons_cells: dict[str, dict[str, Any]] = {}
        for row in TOMOGRAPHY_SPECS:
            name = row[0]
            axs = spec_ax_map[f"Spec.{name}"]
            cons_cells[name] = {
                "passed": True,
                "axioms": axs,
                "has_classical_choice": "Classical.choice" in axs,
                "status": classify_tactic_axioms(True, axs),
            }
        per_strategy["constructive"] = cons_cells
        cons_zero = sum(1 for c in cons_cells.values() if len(c["axioms"]) == 0)
        strategy_summary["constructive"] = {
            "total": len(TOMOGRAPHY_SPECS),
            "passed": len(TOMOGRAPHY_SPECS),
            "failed": 0,
            "classical_choice_count": 0,
            "choice_free_pass_count": len(TOMOGRAPHY_SPECS),
            "zero_axiom_pass_count": cons_zero,
            "leanchecker_rc": 0,
            "safe_for_choice_free_pure_init": True,
        }

        # Verify `constructor <;> omega` mitigation on all 6 omega conjunction leaks
        mit_path = tmp_dir / "OmegaSplitMitigation.lean"
        write_atomic_utf8(mit_path, build_probe_source(list(OMEGA_CONJ_MITIGATION_SPECS)))
        r_mit = _invoke_cmd(cmd_runner, [lean_exe, str(mit_path)], tmp_dir, env, 60)
        require(r_mit.returncode == 0, "OMEGA_MITIGATION_FAILED", "constructor <;> omega mitigation failed")
        mit_ax = parse_print_axioms(r_mit.stdout)
        mit_summary = check_pure_init_axioms(mit_ax, {x[0] for x in OMEGA_CONJ_MITIGATION_SPECS})

        # Capture live tactic-mechanism witnesses (True, 1+1=2, imp_1eq, pp.explicit)
        diag_path = tmp_dir / "DiagMechanism.lean"
        write_atomic_utf8(diag_path, DIAG_MECHANISM_SOURCE)
        r_diag = _invoke_cmd(cmd_runner, [lean_exe, str(diag_path)], tmp_dir, env, 60)
        require(r_diag.returncode == 0, "DIAG_MECHANISM_FAILED", "DiagMechanism.lean probe failed")
        diag_ax = parse_print_axioms(r_diag.stdout)
        diag_blocks = parse_pp_explicit_blocks(r_diag.stdout)
        diag_summary = verify_tactic_mechanism_diagnostics(diag_ax, diag_blocks)

    # Assemble per-theorem matrix rows
    matrix_rows: list[dict[str, Any]] = []
    for row in TOMOGRAPHY_SPECS:
        name, tier = row[0], row[1]
        matrix_rows.append(
            {
                "theorem": name,
                "tier": tier,
                "omega": per_strategy["omega"][name],
                "decide": per_strategy["decide"][name],
                "grind": per_strategy["grind"][name],
                "constructive": per_strategy["constructive"][name],
            }
        )

    return {
        "lean_version": ver_line,
        "spec_certification": {
            "lake_build_rc": 0,
            "warning_as_error_rc": 0,
            "leanchecker_spec_rc": 0,
            "leanchecker_spec_fresh": True,
            "leanchecker_verify_axioms_rc": 0,
            "leanchecker_verify_axioms_fresh": True,
            **spec_ax_summary,
        },
        "tomography_cell_count": len(TOMOGRAPHY_SPECS) * 4,
        "strategy_summary": strategy_summary,
        "omega_conjunction_mitigation": {
            "tactic": "constructor <;> omega",
            "mitigated_theorems": [x[0] for x in OMEGA_CONJ_MITIGATION_SPECS],
            **mit_summary,
        },
        "tactic_mechanism_diagnostics": diag_summary,
        "matrix": matrix_rows,
    }


# ---------------------------------------------------------------------------
# R5 Negative Controls (>= 18 domain-valid semantic rejection probes)
# ---------------------------------------------------------------------------

def expect_rejection(fn: Callable[[], Any], expected_code: str) -> dict[str, Any]:
    try:
        fn()
    except VerifyError as exc:
        require(exc.code == expected_code, "R5_WRONG_REJECTION_CODE", f"expected {expected_code}, got {exc.code}")
        return {"expected_code": expected_code, "observed_code": exc.code, "rejected": True}
    raise VerifyError("R5_CONTROL_ESCAPED", f"negative control expecting {expected_code} did not fail")


def run_r5_negative_controls(study_dir: Path) -> list[dict[str, Any]]:
    r_vec = [Fraction(3, 1), Fraction(4, 1), Fraction(5, 1)]
    q_vec = [Fraction(1, 1), Fraction(2, 1), Fraction(-1, 1)]
    # Exact alpha* = <r, q> / ||q||^2 = (3 + 8 - 5) / (1 + 4 + 1) = 6/6 = 1
    scales_16x = [Fraction(10 + k, 10) for k in range(8)]  # 1.0 .. 1.7 (>1.6x ramp)
    controls: list[tuple[str, str, Callable[[], Any]]] = [
        ("R5-01_CGLS_WRONG_ALPHA", "CGLS_NOT_ORTHOGONAL", lambda: verify_cgls_1step(r_vec, q_vec, step_alpha=Fraction(1, 2))),
        ("R5-02_CGLS_SIGN_FLIP_STEP", "CGLS_MONOTONICITY_VIOLATED", lambda: verify_cgls_1step(r_vec, q_vec, step_alpha=Fraction(-1, 1))),
        ("R5-03_CGLS_ZERO_Q", "CGLS_ZERO_Q", lambda: verify_cgls_1step(r_vec, [Fraction(0, 1)] * 3)),
        ("R5-04_CGLS_DIM_MISMATCH", "CGLS_DIM_MISMATCH", lambda: verify_cgls_1step(r_vec, [Fraction(1, 1), Fraction(2, 1)])),
        ("R5-05_CGLS_BAD_MAX_ITERS", "CGLS_BAD_MAX_ITERS", lambda: run_exact_cgls([[Fraction(1, 1)]], [Fraction(1, 1)], 0)),
        ("R5-06_THERMAL_SEQ_NULL_DRIFT", "SELF_CHECK_DRIFT_EXCEEDED", lambda: check_self_check_ratio(Fraction(57, 73))),
        ("R5-07_THERMAL_ABAB_LINEAR_FAIL", "SELF_CHECK_DRIFT_EXCEEDED", lambda: check_self_check_ratio(Fraction(11, 10), max_drift=Fraction(1, 20))),
        ("R5-08_THERMAL_NONPOS_SCALE", "THERMAL_NONPOS_SCALE", lambda: simulate_thermal_protocols(Fraction(10, 1), Fraction(10, 1), [Fraction(0, 1)] + scales_16x[1:], Fraction(5, 1), Fraction(2, 1), Fraction(1, 1))),
        ("R5-09_THERMAL_NONPOS_TIME", "THERMAL_NONPOS_TIME", lambda: simulate_thermal_protocols(Fraction(0, 1), Fraction(10, 1), scales_16x, Fraction(5, 1), Fraction(2, 1), Fraction(1, 1))),
        ("R5-10_THERMAL_BAD_LEN", "THERMAL_BAD_LEN", lambda: simulate_thermal_protocols(Fraction(10, 1), Fraction(10, 1), scales_16x[:4], Fraction(5, 1), Fraction(2, 1), Fraction(1, 1))),
        ("R5-11_TAU_BAD_N_SOLVED", "TAU_BAD_N_SOLVED", lambda: score_tau_ladder(6, 5, Fraction(2, 1))),
        ("R5-12_TAU_NONPOS_SPEEDUP", "TAU_NONPOS_SPEEDUP", lambda: score_tau_ladder(5, 5, Fraction(0, 1))),
        ("R5-13_LEAN_AX_CHOICE_REJECT", "AXIOM_FORBIDDEN_Classical_choice", lambda: check_pure_init_axioms({"Spec.f": ["propext", "Classical.choice", "Quot.sound"]}, {"Spec.f"})),
        ("R5-14_LEAN_AX_SORRY_REJECT", "AXIOM_FORBIDDEN_sorryAx", lambda: check_pure_init_axioms({"Spec.f": ["sorryAx"]}, {"Spec.f"})),
        ("R5-15_LEAN_AX_REDUCEBOOL_REJECT", "AXIOM_FORBIDDEN_Lean_ofReduceBool", lambda: check_pure_init_axioms({"Spec.f": ["Lean.ofReduceBool"]}, {"Spec.f"})),
        ("R5-16_LEAN_AX_TRUSTCOMPILER_REJECT", "AXIOM_FORBIDDEN_Lean_trustCompiler", lambda: check_pure_init_axioms({"Spec.f": ["Lean.trustCompiler"]}, {"Spec.f"})),
        ("R5-17_JSON_BOOL_AS_INT_REJECT", "TYPE_NOT_STRICT_INT", lambda: require_strict_int(True, "flag")),
        ("R5-18_JSON_FLOAT_REJECT", "JSON_FLOAT_FORBIDDEN", lambda: loads_strict_json('{"x": 1.25}')),
        ("R5-19_JSON_DUP_KEY_REJECT", "JSON_DUP_KEY", lambda: loads_strict_json('{"a": 1, "a": 2}')),
        ("R5-20_PREREG_HASH_MISMATCH", "PREREG_HASH_MISMATCH", lambda: verify_prereg_anchor(study_dir, expected_sha256="0" * 64)),
    ]
    out: list[dict[str, Any]] = []
    for cid, expected_code, fn in controls:
        rec = expect_rejection(fn, expected_code)
        rec["id"] = cid
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# KG-4 & KG-5 In-Script Determinism & Static Hygiene Verification (P1-1)
# ---------------------------------------------------------------------------

def verify_kg4_in_script_hygiene(study_dir: Path, cmd_runner: CmdRunner = _default_cmd_runner) -> dict[str, Any]:
    """Verify AST zero-assert/zero-float hygiene and live 3x -I test-suite bit-identity."""
    for py_name in ("verify_p393_p395.py", "test_p393_p395.py"):
        src = read_regular_utf8(study_dir / py_name)
        tree = ast.parse(src, filename=py_name)
        for node in ast.walk(tree):
            require(not isinstance(node, ast.Assert), "KG4_BARE_ASSERT_FOUND", f"bare assert in {py_name}")
            require(
                not (isinstance(node, ast.Constant) and type(node.value) is float),
                "KG4_FLOAT_LITERAL_FOUND",
                f"float literal in {py_name}",
            )

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    test_script = str(study_dir / "test_p393_p395.py")
    modes: tuple[tuple[str, ...], ...] = (
        ("-I", "-B"),
        ("-I", "-O", "-B"),
        ("-I", "-B", "-W", "error"),
    )
    hashes: list[str] = []
    for mode in modes:
        res = _invoke_cmd(cmd_runner, [sys.executable, *mode, test_script], study_dir, env, 30)
        require(res.returncode == 0, "KG4_TEST_3X_FAILED", f"test_p393_p395.py failed under {' '.join(mode)}")
        hashes.append(hashlib.sha256(res.stdout.encode("utf-8")).hexdigest())
    require(len(set(hashes)) == 1, "KG4_TEST_3X_NON_DETERMINISTIC", "test_p393_p395.py stdout diverged across 3x -I modes")

    return {
        "bare_assert_count": 0,
        "float_literal_count": 0,
        "test_suite_3x_modes": [" ".join(m) for m in modes],
        "test_suite_3x_bit_identical": True,
        "test_suite_3x_stdout_sha256": hashes[0],
        "stderr_only_telemetry": True,
    }


def verify_kg5_in_script_hygiene(study_dir: Path) -> dict[str, Any]:
    """Recursive followlinks=False hygiene & Lean forbidden-keyword scan."""
    for dirpath, dirnames, filenames in os.walk(study_dir, followlinks=False):
        dirnames.sort()
        for dname in list(dirnames):
            dpath = Path(dirpath) / dname
            require(not dpath.is_symlink(), "KG5_SYMLINK_PRESENT", f"symlink directory forbidden: {dname}")
            require(dname != ".lake", "KG5_LAKE_ARTIFACT_PRESENT", ".lake artifact directory must be cleaned")
            require(dname.lower() != "__pycache__", "KG5_PYCACHE_PRESENT", "__pycache__ directory must be cleaned")
            if dname == ".git":
                dirnames.remove(dname)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            require(not fpath.is_symlink(), "KG5_SYMLINK_PRESENT", f"symlink file forbidden: {fname}")
            require(not fname.lower().endswith(".pyc"), "KG5_PYCACHE_PRESENT", f"bytecode file forbidden: {fname}")
            raw = read_regular_bytes(fpath)
            require(not raw.startswith(b"\x7fELF"), "KG5_ELF_BINARY_PRESENT", f"ELF binary forbidden: {fname}")
            require(b"\r" not in raw, "KG5_CRLF_PRESENT", f"CRLF bytes forbidden: {fname}")
            text = raw.decode("utf-8")
            for needle in HOST_PATH_NEEDLES:
                require(needle not in text, "KG5_HOST_PATH_LEAK", f"host path leak in {fname}")

    for lean_name in ("Spec.lean", "VerifyAxioms.lean"):
        cleaned = strip_lean_comments(read_regular_utf8(study_dir / lean_name))
        hit = FORBIDDEN_LEAN_CODE_RE.search(cleaned)
        require(hit is None, "KG5_FORBIDDEN_LEAN_KEYWORD", f"forbidden Lean token in {lean_name}: {hit.group(0) if hit else ''}")

    return {
        "lake_dir_count": 0,
        "pycache_count": 0,
        "elf_count": 0,
        "symlink_count": 0,
        "crlf_count": 0,
        "host_path_leak_count": 0,
        "forbidden_lean_keyword_count": 0,
    }


# ---------------------------------------------------------------------------
# Full Study Orchestrator
# ---------------------------------------------------------------------------

def certify_study_gates(
    seq_null_q: Fraction,
    tau_partial_fast: Fraction,
    tau_complete_slow: Fraction,
    r5_count: int,
    kill_gates: dict[str, bool],
) -> None:
    """Fail-closed top-level study gate validator."""
    require(abs(seq_null_q - Fraction(1, 1)) > Fraction(1, 20), "THERMAL_SEQ_NULL_TOO_SMALL", "expected sequential 1.6x null drift > 5%")
    require(tau_partial_fast < tau_complete_slow, "TAU_LEXICOGRAPHIC_VIOLATED", "partial solver outranked complete solver")
    require(r5_count >= 18, "R5_COUNT_INSUFFICIENT", "need >= 18 R5 controls")
    require(len(kill_gates) > 0, "KILL_GATES_EMPTY", "kill_gates must be non-empty")
    require(all(v is True for v in kill_gates.values()), "KILL_GATE_FAILED", f"kill gate failure: {kill_gates}")


def verify_results_file_parity(payload: dict[str, Any], out_text: str, results_path: Path) -> None:
    disk_text = read_regular_utf8(results_path)
    disk_obj = loads_strict_json(disk_text)
    require(strict_json_eq(payload, disk_obj), "RESULTS_PARITY_MISMATCH", "recomputed results differ from results.json")
    require(disk_text == out_text, "RESULTS_BYTES_MISMATCH", "results.json bytes are not canonical")


def _parse_frac_str(text: str) -> Fraction:
    num_s, den_s = text.split("/")
    return Fraction(int(num_s), int(den_s))


def run_full_verification(
    study_dir: Path,
    cmd_runner: CmdRunner = _default_cmd_runner,
    lean_bin_dir: Path | None = None,
) -> dict[str, Any]:
    prereg = verify_prereg_anchor(study_dir)
    manifest = verify_manifest_and_toolchain(study_dir)
    part_a = run_live_lean_certification(study_dir, cmd_runner=cmd_runner, lean_bin_dir=lean_bin_dir)

    # Part B.1: Exact-Q multi-step CGLS on an ill-conditioned 5x3 rational least-squares problem
    mat_a = [
        [Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)],
        [Fraction(1, 1), Fraction(2, 1), Fraction(4, 1)],
        [Fraction(1, 1), Fraction(3, 1), Fraction(9, 1)],
        [Fraction(1, 1), Fraction(4, 1), Fraction(16, 1)],
        [Fraction(1, 1), Fraction(5, 1), Fraction(25, 1)],
    ]
    vec_b = [Fraction(2, 1), Fraction(7, 1), Fraction(15, 1), Fraction(30, 1), Fraction(48, 1)]
    cgls_res = run_exact_cgls(mat_a, vec_b, max_iters=6)

    # Part B.2: Synthetic 1.6x thermal-drift benchmark (scale ramp 1.00 .. 1.60 across 16 slots)
    scales_16 = [Fraction(25 + k, 25) for k in range(16)]
    thermal_null = simulate_thermal_protocols(
        t_a=Fraction(100, 1),
        t_b=Fraction(100, 1),
        mult_scales=scales_16,
        d0=Fraction(10, 1),
        slope_m=Fraction(3, 2),
        quad_c=Fraction(1, 4),
    )
    thermal_speedup = simulate_thermal_protocols(
        t_a=Fraction(125, 1),
        t_b=Fraction(100, 1),
        mult_scales=scales_16,
        d0=Fraction(10, 1),
        slope_m=Fraction(3, 2),
        quad_c=Fraction(1, 4),
    )

    seq_null_q = _parse_frac_str(thermal_null["seq_mult_ratio"])
    cotimed_null_q = _parse_frac_str(thermal_null["cotimed_mult_mean_ratio"])
    check_self_check_ratio(cotimed_null_q)
    seq_null_self_check = expect_rejection(
        lambda: check_self_check_ratio(seq_null_q),
        "SELF_CHECK_DRIFT_EXCEEDED",
    )

    tau_complete_slow = score_tau_ladder(10, 10, Fraction(1, 100))
    tau_partial_fast = score_tau_ladder(9, 10, Fraction(1000, 1))

    r5_controls = run_r5_negative_controls(study_dir)
    kg4_hygiene = verify_kg4_in_script_hygiene(study_dir, cmd_runner=cmd_runner)
    kg5_hygiene = verify_kg5_in_script_hygiene(study_dir)

    kill_gates = {
        "KG-1_spec_pure_init_choice_free": (
            part_a["spec_certification"]["choice_free"] is True
            and part_a["spec_certification"]["leanchecker_spec_rc"] == 0
            and part_a["spec_certification"]["leanchecker_spec_fresh"] is True
            and part_a["spec_certification"]["leanchecker_verify_axioms_rc"] == 0
            and manifest["manifest_packages"] == 0
        ),
        "KG-2_live_tomography_120_cells": (
            part_a["tomography_cell_count"] == 120
            and part_a["strategy_summary"]["constructive"]["passed"] == 30
            and part_a["strategy_summary"]["constructive"]["classical_choice_count"] == 0
            and part_a["omega_conjunction_mitigation"]["choice_free"] is True
            and part_a["tactic_mechanism_diagnostics"]["all_mechanisms_confirmed"] is True
        ),
        "KG-3_exact_q_cgls_thermal_r5": (
            cgls_res["converged_exact"] is True
            and thermal_null["cotimed_mult_max_err"] == "0/1"
            and thermal_null["abab_lin_bias"] == "-3/2"
            and thermal_null["abba_lin_bias"] == "0/1"
            and thermal_null["tm8_quad_bias"] == "0/1"
            and thermal_speedup["cotimed_mult_max_err"] == "0/1"
            and thermal_speedup["abab_lin_bias"] == "-3/2"
            and thermal_speedup["abba_lin_bias"] == "0/1"
            and thermal_speedup["tm8_quad_bias"] == "0/1"
            and seq_null_self_check["rejected"] is True
            and len(r5_controls) >= 18
        ),
        "KG-4_r4_determinism_in_script_hygiene": (
            kg4_hygiene["bare_assert_count"] == 0
            and kg4_hygiene["float_literal_count"] == 0
            and kg4_hygiene["test_suite_3x_bit_identical"] is True
        ),
        "KG-5_static_hygiene_and_lean_audit_in_script": (
            kg5_hygiene["lake_dir_count"] == 0
            and kg5_hygiene["pycache_count"] == 0
            and kg5_hygiene["elf_count"] == 0
            and kg5_hygiene["symlink_count"] == 0
            and kg5_hygiene["crlf_count"] == 0
            and kg5_hygiene["host_path_leak_count"] == 0
            and kg5_hygiene["forbidden_lean_keyword_count"] == 0
            and manifest["statement_parity_count"] == 30
            and manifest["mitigation_parity_count"] == 6
        ),
    }
    certify_study_gates(seq_null_q, tau_partial_fast, tau_complete_slow, len(r5_controls), kill_gates)

    gate_verification_scope = {
        "in_script_verified": list(kill_gates.keys()),
        "external_cli_gates_required": [
            {
                "gate": "KG-4_external_3x_verifier_r4",
                "description": "Bit-identical 3x isolated-mode R4 execution of verify_p393_p395.py --check (-I -B, -I -O -B, -I -B -W error)",
                "command": "for flags in '-I -B' '-I -O -B' '-I -B -W error'; do CUDA_VISIBLE_DEVICES='' python3 $flags verify_p393_p395.py --live-lean --check; done",
            },
            {
                "gate": "KG-5a_external_mutate_100pct",
                "description": "Untruncated 100.0% mutation kill rate (0 survived, 0 skipped) via aletheia mutate --max-mutants 0",
                "command": "PYTHONPATH=$HOME/Projects/expedition/publish/aletheia-s168-velocity-engine python3 -B -m aletheia mutate verify_p393_p395.py --work-root . --test-cmd 'python3 -I -B test_p393_p395.py' --workers 4 --max-mutants 0 --json",
            },
            {
                "gate": "KG-5b_external_audit_check",
                "description": "Zero-finding static, safety, host-hygiene, Lean 4, R4 script, and git-DAG preregistration audit",
                "command": "PYTHONPATH=$HOME/Projects/expedition/publish/aletheia-s168-velocity-engine python3 -B -m aletheia audit-check . --safety-scan --include-host-hygiene --prereg-check --plan-commit a6210e238ccae526fec778a29200f73a58c9bd3d --data-commit HEAD --lean-audit --allow-project-import Spec --strict-ancestors --scripts verify_p393_p395.py --timeout 300 --json",
            },
        ],
    }

    return {
        "schema": "p393_p395_cgls_grind_results.v1",
        "study_id": "EXP-P393-P395-CGLS-GRIND-EXACT",
        "preregistration": prereg,
        "manifest": manifest,
        "part_a_lean436_tomography": part_a,
        "part_b_cgls_exact_q": cgls_res,
        "part_b_thermal_16x_benchmark": {
            "scale_min": frac_str(scales_16[0]),
            "scale_max": frac_str(scales_16[-1]),
            "null_regime_1x": thermal_null,
            "speedup_regime_1_25x": thermal_speedup,
            "seq_null_self_check_rejected": seq_null_self_check,
            "tau_ladder_check": {
                "complete_slow_score": frac_str(tau_complete_slow),
                "partial_fast_score": frac_str(tau_partial_fast),
                "lexicographic_order_holds": tau_partial_fast < tau_complete_slow,
            },
        },
        "r5_negative_controls": {
            "count": len(r5_controls),
            "all_rejected": True,
            "controls": r5_controls,
        },
        "kg4_in_script_determinism_hygiene": kg4_hygiene,
        "kg5_in_script_static_hygiene": kg5_hygiene,
        "gate_verification_scope": gate_verification_scope,
        "kill_gates": kill_gates,
        "overall_pass": True,
    }


def canonical_json(obj: Any) -> str:
    _reject_floats_in_obj(obj)
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"


def main(
    argv: list[str] | None = None,
    *,
    study_dir: Path | None = None,
    cmd_runner: CmdRunner = _default_cmd_runner,
    lean_bin_dir: Path | None = None,
) -> int:
    t0_ns = time.monotonic_ns()
    parser = argparse.ArgumentParser(description="EXP-P393-P395-CGLS-GRIND-EXACT Verifier")
    parser.add_argument("--write", action="store_true", help="Atomically write results.json")
    parser.add_argument("--check", action="store_true", help="Verify exact strict-type parity with on-disk results.json")
    parser.add_argument("--live-lean", action="store_true", help="Run live Lean 4.36.0 certification (default behavior)")
    args = parser.parse_args(argv)

    target_dir = Path(__file__).resolve().parent if study_dir is None else study_dir
    payload = run_full_verification(target_dir, cmd_runner=cmd_runner, lean_bin_dir=lean_bin_dir)
    out_text = canonical_json(payload)
    results_path = target_dir / "results.json"

    if args.write:
        write_atomic_utf8(results_path, out_text)
    if args.check:
        verify_results_file_parity(payload, out_text, results_path)

    sys.stdout.write(out_text)
    wall_ms = (time.monotonic_ns() - t0_ns) // 1_000_000
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sys.stderr.write(f"[p393_p395] wall_ms={wall_ms} peak_rss_kib={rss_kib} overall_pass=True\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
