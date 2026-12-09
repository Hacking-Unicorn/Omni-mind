#!/usr/bin/env python3
"""Phase 3 distill — Stitch anti-unification + the admission gate.

Implements the Phase 3 admission checklist (design brief
~/workspace/omni-mind-phase3-design-brief-2026-12-03.md SS2) against
the Phase 1 store corpus:

  1. Freeze the corpus (store/memories/mem_*.omni), snapshot by
     SHA-256 content hash.
  2. Anti-unify a pair of memory programs (top-down syntactic
     anti-unification over the body-expression ASTs): the least
     general generalization, differing subtrees replaced by fresh
     variables. Extra memories are checked as instances of the LGG.
  3. Generate the candidate: one abstraction program (the LGG as a
     function) + every instantiating memory rewritten to call it.
  4. Test 1 (compression): DL measured on the stored token stream
     (comments stripped), one token = one word, 1 word = 16 bits,
     DL(nats) = tokens * 16 * ln 2. Pass iff dMDL > 4 nats, where
     dMDL = DL(before) - DL(after, abstraction included).
     The compiled .omni_bc word counts are measured and recorded
     as a secondary accounting.
  5. Test 2 (soundness): EVERY rewritten program (and the
     abstraction) must verify (`omnic compile`, exit 0) and
     reproduce its golden packed output under `omnic run`; the
     store golden_walk regression set must run 0-diff through
     run_store.sh against the rewritten store.
  6. Verdict trit: +1 adopt iff both tests pass; -1 reject with
     the failing gate and its witness recorded. The candidate is
     generated and measured in a scratch directory; the store is
     only modified on adoption (this script never writes to the
     store itself — adoption is the caller's act, on a +1 record).
  7. Never-forget (BL-27 F-2): a memory whose provenance node
     carries the important marker (store/importance.py) is exempt
     from this gate entirely — an important pair member refuses
     the run (verdict -1), an important instance is excluded from
     the rewrite set; both are recorded in the gate record.
  8. Originals protection, completed (BL-29 F-1 + F-2, both
     HIGH): --out is refused if its resolved path lands inside
     the live store (it previously overwrote an original memory
     with the run record); the work-dir stamp is a record bound
     to the directory's resolved path, not a bare file anyone can
     touch; and every subdirectory distill writes through is
     verified to resolve inside the work directory, so a
     symlinked candidate/ can no longer carry a write into the
     live memories.

What existed before this script: mind/distill.omni, an in-Omni
identity stub (no AST access exists in the v0.1 substrate, so the
gate cannot live there), and no Stitch / MDL code anywhere in the
repo. This host-side driver is the smallest faithful version of
the designed machinery, following the repo's host-side pattern
(tuner.py, population.py, run_store.sh).

Usage:
  python3 distill.py --pair mem_0 mem_1 [--instance mem_3] \
      [--work DIR] [--out record.json]

Environment (same convention as run_store.sh):
  OMNIC    : omnic binary. Default: the Pure build at
             ~/workspace/omni-w2-judge/build/pure-bin/omnic_pure.elf
  OMNI_DIR : Omni checkout containing pure/. Default:
             ~/workspace/omni-w2-judge
"""

import argparse
import errno
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from datetime import date as _date
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
MEM_DIR = STORE_DIR / "memories"

sys.path.insert(0, str(STORE_DIR))
# The gate runs against copied stores whose whole tree is hashed
# by the BL-27 F-1 tests: importing a sibling module must not
# litter the measured tree with __pycache__. (The importance
# import below is the first sibling import this module has had;
# the flag keeps the gate's footprint at zero, as it was.)
sys.dont_write_bytecode = True
import importance  # noqa: E402  (the never-forget marker, BL-27 F-2)

DEFAULT_OMNIC = str(Path.home() / "workspace" / "omni-w2-judge" /
                    "build" / "pure-bin" / "omnic_pure.elf")
DEFAULT_OMNI_DIR = str(Path.home() / "workspace" / "omni-w2-judge")

BITS_PER_WORD = 16
NATS_PER_WORD = BITS_PER_WORD * math.log(2)
DELTA_MDL_GATE = 4.0  # nats; pass iff dMDL strictly greater

# ---------------------------------------------------------------------------
# Lexer — the stored token stream (comments stripped). Every lexeme the
# Omni lexer would emit counts once: identifiers/keywords, integer
# literals, string literals, and each punctuation/operator character
# group (`->` is one lexeme; `#`, `[`, `]`, `(`, `)`, `{`, `}`, `,`,
# `;`, `:` are one each).
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(r"""
    (?P<string>"[^"\n]*")
  | (?P<arrow>->)
  | (?P<int>[0-9]+)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<sym>[#\[\](){}.,;:+*/%=<>!&|-])
""", re.VERBOSE)


def strip_comments(text):
    out = []
    for line in text.splitlines():
        i = line.find("//")
        if i >= 0:
            # naive but exact for this corpus: no string literal
            # in any stored program contains '//'
            line = line[:i]
        out.append(line)
    return "\n".join(out)


def tokenize(text):
    toks = []
    pos = 0
    code = strip_comments(text)
    while pos < len(code):
        if code[pos].isspace():
            pos += 1
            continue
        m = TOKEN_RE.match(code, pos)
        if not m:
            raise ValueError(f"lexer: unexpected character {code[pos]!r}")
        toks.append(m.group(0))
        pos = m.end()
    return toks


# ---------------------------------------------------------------------------
# Parser — the expression/statement subset the stored programs use:
# attributes, one or more fn definitions whose bodies are a single
# `return <expr>;`, includes. Expressions: integer literals,
# identifiers, calls, parentheses, binary + - * /. Anything outside
# the subset fails loudly (the tuner.py template-drift discipline).
# ---------------------------------------------------------------------------

class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def expect(self, t):
        got = self.next()
        if got != t:
            raise ValueError(f"parser: expected {t!r}, got {got!r}")

    def parse_file(self):
        includes = []
        fns = []
        while self.peek() is not None:
            if self.peek() == "include":
                self.next()
                inc = self.next()
                if not (inc.startswith('"') and inc.endswith('"')):
                    raise ValueError("parser: include expects a string")
                includes.append(inc[1:-1])
                self.expect(";")
            elif self.peek() == "#":
                attrs = self.parse_attrs()
                fns.append(self.parse_fn(attrs))
            elif self.peek() == "fn":
                fns.append(self.parse_fn([]))
            else:
                raise ValueError(f"parser: unexpected top-level "
                                 f"token {self.peek()!r}")
        return {"includes": includes, "fns": fns}

    def parse_attrs(self):
        attrs = []
        while self.peek() == "#":
            self.next()
            self.expect("[")
            name = self.next()
            args = []
            if self.peek() == "(":
                self.next()
                while self.peek() != ")":
                    args.append(self.next())
                    if self.peek() == ",":
                        self.next()
                self.expect(")")
            self.expect("]")
            attrs.append((name, args))
        return attrs

    def parse_fn(self, attrs):
        self.expect("fn")
        name = self.next()
        self.expect("(")
        params = []
        while self.peek() != ")":
            pname = self.next()
            self.expect(":")
            pty = self.next()
            params.append((pname, pty))
            if self.peek() == ",":
                self.next()
        self.expect(")")
        self.expect("->")
        rty = self.next()
        self.expect("{")
        self.expect("return")
        body = self.parse_expr()
        self.expect(";")
        self.expect("}")
        return {"attrs": attrs, "name": name, "params": params,
                "ret": rty, "body": body}

    def parse_expr(self):
        node = self.parse_term()
        while self.peek() in ("+", "-"):
            op = self.next()
            rhs = self.parse_term()
            node = ("bin", op, node, rhs)
        return node

    def parse_term(self):
        node = self.parse_factor()
        while self.peek() in ("*", "/"):
            op = self.next()
            rhs = self.parse_factor()
            node = ("bin", op, node, rhs)
        return node

    def parse_factor(self):
        t = self.next()
        if t == "(":
            node = self.parse_expr()
            self.expect(")")
            return node
        if t == "-":
            sub = self.parse_factor()
            if sub[0] == "num":
                return ("num", -sub[1])
            return ("bin", "-", ("num", 0), sub)
        if re.fullmatch(r"[0-9]+", t):
            return ("num", int(t))
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t):
            if self.peek() == "(":
                self.next()
                args = []
                while self.peek() != ")":
                    args.append(self.parse_expr())
                    if self.peek() == ",":
                        self.next()
                self.expect(")")
                return ("call", t, args)
            return ("var", t)
        raise ValueError(f"parser: unexpected factor token {t!r}")


def parse_program(text):
    return Parser(tokenize(text)).parse_file()


# ---------------------------------------------------------------------------
# Anti-unification (Stitch): least general generalization of two ASTs.
# AST nodes: ("num", v) ("var", name) ("bin", op, l, r)
#            ("call", name, [args]) and, in an LGG, ("hole", k).
# ---------------------------------------------------------------------------

def anti_unify(a, b, state):
    if a == b:
        return a
    if a[0] == "bin" and b[0] == "bin" and a[1] == b[1]:
        return ("bin", a[1],
                anti_unify(a[2], b[2], state),
                anti_unify(a[3], b[3], state))
    if a[0] == "call" and b[0] == "call" and a[1] == b[1] \
            and len(a[2]) == len(b[2]):
        return ("call", a[1],
                [anti_unify(x, y, state) for x, y in zip(a[2], b[2])])
    key = (a, b)
    if key not in state["holes"]:
        state["holes"][key] = len(state["holes"])
    return ("hole", state["holes"][key])


def match_lgg(lgg, ast, env):
    """Match an LGG against a concrete AST; env maps hole -> subtree.
    Returns True iff ast is an instance of lgg under env."""
    if lgg[0] == "hole":
        if lgg[1] in env:
            return env[lgg[1]] == ast
        env[lgg[1]] = ast
        return True
    if lgg[0] != ast[0]:
        return False
    if lgg[0] == "num":
        return lgg[1] == ast[1]
    if lgg[0] == "var":
        return lgg[1] == ast[1]
    if lgg[0] == "bin":
        return lgg[1] == ast[1] and match_lgg(lgg[2], ast[2], env) \
            and match_lgg(lgg[3], ast[3], env)
    if lgg[0] == "call":
        return lgg[1] == ast[1] and len(lgg[2]) == len(ast[2]) and \
            all(match_lgg(x, y, env) for x, y in zip(lgg[2], ast[2]))
    return False


def free_vars(ast, acc):
    if ast[0] == "var":
        acc.add(ast[1])
    elif ast[0] == "bin":
        free_vars(ast[2], acc)
        free_vars(ast[3], acc)
    elif ast[0] == "call":
        for x in ast[2]:
            free_vars(x, acc)
    return acc


# ---------------------------------------------------------------------------
# Emitter — precedence-aware minimal parentheses (the corpus's style).
# ---------------------------------------------------------------------------

PREC = {"+": 1, "-": 1, "*": 2, "/": 2}


def emit(ast, hole_names):
    if ast[0] == "num":
        return str(ast[1])
    if ast[0] == "var":
        return ast[1]
    if ast[0] == "hole":
        return hole_names[ast[1]]
    if ast[0] == "call":
        return ast[1] + "(" + ", ".join(emit(x, hole_names)
                                        for x in ast[2]) + ")"
    if ast[0] == "bin":
        op = ast[1]
        left = emit(ast[2], hole_names)
        right = emit(ast[3], hole_names)
        if ast[2][0] == "bin" and PREC[ast[2][1]] < PREC[op]:
            left = "(" + left + ")"
        if ast[3][0] == "bin" and PREC[ast[3][1]] <= PREC[op]:
            # Equal precedence on the right is always parenthesized:
            # the emitted text must re-parse to the same AST (and
            # the corpus's own style writes `(1 + 1)` explicitly).
            right = "(" + right + ")"
        return f"{left} {op} {right}"
    raise ValueError(f"emit: unknown node {ast[0]!r}")


def emit_subst(ast, lgg_holes):
    """Emit a concrete subtree found as a hole substitution."""
    return emit(ast, {})


# ---------------------------------------------------------------------------
# omnic routes
# ---------------------------------------------------------------------------

class Omnic:
    def __init__(self):
        self.bin = os.environ.get("OMNIC", DEFAULT_OMNIC)
        self.dir = os.environ.get("OMNI_DIR", DEFAULT_OMNI_DIR)

    def compile(self, src, out_bc, dir_fd=None):
        # BL-31 H4: prepare-then-compile was a race — the fresh
        # target was unlinked, but omnic then opened the target
        # path itself, without O_EXCL, and a replant loop that
        # recreated a hardlink at the target in between won
        # (Grok's loop needed 182 tries) and omnic wrote the
        # bytecode through it into a live memory. The H4 answer
        # moved omnic's output to a temp file in the same
        # directory and renamed it onto the target.
        #
        # BL-33 H-B: that temp was "private" only against
        # guessing. Its name is listed by readdir in the
        # attacker-writable work directory, and the window is
        # the whole subprocess spawn plus compile: a watcher
        # unlinked each temp name as it appeared and hardlinked
        # a marked memory in its place, so omnic's write landed
        # in the memory (attempt 1). H-B's answer moved the
        # temp into a private directory at the store root and
        # verified its (device, inode) identity before landing.
        #
        # BL-34 F-1: H-B's answer was detection, not
        # prevention. Red's store-root watcher swapped the
        # private temp for a symlink to mem_0 DURING the
        # compile and destroyed the memory on attempt 1; the
        # identity check then refused the landing, but the
        # bytes were already written through — omnic had been
        # handed a PATH, and a path can be re-resolved to a
        # different file between our create and omnic's open.
        # Rung 3 removes the path from the invocation: the
        # temp is created O_EXCL in the private directory as
        # before, but the descriptor is KEPT OPEN and omnic
        # receives /dev/fd/<fd> (pass_fds) — the already-open
        # inode, which no directory entry manipulation can
        # redirect. The output is read back from the held
        # descriptor and landed through fresh_write_bytes
        # (unlink + O_EXCL create relative to dir_fd when
        # given), so no rename of an attacker-visible name
        # remains anywhere in the flow. A watcher that finds
        # the private directory can rename or symlink the
        # temp's NAME all it likes: omnic's writes travel
        # through the descriptor to the inode this call
        # created, and the landing reads from the same
        # descriptor.
        #
        # The (dev, ino) identity check survives only as an
        # ADVISORY (BL-34 F-6): it is blind to unlink+recreate
        # inode reuse and its census leg's premise proved
        # environment-dependent, so it no longer gates
        # anything — a mismatch is noted in the result's
        # stderr, never acted on. Prevention is carried by
        # the descriptor, not by detection.
        #
        # FALLBACK (stated per the rung-3 brief): on a
        # platform without /dev/fd, compile falls back to the
        # H-B shape — omnic receives the temp PATH, the
        # identity check resumes its old gating role, and the
        # landing is the rename / fresh-write of that path.
        # The fallback carries H-B's stated residual (a plant
        # that lands before omnic opens is detected, not
        # prevented); the descriptor path is the supported
        # shape and the one the census exercises.
        out_bc = Path(out_bc)
        priv_fallback_note = ""
        try:
            priv = Path(tempfile.mkdtemp(
                prefix=f".omnic-priv-{os.getpid()}-",
                dir=STORE_DIR))
        except OSError:
            priv = Path(tempfile.mkdtemp(
                prefix=f".omnic-priv-{os.getpid()}-"))
            # Placement degraded (the rung-2 cold judge's
            # F4): say so in the result rather than degrading
            # silently.
            priv_fallback_note = (
                "omnic: the store root was not writable for "
                "the private temp directory; it was created "
                "in the default temp dir instead (BL-33 H-B "
                "placement degraded)")
        inner = f"out-{secrets.token_hex(8)}.omni_bc"
        tmp_path = priv / inner
        try:
            fd = os.open(tmp_path, os.O_RDWR | os.O_CREAT
                         | os.O_EXCL, 0o600)
            st = os.fstat(fd)
        except OSError:
            shutil.rmtree(priv, ignore_errors=True)
            raise
        tmp_ident = (st.st_dev, st.st_ino)

        def _cleanup_priv():
            try:
                tmp_path.unlink()
            except OSError:
                pass
            try:
                priv.rmdir()
            except OSError:
                pass

        use_fd = Path("/dev/fd").is_dir()
        if use_fd:
            r = subprocess.run(
                [self.bin, "compile", str(src),
                 f"/dev/fd/{fd}"],
                cwd=self.dir, capture_output=True,
                text=True, pass_fds=(fd,))
        else:
            r = subprocess.run(
                [self.bin, "compile", str(src),
                 str(tmp_path)],
                cwd=self.dir, capture_output=True,
                text=True)
        # Advisory identity observation (BL-34 F-6): reported,
        # never gated on — see the header comment.
        advisory = ""
        try:
            st2 = tmp_path.stat()
        except OSError:
            st2 = None
        if st2 is not None and ((st2.st_dev, st2.st_ino)
                                != tmp_ident
                                or st2.st_nlink != 1):
            advisory = ("omnic: advisory — the private temp "
                        "output's path identity changed during "
                        "compilation; the output was taken from "
                        "the held descriptor, not the path "
                        "(BL-34 F-1/F-6)")
            if not use_fd:
                # Fallback path only: without /dev/fd the
                # identity check is the gate (H-B's shape,
                # with H-B's residual).
                os.close(fd)
                _cleanup_priv()
                return {"exit": 1, "bc_words": None,
                        "stderr": (r.stderr.strip() + "\n" if
                                   r.stderr.strip() else "")
                        + "omnic: the private temp output's "
                          "identity changed during compilation "
                          "(plant detected); refusing to use "
                          "it (BL-33 H-B fallback)"}
        if use_fd:
            os.lseek(fd, 0, os.SEEK_SET)
            chunks = []
            while True:
                chunk = os.read(fd, 1 << 20)
                if not chunk:
                    break
                chunks.append(chunk)
            data = b"".join(chunks)
            os.close(fd)
            if data:
                fresh_write_bytes(out_bc, data, dir_fd=dir_fd)
            else:
                # omnic produced nothing: the target must not
                # keep a previous run's bytes (the pre-H4 code
                # unlinked the target before compiling; same
                # net state).
                prepare_fresh_target(out_bc, dir_fd=dir_fd)
            _cleanup_priv()
        else:
            os.close(fd)
            if st2 is not None:
                try:
                    if dir_fd is not None:
                        os.replace(tmp_path, out_bc.name,
                                   dst_dir_fd=dir_fd)
                    else:
                        os.replace(tmp_path, out_bc)
                except OSError as e:
                    if e.errno != errno.EXDEV:
                        _cleanup_priv()
                        raise
                    fresh_write_bytes(
                        out_bc, tmp_path.read_bytes(),
                        dir_fd=dir_fd)
                _cleanup_priv()
            else:
                _cleanup_priv()
                prepare_fresh_target(out_bc, dir_fd=dir_fd)
        words = None
        if dir_fd is not None:
            try:
                words = os.stat(out_bc.name,
                                dir_fd=dir_fd).st_size // 2
            except OSError:
                words = None
        elif Path(out_bc).exists():
            words = Path(out_bc).stat().st_size // 2
        stderr = r.stderr.strip()
        for note in (priv_fallback_note, advisory):
            if note:
                stderr = (stderr + "\n" if stderr else "") + note
        return {"exit": r.returncode, "bc_words": words,
                "stderr": stderr}

    def run(self, src, arg):
        r = subprocess.run([self.bin, "run", str(src), str(arg)],
                           cwd=self.dir, capture_output=True, text=True)
        m = re.search(r"Int\((-?[0-9]+)\)", r.stdout)
        return {"exit": r.returncode,
                "value": int(m.group(1)) if m else None,
                "stdout": r.stdout.strip(),
                "stderr": r.stderr.strip()}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# The abstraction name becomes an Omni function name, an include
# target, and a file stem in three directories (candidate, bc,
# the regression store's memories/). It must be a bare identifier
# — the lexer's own ident rule — never a path: attack wave 1, F8
# showed `--abstraction-name "../../w2-canary/pwn"` writing the
# candidate source and its bytecode outside the scratch tree.
ABSTRACT_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def valid_abstraction_name(name):
    return ABSTRACT_NAME_RE.fullmatch(name) is not None


def confined_file(directory, filename):
    """directory / filename, resolved, guaranteed to name a file
    directly inside directory. Defense in depth behind
    valid_abstraction_name: even a future caller that skips the
    name check cannot steer a write outside its tree through a
    name-derived path."""
    d = Path(directory).resolve()
    p = (d / filename).resolve()
    if p.parent != d:
        raise ValueError(f"distill: {filename!r} escapes {d}")
    return p


# BL-30 N-1 (HIGH): path resolution sees names, not files. Every
# guard above resolves symlinks, but a HARDLINK has no path-level
# signature at all: a file planted in the work directory (or
# named by --out) under an innocent name can be the same inode
# as a live store memory, and an in-place write through the
# plant rewrites the memory — Grok proved it three ways
# (candidate source, compiled bytecode, --out record), each
# overwriting a never-forget-marked memory on a REJECT run.
# Two countermeasures, one per half of the hole:
#
#   Identity, for designated targets (--out): a target that
#   already exists is refused when its (device, inode) is the
#   identity of any file in the live store under a different
#   path — an alias is refused by what it IS, wherever it sits.
#   (See out_refusal.)
#
#   Fresh inodes, for every write distill performs inside its
#   scratch: a pre-existing entry at a write path is unlinked —
#   never opened — and the file is created O_EXCL, so the bytes
#   land in an inode this run created. Unlinking a planted
#   hardlink removes only the scratch directory entry; the live
#   file it aliased keeps its bytes and its own name. The
#   semantics are replace-by-unlink, not refuse-if-exists,
#   because legitimate re-runs in a stamped work directory
#   rewrite the previous run's candidate and bytecode files as
#   a matter of course; what must never happen is the write
#   going through an entry this run did not create.
#
#   THREAT-MODEL BOUNDARY (write-guard judge F2): these guards
#   protect DESIGNATED targets — the work directory, the --out
#   path, the confined writes inside them — against plants that
#   arrive as directory entries. They do not, and do not claim
#   to, protect against an actor who can already write inside
#   the store itself: anyone who can edit the store's files or
#   this module directly is outside the model, and no comment
#   in this file should be read as claiming that class closed.
#
# BL-31 (HIGH x4) narrowed what "designated" must survive: a
# CONCURRENT actor who never touches the store — only scratch
# and outside paths — raced every check-then-write pair in
# this landing: a hardlink planted at a sibling's --out after
# its refusal (H1), a swap of the --out parent directory
# mid-run, where the fresh-target unlink itself destroyed the
# store file the path had been swapped onto (H2), a swap of
# the candidate/ directory mid-run (H3), and a replant loop
# against omnic's in-place bytecode write (H4). The answers,
# all in this module and shared by the siblings: writes are
# anchored on directory descriptors opened when the target is
# validated (anchor_dir + the dir_fd forms of the fresh-write
# helpers), so later swaps cannot redirect an unlink, a
# create, or a rename; omnic's output goes to a private temp
# file and is renamed onto its target; and the records/
# allowance in out_refusal is scoped to the caller's own
# record file by exact path (M1). What remains outside the
# model is unchanged: an actor who can write inside the store
# tree itself (its directories included) — the guards anchor
# scratch and outside targets, not the store's own interior.
def prepare_fresh_target(path, dir_fd=None):
    """Remove any pre-existing entry at `path` (file or link;
    the entry only — a hardlink's other names are untouched) so
    the next create at this path produces a fresh inode owned by
    this run. Returns the path. (BL-30 N-1.)

    With `dir_fd`, the unlink is relative to that anchored
    directory descriptor (BL-31 H2/H3): the entry removed is
    the one inside the anchored directory, whatever the path
    resolution above it would do today."""
    p = Path(path)
    if dir_fd is not None:
        try:
            os.unlink(p.name, dir_fd=dir_fd)
        except FileNotFoundError:
            pass
        return p
    if os.path.lexists(p):
        p.unlink()
    return p


def fresh_write_text(path, text, dir_fd=None):
    """Write `text` to a file this run creates: any pre-existing
    entry at `path` is unlinked first (never opened), then the
    file is created O_EXCL. A planted hardlink or symlink at the
    path is a directory entry that gets removed, never a write
    target. (BL-30 N-1.)

    With `dir_fd`, the unlink and the O_EXCL create are both
    relative to that anchored directory descriptor, so a
    symlink swap of any parent component after anchoring
    cannot redirect the write (BL-31 H2/H3)."""
    p = prepare_fresh_target(path, dir_fd=dir_fd)
    if dir_fd is not None:
        fd = os.open(p.name, os.O_WRONLY | os.O_CREAT
                     | os.O_EXCL, 0o666, dir_fd=dir_fd)
    else:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                     0o666)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    return p


def fresh_write_bytes(path, data, dir_fd=None):
    """fresh_write_text for bytes (filing's index is bytes)."""
    p = prepare_fresh_target(path, dir_fd=dir_fd)
    if dir_fd is not None:
        fd = os.open(p.name, os.O_WRONLY | os.O_CREAT
                     | os.O_EXCL, 0o666, dir_fd=dir_fd)
    else:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                     0o666)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return p


def anchor_dir(path):
    """Open a descriptor anchored on the directory CURRENTLY at
    `path` and return it (BL-31 H2/H3). Writes performed
    relative to the descriptor (fresh_write_text/bytes with
    dir_fd, Omnic.compile with dir_fd) land in THAT directory
    inode even if a path component above it — or the directory
    name itself — is swapped for a symlink afterwards: the
    descriptor pins the inode, not the spelling. The caller
    owns the descriptor; CLI callers let process exit close it.
    Raises OSError if the path is not an openable directory."""
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY)


def anchor_scratch_dir(path, store_dir=STORE_DIR):
    """anchor_dir for a SCRATCH directory the run will write
    into (the candidate / bytecode / regression-memories
    directories of the distill gate), WITH the store-identity
    fstat anchor_out_dir has carried since BL-33 H-A
    (BL-34 F-2).

    The bare anchor pins whatever inode the path resolves to
    at open time — including, after a symlink flip in the
    window between the work-dir refusal checks and this
    anchor, the LIVE store's memories directory itself. Red's
    F-2 flip did exactly that: the candidate descriptor WAS
    the memories directory, and the run's own writes (which
    carry memory filenames) overwrote mem_0, mem_1 and mem_3
    through the descriptor. The descriptor pins the inode;
    this check refuses to pin a STORE inode. There is no
    allow-list here: a scratch directory is never
    legitimately a store directory (the work-dir refusals
    already forbid the work tree inside the store, and the
    regression copy's directories are fresh inodes of their
    own), so any store identity is a refusal, full stop.
    Raises AnchorRefused (an OSError) before any write."""
    fd = anchor_dir(path)
    st = os.fstat(fd)
    if (st.st_dev, st.st_ino) in store_dir_identities(
            store_dir):
        os.close(fd)
        raise AnchorRefused(
            f"the scratch directory {path} resolved to a "
            f"directory inside the live store; anchoring it "
            f"would aim the run's writes at the store "
            f"(BL-34 F-2)")
    return fd


def store_identities(store_dir):
    """A map of (st_dev, st_ino) -> the set of paths under the
    store carrying that identity — the store's content as
    identities, not paths. A designated write target that
    already exists and shares an identity with a store file at
    a DIFFERENT path is an alias of store content, whatever
    its own path claims. (BL-30 N-1.)"""
    store_dir = Path(store_dir)
    out = {}
    for f in store_dir.rglob("*"):
        try:
            if f.is_file():
                st = f.stat()
                out.setdefault((st.st_dev, st.st_ino),
                               set()).add(f)
        except OSError:
            continue
    return out


def store_dir_identities(store_dir):
    """The set of (st_dev, st_ino) identities of the store
    directory itself and every directory under it — the
    store's directory skeleton as identities. A directory
    descriptor whose identity is in this set IS a store
    directory, whatever path spelling produced it. (BL-33
    H-A.)"""
    store_dir = Path(store_dir)
    out = set()
    for root, dirs, _files in os.walk(store_dir):
        try:
            st = os.stat(root)
        except OSError:
            continue
        out.add((st.st_dev, st.st_ino))
        for d in dirs:
            try:
                st = os.stat(Path(root) / d)
            except OSError:
                continue
            out.add((st.st_dev, st.st_ino))
    return out


class AnchorRefused(OSError):
    """The --out parent anchored onto a store directory that
    the caller's allowance does not sanction (BL-33 H-A). An
    OSError so the call sites' existing anchor-failure
    handlers (refuse rc 2 before any write) catch it."""


def anchor_out_dir(out, store_dir=STORE_DIR, allow_files=()):
    """Anchor the parent directory of an --out target and
    PROVE the anchored directory is not a store directory
    (BL-33 H-A).

    out_refusal judges the target by its resolved path, and
    anchor_dir then opens the parent by its SPELLING — two
    resolutions of the same name at two moments. Grok's flip
    raced exactly that gap: a parent symlink that pointed at
    a safe directory when out_refusal resolved it was flipped
    to the store's memories before anchor_dir opened it, so
    the anchored descriptor — the thing every later write
    trusts — pinned the store, and the fresh-write unlink
    destroyed the live memory the flipped path named. The
    refusal was correct both times it ran; the anchor was
    simply never checked against it.

    The check is on the descriptor, not the spelling: fstat
    the anchored fd, and refuse (close, raise AnchorRefused)
    if its (device, inode) is the store directory itself or
    any directory under it — unless the exemption applies.
    The exemption is the caller's own sanctioned record,
    whose parent is a store directory (records/) BY DESIGN,
    and it is judged WITHOUT re-resolving the target path
    (the rung-2 cold judge's F3: a fresh resolve() here
    would re-open the very resolution gap this function
    closes). The write the caller makes through this fd is
    by BASENAME inside the anchored directory, so the
    effective target is (anchored directory, basename) —
    and the exemption holds iff some allow_file has exactly
    that basename AND its parent directory's (device,
    inode) is the anchored fd's: the descriptor IS the
    sanctioned record's directory, and the name is the
    sanctioned record's name. A flip that lands the parent
    on any other store directory (memories included), or
    on the right directory with the wrong name, refuses
    here."""
    fd = anchor_dir(Path(out).parent)
    st = os.fstat(fd)
    ident = (st.st_dev, st.st_ino)
    # BL-34 F-5, second belt (race-rung-3 cold judge): the
    # store check below covers directories INSIDE the store,
    # but F-5 widened the protection model to DAG-tracked
    # artifacts wherever they live — and out_refusal judges
    # those by resolved PATH, one resolution deep. A parent
    # symlink flipped between out_refusal and this anchor
    # could land the anchor on a tracked artifact's parent
    # directory (programs/, mode63/, mind/) that no store
    # identity names, and the basename write through this fd
    # would replace the tracked file. So the anchored
    # descriptor is ALSO refused when it IS a tracked
    # artifact's parent directory — judged by identity, at
    # anchor time, on the descriptor itself. The exemption
    # mirrors the store one and is narrower: the caller's
    # allow-listed file must BE the tracked artifact in
    # this directory under this name. (Tracked parents
    # inside the store itself are left to the store check
    # below — records/ is one, and its sanctioned-record
    # exemption lives there.)
    tracked = dag_tracked_paths(store_dir)
    tracked_parent_ids = set()
    for t in tracked:
        try:
            pst = os.stat(t.parent)
        except OSError:
            continue
        tracked_parent_ids.add((pst.st_dev, pst.st_ino))
    # Directories inside the store are governed by the
    # store check below (whose exemption sanctions the
    # caller's own record in records/ — itself a tracked
    # parent); this belt is only for tracked parents the
    # store check cannot see.
    if ident in tracked_parent_ids \
            and ident not in store_dir_identities(store_dir):
        exempt = False
        for a in allow_files:
            a = Path(a)
            try:
                pst = os.stat(a.parent)
            except OSError:
                continue
            if (pst.st_dev, pst.st_ino) == ident \
                    and a.name == Path(out).name \
                    and a.resolve() in tracked:
                exempt = True
                break
        if not exempt:
            os.close(fd)
            raise AnchorRefused(
                "the --out parent directory anchored onto "
                "the parent directory of a DAG-tracked "
                "artifact outside the store; a parent "
                "symlink may have been flipped after the "
                "refusal check (BL-34 F-5)")
    if (st.st_dev, st.st_ino) in store_dir_identities(store_dir):
        ident = (st.st_dev, st.st_ino)
        exempt = False
        for a in allow_files:
            a = Path(a)
            try:
                pst = os.stat(a.parent)
            except OSError:
                continue
            if (pst.st_dev, pst.st_ino) == ident \
                    and a.name == Path(out).name:
                exempt = True
                break
        if not exempt:
            os.close(fd)
            raise AnchorRefused(
                "the --out parent directory anchored onto a "
                "directory inside the live store that the "
                "target's allowance does not sanction; a "
                "parent symlink may have been flipped after "
                "the refusal check (BL-33 H-A)")
    return fd


# F1 (BL-27, HIGH): the regression step rebuilds a candidate store
# at work/"store", rmtree-ing whatever already sits there. If --work
# names the live store, one of its ancestors, or a directory inside
# it, that rmtree deletes the live store itself — reproduced in a
# scratch copy (`--work <repo root>` wiped the copy's store/ and
# then crashed in copytree, which had just lost its source). The
# guard below refuses every such --work, and any pre-existing
# non-empty directory distill did not create, before anything is
# created, written, or deleted. A directory distill creates is
# stamped (see stamp_work_dir); only a validly stamped directory
# may be re-entered while non-empty (consolidate.py's labelled
# replays).
#
# BL-29 F-2 (HIGH) hardened both the stamp and the write surface.
# The old stamp was a bare marker file whose mere existence anyone
# could forge with `touch`; with candidate/ symlinked at the live
# memories, the candidate writes then followed the symlink and
# rewrote mem_0/mem_1 in place on a REJECT run. The stamp is now a
# record distill itself writes at creation — tool, kind, creation
# date, and the directory's resolved path — and re-entry validates
# the record against the directory being entered: a bare file,
# arbitrary text, or a stamp transplanted from another directory
# no longer suffices. Independently of the stamp,
# work_write_refusal verifies before any write that every
# subdirectory distill writes through resolves inside the
# resolved work directory, so a symlink escape refuses the run
# no matter what the stamp says.
WORK_MARKER = ".distill-work-dir"
WORK_STAMP_FORMAT = "omni-mind-distill-work-dir/1"


def stamp_record(work):
    """The stamp content distill writes into a work directory it
    creates: a record, not a bare file — the tool, the kind, the
    creation date, and the directory's resolved path, which the
    re-entry check binds the stamp to."""
    return {"format": WORK_STAMP_FORMAT,
            "tool": "store/distill.py",
            "kind": "distill-work-dir",
            "created": _date.today().isoformat(),
            "work_dir": str(Path(work).resolve())}


def stamp_work_dir(work):
    """Write this run's stamp into a work directory. The write
    is a fresh create (see fresh_write_text): a planted link at
    the marker path — symlink or hardlink — is unlinked, never
    followed or written through."""
    marker = Path(work) / WORK_MARKER
    fresh_write_text(marker,
                     json.dumps(stamp_record(work), indent=1) + "\n")


def valid_stamp(work):
    """True iff work's stamp is a record distill could have
    written for THIS directory: well-formed, the right format,
    tool and kind, and its recorded work_dir equal to the
    directory's resolved path. A bare touched file, arbitrary
    text, or a stamp transplanted from another directory is not
    valid."""
    try:
        rec = json.loads((Path(work) / WORK_MARKER).read_text())
    except Exception:
        return False
    return isinstance(rec, dict) \
        and rec.get("format") == WORK_STAMP_FORMAT \
        and rec.get("tool") == "store/distill.py" \
        and rec.get("kind") == "distill-work-dir" \
        and rec.get("work_dir") == str(Path(work).resolve())


def work_dir_refusal(work, store_dir=STORE_DIR):
    """None if `work` is safe distill scratch, else the reason it
    is refused. Pure check: reads directory state, writes nothing."""
    work = Path(work).resolve()
    store_dir = Path(store_dir).resolve()
    if work == store_dir:
        return "it is the live store itself"
    if work in store_dir.parents:
        return "it is an ancestor of the live store, so " \
               "work/store would be the live store"
    if store_dir in work.parents:
        return "it is inside the live store"
    if work.is_dir():
        entries = list(work.iterdir())
        if entries and not valid_stamp(work):
            return "it is a non-empty directory distill did not " \
                   "create (no valid work-dir stamp)"
    return None


def work_write_refusal(work):
    """None if every path distill writes through under `work`
    resolves inside the resolved work directory, else the reason.
    The write-through subdirectories are candidate/ (candidate
    sources), bc/ (bytecode), and store/ (the regression copy,
    rmtree'd and rebuilt each run). Only an existing path can
    escape — a path that does not exist yet is created as a real
    directory by mkdir/copytree — so only existing ones are
    checked. Pure check: writes nothing. (BL-29 F-2.)"""
    work = Path(work).resolve()
    for name in ("candidate", "bc", "store"):
        sub = work / name
        if os.path.lexists(sub):
            resolved = sub.resolve()
            if resolved != work and work not in resolved.parents:
                return f"work/{name} resolves outside the work " \
                       f"directory (to {resolved})"
    return None


def dag_tracked_paths(store_dir):
    """The resolved absolute paths of every artifact the
    store's provenance DAG tracks by file location, wherever
    those files live (BL-34 F-5). The DAG's `file` /
    `embedded_source_in` locations are repo-relative; the set
    is derived from provenance.json itself, so it cannot
    drift from what the DAG actually tracks. An unreadable
    DAG yields the empty set — callers treat that as no
    additional refusals, and provenance verify is the tool
    that reports a broken DAG."""
    store_dir = Path(store_dir)
    try:
        dag = json.loads(
            (store_dir / "provenance.json").read_text())
    except (OSError, ValueError):
        return set()
    repo = store_dir.resolve().parent
    out = set()
    for node in dag.get("artifacts", []):
        art = node.get("artifact", {})
        for key in ("file", "embedded_source_in"):
            rel = art.get(key)
            if rel:
                out.add((repo / rel).resolve())
    return out


def out_refusal(out, store_dir=STORE_DIR, allow_files=()):
    """None if `out` is a safe record target, else the reason.
    BL-29 F-1 (HIGH): --out was the one path argument the F1
    guard family never covered — `--out <store>/memories/
    mem_0.omni` overwrote the original memory with the run
    record. The resolved target must not be the live store or
    anything inside it (a memory file, or any other store path);
    resolution comes first, so a symlink or a ..-path that lands
    in the store is refused by where it lands, not by how it is
    spelled. Legitimate targets outside the store are untouched.

    `allow_files` names the SPECIFIC files inside the store
    the calling tool may rewrite — its own run record, by exact
    resolved path, nothing else (BL-31 M1). The previous form
    of this allowance took whole directories (records/), and
    Grok showed any tool could then overwrite ANY committed
    record through it — including a never-forget marking
    record, the very evidence the marker rests on. A directory
    is not a record home; a tool's own record file is.

    BL-30 N-1 (HIGH) + N-3 (MEDIUM): location is only half the
    check. A target OUTSIDE the store can still BE a store file
    — a hardlink planted under an outside name resolves to an
    innocent path while naming the memory's inode, and the
    record write rewrote a marked memory through it. So an
    existing target is also refused when its (device, inode)
    identity is the identity of any file in the live store
    under a different path: an alias is refused by what it is.
    A target that is a store file at its own path, named in
    allow_files (a tool re-writing its own record file), is
    not an alias and passes. Pure check: writes nothing."""
    if out is None:
        return None
    out = Path(out).resolve()
    store_dir = Path(store_dir).resolve()
    allowed = {Path(a).resolve() for a in allow_files}
    if out == store_dir or store_dir in out.parents:
        if out not in allowed:
            return "it is inside the live store; the record " \
                   "would overwrite store content"
    try:
        st = out.stat()
    except OSError:
        st = None
    if st is not None:
        aliases = store_identities(store_dir).get(
            (st.st_dev, st.st_ino), set())
        others = [p for p in aliases if p.resolve() != out]
        if others:
            return "it is the same file (hardlink) as store " \
                   f"content {others[0]}; the record would " \
                   "overwrite the store through the alias"
    # BL-34 F-5: the store-containment check above protects
    # only what lives under store/, but the provenance DAG
    # tracks artifacts outside it — programs/*.omni,
    # mode63/population.py, mind/graph.omni — and Red
    # overwrote programs/mlp7.omni through adjudicate's
    # --out, rc 0, because nothing refused a target merely
    # for being a tracked artifact. Scope decision (Nova,
    # under Caleb's delegation): DAG-tracked artifacts ARE
    # inside the protection model, wherever they live. A
    # resolved target that is a DAG-tracked file is refused
    # unless it is the caller's own allow-listed record.
    if out not in allowed and out in dag_tracked_paths(
            store_dir):
        return "it is an artifact tracked by the provenance " \
               "DAG; the record would overwrite tracked " \
               "content (BL-34 F-5)"
    return None


def guarded_write_records(writes, store_dir=STORE_DIR,
                          sanctioned_root=None):
    """Write a record writer's whole output set under the
    house discipline (race rung 4, BL-35 F-A1).

    `writes` is a list of (path, text) pairs the caller has
    computed in full BEFORE anything is written. A target is
    sanctioned iff its resolved path lives under
    `sanctioned_root` (default: the store's records/ tree) —
    the exact-path allowance out_refusal and anchor_out_dir
    understand. Every target is refusal-checked first; then
    every parent directory is anchored; only then is the
    first byte written, each file fresh relative to its
    anchored parent descriptor (fresh_write_text). A planted
    entry at a sanctioned name is unlinked by the fresh
    write, never followed; a target that resolves anywhere
    else — a memory, a DAG-tracked artifact, the store root —
    is refused.

    Returns None when every write landed, else the refusal
    reason (a string). A refusal from the check or anchor
    phase means NOTHING has been written; a write-phase
    failure is also returned as a reason, and files earlier
    in the set may already have landed (a failed fresh write
    never touches another target).
    """
    if sanctioned_root is None:
        sanctioned_root = store_dir / "records"
    root = Path(sanctioned_root).resolve()
    allowed = tuple(
        p for p, _text in writes
        if p.resolve().is_relative_to(root))
    for p, _text in writes:
        refusal = out_refusal(p, store_dir=store_dir,
                              allow_files=allowed)
        if refusal is not None:
            return f"write target {p} refused: {refusal}"
    parents = []
    for p, _text in writes:
        if p.parent not in parents:
            parents.append(p.parent)
    for d in parents:
        d.mkdir(parents=True, exist_ok=True)
    fds = {}
    try:
        for p, _text in writes:
            if p.parent in fds:
                continue
            try:
                fds[p.parent] = anchor_out_dir(
                    p, store_dir=store_dir,
                    allow_files=allowed)
            except OSError as e:
                return f"write target directory {p.parent} " \
                       f"refused: its parent directory cannot " \
                       f"be anchored ({e})"
        for p, text in writes:
            try:
                fresh_write_text(p, text,
                                 dir_fd=fds[p.parent])
            except OSError as e:
                return f"write to {p} failed: {e}"
    finally:
        for fd in fds.values():
            os.close(fd)
    return None


# ---------------------------------------------------------------------------
# The gate run
# ---------------------------------------------------------------------------

def header_block(text):
    """The leading // comment block of a source file, verbatim."""
    lines = []
    for line in text.splitlines():
        if line.startswith("//") or line.strip() == "":
            lines.append(line)
        else:
            break
    return "\n".join(lines).rstrip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, required=True,
                    metavar="MEM", help="the two memories to anti-unify")
    ap.add_argument("--instance", nargs="*", default=[],
                    metavar="MEM", help="further memories checked as "
                                        "instances of the LGG")
    ap.add_argument("--abstraction-name", default="pack_mem")
    ap.add_argument("--work", default=None,
                    help="scratch dir for the candidate (default: "
                         "a temp dir under /tmp)")
    ap.add_argument("--out", default=None, help="record JSON path")
    args = ap.parse_args()

    # F8: refuse a non-identifier abstraction name before any
    # directory is created or any byte is written.
    if not valid_abstraction_name(args.abstraction_name):
        print(f"distill: --abstraction-name "
              f"{args.abstraction_name!r} is not a bare identifier; "
              f"refused before any write", file=sys.stderr)
        return 2

    # Memory ids become file stems in the candidate, bytecode and
    # regression directories; on the same bare-identifier grammar
    # as the abstraction name, a path-shaped id is refused before
    # any write, so every name-derived write below is confined by
    # construction (confined_file is the second wall).
    for mem in args.pair + args.instance:
        if not valid_abstraction_name(mem):
            print(f"distill: memory id {mem!r} is not a bare "
                  f"identifier; refused before any write",
                  file=sys.stderr)
            return 2

    # F1: refuse an unsafe --work before any directory is created
    # or any byte is written (see work_dir_refusal). The rmtree in
    # the regression step below only ever targets work/"store",
    # whose safety this guard establishes.
    work = Path(args.work) if args.work else \
        Path(f"/tmp/distill-run-{os.getpid()}")
    refusal = work_dir_refusal(work)
    if refusal is not None:
        print(f"distill: --work {str(work)!r} refused: {refusal}; "
              f"refused before any write", file=sys.stderr)
        return 2

    # BL-29 F-1: refuse an --out that lands inside the live store
    # before any directory is created or any byte is written
    # (see out_refusal).
    refusal = out_refusal(args.out)
    if refusal is not None:
        print(f"distill: --out {args.out!r} refused: {refusal}; "
              f"refused before any write", file=sys.stderr)
        return 2

    # BL-29 F-2: refuse a work directory whose write-through
    # subdirectories escape it through a symlink, before any
    # write (see work_write_refusal).
    refusal = work_write_refusal(work)
    if refusal is not None:
        print(f"distill: --work {str(work)!r} refused: {refusal}; "
              f"refused before any write", file=sys.stderr)
        return 2

    # BL-31 H2: anchor the --out parent directory NOW, while
    # its resolution is the one out_refusal just validated.
    # finish() writes the record relative to this descriptor:
    # if a parent component is swapped for a symlink into the
    # store mid-run, the write still lands in the directory
    # that was checked — the pre-H2 code resolved the path at
    # write time, and prepare_fresh_target unlinked the LIVE
    # store file the swapped path landed on (the unlink itself
    # was the destruction). A parent that cannot be opened as
    # a directory refuses the run here, before any write,
    # instead of crashing at finish time.
    # BL-33 H-A: the anchor itself is now checked — the flip
    # can also land BETWEEN the refusal and the anchor, so
    # anchor_out_dir fstats the descriptor and refuses if it
    # is a store directory (see anchor_out_dir).
    args._out_fd = None
    if args.out:
        try:
            args._out_fd = anchor_out_dir(args.out)
        except OSError as e:
            print(f"distill: --out {args.out!r} refused: its "
                  f"parent directory cannot be anchored ({e}); "
                  f"refused before any write", file=sys.stderr)
            return 2

    omnic = Omnic()
    work = work.resolve()
    cand_dir = work / "candidate"
    bc_dir = work / "bc"
    cand_dir.mkdir(parents=True, exist_ok=True)
    bc_dir.mkdir(parents=True, exist_ok=True)
    # BL-31 H3: anchor the candidate and bytecode directories
    # BEFORE the stamp makes the run observable, and write
    # relative to the descriptors from here on. Grok's shape —
    # mv candidate away, symlink it at store/memories — then
    # redirects nothing: the writes land in the real candidate
    # directory (under its new name), and the store is never
    # resolved into the write path again.
    try:
        cand_fd = anchor_scratch_dir(cand_dir)
        bc_fd = anchor_scratch_dir(bc_dir)
    except OSError as e:
        print(f"distill: the work directory anchor was "
              f"refused: {e}; refused before any write",
              file=sys.stderr)
        return 2
    stamp_work_dir(work)

    record = {"gate": "phase3-distill-admission",
              "encoding": "stored token stream, comments stripped; "
                          "1 token = 1 word; 1 word = 16 bits; "
                          "DL(nats) = tokens * 16 * ln 2",
              "delta_mdl_gate_nats": DELTA_MDL_GATE,
              "omnic": omnic.bin, "omni_dir": omnic.dir}

    # -- 1. Freeze the corpus -------------------------------------------
    mem_files = sorted(MEM_DIR.glob("mem_*.omni"))
    snapshot = []
    for f in mem_files:
        snapshot.append({"name": f.name, "sha256": sha256_file(f),
                         "tokens": len(tokenize(f.read_text()))})
    snap_material = "\n".join(f"{s['name']}:{s['sha256']}"
                              for s in snapshot)
    record["corpus_snapshot"] = {
        "files": snapshot,
        "snapshot_sha256": hashlib.sha256(
            snap_material.encode()).hexdigest()}

    def load(mem):
        f = MEM_DIR / f"{mem}.omni"
        if not f.exists():
            print(f"distill: no such memory file: {f}", file=sys.stderr)
            return None
        text = f.read_text()
        return {"id": mem, "file": f, "text": text,
                "prog": parse_program(text)}

    pair = [load(m) for m in args.pair]
    extras = [load(m) for m in args.instance]
    if any(x is None for x in pair + extras):
        return 2

    for m in pair + extras:
        fns = m["prog"]["fns"]
        if len(fns) != 1 or fns[0]["name"] != "main":
            print(f"distill: {m['id']} is not a single-main program; "
                  f"outside this driver's subset", file=sys.stderr)
            return 2
        m["fn"] = fns[0]

    # -- Never-forget guard (BL-27 F-2) --------------------------------
    # Caleb's founding constraint: a memory marked important is
    # exempt from replacement-by-abstraction, forever. The marker
    # lives on the memory's provenance node (store/importance.py).
    # The pair defines the abstraction, so an important pair member
    # refuses the run outright (verdict -1, the reason on record);
    # an important instance is excluded from the rewrite set and
    # the exclusion is recorded — it is never silently rewritten,
    # and its tokens stay on the untouched side of the MDL
    # accounting below. When nothing in the set is marked, the
    # record gains no key and the run is byte-identical to the
    # pre-guard gate.
    # The reads are the STRICT ones (BL-30 N-4): if the marker
    # state cannot be determined — a corrupt or missing DAG —
    # the run refuses (rc 2, the reason on record) rather than
    # treat every memory as unmarked. Fail closed.
    try:
        nf_pair = [m["id"] for m in pair
                   if importance.is_important_strict(STORE_DIR,
                                                     m["id"])]
        nf_excluded = [m["id"] for m in extras
                       if importance.is_important_strict(
                           STORE_DIR, m["id"])]
    except importance.ImportanceUndetermined as e:
        record["verdict"] = -1
        record["verdict_reason"] = \
            "ABORT: never-forget marker state undetermined — " \
            f"{e}; the run refuses rather than treat memories " \
            f"as unmarked (BL-30 N-4)"
        print(f"distill: {record['verdict_reason']}",
              file=sys.stderr)
        finish(record, args)
        return 2
    if nf_pair or nf_excluded:
        record["never_forget"] = {
            "important_in_pair": nf_pair,
            "excluded_instances": nf_excluded,
            "rule": "a memory marked important is exempt from "
                    "replacement-by-abstraction (Caleb, "
                    "2026-12-03: never forget)"}
    if nf_pair:
        record["verdict"] = -1
        record["verdict_reason"] = \
            "REJECT: never-forget — pair member(s) " + \
            ", ".join(nf_pair) + " are marked important and are " \
            "exempt from distill; the pair defines the " \
            "abstraction, so no run exists without them"
        finish(record, args)
        return 1
    if nf_excluded:
        extras = [m for m in extras
                  if m["id"] not in set(nf_excluded)]

    # -- 2. Anti-unify the pair; check the instances --------------------
    state = {"holes": {}}
    lgg = anti_unify(pair[0]["fn"]["body"], pair[1]["fn"]["body"], state)
    hole_subs = {}
    for (a, b), k in state["holes"].items():
        hole_subs[k] = (a, b)
    n_holes = len(state["holes"])
    hole_names = {k: (f"value{k}" if n_holes > 1 else "value")
                  for k in range(n_holes)}

    instances = []
    ok = True
    for m in pair + extras:
        env = {}
        if not match_lgg(lgg, m["fn"]["body"], env):
            ok = False
        instances.append({"id": m["id"], "instance": ok,
                            "substitution": {hole_names[k]:
                                             emit_subst(v, None)
                                             for k, v in env.items()}})
        if not ok:
            break
    record["anti_unification"] = {
        "pair": args.pair,
        "lgg_body": emit(lgg, hole_names),
        "holes": n_holes,
        "instances": instances}
    if not ok:
        record["verdict"] = -1
        record["verdict_reason"] = "an instance does not match the LGG"
        finish(record, args)
        return 1

    # Free identifiers of the LGG (e.g. ctx) become trailing params.
    fv = sorted(free_vars(lgg, set()))
    abs_params = [(hole_names[k], "i64") for k in range(n_holes)] + \
                 [(v, "i64") for v in fv]
    abs_name = args.abstraction_name

    def call_for(m):
        env = {}
        match_lgg(lgg, m["fn"]["body"], env)
        call_args = [emit_subst(env[k], None) for k in range(n_holes)] \
            + fv
        return f"{abs_name}({', '.join(call_args)})"

    # -- 3. Generate the candidate --------------------------------------
    attr_block = "\n".join(
        "#[" + name + ("(" + ", ".join(a) + ")" if a else "") + "]"
        for name, a in pair[0]["fn"]["attrs"])
    abs_src = (
        "// " + "=" * 78 + "\n"
        f"// {abs_name.upper()} — distilled abstraction (Phase 3 distill "
        "candidate,\n"
        "// 2026-12-03). Least general generalization of "
        + " + ".join(args.pair)
        + (" + ".join([""] + args.instance) if args.instance else "")
        + ",\n"
        "// produced by store/distill.py (Stitch anti-unification).\n"
        "// Admission is decided by the gate record, not by this file.\n"
        "// " + "=" * 78 + "\n\n"
        + attr_block + "\n"
        f"fn {abs_name}({', '.join(p + ': ' + t for p, t in abs_params)})"
        f" -> i64 {{\n"
        f"    return {emit(lgg, hole_names)};\n"
        "}\n")
    abs_file = confined_file(cand_dir, f"{abs_name}.omni")
    fresh_write_text(abs_file, abs_src, dir_fd=cand_fd)

    rewritten = []
    for m in pair + extras:
        note = ("// DISTILL CANDIDATE (Phase 3, 2026-12-03): body "
                f"rewritten to call {abs_name} —\n"
                f"// distilled-from {args.pair[0]} + {args.pair[1]}"
                + (f" + {' + '.join(args.instance)}"
                   if args.instance else "")
                + " via store/distill.py.\n")
        src = (header_block(m["text"]) + "\n" + note
               + f'include "{abs_name}.omni";\n\n'
               + attr_block + "\n"
               f"fn main(ctx: i64) -> i64 {{\n"
               f"    return {call_for(m)};\n"
               "}\n")
        f = confined_file(cand_dir, f"{m['id']}.omni")
        fresh_write_text(f, src, dir_fd=cand_fd)
        rewritten.append({"id": m["id"], "file": str(f), "source": src})
    record["candidate"] = {"abstraction": {"name": abs_name,
                                           "file": str(abs_file),
                                           "source": abs_src},
                           "rewritten": rewritten}

    # -- 4. Test 1: dMDL --------------------------------------------------
    rewrite_names = {f"{m['id']}.omni" for m in pair + extras}
    tokens_before = sum(s["tokens"] for s in snapshot)
    untouched = sum(s["tokens"] for s in snapshot
                    if s["name"] not in rewrite_names)
    tokens_after = untouched + len(tokenize(abs_src)) + \
        sum(len(tokenize(r["source"])) for r in rewritten)
    record["mdl_rewrite_set"] = sorted(rewrite_names)
    dl_before = tokens_before * NATS_PER_WORD
    dl_after = tokens_after * NATS_PER_WORD
    dmdl = dl_before - dl_after
    record["mdl"] = {"tokens_before": tokens_before,
                     "tokens_after": tokens_after,
                     "dl_before_nats": dl_before,
                     "dl_after_nats": dl_after,
                     "delta_mdl_nats": dmdl,
                     "test1_pass": dmdl > DELTA_MDL_GATE}

    # -- 5. Test 2: verifier soundness + behavior -------------------------
    # Baseline leg: the originals verify and produce their goldens.
    golden_packed = {}
    baseline = []
    for m in pair + extras:
        c = omnic.compile(m["file"],
                          confined_file(bc_dir,
                                        f"orig_{m['id']}.omni_bc"),
                          dir_fd=bc_fd)
        r = omnic.run(m["file"], 0)
        golden_packed[m["id"]] = r["value"]
        baseline.append({"id": m["id"], "compile": c, "run": r})
    record["baseline_originals"] = baseline

    checks = []
    abs_c = omnic.compile(abs_file,
                          confined_file(bc_dir, f"{abs_name}.omni_bc"),
                          dir_fd=bc_fd)
    checks.append({"program": abs_name, "kind": "abstraction",
                   "compile": abs_c, "run": None,
                   "pass": abs_c["exit"] == 0})
    for m, r in zip(pair + extras, rewritten):
        c = omnic.compile(r["file"],
                          confined_file(bc_dir,
                                        f"new_{m['id']}.omni_bc"),
                          dir_fd=bc_fd)
        run = omnic.run(r["file"], 0)
        checks.append({"program": m["id"], "kind": "rewritten",
                       "compile": c, "run": run,
                       "expected_packed": golden_packed[m["id"]],
                       "pass": c["exit"] == 0
                       and run["value"] == golden_packed[m["id"]]})
    record["soundness"] = {"checks": checks,
                           "all_pass": all(c["pass"] for c in checks)}
    record["mdl"]["bc_words_before"] = sum(
        b["compile"]["bc_words"] or 0 for b in baseline)
    record["mdl"]["bc_words_after"] = sum(
        c["compile"]["bc_words"] or 0 for c in checks)

    # Regression: golden_walk set through run_store.sh, candidate store.
    reg_dir = work / "store"
    if reg_dir.exists():
        shutil.rmtree(reg_dir)
    shutil.copytree(STORE_DIR, reg_dir,
                    ignore=shutil.ignore_patterns("__pycache__"))
    # The copies into the regression store's memories/ are
    # anchored on the directory copytree just created (BL-31
    # H3, same class as candidate/): a swap of that directory
    # after this point cannot redirect the writes into the
    # live store — they land relative to the descriptor.
    try:
        reg_mem_fd = anchor_scratch_dir(reg_dir / "memories")
    except OSError as e:
        print(f"distill: the regression store anchor was "
              f"refused: {e}; refused before the regression "
              f"writes", file=sys.stderr)
        return 2
    for r in rewritten:
        fresh_write_bytes(
            confined_file(reg_dir / "memories", f"{r['id']}.omni"),
            Path(r["file"]).read_bytes(), dir_fd=reg_mem_fd)
    fresh_write_bytes(
        confined_file(reg_dir / "memories", f"{abs_name}.omni"),
        abs_file.read_bytes(), dir_fd=reg_mem_fd)
    cases = [("0", "10", 99), ("1", "10", 99), ("0", "0", 42),
             ("0", "1", 99), ("2", "10", 0), ("3", "0", 7)]
    env = dict(os.environ, OMNIC=omnic.bin, OMNI_DIR=omnic.dir)
    reg = []
    for start, fuel, want in cases:
        r = subprocess.run(["bash", str(reg_dir / "run_store.sh"),
                            start, fuel],
                           capture_output=True, text=True, env=env)
        got = int(r.stdout.strip()) if r.stdout.strip().lstrip("-") \
            .isdigit() else None
        reg.append({"start": start, "fuel": fuel, "expected": want,
                    "got": got, "pass": got == want})
    record["regression_golden_walk"] = {
        "cases": reg, "all_pass": all(c["pass"] for c in reg)}

    # -- 6. Verdict --------------------------------------------------------
    test2 = record["soundness"]["all_pass"] and \
        record["regression_golden_walk"]["all_pass"]
    record["test2_pass"] = test2
    if record["mdl"]["test1_pass"] and test2:
        record["verdict"] = 1
        record["verdict_reason"] = "ADOPT: dMDL > 4 nats and 100% " \
                                   "verifier soundness, regression 0-diff"
    else:
        record["verdict"] = -1
        failed = []
        if not record["mdl"]["test1_pass"]:
            failed.append(f"Test 1 (dMDL {dmdl:.2f} nats <= 4)")
        if not test2:
            failed.append("Test 2 (soundness/regression)")
        record["verdict_reason"] = "REJECT: failed " + " and ".join(failed)
    finish(record, args)
    v = record["verdict"]
    print(f"distill: dMDL = {dmdl:.2f} nats "
          f"(tokens {tokens_before} -> {tokens_after}); "
          f"soundness {'PASS' if test2 else 'FAIL'}; "
          f"verdict {'+1 ADOPT' if v == 1 else '-1 REJECT'}")
    return 0 if v == 1 else 1


def finish(record, args):
    if args.out:
        # BL-30 N-1: the record write itself is a fresh create,
        # so a target planted at the --out NAME after the
        # out_refusal check is unlinked, never written through.
        # BL-31 H2: the write is relative to the parent
        # directory descriptor main anchored before the run
        # (args._out_fd), so a mid-run swap of a parent
        # component cannot redirect either the unlink or the
        # create into the store — the earlier comment here
        # claimed the unlink made any late plant safe, and
        # Grok proved the unlink itself was the destructive
        # step when the parent had been swapped. Without an
        # anchor (a caller that never took one), the write is
        # the path-based fresh create.
        fresh_write_text(Path(args.out),
                         json.dumps(record, indent=1),
                         dir_fd=getattr(args, "_out_fd", None))
        print(f"distill: record written to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
