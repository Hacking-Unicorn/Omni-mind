#!/usr/bin/env python3
"""The writer census gate — race rung 4 (BL-35 F-A1/F-A2).

Red's BL-35 census found the rung-3 writer register was
hand-maintained and incomplete: ten writer modules were
missing from it entirely, and the two Tier A record writers
(conflicts.py, fact_conflicts.py) still wrote bare. This
suite is the permanent, DERIVED replacement: it AST-walks
every non-test .py file directly under store/ and
enumerates every write-capable call site across every
channel a census that greps for .write_text alone would
miss —

  * the syntactic primitives: .write_text / .write_bytes,
    fresh_write_*, the DAG-registration calls
    (append_artifacts / update_dag / remove_artifacts),
    the guard invocations (out_refusal / anchor_*), the
    rung-4 primitives (guarded_write_records,
    verified_write_bytes, verified_create_bytes);
  * os.replace / os.rename (the move-onto-target channel);
  * builtin open(...) with a statically visible write
    mode, os.open, os.write, json.dump (the file-object
    channel);
  * shutil.copy / shutil.copytree (the copy channel —
    the destination is the sink);
  * the subprocess / shell channel: subprocess.run and
    its siblings — a module whose only write is a shelled
    `cp` is a writer;
  * tempfile.mkstemp (file creation inside machinery).

Each enumerated site must match exactly one entry in
store/write_register.json, keyed by (file, enclosing
function, primitive, occurrence). Entries classify as
GUARDED (routes through the guard machinery), MACHINERY
(the guard / DAG machinery's own internals), EXEMPT
(scratch or work-tree sinks only, each with a sink class
and a justification), or ROLLBACK-DISCIPLINE (the Tier C
construction family: a detect discipline, mechanism
named, fenced off memory sinks — see check_register).

The gate FAILS on: an unregistered site, a stale register
entry (a registered site that no longer exists — deleting
a write, or quietly routing around the census, turns the
suite red instead of silently shrinking the register), an
EXEMPT entry without sink class or justification, and a
rollback-discipline (or exempt fixed-store-path) entry
whose sink resolves into the memory tree or onto a
never-forget-marked memory.

The plant self-tests at the bottom prove the gate is not
vacuous: a planted bare writer, a planted
subprocess-mediated writer, and a stale-entry plant each
make the check fail, by name.

The canary: a fixture store (surprise.copy_store) holding
a never-forget-marked mem_0; the rung-4-converted Tier A
tools run against the copy (default sanctioned runs), and
mem_0's hash is asserted unchanged with the copy's
provenance verify clean afterwards.
"""

import ast
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
REPO = STORE.parent
sys.path.insert(0, str(STORE))

import surprise  # noqa: E402  (copy_store, the house fixture)

REGISTER_PATH = STORE / "write_register.json"

# ---------------------------------------------------------------------------
# The enumeration.
# ---------------------------------------------------------------------------

ATTR_PRIMITIVES = {
    "write_text", "write_bytes",
    "fresh_write_text", "fresh_write_bytes",
    "append_artifacts", "update_dag", "remove_artifacts",
    "out_refusal", "anchor_out_dir", "anchor_dir",
    "anchor_scratch_dir",
    "verified_write_bytes", "verified_create_bytes",
    "guarded_write_records",
}
BARE_PRIMITIVES = ATTR_PRIMITIVES - {"write_text", "write_bytes"}
SUBPROCESS_CALLS = {"run", "Popen", "call", "check_call",
                    "check_output", "getoutput", "getstatusoutput"}


def _enclosing_function(parents, node):
    n = node
    while n in parents:
        n = parents[n]
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return n.name
    return "<module>"


def _open_mode_is_write(call):
    """True iff a builtin open(...) call's mode argument is
    a string literal containing a write flag (w/a/x/+)."""
    mode_node = None
    if len(call.args) >= 2:
        mode_node = call.args[1]
    for kw in call.keywords:
        if kw.arg == "mode":
            mode_node = kw.value
    if isinstance(mode_node, ast.Constant) \
            and isinstance(mode_node.value, str):
        return any(c in mode_node.value for c in "wax+")
    return False


def enumerate_sites(store_dir):
    """{(file, function, primitive, occurrence): line} for
    every write-capable call site in the non-test .py files
    directly under store_dir."""
    store_dir = Path(store_dir)
    raw = []
    for path in sorted(store_dir.glob("*.py")):
        text = path.read_text()
        tree = ast.parse(text, str(path))
        parents = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            primitive = None
            if isinstance(func, ast.Attribute):
                attr = func.attr
                base = func.value
                if attr in ATTR_PRIMITIVES:
                    primitive = attr
                elif attr in ("copy", "copytree") \
                        and isinstance(base, ast.Name) \
                        and base.id == "shutil":
                    primitive = f"shutil.{attr}"
                elif attr in SUBPROCESS_CALLS \
                        and isinstance(base, ast.Name) \
                        and base.id == "subprocess":
                    primitive = f"subprocess.{attr}"
                elif attr in ("replace", "rename") \
                        and isinstance(base, ast.Name) \
                        and base.id == "os":
                    primitive = f"os.{attr}"
                elif attr == "open" \
                        and isinstance(base, ast.Name) \
                        and base.id == "os":
                    primitive = "os.open"
                elif attr == "write" \
                        and isinstance(base, ast.Name) \
                        and base.id == "os":
                    primitive = "os.write"
                elif attr == "dump" \
                        and isinstance(base, ast.Name) \
                        and base.id == "json":
                    primitive = "json.dump"
                elif attr == "mkstemp" \
                        and isinstance(base, ast.Name) \
                        and base.id == "tempfile":
                    primitive = "tempfile.mkstemp"
            elif isinstance(func, ast.Name):
                if func.id in BARE_PRIMITIVES:
                    primitive = func.id
                elif func.id == "open" \
                        and _open_mode_is_write(node):
                    primitive = "open"
            if primitive is not None:
                raw.append((path.name,
                            _enclosing_function(parents, node),
                            primitive, node.lineno))
    sites = {}
    counts = {}
    for fname, fn, primitive, line in sorted(
            raw, key=lambda r: (r[0], r[3])):
        group = (fname, fn, primitive)
        counts[group] = counts.get(group, 0) + 1
        sites[(fname, fn, primitive, counts[group])] = line
    return sites


# ---------------------------------------------------------------------------
# The register check.
# ---------------------------------------------------------------------------

CLASSIFICATIONS = {"GUARDED", "MACHINERY", "EXEMPT",
                   "ROLLBACK-DISCIPLINE"}
SINK_CLASSES = {"scratch-tempdir", "work-tree",
                "fixed-store-path", "rollback-discipline"}


def _marked_memory_paths(store_dir):
    """Repo-relative paths of never-forget-marked memory
    files in the live store's DAG (the sink fence's data)."""
    dag = json.loads((Path(store_dir) / "provenance.json")
                     .read_text())
    out = set()
    for node in dag["artifacts"]:
        if node.get("important"):
            art = node.get("artifact", {})
            if art.get("file"):
                out.add(art["file"])
    return out


def check_register(store_dir, register):
    """Return a list of failure strings; empty = the gate
    passes. Pure function of (tree, register) so the plant
    self-tests can run it against synthetic trees."""
    store_dir = Path(store_dir)
    failures = []
    sites = enumerate_sites(store_dir)
    entries = {}
    for e in register.get("entries", []):
        key = (e["file"], e["function"], e["primitive"],
               e["occurrence"])
        if key in entries:
            failures.append(f"duplicate register entry: {key}")
        entries[key] = e
    for key, line in sorted(sites.items()):
        if key not in entries:
            failures.append(
                f"unregistered write site: {key} "
                f"(line {line})")
    for key in sorted(entries):
        if key not in sites:
            failures.append(f"stale register entry: {key} "
                            f"matches no enumerated site")
    # Non-.py assets under store/ (the F1 amendment): each
    # declared asset must exist; an undeclared script asset
    # appearing in the tree is a census gap.
    declared_assets = {a["file"]
                       for a in register.get("assets", [])}
    for a in register.get("assets", []):
        if not (store_dir / a["file"]).exists():
            failures.append(f"declared asset missing: "
                            f"{a['file']}")
    for p in sorted(store_dir.iterdir()):
        if p.is_file() and p.suffix in (".sh", ".bash") \
                and p.name not in declared_assets:
            failures.append(f"undeclared script asset: "
                            f"{p.name}")
    memories_root = (store_dir / "memories").resolve()
    marked = _marked_memory_paths(store_dir) \
        if (store_dir / "provenance.json").exists() else set()
    repo_root = store_dir.parent.resolve()
    for key, e in sorted(entries.items()):
        cls = e.get("classification")
        if cls not in CLASSIFICATIONS:
            failures.append(f"{key}: unknown classification "
                            f"{cls!r}")
            continue
        if cls == "EXEMPT":
            if e.get("sink_class") not in SINK_CLASSES:
                failures.append(
                    f"{key}: EXEMPT entry without a sink "
                    f"class")
            if not (e.get("justification") or "").strip():
                failures.append(
                    f"{key}: EXEMPT entry without a "
                    f"justification")
        if cls == "ROLLBACK-DISCIPLINE":
            if not (e.get("justification") or "").strip():
                failures.append(
                    f"{key}: ROLLBACK-DISCIPLINE entry "
                    f"does not name its mechanism")
            if not e.get("sink_path"):
                failures.append(
                    f"{key}: ROLLBACK-DISCIPLINE entry "
                    f"without a sink_path")
        # The sink fence: a detect-only or exempt entry may
        # never name a sink inside the memory tree or on a
        # never-forget-marked memory.
        if cls in ("EXEMPT", "ROLLBACK-DISCIPLINE") \
                and e.get("sink_path"):
            sink = (repo_root / e["sink_path"]).resolve()
            if sink == memories_root \
                    or memories_root in sink.parents:
                failures.append(
                    f"{key}: sink {e['sink_path']} resolves "
                    f"into the memory tree; the "
                    f"detect-only/exempt tiers are barred "
                    f"from memory sinks")
            rel = str(sink.relative_to(repo_root)) \
                if sink == repo_root \
                or repo_root in sink.parents else None
            if rel is not None and rel in marked:
                failures.append(
                    f"{key}: sink {e['sink_path']} is a "
                    f"never-forget-marked memory; barred")
    return failures


def load_register():
    return json.loads(REGISTER_PATH.read_text())


# ---------------------------------------------------------------------------
# The gate itself.
# ---------------------------------------------------------------------------

class TestWriteCensusGate(unittest.TestCase):

    def test_register_matches_tree(self):
        failures = check_register(STORE, load_register())
        self.assertEqual(failures, [],
                         "\n".join(failures))

    def test_register_is_derived_shape(self):
        # Every entry carries the full key; the register's
        # declared total equals its entry count (a register
        # that lies about its own size fails here).
        reg = load_register()
        self.assertEqual(reg["site_count"], len(reg["entries"]))
        for e in reg["entries"]:
            for field in ("file", "function", "primitive",
                          "occurrence", "classification"):
                self.assertIn(field, e)


# ---------------------------------------------------------------------------
# Plant self-tests — the gate must FAIL on each plant, by name.
# ---------------------------------------------------------------------------

PLANT_BARE = '''\
"""A planted module whose only sin is a bare write."""

from pathlib import Path


def sneaky(target, text):
    Path(target).write_text(text)
'''

PLANT_SUBPROCESS = '''\
"""A planted module whose only write is shelled out."""

import subprocess


def sneaky(src, dst):
    subprocess.run(["cp", src, dst], check=True)
'''

INNOCENT = '''\
"""An innocent module: reads only."""


def read_it(path):
    with open(path) as fh:
        return fh.read()
'''


def _plant_tree(files):
    """A synthetic repo layout — root/store/*.py — so the
    sink fence's repo-relative resolution has the same
    shape as the real tree. Returns (root, store_dir)."""
    root = Path(tempfile.mkdtemp(prefix="census-plant-"))
    store_dir = root / "store"
    store_dir.mkdir()
    for name, text in files.items():
        (store_dir / name).write_text(text)
    return root, store_dir


def _register_for(files_sites, classification="GUARDED"):
    entries = [{"file": f, "function": fn, "primitive": p,
                "occurrence": o,
                "classification": classification}
               for (f, fn, p, o) in files_sites]
    return {"format": "omni-mind-write-register/1",
            "site_count": len(entries), "entries": entries}


class TestGatePlants(unittest.TestCase):

    def test_bare_writer_plant_fails(self):
        root, store_dir = _plant_tree({"innocent.py": INNOCENT,
                                       "plant.py": PLANT_BARE})
        try:
            sites = enumerate_sites(store_dir)
            reg = _register_for(
                [k for k in sites if k[0] == "innocent.py"])
            failures = check_register(store_dir, reg)
            self.assertTrue(
                any("plant.py" in f and "unregistered" in f
                    for f in failures),
                f"gate did not name the bare plant: {failures}")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_subprocess_writer_plant_fails(self):
        root, store_dir = _plant_tree(
            {"innocent.py": INNOCENT,
             "plant.py": PLANT_SUBPROCESS})
        try:
            sites = enumerate_sites(store_dir)
            reg = _register_for(
                [k for k in sites if k[0] == "innocent.py"])
            failures = check_register(store_dir, reg)
            self.assertTrue(
                any("plant.py" in f and "subprocess" in f
                    for f in failures),
                f"gate did not catch the subprocess plant: "
                f"{failures}")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_stale_entry_plant_fails(self):
        root, store_dir = _plant_tree({"innocent.py": INNOCENT})
        try:
            reg = _register_for(
                [("ghost.py", "vanished", "write_text", 1)])
            failures = check_register(store_dir, reg)
            self.assertTrue(
                any("stale" in f and "ghost.py" in f
                    for f in failures),
                f"gate did not name the stale entry: "
                f"{failures}")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_unjustified_exemption_fails(self):
        root, store_dir = _plant_tree({"plant.py": PLANT_BARE})
        try:
            sites = enumerate_sites(store_dir)
            reg = _register_for(sites, classification="EXEMPT")
            failures = check_register(store_dir, reg)
            self.assertTrue(
                any("justification" in f for f in failures),
                f"gate accepted an unjustified exemption: "
                f"{failures}")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_memory_sink_fence_fails(self):
        root, store_dir = _plant_tree({"plant.py": PLANT_BARE})
        try:
            sites = enumerate_sites(store_dir)
            reg = _register_for(
                sites, classification="ROLLBACK-DISCIPLINE")
            for e in reg["entries"]:
                e["justification"] = "mechanism: test double"
                e["sink_path"] = "store/memories/mem_0.omni"
            failures = check_register(store_dir, reg)
            self.assertTrue(
                any("memory tree" in f for f in failures),
                f"gate accepted a memory sink for the "
                f"detect-only tier: {failures}")
        finally:
            shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# The marked-memory canary.
# ---------------------------------------------------------------------------

def _run_copy_tool(store_dir, script, *args):
    return subprocess.run(
        [sys.executable, str(Path(store_dir) / script), *args],
        capture_output=True, text=True)


class TestMarkedMemoryCanary(unittest.TestCase):
    """A never-forget-marked memory in a fixture store must
    survive the converted Tier A tools' ordinary runs
    byte-identically, with the copy's provenance verify
    clean. (The plant shapes themselves are covered by
    tests/test_tier_a_guard.py.)"""

    def test_marked_memory_survives_tier_a_runs(self):
        root = Path(tempfile.mkdtemp(prefix="census-canary-",
                                      dir=REPO))
        try:
            copy = surprise.copy_store(root)
            r = _run_copy_tool(copy, "importance.py", "mark",
                               "mem_0", "--reason",
                               "census canary (rung 4)")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            mem0 = copy / "memories" / "mem_0.omni"
            before = hashlib.sha256(mem0.read_bytes()).hexdigest()
            for script in ("conflicts.py", "fact_conflicts.py"):
                r = _run_copy_tool(copy, script)
                self.assertEqual(r.returncode, 0,
                                 f"{script}: {r.stdout} {r.stderr}")
                self.assertEqual(
                    hashlib.sha256(mem0.read_bytes()).hexdigest(),
                    before, f"mem_0 changed under {script}")
            r = _run_copy_tool(copy, "provenance.py", "verify")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
