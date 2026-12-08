#!/usr/bin/env python3
"""Continuous affect/signal layer for the Omni-Mind store.

Mind judges in trits (balanced ternary: -1 / 0 / +1, 0 = unknown).
Until now every trit was computed directly from discrete evidence.
This module adds the layer underneath: continuous signals that move
on two timescales and are PROJECTED into trit judgments at decision
points, with the continuous trace kept as each judgment's provenance
(the mapping recommended in the Female Framework review, 2026-12-03,
section 5 points 1-2).

Design (abstracted to Mind's domain from the framework's
multi-timescale affect state; NOT the framework's parameters):

  - Each signal carries a FAST variable x and a SLOW baseline b.
  - One discrete step, per signal, in fixed order:
      1. events: impulses from this step's inputs are added to x
         (clamped to the signal's range);
      2. decay: x relaxes toward b, x <- b + (x - b) * decay;
      3. drift: b moves toward the experienced fast value,
         b <- b + eta * (x - b), where eta is ASYMMETRIC: drift in
         the signal's adverse direction uses eta_neg, the other way
         eta_pos, with eta_neg = NEGATIVITY_ASYMMETRY_RATIO * eta_pos
         (the ratio is a named parameter in affect-parameters.json,
         derived from Caleb's framework design, unvalidated as
         biology).
  - Projection: d = x - b. trit is +1 when d > outer_threshold,
    -1 when d < -outer_threshold, else 0. The dead-zone
    (|d| <= dead_zone) is the guaranteed-unknown band around the
    baseline; the annulus between dead-zone and outer threshold is
    recorded as zone "subthreshold" and also projects to 0.
    Projection is monotonic non-decreasing in x.
  - Every projection is a first-class record carrying its full
    continuous trace (value, baseline, delta, thresholds, zone).
    A run record (format omni-mind-affect-run/1) holds the whole
    trace; projections are individually addressable inside it
    (projections.<pid>.canonical) so each can be registered as its
    own node in the provenance DAG.

Integration shipped here: an adapter translating a fact_conflicts.py
check record (omni-mind-fact-conflict-check/1) into affect events —
contested slots and index misattributions drive surprise up and the
trust climate down; agreed slots and verified attributions repair
the climate slightly. Adapter weights live in the parameters file.

Deterministic: fixed event order, fixed arithmetic order, no clocks
or randomness inside the engine (the run date is supplied by the
caller). Stdlib only, following the repo's host-side pattern.

Usage:
  python3 affect.py run --scenario FILE --out FILE [--register]
  python3 affect.py adapter-events --record FILE
"""

import argparse
import json
import sys
from pathlib import Path

STORE_DIR = Path(__file__).resolve().parent
REPO = STORE_DIR.parent
PARAMS_FILE = STORE_DIR / "affect-parameters.json"
DAG_FILE = STORE_DIR / "provenance.json"
RECORDS_DIR = STORE_DIR / "records"

sys.path.insert(0, str(STORE_DIR))
import distill  # noqa: E402
import provenance  # noqa: E402  (the DAG lock; BL-34 F-3)


def canonical(obj):
    """Canonical JSON bytes for a trace object (deterministic)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def load_parameters(path=PARAMS_FILE):
    return json.loads(Path(path).read_text())


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class AffectLayer:
    """The continuous signal layer. State: per signal, x and b."""

    def __init__(self, params):
        self.params = params
        ratio = params["negativity_asymmetry"]["ratio"]
        self.signals = {}
        for name, cfg in params["signals"].items():
            self.signals[name] = {
                "cfg": cfg,
                "x": cfg["initial_value"],
                "b": cfg["initial_baseline"],
                "eta_pos": cfg["eta_pos"],
                "eta_neg": ratio * cfg["eta_pos"],
            }

    def step(self, events=()):
        """Advance one step. events: iterable of
        {"signal": name, "impulse": float}. Returns the list of
        impulses actually applied (after clamping), per signal."""
        applied = {}
        # 1. events
        for ev in events:
            s = self.signals[ev["signal"]]
            lo, hi = s["cfg"]["range"]
            new = _clamp(s["x"] + ev["impulse"], lo, hi)
            applied[ev["signal"]] = applied.get(ev["signal"], 0.0) \
                + (new - s["x"])
            s["x"] = new
        # 2. decay toward baseline, 3. asymmetric baseline drift
        for s in self.signals.values():
            cfg = s["cfg"]
            lo, hi = cfg["range"]
            s["x"] = _clamp(s["b"] + (s["x"] - s["b"]) * cfg["decay"],
                            lo, hi)
            g = s["x"] - s["b"]
            adverse = (g > 0 and cfg["adverse_direction"] == "up") or \
                      (g < 0 and cfg["adverse_direction"] == "down")
            eta = s["eta_neg"] if adverse else s["eta_pos"]
            s["b"] = _clamp(s["b"] + eta * g, lo, hi)
        return applied

    def project(self, name):
        """Project one signal's current state into a trit judgment,
        with the full continuous trace."""
        s = self.signals[name]
        cfg = s["cfg"]
        d = s["x"] - s["b"]
        dead, outer = cfg["dead_zone"], cfg["outer_threshold"]
        if d > outer:
            trit, zone = 1, "beyond"
        elif d < -outer:
            trit, zone = -1, "beyond"
        elif abs(d) <= dead:
            trit, zone = 0, "dead"
        else:
            trit, zone = 0, "subthreshold"
        return {"signal": name, "value": s["x"], "baseline": s["b"],
                "delta": d, "dead_zone": dead, "outer_threshold": outer,
                "zone": zone, "trit": trit}

    def snapshot(self):
        return {name: {"x": s["x"], "b": s["b"]}
                for name, s in sorted(self.signals.items())}


def events_from_fact_conflict_record(record, params):
    """Adapter (wired integration): translate a fact_conflicts.py
    check record into affect events, one per judged item, in the
    record's own order. Returns a list of event dicts carrying
    'signal', 'impulse', 'kind', and 'detail'."""
    w = params["fact_conflict_adapter"]
    events = []

    def emit(weights, kind, detail):
        for signal in sorted(weights):
            events.append({"signal": signal, "impulse": weights[signal],
                           "kind": kind, "detail": detail})

    for slot in record["slots"]:
        detail = f"slot ({slot['subject']}, {slot['attribute']})"
        if slot["state"] == "contested":
            kinds = {c["kind"] for c in slot["claims"]}
            key = ("claim_vs_measurement" if "measurement" in kinds
                   else "contested_slot")
            emit(w[key], key, detail)
        elif slot["state"] == "agreed":
            emit(w["agreed_slot"], "agreed_slot", detail)
    for att in record["attributions"]:
        detail = (f"attribution {att['claim']} on "
                  f"({att['slot']['subject']}, {att['slot']['attribute']})")
        if att["state"] == "misattribution":
            emit(w["index_misattribution"], "index_misattribution",
                 detail)
        elif att["state"] == "verified":
            emit(w["verified_attribution"], "verified_attribution",
                 detail)
    return events


def resolve_adapter_steps(scenario, params):
    """In place: replace any step's "adapter_record" (a repo-relative
    path to a fact-conflict check record) with the translated
    "adapter_events". Returns the scenario."""
    for sdef in scenario["steps"]:
        src = sdef.pop("adapter_record", None)
        if src:
            rec = json.loads((REPO / src).read_text())
            sdef["adapter_events"] = \
                events_from_fact_conflict_record(rec, params)
            sdef["adapter_source"] = src
    return scenario


def run_scenario(scenario, params):
    """Run a scenario dict against a fresh layer. A scenario step is
    {"events": [...], "project": [signal, ...]}; a step may instead
    carry {"adapter_events": [...]} (pre-translated events, e.g.
    from the fact-conflict adapter). Returns (record, trace_text):
    the run record dict and its canonical trace serialization."""
    layer = AffectLayer(params)
    steps = []
    projections = {}
    seq = 0
    for i, sdef in enumerate(scenario["steps"]):
        events = list(sdef.get("events", [])) \
            + list(sdef.get("adapter_events", []))
        applied = layer.step(events)
        proj_here = []
        for name in sdef.get("project", []):
            seq += 1
            pid = f"p{seq:04d}"
            p = layer.project(name)
            p["id"] = pid
            p["step"] = i
            body = {k: p[k] for k in sorted(p)}
            p["canonical"] = canonical(body)
            projections[pid] = p
            proj_here.append(pid)
        steps.append({"step": i, "events": events,
                      "applied": applied,
                      "state": layer.snapshot(),
                      "projections": proj_here})
    record = {"format": "omni-mind-affect-run/1",
              "scenario": scenario.get("name", "unnamed"),
              "parameters": params["id"],
              "steps": steps,
              "projections": projections}
    trace = {"steps": steps, "projections": projections}
    return record, canonical(trace)


def build_nodes(record, record_artifact, run_id, extra_parents=()):
    """Provenance nodes for a run: the parameters node (if absent
    from the DAG it is the caller's job to include it — see
    register_run), the run-record node, and one node per projection
    pointing at its canonical string inside the record."""
    nodes = [{
        "id": run_id, "kind": "affect-run-record",
        "artifact": record_artifact,
        "parents": ["affect-parameters-v1", *extra_parents],
        "produced_by": {"date": record["date"], "run": run_id,
                        "tool": "store/affect.py"},
        "note": f"{len(record['projections'])} projection(s); "
                f"scenario {record['scenario']!r}",
    }]
    for pid, p in sorted(record["projections"].items()):
        if "file" in record_artifact:
            art = {"embedded_source_in": record_artifact["file"],
                   "field": f"projections.{pid}.canonical"}
        else:
            art = record_artifact
        nodes.append({
            "id": f"{run_id}-{pid}", "kind": "affect-projection",
            "artifact": art, "parents": [run_id],
            "produced_by": {"date": record["date"], "run": run_id,
                            "tool": "store/affect.py"},
            "note": f"projection of {p['signal']} at step "
                    f"{p['step']}: trit {p['trit']:+d} "
                    f"(zone {p['zone']})",
        })
    return nodes


def register_run(record, record_path, dag_path=DAG_FILE,
                 params_path=PARAMS_FILE, extra_parents=()):
    """Append this run's nodes (and the parameters node, if new) to
    the provenance DAG. Artifact paths are written repo-relative
    when the record lives under the repo, absolute otherwise.
    Returns the list of node ids added.

    The append is a LOCKED MERGE (BL-34 F-3): nodes are built
    locally, then provenance.append_artifacts merges them
    under dag_lock from a fresh read. The pre-rung-3 shape
    (read, mutate in memory, unconditional write_text) could
    silently erase a concurrent writer's append — including
    a never-forget marking."""
    import hashlib

    def rel(p):
        p = Path(p).resolve()
        try:
            return str(p.relative_to(REPO.resolve()))
        except ValueError:
            return str(p)

    nodes_out = []

    def add(node, artifact_bytes):
        node["sha256"] = hashlib.sha256(artifact_bytes).hexdigest()
        nodes_out.append(node)

    params_bytes = Path(params_path).read_bytes()
    add({"id": "affect-parameters-v1", "kind": "affect-parameters",
         "artifact": {"file": rel(params_path)}, "parents": [],
         "produced_by": {"date": record["date"],
                         "run": "affect-layer-increment",
                         "tool": "store/affect.py"},
         "note": "Signal definitions, dynamics rates, projection "
                 "thresholds, adapter weights. Design parameters "
                 "abstracted from Caleb's framework corpus; not "
                 "biological measurements."}, params_bytes)

    record_bytes = Path(record_path).read_bytes()
    run_id = record["run_id"]
    nodes = build_nodes(record, {"file": rel(record_path)}, run_id,
                        extra_parents)
    for node in nodes:
        if node["kind"] == "affect-run-record":
            add(node, record_bytes)
        else:
            pid = node["id"].rsplit("-", 1)[1]
            add(node, record["projections"][pid]["canonical"]
                .encode())
    return provenance.append_artifacts(Path(dag_path).parent,
                                       nodes_out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--scenario", required=True)
    rp.add_argument("--out", required=True)
    rp.add_argument("--date", default="2026-12-03")
    rp.add_argument("--register", action="store_true")
    ap2 = sub.add_parser("adapter-events")
    ap2.add_argument("--record", required=True)
    args = ap.parse_args(argv)

    params = load_parameters()
    if args.cmd == "adapter-events":
        record = json.loads(Path(args.record).read_text())
        events = events_from_fact_conflict_record(record, params)
        print(json.dumps(events, indent=1))
        return 0

    # BL-33 H-C: this tool's --out was never brought under
    # the write-guard — the BL-29 F-1 class: `--out <store>/
    # memories/mem_0.omni` overwrote the memory with the run
    # record, rc 0. The shared discipline now runs before
    # any write: distill.out_refusal (store containment +
    # inode identity; this tool's own run record allowed by
    # exact path — BL-31 M1), the parent anchored and
    # identity-checked (BL-33 H-A), and the record written
    # as a fresh inode relative to that descriptor (BL-31
    # H1). Boundary (write-guard judge F2): this guard
    # protects the designated --out target; an actor who can
    # already write inside the store itself is outside the
    # model.
    own_record = RECORDS_DIR / f"affect-run-{args.date}.json"
    refusal = distill.out_refusal(
        args.out, store_dir=STORE_DIR, allow_files=(own_record,))
    if refusal is not None:
        print(f"affect: --out {args.out!r} refused: "
              f"{refusal}; refused before any write",
              file=sys.stderr)
        return 2
    try:
        out_fd = distill.anchor_out_dir(
            args.out, store_dir=STORE_DIR,
            allow_files=(own_record,))
    except OSError as e:
        print(f"affect: --out {args.out!r} refused: its "
              f"parent directory cannot be anchored ({e}); "
              f"refused before any write", file=sys.stderr)
        return 2

    scenario = json.loads(Path(args.scenario).read_text())
    # A scenario step may name a fact-conflict record to adapt.
    resolve_adapter_steps(scenario, params)
    record, _trace = run_scenario(scenario, params)
    record["date"] = args.date
    slug = "".join(c if c.isalnum() else "-"
                   for c in scenario.get("name", "run")).strip("-")
    record["run_id"] = f"affect-run-{args.date}-{slug}"
    out = Path(args.out)
    distill.fresh_write_text(
        out, json.dumps(record, indent=1) + "\n", dir_fd=out_fd)
    print(f"affect run: {len(record['steps'])} step(s), "
          f"{len(record['projections'])} projection(s) "
          f"-> {out}")
    if args.register:
        extra = []
        if any("adapter_source" in s for s in scenario["steps"]):
            extra.append("eve-fact-conflict-check-2026-12-03")
        added = register_run(record, out, extra_parents=extra)
        print(f"provenance: added {len(added)} node(s): "
              + ", ".join(added))
    return 0


if __name__ == "__main__":
    sys.exit(main())
