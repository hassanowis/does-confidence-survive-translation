"""GPU-time estimate for an EXPLORATORY H3 extension run, from the real Phase 5 runs (read only).

Per model (main SLAKE run, results/phase5/runs/<model>/): rows, mean latency_s of a forward pass (all rows and the
38 masked items), per-worker model load seconds, weight download seconds, the passes-phase wall time and the whole
notebook time (kaggle_notebook_log.txt, last time stamp). The two pilots (76 passes each, same notebook, two T4s) give
the fixed cost of a tiny session. Writes results/h3x/timing_estimate.json.

Run:  code/.venv/Scripts/python.exe -I -B results/h3x/timing_h3x.py [N_NEW_ITEMS ...]
"""
from __future__ import annotations

import json
import re
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
RUNS = PROJECT / "results" / "phase5" / "runs"
OUT = PROJECT / "results" / "h3x"
MODELS = ["qwen3_vl_8b", "internvl3_8b", "llava_next_7b", "medgemma_4b", "llava_med_7b"]


def notebook_seconds(path: Path):
    if not path.is_file():
        return None
    last = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^\s*([0-9.]+)s\s", line)
        if m:
            last = float(m.group(1))
    return last


def run_facts(d: Path) -> dict:
    ev = [json.loads(x) for x in (d / "run_log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    start = next(e["time"] for e in ev if e.get("event") == "session_start")
    snap = next((e.get("seconds") for e in ev if e.get("event") == "snapshot_ready"), None)
    loads = [e["load_seconds"] for e in ev if e.get("event") == "model_loaded"]
    exits = [e["time"] for e in ev if e.get("event") == "worker_exited"]
    wstart = {e["worker"]: e["time"] for e in ev if e.get("event") == "worker_start"}
    wend = {e["worker"]: e["time"] for e in ev if e.get("event") == "worker_end"}
    wload = {e["worker"]: e["load_seconds"] for e in ev if e.get("event") == "model_loaded"}
    wrows = {e["worker"]: e["new_rows"] for e in ev if e.get("event") == "worker_end"}
    # wall seconds per pass of each worker after its model load (includes image loading, tokenising, writing)
    wall_pp = {w: (wend[w] - wstart[w] - wload[w]) / wrows[w] for w in wend if wrows.get(w)}
    p = pd.read_csv(d / "raw_predictions.csv", usecols=["kind", "dataset", "condition", "latency_s"])
    un = p[p["kind"] == "unanswerable"]
    return {"rows": int(len(p)), "mean_latency_s_all": float(p["latency_s"].mean()),
            "mean_latency_s_masked": float(un["latency_s"].mean()) if len(un) else None,
            "masked_rows": int(len(un)),
            "weights_download_s": snap, "model_load_s_per_worker": loads,
            "wall_s_per_pass_per_worker": {str(k): round(v, 3) for k, v in wall_pp.items()},
            "passes_phase_wall_h": (max(exits) - start) / 3600 if exits else None,
            "notebook_total_h": (notebook_seconds(d / "kaggle_notebook_log.txt") or float("nan")) / 3600}


def main(argv) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    scenarios = [int(x) for x in argv] or [0, 3, 5, 8, 23, 28, 34]
    facts = {m: run_facts(RUNS / m) for m in MODELS}
    pilots = {m: run_facts(RUNS / f"{m}_pilot") for m in ("qwen3_vl_8b", "medgemma_4b")}
    # fixed cost of a session = whole notebook minus the passes (two workers in parallel)
    fixed = {}
    for m, f in list(facts.items()) + [(k + "_pilot", v) for k, v in pilots.items()]:
        wpp = max(f["wall_s_per_pass_per_worker"].values())
        fixed[m] = f["notebook_total_h"] - (f["rows"] / 2) * wpp / 3600
    fixed_h = max(fixed.values())
    est = {}
    for n in scenarios:
        per = {}
        for m, f in facts.items():
            wpp = max(f["wall_s_per_pass_per_worker"].values())
            passes = 4 * n
            for label, k in (("masked_only", passes), ("masked_plus_twins_rerun", 2 * passes)):
                pass_h = (k / 2) * wpp / 3600                      # two T4 workers share the passes
                per.setdefault(m, {})[label] = {"passes": k, "passes_h_two_gpus": round(pass_h, 4),
                                                "session_h_with_fixed_cost": round(pass_h + fixed[m], 3)}
        tot = {lab: round(sum(per[m][lab]["session_h_with_fixed_cost"] for m in per), 3)
               for lab in ("masked_only", "masked_plus_twins_rerun")}
        est[str(n)] = {"per_model": per, "total_session_h_5_models": tot,
                       "total_T4_gpu_h_5_models (2 GPUs x session)": {k: round(2 * v, 3) for k, v in tot.items()},
                       "kaggle_sessions": 5}
    out = {"label": "EXPLORATORY H3 extension: compute estimate from the real Phase 5 runs",
           "models": facts, "pilots": pilots, "fixed_session_h_by_run": {k: round(v, 3) for k, v in fixed.items()},
           "fixed_session_h_max": round(fixed_h, 3), "estimate_by_new_items": est}
    (OUT / "timing_estimate.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for m, f in facts.items():
        print(f"{m:15s} rows {f['rows']}  latency all {f['mean_latency_s_all']:.3f}s masked "
              f"{f['mean_latency_s_masked']:.3f}s  wall/pass/worker {f['wall_s_per_pass_per_worker']}  download "
              f"{f['weights_download_s']}s load {f['model_load_s_per_worker']}s  passes phase "
              f"{f['passes_phase_wall_h']:.2f} h  notebook {f['notebook_total_h']:.2f} h  fixed {fixed[m]:.3f} h")
    for m, f in pilots.items():
        print(f"{m+'_pilot':15s} rows {f['rows']}  notebook {f['notebook_total_h']:.3f} h  fixed {fixed[m+'_pilot']:.3f} h")
    for n, e in est.items():
        print(f"N={n:>3} new masked items: sessions 5; total session h {e['total_session_h_5_models']}; "
              f"T4 GPU-h {e['total_T4_gpu_h_5_models (2 GPUs x session)']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
