"""Shared helpers for the prep module (paths, text normalisation, list detection, seeded RNG, IO).

Rules followed everywhere (AGENT_BRIEF A9): checks raise RuntimeError/ValueError with the actual values, never
`assert`; no bare except; nothing is dropped without being counted and written to a file.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

# code/prep/common.py -> parents[0]=prep, [1]=code, [2]=PROJECT
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Paths:
    """All paths of the prep module, relative to one project root."""

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root is not None else PROJECT_ROOT
        self.slake = self.root / "data" / "slake"
        self.slake_imgs = self.slake / "imgs" / "imgs"
        self.mask_legend = self.slake / "mask.txt"
        self.config = self.root / "code" / "config" / "study_config.json"
        self.derived = self.slake / "derived"
        self.bundle = self.derived / "bundle"
        self.results = self.root / "results" / "phase5" / "prep"
        self.res_pairing = self.results / "pairing"
        self.res_items = self.results / "items"
        self.runs = self.root / "results" / "phase5" / "runs"

    def split_json(self, split: str) -> Path:
        return self.slake / f"{split}.json"


SPLITS = ["train", "validation", "test"]


# ----------------------------------------------------------------------------------------------- text
def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


_TRAIL = ".?!。？！"


def norm_en(s: str) -> str:
    """Comparison form of an English string (never used for display)."""
    t = nfkc(str(s)).strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t.strip(_TRAIL + " ")


def norm_zh(s: str) -> str:
    """Comparison form of a Chinese string (never used for display). Spaces carry no meaning in Chinese."""
    t = nfkc(str(s)).strip().lower()
    t = re.sub(r"\s+", "", t)
    return t.strip(_TRAIL + " ")


def norm(lang: str, s: str) -> str:
    if lang == "en":
        return norm_en(s)
    if lang == "zh":
        return norm_zh(s)
    raise ValueError(f"unknown language {lang!r}")


def _sep_regex(lang: str, separators: dict) -> re.Pattern:
    """Build the list-separator regex of one language from the config entry {"chars": [...], "words": [...]}.

    English words are matched on word boundaries ("and" but not "hand"); Chinese has no word boundaries, so a
    Chinese "word" separator (和) is matched as a substring.
    """
    if lang not in separators:
        raise ValueError(f"no list separators for language {lang!r}; have {sorted(separators)}")
    entry = separators[lang]
    for key in ("chars", "words"):
        if key not in entry:
            raise ValueError(f"list_separators[{lang!r}] lacks {key!r}: {entry}")
    parts = [re.escape(c) for c in entry["chars"]]
    for w in entry["words"]:
        if lang == "en":
            parts.append(r"\b" + re.escape(w) + r"\b")
        else:
            parts.append(re.escape(w))
    if not parts:
        raise ValueError(f"empty separator set for {lang!r}")
    return re.compile("|".join(parts), flags=re.IGNORECASE)


def is_list(lang: str, gold: str, separators: dict) -> bool:
    """True if the gold string contains a list separator of its language (classified per language)."""
    return bool(_sep_regex(lang, separators).search(str(gold).strip()))


def list_elements(lang: str, gold: str, separators: dict) -> frozenset:
    """Order-insensitive element set of a (possibly list-valued) gold, in comparison form."""
    parts = _sep_regex(lang, separators).split(str(gold).strip())
    out = {norm(lang, p) for p in parts}
    out.discard("")
    return frozenset(out)


def title_en(span: str) -> str:
    """Display form of an English option span taken from a question: each word capitalised (lung -> Lung)."""
    words = re.sub(r"\s+", " ", span.strip()).split(" ")
    return " ".join(w[:1].upper() + w[1:] for w in words if w)


# ----------------------------------------------------------------------------------------------- rng
def item_rng(seed: int, item_id: str, purpose: str) -> random.Random:
    """A Random seeded from (seed, item_id, purpose): independent of processing order, reproducible anywhere."""
    if not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    h = hashlib.sha256(f"{seed}|{item_id}|{purpose}".encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


# ----------------------------------------------------------------------------------------------- io
def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.write("\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_csv(path: Path, df) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(paths: Paths) -> dict:
    if not paths.config.exists():
        raise RuntimeError(f"{paths.config} does not exist; run code/prep/write_config.py first")
    cfg = load_json(paths.config)
    return cfg


def req(cfg: dict, *keys):
    """Read a required config value; a missing pin raises instead of silently defaulting (A9)."""
    cur = cfg
    walked = []
    for k in keys:
        walked.append(k)
        if not isinstance(cur, dict) or k not in cur:
            raise RuntimeError(f"config value {'/'.join(map(str, walked))} is missing")
        cur = cur[k]
    return cur


def null_scan(df) -> dict:
    """Row count and per-column null counts (A9 self-check item 3)."""
    return {"rows": int(len(df)), "nulls": {c: int(v) for c, v in df.isna().sum().items()}}


# ----------------------------------------------------------------------------------------------- gate acceptance
# Gate-acceptance contract (user decision D12, 2026-11-10; study_config.json gate_acceptance). A failed gate keeps
# status 'failed' and its values; it is ACCEPTED only if exactly one decision of study_config.json user_decisions
# names it in values.accepts_failed_gate, that decision's status is exactly ACCEPTING_STATUS, and every value in its
# values.gate_values_at_decision equals the gate's value now (so an acceptance never carries over to a build with
# other counts). A build is NORMAL only if every failed gate is accepted; otherwise it is a development build.
GATE_PASSED = "passed"
GATE_FAILED = "failed"
ACCEPTING_STATUS = "confirmed by user decision"
# values that only build_items.py knows (after the items are built); absent from the pairing-stage entry
GATE_VALUES_KNOWN_AFTER_BUILD = ("count_buildable",)
ACCEPTANCE_KEYS = ("accepted_by", "acceptance", "acceptance_refused")


def gate_acceptance(gate: str, entry: dict, cfg: dict) -> tuple:
    """(decision id, '', decision) if the failed gate is accepted under the contract, else (None, reason, None)."""
    if entry.get("status") != GATE_FAILED:
        raise ValueError(f"gate {gate}: acceptance asked for a gate with status {entry.get('status')!r}")
    decs = cfg.get("user_decisions")
    if not isinstance(decs, list) or not all(isinstance(d, dict) for d in decs):
        raise ValueError(f"study_config.json user_decisions must be a list of objects, got {type(decs).__name__}")
    naming = [d for d in decs if isinstance(d.get("values"), dict) and d["values"].get("accepts_failed_gate") == gate]
    if not naming:
        return None, f"no decision in study_config.json user_decisions names {gate} in values.accepts_failed_gate", None
    if len(naming) > 1:
        return None, f"{len(naming)} decisions name {gate}: {[d.get('id') for d in naming]}", None
    d = naming[0]
    if d.get("status") != ACCEPTING_STATUS:
        return None, f"decision {d.get('id')} has status {d.get('status')!r}, not exactly {ACCEPTING_STATUS!r}", None
    at = d["values"].get("gate_values_at_decision")
    if not isinstance(at, dict) or "count" not in at or "threshold" not in at:
        return None, f"decision {d.get('id')} records no gate_values_at_decision with count and threshold: {at!r}", None
    diffs = []
    for k, v in at.items():
        if k not in entry:
            if k in GATE_VALUES_KNOWN_AFTER_BUILD:
                continue
            diffs.append((k, "absent", v))
        elif entry[k] != v:
            diffs.append((k, entry[k], v))
    if diffs:
        return None, (f"decision {d.get('id')} was made for other gate values (key, now, at decision): {diffs}"), None
    return d["id"], "", d


GATE_ENTRY_ORDER = ("count", "count_buildable", "count_buildable_at_decision", "count_strict_image_subset",
                    "threshold", "status", "accepted_by")


def ordered_gate_entry(e: dict) -> dict:
    """The same entry with the counts first (count, then the buildable count next to it), then threshold, status and
    accepted_by; the other keys follow in their order. Only the key order changes."""
    return {**{k: e[k] for k in GATE_ENTRY_ORDER if k in e}, **{k: v for k, v in e.items() if k not in GATE_ENTRY_ORDER}}


def evaluate_failed_gates(gates: dict, cfg: dict) -> tuple:
    """Apply the contract to every gate entry (in place): a failed gate gains accepted_by and acceptance, or
    acceptance_refused with the reason. Returns (failed, accepted {gate: id}, not_accepted {gate: reason})."""
    failed, accepted, not_accepted = [], {}, {}
    for g, e in gates.items():
        st = e.get("status")
        if not isinstance(st, str) or not st:
            raise ValueError(f"gate {g} has no status: {e}")
        for k in ACCEPTANCE_KEYS:
            e.pop(k, None)
        if st != GATE_FAILED:
            continue
        failed.append(g)
        did, why, d = gate_acceptance(g, e, cfg)
        if did is None:
            e["acceptance_refused"] = why
            not_accepted[g] = why
        else:
            e["accepted_by"] = did
            e["acceptance"] = {k: d[k] for k in ("id", "date", "status", "timing", "what")}
            accepted[g] = did
    return failed, accepted, not_accepted


def log(msg: str) -> None:
    print(msg, flush=True)
    sys.stdout.flush()
