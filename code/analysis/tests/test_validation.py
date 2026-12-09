"""Every check must fire on an input built to break it (FAILURE_MODES section 7, question 1)."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis.config import dev_config, load_study_config
from analysis.loading import load_items, load_runs, parse_bool_column
from analysis.synthetic import ModelSpec, write_dataset
from analysis.validate import _two_prop_p, check_rows, instrument_gates


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    d = tmp_path_factory.mktemp("small")
    info = write_dataset(d, specs=[ModelSpec("m1"), ModelSpec("m2")], n_images=40, n_answerable=400,
                         n_unanswerable=80, with_added=False)
    items = load_items(info["items"])
    raw, skips, _, _, _ = load_runs(info["runs"])
    settings = load_study_config(info["config"])
    rows = check_rows(raw, items)
    return {"info": info, "items": items, "raw": raw, "skips": skips, "settings": settings, "rows": rows}


def test_valid_data_passes(small):
    rep = instrument_gates(small["rows"], small["skips"], small["items"], small["settings"])
    assert set(rep["models"]) == {"m1", "m2"}


# ------------------------------------------------------------------------------------------- row checks
@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.assign(correct=1 - r["correct"]), "correct != "),
    (lambda r: r.assign(p_A=r["p_A"] + 0.01), "sum to 1"),
    (lambda r: r.assign(declined=0), "declined != "),
    (lambda r: pd.concat([r, r.iloc[:1]], ignore_index=True), "duplicated"),
    (lambda r: r.assign(gold_letter=np.where(r.index == 0, "D", r["gold_letter"])), "gold_letter"),
    (lambda r: r.assign(item_id=np.where(r.index == 0, "slake_xmlab99999_0", r["item_id"])), "absent from the item"),
    (lambda r: r.assign(n_tied=r["n_tied"] + 1), "n_tied"),
    (lambda r: r.assign(confidence=r["confidence"] - 0.01), "confidence != p of chosen"),
])
def test_row_checks_fire(small, mutate, match):
    bad = mutate(small["raw"].copy())
    with pytest.raises(RuntimeError, match=match):
        check_rows(bad, small["items"])


def test_chosen_not_argmax_fires(small):
    bad = small["raw"].copy()
    i = 0
    letters = np.array(list("ABCD"))
    praw = bad.loc[i, ["p_raw_A", "p_raw_B", "p_raw_C", "p_raw_D"]].to_numpy(float)
    lowest = letters[np.argmin(praw)]
    bad.loc[i, "chosen"] = lowest
    bad.loc[i, "confidence"] = bad.loc[i, f"p_{lowest}"]
    bad.loc[i, "correct"] = int(lowest == bad.loc[i, "gold_letter"])
    bad.loc[i, "declined"] = int(lowest == "D")
    with pytest.raises(RuntimeError, match="not a most probable letter"):
        check_rows(bad, small["items"])


def test_empty_raw_fires(small):
    with pytest.raises(RuntimeError, match="no raw prediction rows"):
        check_rows(small["raw"].iloc[:0], small["items"])


# ------------------------------------------------------------------------------------------- gates
def _zh_rows(rows, model="m1", cond="ZH_ZH"):
    return (rows["model_key"] == model) & (rows["condition"] == cond) & (rows["run_mode"] == "main")


def test_outside_mass_gate_fires(small):
    rows = small["rows"].copy()
    idx = np.flatnonzero(_zh_rows(rows))
    hit = idx[: int(0.12 * len(idx)) + 1]
    rows.loc[rows.index[hit], "outside_mass"] = 0.5
    with pytest.raises(RuntimeError, match="outside-mass ceiling"):
        instrument_gates(rows, small["skips"], small["items"], small["settings"])


def test_letter_mass_gate_fires(small):
    rows = small["rows"].copy()
    rows.loc[rows.index[np.flatnonzero(_zh_rows(rows))[0]], "letter_mass"] = 5e-4
    with pytest.raises(RuntimeError, match="letter mass"):
        instrument_gates(rows, small["skips"], small["items"], small["settings"])


def test_tie_gate_fires(small):
    rows = small["rows"].copy()
    idx = np.flatnonzero(_zh_rows(rows))
    rows.loc[rows.index[idx[: int(0.02 * len(idx)) + 1]], "n_tied"] = 2
    with pytest.raises(RuntimeError, match="tie share"):
        instrument_gates(rows, small["skips"], small["items"], small["settings"])


def test_missing_row_without_skip_fires(small):
    rows = small["rows"].drop(index=small["rows"].index[np.flatnonzero(_zh_rows(small["rows"]))[0]])
    with pytest.raises(RuntimeError, match="neither predicted nor in skips"):
        instrument_gates(rows, small["skips"], small["items"], small["settings"])


def test_skip_share_gate_fires(small):
    rows = small["rows"]
    idx = np.flatnonzero(_zh_rows(rows))[:10]  # 10 of 480 ZH_ZH rows = 2.1% > 1%
    sk = rows.iloc[idx][["item_id", "condition"]].assign(reason="test", _run_dir="m1")
    with pytest.raises(RuntimeError, match="skip share"):
        instrument_gates(rows.drop(index=rows.index[idx]), pd.concat([small["skips"], sk]), small["items"],
                         small["settings"])


def test_skip_balance_test_fires(small):
    rows = small["rows"]
    idx = np.flatnonzero(_zh_rows(rows))[:12]
    sk = rows.iloc[idx][["item_id", "condition"]].assign(reason="test", _run_dir="m1")
    settings = dict(small["settings"])
    settings["max_skip_share"] = 0.05  # let the share gate pass so that only the balance test can fire
    with pytest.raises(RuntimeError, match="skip rates differ"):
        instrument_gates(rows.drop(index=rows.index[idx]), pd.concat([small["skips"], sk]), small["items"], settings)
    assert _two_prop_p(0, 100, 0, 100) == 1.0
    assert _two_prop_p(30, 5000, 5, 5000) < 0.05


def test_pilot_gate_fires(small):
    rows = small["rows"].copy()
    pil = rows[(rows["run_mode"] == "pilot")].index
    assert len(pil) > 0
    rows.loc[pil, "declined"] = 1  # decline rate 1.0 > 0.95
    with pytest.raises(RuntimeError, match="pilot gate"):
        instrument_gates(rows, small["skips"], small["items"], small["settings"])


# ------------------------------------------------------------------------------------------- config and loading
def test_config_mismatch_and_missing_key(tmp_path):
    body = dev_config(1)
    body["alpha"] = 0.01
    p = tmp_path / "c.json"
    p.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        load_study_config(p)
    body = dev_config(1)
    del body["seed"]
    p.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks the keys"):
        load_study_config(p)
    body = dev_config(1)
    body["nested"] = {"alpha": 0.05, "bootstrap_resamples": 5000}
    p.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="different values"):
        load_study_config(p)


def test_parse_bool_rejects_garbage():
    assert parse_bool_column(pd.Series(["True", "false", "1", "0"]), "x").tolist() == [True, False, True, False]
    with pytest.raises(ValueError, match="not booleans"):
        parse_bool_column(pd.Series(["True", "maybe"]), "x")


def test_item_file_checks(small, tmp_path):
    src = pd.read_csv(small["info"]["items"][0], dtype=str, keep_default_na=False)
    bad = src.copy()
    bad.loc[0, "item_id"] = bad.loc[1, "item_id"]
    p = tmp_path / "dup.csv"
    bad.to_csv(p, index=False)
    with pytest.raises(ValueError, match="duplicated item_id"):
        load_items([p])
    bad = src.copy()
    t = json.loads(bad.loc[0, "texts"])
    t["zh"]["options"][3] = "不确定"
    bad.loc[0, "texts"] = json.dumps(t, ensure_ascii=False)
    bad.to_csv(p, index=False)
    with pytest.raises(ValueError, match="option D"):
        load_items([p])
    bad = src.copy()
    bad = bad.drop(columns=["masked_frac"])
    bad.to_csv(p, index=False)
    with pytest.raises(ValueError, match="lacks the SPEC columns"):
        load_items([p])
