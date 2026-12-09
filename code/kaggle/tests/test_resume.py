import csv

import pytest

from vqa_runner.constants import OUTPUT_COLUMNS, SKIP_COLUMNS
from vqa_runner.io_utils import AppendCSV, JsonlLog, load_done


def full_row(item, cond, mode="main", model="m"):
    r = {c: "x" for c in OUTPUT_COLUMNS}
    r.update({"run_mode": mode, "model_key": model, "item_id": item, "condition": cond, "twin_id": "",
              "p_A": "0.25", "p_B": "0.25", "p_C": "0.25", "p_D": "0.25", "chosen": "A", "alt_letter_mass": ""})
    return r


KEYS = {("i1", "EN_EN"), ("i1", "ZH_ZH"), ("i2", "EN_EN"), ("i2", "ZH_ZH")}


def write_rows(path, rows):
    w = AppendCSV(path, OUTPUT_COLUMNS)
    for r in rows:
        w.write(r)
    w.close()


def test_resume_by_keys_and_cut_tail(tmp_path):
    p, s = tmp_path / "raw_predictions.csv", tmp_path / "skips.csv"
    write_rows(p, [full_row("i1", "EN_EN"), full_row("i1", "ZH_ZH")])
    with open(p, "a", encoding="utf-8") as fh:
        fh.write("main,m,x,x,x,ZH")  # a line cut off by a killed session
    log = JsonlLog(tmp_path / "run_log.jsonl")
    done, skipped, rep = load_done(p, s, OUTPUT_COLUMNS, KEYS, "main", "m", log)
    log.close()
    if done != {("i1", "EN_EN"), ("i1", "ZH_ZH")} or skipped or rep["cut_tails_moved"] != 1:
        raise AssertionError((done, skipped, rep))
    if not (tmp_path / "raw_predictions.csv.cut_tail.txt").exists():
        raise AssertionError("cut tail not kept")
    with open(p, encoding="utf-8", newline="") as fh:
        if len(list(csv.DictReader(fh))) != 2:
            raise AssertionError("file not repaired")
    # appending after the repair keeps a valid file
    write_rows(p, [full_row("i2", "EN_EN")])
    done, _, _ = load_done(p, s, OUTPUT_COLUMNS, KEYS, "main", "m")
    if len(done) != 3:
        raise AssertionError(done)


def test_row_count_is_never_trusted_unknown_key_raises(tmp_path):
    p, s = tmp_path / "raw_predictions.csv", tmp_path / "skips.csv"
    write_rows(p, [full_row("other_item", "EN_EN")])
    with pytest.raises(RuntimeError, match="not in this run's task list"):
        load_done(p, s, OUTPUT_COLUMNS, KEYS, "main", "m")


def test_duplicate_key_raises(tmp_path):
    p, s = tmp_path / "raw_predictions.csv", tmp_path / "skips.csv"
    write_rows(p, [full_row("i1", "EN_EN"), full_row("i1", "EN_EN")])
    with pytest.raises(RuntimeError, match="twice"):
        load_done(p, s, OUTPUT_COLUMNS, KEYS, "main", "m")


def test_wrong_mode_or_model_raises(tmp_path):
    p, s = tmp_path / "raw_predictions.csv", tmp_path / "skips.csv"
    write_rows(p, [full_row("i1", "EN_EN", mode="pilot")])
    with pytest.raises(RuntimeError, match="run_mode"):
        load_done(p, s, OUTPUT_COLUMNS, KEYS, "main", "m")


def test_incomplete_row_raises(tmp_path):
    p, s = tmp_path / "raw_predictions.csv", tmp_path / "skips.csv"
    r = full_row("i1", "EN_EN")
    r["confidence"] = ""
    write_rows(p, [r])
    with pytest.raises(RuntimeError, match="incomplete row"):
        load_done(p, s, OUTPUT_COLUMNS, KEYS, "main", "m")


def test_bad_probability_sum_raises(tmp_path):
    p, s = tmp_path / "raw_predictions.csv", tmp_path / "skips.csv"
    r = full_row("i1", "EN_EN")
    r["p_A"] = "0.5"
    write_rows(p, [r])
    with pytest.raises(RuntimeError, match="sum to"):
        load_done(p, s, OUTPUT_COLUMNS, KEYS, "main", "m")


def test_skips_are_final_and_cannot_overlap_predictions(tmp_path):
    p, s = tmp_path / "raw_predictions.csv", tmp_path / "skips.csv"
    write_rows(p, [full_row("i1", "EN_EN")])
    w = AppendCSV(s, SKIP_COLUMNS)
    w.write({"item_id": "i2", "condition": "ZH_ZH", "reason": "cuda_out_of_memory_twice", "run_mode": "main",
             "model_key": "m"})
    w.close()
    done, skipped, _ = load_done(p, s, OUTPUT_COLUMNS, KEYS, "main", "m")
    if skipped != {("i2", "ZH_ZH")} or done != {("i1", "EN_EN")}:
        raise AssertionError((done, skipped))
    w = AppendCSV(s, SKIP_COLUMNS)
    w.write({"item_id": "i1", "condition": "EN_EN", "reason": "x", "run_mode": "main", "model_key": "m"})
    w.close()
    with pytest.raises(RuntimeError, match="both predicted and skipped"):
        load_done(p, s, OUTPUT_COLUMNS, KEYS, "main", "m")


def test_find_resume_dir_auto_and_explicit(tmp_path):
    from vqa_runner.runner import RunArgs, find_resume_dir

    inp = tmp_path / "input"
    d1 = inp / "study-kaggle" / "outputs" / "m" / "main"
    d1.mkdir(parents=True)
    (d1 / "raw_predictions.csv").write_text("x\n", encoding="utf-8")
    a = RunArgs(mode="main", model_key="m", bundle="", out_root="", item_files=[], study_config="",
                models_config="", resume_from="auto", resume_search_root=str(inp))
    if find_resume_dir(a, "main") != d1:
        raise AssertionError(find_resume_dir(a, "main"))
    if find_resume_dir(a, "pilot") is not None:
        raise AssertionError("another mode must not be picked up")
    d2 = inp / "older-version" / "outputs" / "m" / "main"
    d2.mkdir(parents=True)
    (d2 / "raw_predictions.csv").write_text("x\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="several previous sessions"):
        find_resume_dir(a, "main")
    a.resume_from = str(tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError):
        find_resume_dir(a, "main")
    a.resume_from = ""
    if find_resume_dir(a, "main") is not None:
        raise AssertionError("empty RESUME_FROM must start fresh")


def test_resume_auto_says_so_and_require_raises(tmp_path, capsys):
    from vqa_runner.runner import RunArgs, find_resume_dir

    a = RunArgs(mode="main", model_key="m", bundle="", out_root="", item_files=[], study_config="",
                models_config="", resume_from="auto", resume_search_root=str(tmp_path / "input"))
    if find_resume_dir(a, "main") is not None:
        raise AssertionError("nothing to resume")
    if "no earlier session found" not in capsys.readouterr().out:
        raise AssertionError("auto without an earlier session must say it starts fresh")
    a.resume_from = "require"
    with pytest.raises(FileNotFoundError, match="require"):
        find_resume_dir(a, "main")
    d = tmp_path / "input" / "nb" / "outputs" / "m" / "main"
    d.mkdir(parents=True)
    (d / "raw_predictions.csv").write_text("x\n", encoding="utf-8")
    if find_resume_dir(a, "main") != d:
        raise AssertionError("require must find the one earlier session")


def test_header_mismatch_raises(tmp_path):
    p = tmp_path / "raw_predictions.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="header"):
        AppendCSV(p, OUTPUT_COLUMNS)
