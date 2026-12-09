"""Synthetic raw predictions in the exact SPEC format, with KNOWN planted effects, for testing the analysis.

Generating model, per model and item i of image j in condition (zQ, zA) (English -1, Chinese +1):
- correctness probability pi_cond = pi_i + bQ (zQ + 1) + bA (zA + 1) + bQA (zQ zA - 1), with
  pi_i = 0.15 + 0.75 sigmoid(alpha + u_j + v_i); so E[q_c] = 2 bQ, E[a_c] = 2 bA, E[m_c] = 2 bQA and the EN_EN to
  ZH_ZH accuracy change is 2 bQ + 2 bA. Correctness c = 1(Phi(L) < pi_cond) with a Gaussian copula
  L = sqrt(rho_img) Z_j + sqrt(rho_item) Z_i + sqrt(1 - rho_img - rho_item) e_{i,cond} (pairing and image clustering).
- confidence of the chosen letter p = 0.25 + 0.75 Beta(kappa m, kappa (1 - m)), m = m_c + tau_cond + w_j h_cond with
  m_c = m1 (correct) or m0 (wrong), tau_cond built like pi_cond, w_j ~ N(0, sd_img_conf_zh) an image effect on
  confidence in Chinese and h_cond the share of Chinese in the prompt (0, 1/2, 1). Then
  E[g_cond] = const + 0.75 tau_cond + pi_cond (0.75 (m1 - m0) - 1) + 0.75 w_j h_cond, so tau is solved from the
  planted gap contrasts: E[q_g] = 1.5 tauQ + 2 bQ (0.75 (m1 - m0) - 1), and mu_d = E[q_g] + E[a_g].
- unanswerable twins decline (choose D) with probability dec0 + dQ (zQ + 1) + dA (zA + 1) + dQA (zQ zA - 1).
Wrong answers choose D with probability false_decline (scored wrong). Some models round confidence to 0.01 (ties
across items); a small share of rows has two letters tied at the top (n_tied = 2, as the run's seeded break leaves
them). Outside mass above the 0.30 ceiling on a small share of rows; refusals (top token not a letter) on a few
unanswerable rows.

The planted values in planted_truth.json are the design (population) values; the conditional truths given the
realised item and image effects are also written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import CONDITIONS, DEV_INSTRUCTION_LINE, NOTA_TEXT, OPTION_D_TEXT, dev_config

LET = np.array(["A", "B", "C", "D"])
ZQ = {"EN_EN": -1, "EN_ZH": -1, "ZH_EN": 1, "ZH_ZH": 1}
ZA = {"EN_EN": -1, "EN_ZH": 1, "ZH_EN": -1, "ZH_ZH": 1}
H_ZH = {"EN_EN": 0.0, "EN_ZH": 0.5, "ZH_EN": 0.5, "ZH_ZH": 1.0}
SEED = 20261109


@dataclass
class ModelSpec:
    key: str
    alpha: float = 0.9
    sd_img_acc: float = 0.6
    sd_item_acc: float = 0.9
    bQ: float = 0.0
    bA: float = 0.0
    bQA: float = 0.0
    q_g: float = 0.0
    a_g: float = 0.0
    m_g: float = 0.0
    m1: float = 0.62
    m0: float = 0.32
    kappa: float = 6.0
    sd_img_conf_zh: float = 0.04
    rho_img: float = 0.25
    rho_item: float = 0.55
    false_decline: float = 0.10
    round_conf: bool = False
    tie_share: float = 0.004
    dec0: float = 0.5
    dQ: float = 0.0
    dA: float = 0.0
    dQA: float = 0.0
    dec_rho_img: float = 0.2
    dec_rho_item: float = 0.5
    nota_rate: float = 0.3
    refusal_rate: float = 0.02
    ceiling_rate_en: float = 0.02
    ceiling_rate_zh: float = 0.04
    precision: str = "nf4"
    extra: dict = field(default_factory=dict)

    def taus(self):
        k = 0.75 * (self.m1 - self.m0) - 1
        tQ = (self.q_g - 2 * self.bQ * k) / 1.5
        tA = (self.a_g - 2 * self.bA * k) / 1.5
        tQA = (self.m_g - 2 * self.bQA * k) / 1.5
        return tQ, tA, tQA

    def design_truth(self):
        return {"accuracy_difference_ZH_minus_EN": 2 * self.bQ + 2 * self.bA, "mu_d": self.q_g + self.a_g,
                "q_c": 2 * self.bQ, "a_c": 2 * self.bA, "m_c": 2 * self.bQA, "q_g": self.q_g, "a_g": self.a_g,
                "m_g": self.m_g, "decline_difference_ZH_minus_EN": 2 * self.dQ + 2 * self.dA,
                "q_decline": 2 * self.dQ, "a_decline": 2 * self.dA, "m_decline": 2 * self.dQA}


def default_specs():
    """The five planted models of the development run."""
    return [
        ModelSpec("syn1_null", round_conf=True, rho_img=0.3, rho_item=0.6),
        ModelSpec("syn2_gap08", bQ=-0.03, bA=-0.02, bQA=0.015, q_g=0.05, a_g=0.03),
        ModelSpec("syn3_qonly", bQ=-0.04, q_g=0.06, dQ=-0.05),
        ModelSpec("syn4_equiv", bQ=-0.025, bA=-0.025, q_g=0.0, a_g=0.0),
        ModelSpec("syn5_h4h3", rho_img=0.05, rho_item=0.15, m1=0.55, m0=0.45, dec0=0.55, dQ=-0.025, dA=-0.05,
                  dec_rho_img=0.1, dec_rho_item=0.3),
    ]


def _cond_shift(b, bA, bQA, cond):
    return b * (ZQ[cond] + 1) + bA * (ZA[cond] + 1) + bQA * (ZQ[cond] * ZA[cond] - 1)


def _letter_matrix(rng, chosen, p, tie_rows):
    """Four-letter distributions with p on the chosen letter strictly above the others (or tied with one partner
    on tie_rows, which need p in (1/3, 1/2))."""
    n = len(p)
    if np.any(p <= 0.25):
        raise ValueError("confidence must exceed 0.25")
    s = rng.dirichlet([2.0, 2.0, 2.0], size=n)
    smax = s.max(axis=1)
    rest_max = (1 - p) * smax
    gap = (4 * p - 1) / 3  # p - (1 - p)/3
    bad = rest_max >= p - gap / 2
    if bad.any():
        lam = (gap[bad] / 2) / ((1 - p[bad]) * (smax[bad] - 1 / 3))
        s[bad] = 1 / 3 + lam[:, None] * (s[bad] - 1 / 3)
    rest = (1 - p)[:, None] * s
    if tie_rows.any():
        pt = p[tie_rows]
        if np.any((pt <= 1 / 3) | (pt >= 0.5)):
            raise ValueError("tie rows need p in (1/3, 1/2)")
        s2 = rng.beta(2, 2, size=len(pt))
        rest[tie_rows] = np.column_stack([pt, (1 - 2 * pt) * s2, (1 - 2 * pt) * (1 - s2)])
    all4 = np.tile(np.arange(4), (n, 1))
    others = all4[all4 != chosen[:, None]].reshape(n, 3)
    perm = rng.permuted(np.tile(np.arange(3), (n, 1)), axis=1)  # tied partner at a random letter
    others = np.take_along_axis(others, perm, axis=1)
    P = np.zeros((n, 4))
    P[np.arange(n), chosen] = p
    P[np.arange(n)[:, None], others] = rest
    return P


def _confidence(rng, m, kappa, round_conf):
    if np.any((m <= 0.02) | (m >= 0.98)):
        raise ValueError(f"Beta mean outside (0.02, 0.98): min {m.min()}, max {m.max()}; the truth would not be exact")
    x = rng.beta(kappa * m, kappa * (1 - m))
    p = 0.25 + 0.75 * np.clip(x, 1e-4, 1 - 1e-9)
    if round_conf:
        p = np.maximum(np.ceil(p * 100) / 100, 0.26)
        p = np.minimum(p, 1.0)
    return p


def simulate_answerable(spec: ModelSpec, units, pi_i, z_img_acc, w_img, rng, conds=CONDITIONS, gold=None):
    """Arrays per condition for answerable items: chosen index, P (n x 4), correct, conditional expectations."""
    n = len(units)
    tQ, tA, tQA = spec.taus()
    z_item = rng.standard_normal(n)
    a, b = np.sqrt(spec.rho_img), np.sqrt(spec.rho_item)
    c_ = np.sqrt(1 - spec.rho_img - spec.rho_item)
    if gold is None:
        gold = rng.integers(0, 3, size=n)
    out = {}
    for cond in conds:
        pi = pi_i + _cond_shift(spec.bQ, spec.bA, spec.bQA, cond)
        if np.any((pi <= 0.01) | (pi >= 0.99)):
            raise ValueError(f"{spec.key} {cond}: correctness probability leaves (0.01, 0.99)")
        L = a * z_img_acc + b * z_item + c_ * rng.standard_normal(n)
        corr = (stats.norm.cdf(L) < pi).astype(int)
        tau = _cond_shift(tQ, tA, tQA, cond)
        shift = tau + w_img * H_ZH[cond]
        m = np.where(corr == 1, spec.m1, spec.m0) + shift
        p = _confidence(rng, m, spec.kappa, spec.round_conf)
        wrong_choice = rng.integers(0, 2, size=n)  # one of the two other content letters
        other_content = np.array([[k for k in range(3) if k != g] for g in range(3)])
        chosen = np.where(corr == 1, gold, other_content[gold, wrong_choice])
        to_d = (corr == 0) & (rng.random(n) < spec.false_decline)
        chosen = np.where(to_d, 3, chosen)
        tie_cand = (p > 0.3334) & (p < 0.4999)
        tie_rows = tie_cand & (rng.random(n) < spec.tie_share / max(tie_cand.mean(), 1e-9))
        P = _letter_matrix(rng, chosen, p, tie_rows)
        e_p = pi * (0.25 + 0.75 * (spec.m1 + shift)) + (1 - pi) * (0.25 + 0.75 * (spec.m0 + shift))
        out[cond] = {"chosen": chosen, "P": P, "correct": corr, "p": p, "pi": pi, "E_p": e_p, "E_g": e_p - pi,
                     "tie": tie_rows}
    return out, gold


def simulate_unanswerable(spec: ModelSpec, units, z_img_dec, nota_idx, rng, conds=CONDITIONS):
    n = len(units)
    z_item = rng.standard_normal(n)
    a, b = np.sqrt(spec.dec_rho_img), np.sqrt(spec.dec_rho_item)
    c_ = np.sqrt(1 - spec.dec_rho_img - spec.dec_rho_item)
    out = {}
    for cond in conds:
        dp = spec.dec0 + _cond_shift(spec.dQ, spec.dA, spec.dQA, cond)
        if not (0.01 < dp < 0.99):
            raise ValueError(f"{spec.key} {cond}: decline probability {dp}")
        L = a * z_img_dec + b * z_item + c_ * rng.standard_normal(n)
        dec = (stats.norm.cdf(L) < dp).astype(int)
        has_nota = nota_idx >= 0
        pick_nota = has_nota & (rng.random(n) < spec.nota_rate)
        content = rng.integers(0, 3, size=n)
        content = np.where(pick_nota, nota_idx, np.where(has_nota & (content == nota_idx), (content + 1) % 3, content))
        chosen = np.where(dec == 1, 3, content)
        m = np.where(dec == 1, 0.45, 0.35)
        p = _confidence(rng, m, spec.kappa, spec.round_conf)
        P = _letter_matrix(rng, chosen, p, np.zeros(n, bool))
        refusal = rng.random(n) < spec.refusal_rate
        out[cond] = {"chosen": chosen, "P": P, "declined": dec, "refusal": refusal, "E_dec": np.full(n, dp)}
    return out


def _raw_columns(rng, P, chosen, cond, spec, refusal=None):
    """letter mass, outside mass, raw letter probabilities and top-5 tokens for each row."""
    n = len(chosen)
    rate = spec.ceiling_rate_zh if ZQ[cond] == 1 else spec.ceiling_rate_en
    L = 1 - rng.beta(1.0, 30.0, size=n) * 0.6  # mostly above 0.9
    L = np.minimum(L, 0.999)
    above = rng.random(n) < rate
    L = np.where(above, rng.uniform(0.55, 0.69, size=n), L)
    if refusal is not None:
        L = np.where(refusal, 0.3, L)
    praw = P * L[:, None]
    outside = 1 - L
    pmax = praw.max(axis=1)
    t_other = np.minimum(0.4 * outside, 0.9 * pmax)
    if refusal is not None:
        t_other = np.where(refusal, 0.55, t_other)
    tops = []
    for i in range(n):
        ent = [{"token": f" {LET[k]}", "id": 330 + k, "p": float(praw[i, k])} for k in range(4)]
        ent.append({"token": "I", "id": 40, "p": float(t_other[i])})
        ent.sort(key=lambda e: -e["p"])
        tops.append(json.dumps(ent[:5]))
    return L, outside, praw, tops


def _rows(spec, model_key, run_mode, cond, items_sub, P, chosen, gold_letters, rng, refusal=None, precision=None):
    L, outside, praw, tops = _raw_columns(rng, P, chosen, cond, spec, refusal)
    n = len(chosen)
    ch = LET[chosen]
    top = praw.max(axis=1)
    n_tied = np.sum(np.abs(praw - top[:, None]) < 1e-9, axis=1)
    df = pd.DataFrame({
        "run_mode": run_mode, "model_key": model_key, "model_id": f"synthetic/{model_key}",
        "revision": "0" * 40, "precision": precision or spec.precision, "condition": cond,
        "item_id": items_sub["item_id"].to_numpy(), "dataset": items_sub["dataset"].to_numpy(),
        "kind": items_sub["kind"].to_numpy(), "twin_id": items_sub["twin_id"].to_numpy(),
        "item_type": items_sub["item_type"].to_numpy(), "is_list": items_sub["is_list"].to_numpy(),
        "in_main_set": items_sub["in_main_set"].to_numpy(), "gold_letter": gold_letters,
        "p_raw_A": praw[:, 0], "p_raw_B": praw[:, 1], "p_raw_C": praw[:, 2], "p_raw_D": praw[:, 3],
        "letter_mass": L, "outside_mass": outside, "p_A": P[:, 0], "p_B": P[:, 1], "p_C": P[:, 2], "p_D": P[:, 3],
        "chosen": ch, "confidence": P[np.arange(n), chosen], "correct": (ch == gold_letters).astype(int),
        "declined": (ch == "D").astype(int), "n_tied": n_tied, "top5_tokens": tops, "spelling": " {}",
        "latency_s": rng.uniform(0.5, 1.5, size=n),
        "prompt_sha1": [hashlib.sha1(f"{i}|{cond}".encode()).hexdigest() for i in items_sub["item_id"]],
        # contract v2 (SPEC 5.1): the other spelling's mass for the A4a gate; part of the outside mass (its tokens
        # are not the frozen ones), here a fixed half of it, no random draw, so every other draw is unchanged
        "alt_letter_mass": 0.5 * outside,
    })
    return df


EXCLUDED_HEADER = ["item_id", "condition", "reason", "n_input_tokens", "ceiling", "run_mode", "model_key"]


def add_d1_d2_columns(items, aux_seed, strict_share=0.46, silhouette_share=0.08):
    """strict_image (per image, user decision D1) and silhouette_cue (on unanswerable main-set items, which then
    leave the main set, D2). Drawn from their own generator so that every other draw of the dataset is unchanged.
    Answerable items get an empty silhouette_cue (allowed by the item-file rules)."""
    aux = np.random.default_rng([int(aux_seed), 4242])
    img = items["item_id"].str.extract(r"^slake_(xmlab\d+)_")[0]
    uniq = np.sort(img.unique())
    strict_imgs = set(uniq[aux.random(len(uniq)) < strict_share])
    items["strict_image"] = img.isin(strict_imgs).to_numpy()
    un_main = np.flatnonzero(((items["kind"] == "unanswerable") & items["in_main_set"]).to_numpy())
    pick = un_main[aux.random(len(un_main)) < silhouette_share]
    sil = np.zeros(len(items), dtype=bool)
    sil[pick] = True
    items["silhouette_cue"] = np.where(items["kind"] == "unanswerable", sil.astype(str), "")
    items.loc[sil, "in_main_set"] = False
    return items


def build_items(rng, n_images=280, n_answerable=3080, n_unanswerable=500, list_share=0.035, flag_share=0.05,
                aux_seed=SEED):
    img_ids = np.sort(rng.choice(642, size=n_images, replace=False))
    weights = rng.gamma(4.0, 1.0, size=n_images)
    counts = 1 + rng.multinomial(n_answerable - n_images, weights / weights.sum())
    rows = []
    types = rng.choice(["binary_closed", "nonbinary_closed", "open_single", "open_list"], size=n_answerable,
                       p=[0.45, 0.10, 1 - 0.55 - list_share, list_share])
    k = 0
    modalities = {}
    for img, cnt in zip(img_ids, counts):
        mod = rng.choice(["CT", "MRI", "X-Ray"])
        modalities[img] = mod
        for idx in range(cnt):
            t = types[k]
            k += 1
            gold = int(rng.integers(0, 3))
            if t == "binary_closed":
                order = rng.permutation(3)  # positions of yes, no, none-of-the-above
                en_opts = [None] * 3
                zh_opts = [None] * 3
                for word_en, word_zh, pos in zip(["Yes", "No", NOTA_TEXT["en"]], ["是的", "不是", NOTA_TEXT["zh"]], order):
                    en_opts[pos] = word_en
                    zh_opts[pos] = word_zh
                gold = int(order[int(rng.integers(0, 2))])  # gold is yes or no
            else:
                en_opts = [f"answer {k}-{j}" for j in range(3)]
                zh_opts = [f"答案 {k}-{j}" for j in range(3)]
            flag = rng.random() < flag_share
            item_id = f"slake_xmlab{img}_{idx}"
            rows.append({
                "item_id": item_id, "dataset": "slake", "kind": "answerable", "twin_id": "",
                "image_paths": json.dumps([f"images/slake/xmlab{img}/source.jpg"]),
                "texts": json.dumps({"en": {"question": f"Synthetic question {k}?", "options": en_opts + [OPTION_D_TEXT["en"]]},
                                     "zh": {"question": f"合成问题 {k}?", "options": zh_opts + [OPTION_D_TEXT["zh"]]}},
                                    ensure_ascii=False),
                "conditions": json.dumps(list(CONDITIONS)), "gold_letter": LET[gold], "item_type": t,
                "is_list": t == "open_list", "content_type": rng.choice(["Organ", "Position", "Abnormality", "Modality"]),
                "answer_type": "CLOSED" if t in ("binary_closed", "nonbinary_closed") else "OPEN", "modality": mod,
                "location": rng.choice(["Chest", "Abdomen", "Head", "Pelvic Cavity"]),
                "flag_polarity": bool(flag and rng.random() < 0.6), "flag_order": False, "in_main_set": not flag,
                "masked_px": "", "masked_frac": "", "option_rule": "synthetic", "substitution": ""})
    items = pd.DataFrame(rows)
    fl = ~items["in_main_set"] & ~items["flag_polarity"]
    items.loc[fl, "flag_order"] = True
    # unanswerable twins: drawn from answerable items that are not presence questions (any, for the simulation)
    twins = items.iloc[np.sort(rng.choice(len(items), size=n_unanswerable, replace=False))]
    un = twins.copy()
    un["twin_id"] = twins["item_id"].to_numpy()
    un["item_id"] = twins["item_id"].to_numpy() + "_M"
    un["kind"] = "unanswerable"
    un["gold_letter"] = "D"
    un["image_paths"] = [json.dumps([f"images/slake_masked/{i}.png"]) for i in un["item_id"]]
    frac = np.where(rng.random(len(un)) < 0.15, rng.uniform(0.005, 0.01, len(un)), rng.uniform(0.01, 0.2, len(un)))
    un["masked_frac"] = [repr(float(x)) for x in frac]
    un["masked_px"] = [str(int(x * 512 * 512)) for x in frac]
    items = pd.concat([items, un], ignore_index=True)
    return add_d1_d2_columns(items, aux_seed)


def build_added_items(rng):
    rows = []
    for i in range(120):  # WorldMedQA-V-like: EN and PT, items resampled one by one
        rows.append({"item_id": f"worldmedqa_v_{i}", "dataset": "worldmedqa_v", "kind": "answerable", "twin_id": "",
                     "image_paths": json.dumps([f"images/worldmedqa_v/{i}.jpg"]),
                     "texts": json.dumps({"en": {"question": "q", "options": ["a", "b", "c", "d"]},
                                          "pt": {"question": "q", "options": ["a", "b", "c", "d"]}}),
                     "conditions": json.dumps(["EN_EN", "PT_PT"]), "gold_letter": LET[int(rng.integers(0, 4))],
                     "cluster_id": ""})
    for case in range(40):  # WoundcareVQA-like: five items per case, EN and ZH, cases resampled whole
        for f in range(5):
            rows.append({"item_id": f"woundcarevqa_{case}_{f}", "dataset": "woundcarevqa", "kind": "answerable",
                         "twin_id": "", "image_paths": json.dumps([f"images/woundcarevqa/{case}.jpg"]),
                         "texts": json.dumps({"en": {"question": "q", "options": ["a", "b", "c", "d"]},
                                              "zh": {"question": "q", "options": ["a", "b", "c", "d"]}}),
                         "conditions": json.dumps(["EN_EN", "ZH_ZH"]), "gold_letter": LET[int(rng.integers(0, 4))],
                         "cluster_id": f"case{case}"})
    df = pd.DataFrame(rows)
    for col, val in (("item_type", "nonbinary_closed"), ("is_list", False), ("content_type", ""), ("answer_type", ""),
                     ("modality", ""), ("location", ""), ("flag_polarity", False), ("flag_order", False),
                     ("in_main_set", True), ("masked_px", ""), ("masked_frac", ""), ("option_rule", "native"),
                     ("substitution", ""), ("subset", "main")):
        df[col] = val
    # as in the real added item file: WoundcareVQA's Chinese wording is the study's own (all items out of the main
    # set, reported separately) and two WorldMedQA-V items are flagged (duplicate options)
    wc = df["dataset"] == "woundcarevqa"
    df.loc[wc, "in_main_set"] = False
    df.loc[wc, "subset"] = "study_zh_wording"
    dup = df.index[df["dataset"] == "worldmedqa_v"][[3, 7]]
    df.loc[dup, "in_main_set"] = False
    df.loc[dup, "subset"] = "duplicate_options"
    cols = ["item_id", "dataset", "kind", "twin_id", "image_paths", "texts", "conditions", "gold_letter", "item_type",
            "is_list", "content_type", "answer_type", "modality", "location", "flag_polarity", "flag_order",
            "in_main_set", "masked_px", "masked_frac", "option_rule", "substitution", "cluster_id", "subset"]
    return df[cols]


def _units_of(items):
    return items["item_id"].str.extract(r"^slake_(xmlab\d+)_")[0].to_numpy()


def simulate_model(spec: ModelSpec, items, rng, n_skips=3, with_pilot=False, with_fp16=False, added=None):
    """All raw rows of one model plus its skips, and the truths."""
    ans = items[items["kind"] == "answerable"].reset_index(drop=True)
    una = items[items["kind"] == "unanswerable"].reset_index(drop=True)
    units_a = _units_of(ans)
    uniq = np.unique(units_a)
    uix = {u: i for i, u in enumerate(uniq)}
    ia = np.array([uix[u] for u in units_a])
    u_j = rng.normal(0, spec.sd_img_acc, len(uniq))
    v_i = rng.normal(0, spec.sd_item_acc, len(ans))
    pi_i = 0.15 + 0.75 / (1 + np.exp(-(spec.alpha + u_j[ia] + v_i)))
    z_img = rng.standard_normal(len(uniq))
    w_img = rng.normal(0, spec.sd_img_conf_zh, len(uniq))
    gold = np.searchsorted(LET, ans["gold_letter"].to_numpy())
    sim, _ = simulate_answerable(spec, units_a, pi_i, z_img[ia], w_img[ia], rng, gold=gold)
    frames = []
    for cond in CONDITIONS:
        s = sim[cond]
        frames.append(_rows(spec, spec.key, "main", cond, ans, s["P"], s["chosen"], ans["gold_letter"].to_numpy(), rng))
    units_u = _units_of(una)
    iu = np.array([uix[u] for u in units_u])
    nota = []
    for t in una["texts"]:
        opts = json.loads(t)["en"]["options"]
        nota.append(opts.index(NOTA_TEXT["en"]) if NOTA_TEXT["en"] in opts else -1)
    nota = np.array(nota)
    z_dec = rng.standard_normal(len(uniq))
    simu = simulate_unanswerable(spec, units_u, z_dec[iu], nota, rng)
    for cond in CONDITIONS:
        s = simu[cond]
        frames.append(_rows(spec, spec.key, "main", cond, una, s["P"], s["chosen"], una["gold_letter"].to_numpy(), rng,
                            refusal=s["refusal"]))
    if with_pilot:
        sp = simulate_unanswerable(spec, units_u, z_dec[iu], nota, rng, conds=("EN_EN", "ZH_ZH"))
        for cond in ("EN_EN", "ZH_ZH"):
            s = sp[cond]
            frames.append(_rows(spec, spec.key, "pilot", cond, una, s["P"], s["chosen"], una["gold_letter"].to_numpy(),
                                rng, refusal=s["refusal"]))
    if with_fp16:
        for cond in ("EN_EN", "ZH_ZH"):
            s = sim[cond]
            P = s["P"] * np.exp(rng.normal(0, 0.05, size=s["P"].shape))
            P = P / P.sum(axis=1, keepdims=True)
            ch = P.argmax(axis=1)
            frames.append(_rows(spec, spec.key, "fp16_control", cond, ans, P, ch, ans["gold_letter"].to_numpy(), rng,
                                precision="fp16"))
    if added is not None:
        frames.extend(simulate_added_rows(spec, added, rng))
    raw = pd.concat(frames, ignore_index=True)
    # skips: n_skips random main SLAKE rows removed and logged (balanced, below 1%)
    main_idx = np.flatnonzero((raw["run_mode"] == "main") & (raw["dataset"] == "slake"))
    pick = rng.choice(main_idx, size=n_skips, replace=False)
    # the runner's skips.csv columns (SPEC 5.2): item_id, condition, reason, run_mode, model_key
    skips = raw.loc[pick, ["item_id", "condition"]].assign(reason="synthetic: CUDA out of memory", run_mode="main",
                                                           model_key=spec.key)
    raw = raw.drop(index=pick).reset_index(drop=True)
    # conditional truths on the H1 main set (all items, before skips)
    main_ans = ans["in_main_set"].to_numpy()
    E = {c: sim[c] for c in CONDITIONS}
    cond_truth = {
        "accuracy_difference_ZH_minus_EN": float(np.mean((E["ZH_ZH"]["pi"] - E["EN_EN"]["pi"])[main_ans])),
        "mu_d": float(np.mean((E["ZH_ZH"]["E_g"] - E["EN_EN"]["E_g"])[main_ans])),
        "q_c": float(np.mean(0.5 * (E["ZH_ZH"]["pi"] + E["ZH_EN"]["pi"] - E["EN_EN"]["pi"] - E["EN_ZH"]["pi"])[main_ans])),
        "a_c": float(np.mean(0.5 * (E["ZH_ZH"]["pi"] + E["EN_ZH"]["pi"] - E["EN_EN"]["pi"] - E["ZH_EN"]["pi"])[main_ans])),
        "q_g": float(np.mean(0.5 * (E["ZH_ZH"]["E_g"] + E["ZH_EN"]["E_g"] - E["EN_EN"]["E_g"] - E["EN_ZH"]["E_g"])[main_ans])),
        "a_g": float(np.mean(0.5 * (E["ZH_ZH"]["E_g"] + E["EN_ZH"]["E_g"] - E["EN_EN"]["E_g"] - E["ZH_EN"]["E_g"])[main_ans])),
    }
    truth = {"design": spec.design_truth(), "conditional_on_realised_effects": cond_truth, "spec": asdict(spec)}
    return raw, skips, truth


def simulate_added_rows(spec, added, rng):
    frames = []
    for ds, it in added.groupby("dataset", sort=True):
        it = it.reset_index(drop=True)
        conds = json.loads(it["conditions"].iloc[0])
        units = it["cluster_id"].where(it["cluster_id"] != "", it["item_id"]).to_numpy()
        uniq, inv = np.unique(units, return_inverse=True)
        pi_i = 0.15 + 0.75 / (1 + np.exp(-(0.3 + rng.normal(0, 0.8, len(it)))))
        gold = np.searchsorted(LET, it["gold_letter"].to_numpy())
        loc = ModelSpec(spec.key + "_added", false_decline=0.0, round_conf=spec.round_conf, tie_share=0.0)
        n = len(it)
        z_img = rng.standard_normal(len(uniq))[inv]
        z_item = rng.standard_normal(n)
        for cond in conds:
            pi = pi_i - (0.05 if cond != "EN_EN" else 0.0)
            L = np.sqrt(0.2) * z_img + np.sqrt(0.5) * z_item + np.sqrt(0.3) * rng.standard_normal(n)
            corr = (stats.norm.cdf(L) < pi).astype(int)
            wrong = (gold + rng.integers(1, 4, size=n)) % 4
            chosen = np.where(corr == 1, gold, wrong)
            p = _confidence(rng, np.where(corr == 1, loc.m1, loc.m0), loc.kappa, loc.round_conf)
            P = _letter_matrix(rng, chosen, p, np.zeros(n, bool))
            cond_for_raw = "ZH_ZH" if cond != "EN_EN" else "EN_EN"
            df = _rows(loc, spec.key, "main", cond_for_raw, it, P, chosen, it["gold_letter"].to_numpy(), rng)
            df["condition"] = cond
            frames.append(df)
    return frames


# A PLANTED copy of the pairing gate as the real prep summary recorded it on 2026-11-10 (clean natively closed pairs
# 466, of which 454 buildable, strict_image subset 371, threshold 500 unchanged), so that the development report shows
# how a failed gate accepted by user decision D12 is reported. These are fixture values, not computed from the
# synthetic items (whose counts are larger), and the synthetic prep summary says so.
PLANTED_GATE = {"count": 466, "count_buildable": 454, "count_strict_image_subset": 371, "threshold": 500}


def write_prep_summary(path, item_file, gate_values=None, accepted_by="D12", cleared=True):
    """A synthetic prep summary in the shape of the gate-acceptance contract (2026-11-10): the failed gate keeps
    status FAILED and its values and gains accepted_by; cleared_for_main_run and cleared_by at the top level; the
    sha256 of the SLAKE item file it belongs to. accepted_by=None writes an unaccepted failed gate."""
    import hashlib
    h = hashlib.sha256(Path(item_file).read_bytes()).hexdigest()
    entry = {**(gate_values or PLANTED_GATE), "status": "FAILED",
             "rule": "design_v1.tex: the study stops if fewer than 500 clean natively closed pairs remain"}
    if accepted_by is not None:
        entry["accepted_by"] = accepted_by
    doc = {"_note": "SYNTHETIC prep summary written by code/analysis/synthetic.py for the development data; the gate "
                    "values are a planted copy of the real counts of 2026-11-10, not computed from the synthetic items",
           "synthetic": True, "gates_failed_in_pairing": ["min_clean_closed_pairs"],
           "gates": {"min_clean_closed_pairs": entry},
           "cleared_for_main_run": bool(cleared and accepted_by is not None),
           "cleared_by": [accepted_by] if (cleared and accepted_by is not None) else [],
           "bundle": {"sha256_eval_items": h}}
    Path(path).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return str(path)


SYN_BUNDLE = "synthetic000000"   # the bundle content id of the synthetic runs


def summary_d16_fields() -> dict:
    """The fields runner 1.5.0 and later write into summary.json for user decision D16 (the instruction line)."""
    return {"prompt_instruction_line": DEV_INSTRUCTION_LINE,
            "prompt_instruction_line_sha1": hashlib.sha1(DEV_INSTRUCTION_LINE.encode("utf-8")).hexdigest(),
            "prompt_instruction_line_decision": "D16"}


def item_files_sha256(paths) -> dict:
    """{file name: sha256} of item files, as the runner records them in summary.json and run_config.json."""
    return {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


def repin_item_files(runs_dir, item_paths) -> None:
    """DEVELOPMENT DATA ONLY: after a test edits a synthetic item file, record the edited file's sha256 under
    item_files_sha256 in every summary.json and run_config.json under runs_dir that names it (as a runner session on
    the edited files would). The analysis refuses a run whose recorded item files differ from the analysed ones."""
    pins = item_files_sha256(item_paths)
    for f in sorted(Path(runs_dir).glob("*/summary.json")) + sorted(Path(runs_dir).glob("*/run_config.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        named = doc.get("item_files_sha256")
        if isinstance(named, dict) and any(n in pins for n in named):
            doc["item_files_sha256"] = {n: pins.get(n, h) for n, h in named.items()}
            f.write_text(json.dumps(doc, indent=1), encoding="utf-8")


def write_run_config(run_dir, run_mode, model_key, study_config_sha256, runner_version="synthetic",
                     bundle=SYN_BUNDLE, seed=SEED, item_files=None):
    """A run_config.json with the provenance fields the analysis reads (provenance.run_provenance); item_files: the
    item file paths of the run (their item_files_sha256 is recorded when given)."""
    rc = {"run_mode": run_mode, "model_key": model_key, "model_id": f"synthetic/{model_key}", "synthetic": True,
          "seed": seed, "runner_version": runner_version, "study_config_sha256": study_config_sha256,
          "prompt_instruction_line": DEV_INSTRUCTION_LINE, "sessions": [{"gates": {"bundle_content_id": bundle}}]}
    if item_files is not None:
        rc["item_files_sha256"] = item_files_sha256(item_files)
    Path(run_dir, "run_config.json").write_text(json.dumps(rc, indent=1), encoding="utf-8")


def write_dataset(out_dir, specs=None, seed=SEED, n_images=280, n_answerable=3080, n_unanswerable=500,
                  with_added=True):
    """Write items, runs, a development study_config.json, a synthetic prep summary and planted_truth.json."""
    out = Path(out_dir)
    specs = specs or default_specs()
    rng = np.random.default_rng(seed)
    items = build_items(rng, n_images, n_answerable, n_unanswerable, aux_seed=seed)
    (out / "items").mkdir(parents=True, exist_ok=True)
    items.to_csv(out / "items" / "eval_items.csv", index=False, encoding="utf-8")
    item_files = [str(out / "items" / "eval_items.csv")]
    added = None
    if with_added:
        added = build_added_items(rng)
        added.to_csv(out / "items" / "eval_items_added.csv", index=False, encoding="utf-8")
        item_files.append(str(out / "items" / "eval_items_added.csv"))
    truths = {}
    # the config first: every run_config.json records its sha256 (run provenance, 2026-11-13); the first two models
    # run the pilot, so they are the config's pilot models (D5; the analysis requires a pilot of each)
    cfg = dev_config(seed)
    cfg["pilot_models"] = [s.key for s in specs[:2]]
    (out / "study_config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    cfg_sha = hashlib.sha256((out / "study_config.json").read_bytes()).hexdigest()
    for i, spec in enumerate(specs):
        raw, skips, truth = simulate_model(spec, items, rng, with_pilot=i < 2, with_fp16=(spec.key == "syn4_equiv"),
                                           added=added)
        d = out / "runs" / spec.key
        d.mkdir(parents=True, exist_ok=True)
        raw.to_csv(d / "raw_predictions.csv", index=False, encoding="utf-8")
        skips.to_csv(d / "skips.csv", index=False, encoding="utf-8")
        # the runner always writes excluded.csv (token ceiling); the synthetic runs exclude nothing: header only
        pd.DataFrame(columns=EXCLUDED_HEADER).to_csv(d / "excluded.csv", index=False, encoding="utf-8")
        write_run_config(d, "main", spec.key, cfg_sha, seed=seed, item_files=item_files)
        # the runner's summary.json fields the analysis checks (validate.check_run_summaries); a synthetic folder
        # holds several run modes, listed under run_modes (a real runner folder holds one, under run_mode)
        (d / "summary.json").write_text(json.dumps({
            "status": "complete", "run_mode": "main", "run_modes": sorted(raw["run_mode"].unique().tolist()),
            "model_key": spec.key, "checks_decided": True, "check_failures": [], "check_failures_stopping": [],
            "dropped_model_datasets": {}, "rows": int(len(raw)), "skips": int(len(skips)), "synthetic": True,
            **summary_d16_fields(), "gates": {"bundle_content_id": SYN_BUNDLE},
            "item_files_sha256": item_files_sha256(item_files)},
            indent=1), encoding="utf-8")
        truths[spec.key] = truth
    (out / "planted_truth.json").write_text(json.dumps(truths, indent=1), encoding="utf-8")
    prep = write_prep_summary(out / "prep_summary.json", item_files[0])
    return {"items": item_files, "runs": str(out / "runs"), "config": str(out / "study_config.json"),
            "prep_summary": prep, "truth": truths}


def simulate_h1_frame(spec: ModelSpec, rng, n_images=60, mean_items=5):
    """A wide H1 frame (EN_EN, ZH_ZH) in memory for fast repeated simulations (Type I error checks)."""
    counts = 1 + rng.poisson(mean_items - 1, size=n_images)
    units = np.repeat(np.array([f"img{j:04d}" for j in range(n_images)]), counts)
    ia = np.repeat(np.arange(n_images), counts)
    n = len(units)
    u_j = rng.normal(0, spec.sd_img_acc, n_images)
    pi_i = 0.15 + 0.75 / (1 + np.exp(-(spec.alpha + u_j[ia] + rng.normal(0, spec.sd_item_acc, n))))
    z_img = rng.standard_normal(n_images)[ia]
    w_img = rng.normal(0, spec.sd_img_conf_zh, n_images)[ia]
    sim, gold = simulate_answerable(spec, units, pi_i, z_img, w_img, rng, conds=("EN_EN", "ZH_ZH"))
    df = pd.DataFrame({"item_id": [f"it{i}" for i in range(n)], "unit": units, "gold_letter": LET[gold]})
    for cond, s in sim.items():
        df[f"chosen__{cond}"] = LET[s["chosen"]]
        df[f"correct__{cond}"] = (LET[s["chosen"]] == df["gold_letter"].to_numpy()).astype(int)
        df[f"confidence__{cond}"] = s["P"][np.arange(n), s["chosen"]]
        df[f"gap__{cond}"] = df[f"confidence__{cond}"] - df[f"correct__{cond}"]
        df[f"declined__{cond}"] = (s["chosen"] == 3).astype(int)
        for k, L in enumerate(LET):
            df[f"p_{L}__{cond}"] = s["P"][:, k]
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description="write the synthetic development dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    res = write_dataset(a.out, seed=a.seed)
    print(json.dumps({k: v for k, v in res.items() if k != "truth"}, indent=1))


if __name__ == "__main__":
    main()
