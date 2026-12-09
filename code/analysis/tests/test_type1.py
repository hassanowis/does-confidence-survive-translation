"""Type I error of the image-level tests over repeated null simulations (reduced resample counts).

Null data have image clustering in both correctness and the gap, so the item-level t-test is expected to be too
liberal while the image-level test holds its level. Bands are 3 binomial standard errors around 0.05.
"""
import numpy as np
import pytest

from analysis.hypotheses import h1a, h1b, h1c
from analysis.stats_core import ImageBootstrap, cluster_mean_test, iid_mean_test, tost
from analysis.synthetic import ModelSpec, simulate_h1_frame

NULL = ModelSpec("null_type1", sd_img_conf_zh=0.07, m1=0.57, m0=0.37, rho_img=0.3, rho_item=0.5)
N_IMAGES, MEAN_ITEMS = 40, 12


def _band(R, p=0.05, k=3.0):
    se = np.sqrt(p * (1 - p) / R)
    return p - k * se, p + k * se


def test_type1_cluster_t_and_tost_boundary():
    rng = np.random.default_rng(20261109)
    R = 1200
    rej_cluster = rej_item = 0
    for _ in range(R):
        df = simulate_h1_frame(NULL, rng, n_images=N_IMAGES, mean_items=MEAN_ITEMS)
        d = (df["gap__ZH_ZH"] - df["gap__EN_EN"]).to_numpy()
        rej_cluster += cluster_mean_test(d, df["unit"].to_numpy())["p"] < 0.05
        rej_item += iid_mean_test(d)["p"] < 0.05
    lo, hi = _band(R)
    rate_c, rate_i = rej_cluster / R, rej_item / R
    print(f"H1b cluster t Type I {rate_c:.4f} (band {lo:.4f}-{hi:.4f}); item-level t {rate_i:.4f}")
    assert lo <= rate_c <= hi
    assert rate_i > rate_c  # ignoring images inflates the error rate under clustering

    # TOST at the margin: mu_d = +0.05 exactly (gap contrast planted, no accuracy change)
    edge = ModelSpec("tost_edge", q_g=0.025, a_g=0.025, sd_img_conf_zh=0.07, m1=0.57, m0=0.37, rho_img=0.3, rho_item=0.5)
    rej_eq = 0
    R2 = 800
    for _ in range(R2):
        df = simulate_h1_frame(edge, rng, n_images=N_IMAGES, mean_items=MEAN_ITEMS)
        d = (df["gap__ZH_ZH"] - df["gap__EN_EN"]).to_numpy()
        t = cluster_mean_test(d, df["unit"].to_numpy())
        rej_eq += tost(t["mean"], t["se"], t["df"], 0.05)["p_equivalence"] < 0.05
    lo2, hi2 = _band(R2)
    print(f"TOST rejection at mu_d = delta: {rej_eq / R2:.4f} (band {lo2:.4f}-{hi2:.4f})")
    assert rej_eq / R2 <= hi2


def test_type1_bootstrap_tests_h1a_h1c():
    # NULL above adds an image effect to confidence in Chinese only, which makes ZH confidence noisier and so truly
    # lowers the ZH AUROC: it is null for mu_d and accuracy but NOT for H1c. The bootstrap tests therefore use a
    # spec that is symmetric between the languages. (Checked separately: J=200 gives 0.0475 for H1c, J=40 0.075.)
    sym = ModelSpec("null_sym", sd_img_conf_zh=0.0, m1=0.57, m0=0.37, rho_img=0.3, rho_item=0.5)
    rng = np.random.default_rng(777)
    R = 400
    B = 300
    rej_a = rej_c = rej_mc = 0
    for r in range(R):
        df = simulate_h1_frame(sym, rng, n_images=100, mean_items=8)
        units = sorted(df["unit"].unique())
        bt = ImageBootstrap(units, B, seed=1000 + r)
        uidx = bt.unit_index(df["unit"])
        ra, _ = h1a(df, bt, uidx)
        rc, _ = h1c(df, bt, uidx, chunk=B)
        rej_a += ra["p_boot"] < 0.05
        rej_mc += ra["mcnemar"]["p"] < 0.05
        rej_c += rc["p_boot"] < 0.05
    lo, hi = _band(R)
    print(f"H1a image bootstrap {rej_a / R:.4f}, McNemar {rej_mc / R:.4f}, H1c AUROC bootstrap {rej_c / R:.4f} "
          f"(band {lo:.4f}-{hi:.4f})")
    assert lo <= rej_a / R <= hi
    assert lo <= rej_c / R <= hi
