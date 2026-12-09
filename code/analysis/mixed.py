"""Secondary analysis that enters no test: a mixed-effects logistic model of correctness with a random intercept
for each image (design_v1.tex, Validation and sensitivity analyses, last paragraph).

Fitted with statsmodels BinomialBayesMixedGLM by variational Bayes (the only mixed logistic model in the pinned
environment); the fixed effects are z_Q, z_A and z_Q z_A coded -1/+1 as in the sign table. Posterior means and
standard deviations are reported as descriptions, on the logit scale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from .config import CONDITIONS

ZQ = {"EN_EN": -1, "EN_ZH": -1, "ZH_EN": 1, "ZH_ZH": 1}
ZA = {"EN_EN": -1, "EN_ZH": 1, "ZH_EN": -1, "ZH_ZH": 1}


def mixed_logistic(h2w) -> dict:
    long = []
    for c in CONDITIONS:
        long.append(pd.DataFrame({"c": h2w[f"correct__{c}"].astype(int).to_numpy(), "zQ": ZQ[c], "zA": ZA[c],
                                  "image": h2w["unit"].to_numpy()}))
    df = pd.concat(long, ignore_index=True)
    df["zQzA"] = df["zQ"] * df["zA"]
    model = BinomialBayesMixedGLM.from_formula("c ~ zQ + zA + zQzA", {"image": "0 + C(image)"}, df)
    fit = model.fit_vb()
    names = list(model.exog_names)
    out = {"method": "statsmodels BinomialBayesMixedGLM.fit_vb (variational Bayes), random intercept per image",
           "n_rows": int(len(df)), "n_images": int(df["image"].nunique()), "fixed_effects": {}}
    for nm, mu, sd in zip(names, fit.fe_mean, fit.fe_sd):
        out["fixed_effects"][nm] = {"posterior_mean": float(mu), "posterior_sd": float(sd)}
    out["image_sd_log"] = {"posterior_mean": float(fit.vcp_mean[0]), "posterior_sd": float(fit.vcp_sd[0])}
    out["image_sd"] = float(np.exp(fit.vcp_mean[0]))
    out["note"] = "enters no test; logit-scale coefficients are half the difference between levels (coding -1/+1)"
    return out
