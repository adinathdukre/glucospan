"""Shared paths and helpers for the CBIO7401 GlucoFM extension experiments.

Paths can be changed with environment variables:
    CBIO7401_DATA   folder with data_pretrain/ and data_cgmacros/ (default: ./data_raw)
    CBIO7401_WORK   folder for intermediate files (default: ./work)
"""
from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = pathlib.Path(os.environ.get("CBIO7401_DATA", ROOT / "data_raw"))
WORK = pathlib.Path(os.environ.get("CBIO7401_WORK", ROOT / "work"))
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for p in (WORK, RESULTS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)

CGMACROS = DATA / "data_cgmacros" / "CGMacros"
PRETRAIN = DATA / "data_pretrain"

if str(ROOT) not in sys.path:          # makes `import glucofm` work from any folder
    sys.path.insert(0, str(ROOT))

NUT = ["Calories", "Carbs", "Protein", "Fat", "Fiber"]


def day_windows(ts, g, min_cov: float = 0.7):
    """Calendar-day windows on a 5-minute grid.

    ts: timestamps, g: glucose (mg/dL). Readings outside 39-401 mg/dL are dropped.
    Returns a list of (date, x[288], m[288]) for days with at least `min_cov` of the
    288 slots observed; x is 0 where m is 0.
    """
    df = pd.DataFrame({"t": pd.to_datetime(ts), "g": g}).dropna()
    df = df[(df.g >= 39) & (df.g <= 401)]
    df["slot"] = (df.t.dt.hour * 60 + df.t.dt.minute) // 5
    df["date"] = df.t.dt.normalize()
    agg = df.groupby(["date", "slot"]).g.mean().reset_index()
    out = []
    for dt, grp in agg.groupby("date"):
        x = np.zeros(288, np.float32)
        m = np.zeros(288, np.float32)
        x[grp.slot.values] = grp.g.values
        m[grp.slot.values] = 1
        if m.mean() >= min_cov:
            out.append((dt, x, m))
    return out


def daily_summaries(x, m):
    """Five classical CGM summaries of one day: mean, SD, CV, time in 70-180, time above 180."""
    v = x[m > 0]
    return [v.mean(), v.std(), v.std() / v.mean(), ((v >= 70) & (v <= 180)).mean(), (v > 180).mean()]


def load_encoder():
    """Frozen GlucoFM encoder from scripts/02_pretrain.py."""
    import torch
    from glucofm.config import Config
    from glucofm.model import GlucoFMEncoder

    enc = GlucoFMEncoder(Config())
    enc.load_state_dict(torch.load(WORK / "glucofm_encoder_public.pt", weights_only=False)["online"])
    enc.eval()
    return enc
