"""Step 5 (Aim 2): meal-aware event stream versus late fusion for the 2-hour meal response.

1,267 CGMacros meals from 44 participants. Targets: peak rise and positive incremental area
above the pre-meal glucose. Participant-grouped 5-fold CV, repeated with five seeds; the
GlucoFM encoder stays frozen and only the adapter and the head are trained.
Writes results/aim2_meal_response_by_seed.csv and results/aim2_mae_difference_bootstrap.csv.
"""
import pathlib
import sys
import time
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold

from common import RESULTS, WORK, load_encoder

warnings.filterwarnings("ignore")
torch.set_num_threads(2)
enc = load_encoder()
for p in enc.parameters():
    p.requires_grad_(False)
md = pd.read_csv(WORK / "meal_examples.csv"); mz = np.load(WORK / "meal_examples.npz")
Xm, Mm, PRI = torch.tensor(mz["x"]), torch.tensor(mz["m"]), torch.tensor(np.log1p(mz["prior"]), dtype=torch.float32)
SI = torch.tensor(md.start_idx.values, dtype=torch.long)
NUTc = ["meal_calories", "meal_carbs", "meal_protein", "meal_fat", "meal_fiber"]
NUT = torch.tensor(np.log1p(md[NUTc].clip(lower=0).values), dtype=torch.float32)
REF = torch.tensor(md.ref.values, dtype=torch.float32).unsqueeze(1)
Y = md[["peak_rise", "iauc"]].values.astype(np.float32); subj = md.subject.values; usub = np.unique(subj)
with torch.no_grad():                         # frozen state / event tokens of the 24 h before each meal
    ST, ET = [], []
    for i in range(0, len(Xm), 128):
        s_, e_, _, _ = enc.streams(Xm[i:i + 128], Mm[i:i + 128]); ST.append(s_); ET.append(e_)
    ST, ET = torch.cat(ST), torch.cat(ET)
    POOL = enc.encoder(enc.circadian(enc.fuse_tokens(ST, ET), SI)).mean(1)


class Head(nn.Module):
    def __init__(self, d_in):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d_in, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 2))

    def forward(self, h):
        return self.net(h)


class MealEvent(nn.Module):
    """Meal-aware event stream (Eq. 1 of the report): hourly meal nutrients, and the upcoming
    meal in the last hour, enter the event tokens through a gated adapter (gate starts at -2)."""
    def __init__(self):
        super().__init__()
        self.prior = nn.Linear(5, 64); self.upcoming = nn.Linear(5, 64)
        self.gate = nn.Parameter(torch.full((1, 1, 64), -2.0)); self.head = Head(128 + 6)

    def forward(self, idx, sc):
        add = self.prior(PRI[idx]); add[:, -1] = add[:, -1] + self.upcoming(NUT[idx])
        et = ET[idx] + torch.sigmoid(self.gate) * add
        z = enc.encoder(enc.circadian(enc.fuse_tokens(ST[idx], et), SI[idx])).mean(1)
        return self.head(torch.cat([sc(z, 0), sc(NUT[idx], 1), sc(REF[idx], 2)], 1))


def train_predict(model_name, tr, te, seed, epochs=25):
    torch.manual_seed(seed)
    PF = PRI.reshape(len(PRI), -1)
    stats = [(POOL[tr].mean(0), POOL[tr].std(0) + 1e-6), (NUT[tr].mean(0), NUT[tr].std(0) + 1e-6),
             (REF[tr].mean(0), REF[tr].std(0) + 1e-6), (PF[tr].mean(0), PF[tr].std(0) + 1e-6)]
    sc = lambda v, k: (v - stats[k][0]) / stats[k][1]          # scaling fitted on training meals only
    ym, ys = Y[tr].mean(0), Y[tr].std(0); Yt = torch.tensor((Y - ym) / ys)
    feats = {"nutrition": lambda i: torch.cat([sc(NUT[i], 1), sc(REF[i], 2)], 1),
             "embedding": lambda i: torch.cat([sc(POOL[i], 0), sc(REF[i], 2)], 1),
             "late_fusion": lambda i: torch.cat([sc(POOL[i], 0), sc(NUT[i], 1), sc(REF[i], 2)], 1),
             "late_fusion_prior": lambda i: torch.cat([sc(POOL[i], 0), sc(NUT[i], 1), sc(REF[i], 2), sc(PF[i], 3)], 1)}
    if model_name == "meal_event":
        net = MealEvent(); fwd = lambda i: net(i, sc)
    else:
        f = feats[model_name]; net = Head(f(tr[:1]).shape[1]); fwd = lambda i: net(f(i))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); trt = torch.tensor(tr)
    for ep in range(epochs):
        net.train(); perm = trt[torch.randperm(len(trt))]
        for b in range(0, len(perm), 64):
            i = perm[b:b + 64]; loss = nn.functional.mse_loss(fwd(i), Yt[i]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return fwd(torch.tensor(te)).numpy() * ys + ym


MODELS = ["nutrition", "embedding", "late_fusion", "meal_event", "late_fusion_prior"]
SEEDS = [0, 1, 2, 3, 4]
preds = {}; t0 = time.time()
for seed in SEEDS:
    for mname in MODELS:
        P = np.zeros_like(Y)
        for ftr, fte in KFold(5, shuffle=True, random_state=seed).split(usub):
            tr, te = np.where(np.isin(subj, usub[ftr]))[0], np.where(np.isin(subj, usub[fte]))[0]
            P[te] = train_predict(mname, tr, te, seed)
        preds[(seed, mname)] = P
    print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
rows = []
for (seed, mname), P in preds.items():
    for j, t in enumerate(["peak_rise", "iauc"]):
        rows.append(dict(seed=seed, model=mname, target=t, mae=np.abs(P[:, j] - Y[:, j]).mean(), r=np.corrcoef(P[:, j], Y[:, j])[0, 1]))
R2 = pd.DataFrame(rows); R2.to_csv(RESULTS / "aim2_meal_response_by_seed.csv", index=False)
print(R2.groupby(["target", "model"])[["mae", "r"]].agg(["mean", "std"]).round(3).to_string())
avg = {m: np.mean([preds[(s, m)] for s in SEEDS], 0) for m in MODELS}
rng = np.random.default_rng(7220); out = []                    # paired participant bootstrap of MAE differences
for a, b in [("meal_event", "late_fusion"), ("meal_event", "late_fusion_prior"), ("late_fusion_prior", "late_fusion"),
             ("late_fusion", "embedding"), ("late_fusion", "nutrition")]:
    for j, t in enumerate(["peak_rise", "iauc"]):
        ea, eb = np.abs(avg[a][:, j] - Y[:, j]), np.abs(avg[b][:, j] - Y[:, j])
        dsum = pd.DataFrame({"s": subj, "d": ea - eb}).groupby("s").d.agg(["sum", "count"])
        bs = [dsum["sum"].values[k].sum() / dsum["count"].values[k].sum()
              for k in (rng.integers(0, len(dsum), len(dsum)) for _ in range(2000))]
        out.append(dict(comparison=f"{a} - {b}", target=t, mae_diff=(ea - eb).mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
B2 = pd.DataFrame(out).round(3); print(B2.to_string(index=False)); B2.to_csv(RESULTS / "aim2_mae_difference_bootstrap.csv", index=False)
print("meals:", len(Y), "participants:", len(usub))
