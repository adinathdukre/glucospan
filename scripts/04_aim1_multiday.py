"""Step 4 (Aim 1): does a day-level encoder over consecutive days beat the mean of day embeddings?

Task: HbA1c >= 5.7% for the 44 CGMacros participants with at least seven valid days.
Each run of K consecutive days gives one prediction; a participant's score is the mean over
their runs. Participant-level stratified 5-fold CV, repeated with five seeds.
Writes results/aim1_multiday_auroc_by_seed.csv and results/aim1_dayenc_bootstrap.csv.
"""
import pathlib
import sys
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import RESULTS, WORK, daily_summaries, load_encoder

warnings.filterwarnings("ignore")
torch.set_num_threads(2)

d = np.load(WORK / "cgmacros_days.npz"); X, M, S, D = d["x"], d["m"], d["subj"], d["date"]
emb_file = WORK / "cgmacros_day_emb.npy"
if not emb_file.exists():                     # frozen GlucoFM day embeddings
    enc = load_encoder()
    with torch.no_grad():
        E = torch.cat([enc.embed(torch.tensor(X[i:i + 128]), torch.tensor(M[i:i + 128]),
                                 torch.zeros(len(X[i:i + 128]), dtype=torch.long)) for i in range(0, len(X), 128)]).numpy()
    np.save(emb_file, E)
E = np.load(emb_file)
F = np.array([daily_summaries(X[i], M[i]) for i in range(len(X))])
lab = pd.read_csv(WORK / "cgmacros_labels.csv").set_index("subject")
cnt = pd.Series(S).value_counts()
subs = np.array(sorted(cnt[cnt >= 7].index)); y_sub = lab.loc[subs, "dysgly"].values
print("participants with >=7 valid days:", len(subs), "of", len(cnt), "| HbA1c>=5.7:", int(y_sub.sum()))
order = {s: np.argsort(D[S == s]) for s in subs}


def windows(K):
    """All runs of K consecutive valid days per participant."""
    out = []
    for s in subs:
        idx = np.where(S == s)[0][order[s]]
        for j in range(0, len(idx) - K + 1):
            out.append((s, idx[j:j + K]))
    return out


class DayEncoder(nn.Module):
    """One-layer Transformer over K frozen day embeddings, attention pooling, logistic output."""
    def __init__(self, d_in=128, d=64, kmax=7):
        super().__init__()
        self.inp = nn.Linear(d_in, d); self.pos = nn.Parameter(torch.zeros(1, kmax, d))
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True, norm_first=True), 1,
                                        enable_nested_tensor=False)
        self.att = nn.Linear(d, 1); self.out = nn.Linear(d, 1)

    def forward(self, z):
        h = self.tf(self.inp(z) + self.pos[:, :z.shape[1]])
        a = torch.softmax(self.att(h), 1)
        return self.out((a * h).sum(1)).squeeze(-1)


def fit_dayenc(Ztr, ytr, seed, epochs=60):
    torch.manual_seed(seed); net = DayEncoder(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    Zt, yt = torch.tensor(Ztr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    pw = torch.tensor((1 - ytr.mean()) / max(ytr.mean(), 1e-6))
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Zt))
        for b in range(0, len(Zt), 64):
            i = perm[b:b + 64]; loss = nn.functional.binary_cross_entropy_with_logits(net(Zt[i]), yt[i], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net


SEEDS, KS = [0, 1, 2, 3, 4], [1, 3, 5, 7]
res, subj_scores = [], {}
for K in KS:
    win = windows(K); ws = np.array([w[0] for w in win]); wi = np.stack([w[1] for w in win])
    for seed in SEEDS:
        sc = {m: np.full(len(subs), np.nan) for m in ["mean", "dayenc", "summary"]}
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(subs, y_sub):
            trm, tem = np.isin(ws, subs[tr]), np.isin(ws, subs[te]); ytr_w = lab.loc[ws[trm], "dysgly"].values
            Zm = E[wi].mean(1); ss = StandardScaler().fit(Zm[trm])            # mean of K days -> logistic (C = 1)
            pm = LogisticRegression(C=1.0, max_iter=2000).fit(ss.transform(Zm[trm]), ytr_w).predict_proba(ss.transform(Zm[tem]))[:, 1]
            Fm = F[wi].mean(1); sf = StandardScaler().fit(Fm[trm])            # five CGM summaries -> logistic
            pf = LogisticRegression(C=1.0, max_iter=2000).fit(sf.transform(Fm[trm]), ytr_w).predict_proba(sf.transform(Fm[tem]))[:, 1]
            tri = np.unique(wi[trm]); mu, sd = E[tri].mean(0), E[tri].std(0) + 1e-6
            Zs = (E[wi] - mu) / sd; net = fit_dayenc(Zs[trm], ytr_w, seed)  # day-level encoder
            with torch.no_grad():
                pdn = torch.sigmoid(net(torch.tensor(Zs[tem], dtype=torch.float32))).numpy()
            for s in subs[te]:
                k = ws[tem] == s; j = np.where(subs == s)[0][0]
                sc["mean"][j], sc["dayenc"][j], sc["summary"][j] = pm[k].mean(), pdn[k].mean(), pf[k].mean()
        for mname, v in sc.items():
            assert not np.isnan(v).any(), (K, seed, mname)
            res.append(dict(K=K, seed=seed, model=mname, auroc=roc_auc_score(y_sub, v))); subj_scores[(K, seed, mname)] = v
R = pd.DataFrame(res); R.to_csv(RESULTS / "aim1_multiday_auroc_by_seed.csv", index=False)
print("windows per K:", {K: len(windows(K)) for K in KS})
print(R.groupby(["K", "model"]).auroc.agg(["mean", "std"]).unstack("model").round(3).to_string())
rng = np.random.default_rng(7220); boot = []                                  # paired participant bootstrap
for K in KS:
    for other in ["mean", "summary"]:
        a = np.mean([subj_scores[(K, s, "dayenc")] for s in SEEDS], 0); b = np.mean([subj_scores[(K, s, other)] for s in SEEDS], 0)
        diffs = []
        for _ in range(2000):
            i = rng.integers(0, len(subs), len(subs))
            if y_sub[i].min() == y_sub[i].max():
                continue
            diffs.append(roc_auc_score(y_sub[i], a[i]) - roc_auc_score(y_sub[i], b[i]))
        boot.append(dict(K=K, comparison=f"dayenc - {other}", diff=roc_auc_score(y_sub, a) - roc_auc_score(y_sub, b),
                         lo=np.percentile(diffs, 2.5), hi=np.percentile(diffs, 97.5)))
B = pd.DataFrame(boot).round(3); print(B.to_string(index=False)); B.to_csv(RESULTS / "aim1_dayenc_bootstrap.csv", index=False)
