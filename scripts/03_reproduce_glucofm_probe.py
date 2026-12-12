"""Step 3: reproduction check of GlucoFM on CGMacros, following the paper's probe protocol.

Protocol (GlucoFM, Appendix D.1): frozen encoder, embeddings of non-overlapping 24-hour
windows, one logistic regression (L2, lbfgs, max_iter 1000) on standardised embeddings,
5-fold subject-grouped cross-validation repeated for 10 iterations, every held-out window
predicted on its own, ROC-AUC and PR-AUC over the held-out windows of each fold
(macro one-vs-rest for the 3-class task), averaged over the 50 folds.

Labels follow the CGMacros clinical table (bio.csv):
  diabetes (3 class)    HbA1c < 5.7 / 5.7-6.4 / >= 6.5 %
  insulin resistance    HOMA-IR = insulin x fasting glucose / 405 > 2.9
  hyperlipidemia        total cholesterol >= 240, LDL >= 160 or triglycerides >= 200 mg/dL
  obesity               BMI >= 30

The paper's values (GlucoFM Table 3, CGMacros) are printed next to ours. The same probe on
five daily CGM summaries is reported as a reference.
Writes results/reproduction_glucofm_cgmacros.csv.
"""
import pathlib
import sys
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import CGMACROS, RESULTS, WORK, daily_summaries, load_encoder

warnings.filterwarnings("ignore")
torch.set_num_threads(2)

# GlucoFM paper, Table 3, CGMacros rows (PR-AUC, ROC-AUC, in %)
PAPER = {"diabetes_3class": (65.9, 78.7), "insulin_resistance": (91.9, 81.2),
         "hyperlipidemia": (36.1, 54.7), "obesity": (64.9, 62.6)}

# ---- labels
b = pd.read_csv(CGMACROS / "bio.csv"); b.columns = [c.strip() for c in b.columns]
num = lambda c: pd.to_numeric(b[c], errors="coerce")
a1c, ins, fpg = num("A1c PDL (Lab)"), num("Insulin"), num("Fasting GLU - PDL (Lab)")
tc, ldl, tg, bmi = num("Cholesterol"), num("LDL (Cal)"), num("Triglycerides"), num("BMI")
lab = pd.DataFrame({"subject": b.subject.astype(int)})
lab["diabetes_3class"] = np.select([a1c < 5.7, (a1c >= 5.7) & (a1c < 6.5), a1c >= 6.5], [0, 1, 2], default=-1)
homa = ins * fpg / 405.0
lab["insulin_resistance"] = np.where(homa.notna(), (homa > 2.9).astype(int), -1)
known = tc.notna() | ldl.notna() | tg.notna()
lab["hyperlipidemia"] = np.where(known, ((tc >= 240) | (ldl >= 160) | (tg >= 200)).astype(int), -1)
lab["obesity"] = np.where(bmi.notna(), (bmi >= 30).astype(int), -1)
lab = lab.set_index("subject")

# ---- frozen day embeddings and daily summaries
d = np.load(WORK / "cgmacros_days.npz"); X, M, S = d["x"], d["m"], d["subj"]
enc = load_encoder()
with torch.no_grad():
    E = torch.cat([enc.embed(torch.tensor(X[i:i + 128]), torch.tensor(M[i:i + 128]),
                             torch.zeros(len(X[i:i + 128]), dtype=torch.long)) for i in range(0, len(X), 128)]).numpy()
np.save(WORK / "cgmacros_day_emb.npy", E)
F = np.array([daily_summaries(X[i], M[i]) for i in range(len(X))])


def probe(Z, y, groups, n_splits=5, n_iters=10, seed=0):
    """GlucoFM App. D.1 probe; returns mean ROC-AUC and PR-AUC (in %) over all folds,
    the SD across the n_iters fold permutations, and the number of usable folds."""
    classes = np.unique(y); uniq = np.unique(groups); rocs, prs, it_roc, it_pr = [], [], [], []
    for it in range(n_iters):
        n0 = len(rocs)
        perm = np.random.default_rng(seed + it).permutation(len(uniq))
        remap = dict(zip(uniq, perm)); g = np.array([remap[s] for s in groups])
        for tr, te in GroupKFold(n_splits=n_splits).split(Z, y, groups=g):
            if len(np.unique(y[tr])) < len(classes) or len(np.unique(y[te])) < 2:
                continue
            sc = StandardScaler().fit(Z[tr])
            clf = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=seed).fit(sc.transform(Z[tr]), y[tr])
            p = clf.predict_proba(sc.transform(Z[te]))
            if len(classes) == 2:
                rocs.append(roc_auc_score(y[te], p[:, 1])); prs.append(average_precision_score(y[te], p[:, 1]))
            else:
                present = [k for k, c in enumerate(classes) if (y[te] == c).any()]
                oh = (y[te][:, None] == classes[None, :]).astype(int)
                rocs.append(roc_auc_score(oh[:, present], p[:, present], average="macro", multi_class="ovr"))
                prs.append(average_precision_score(oh[:, present], p[:, present], average="macro"))
        it_roc.append(np.mean(rocs[n0:])); it_pr.append(np.mean(prs[n0:]))
    return (100 * np.mean(rocs), 100 * np.mean(prs), len(rocs),
            100 * np.std(it_roc, ddof=1), 100 * np.std(it_pr, ddof=1))


rows = []
for task, (pr_paper, roc_paper) in PAPER.items():
    y_all = lab.loc[S, task].values; keep = y_all >= 0
    y, grp = y_all[keep], S[keep]
    roc, pr, nf, roc_sd, pr_sd = probe(E[keep], y, grp)
    roc_s, pr_s, _, roc_s_sd, pr_s_sd = probe(F[keep], y, grp)
    rows.append(dict(task=task, subjects=len(np.unique(grp)), windows=int(keep.sum()), folds=nf,
                     paper_roc=roc_paper, ours_roc=round(roc, 1), ours_roc_sd=round(roc_sd, 1),
                     summaries_roc=round(roc_s, 1), summaries_roc_sd=round(roc_s_sd, 1),
                     paper_pr=pr_paper, ours_pr=round(pr, 1), ours_pr_sd=round(pr_sd, 1),
                     summaries_pr=round(pr_s, 1), summaries_pr_sd=round(pr_s_sd, 1)))
R = pd.DataFrame(rows)
R.to_csv(RESULTS / "reproduction_glucofm_cgmacros.csv", index=False)
print(R.to_string(index=False))
