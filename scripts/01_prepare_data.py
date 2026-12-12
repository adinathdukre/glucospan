"""Step 1: build the 24-hour windows, labels and meal-response examples.

Pretraining corpus: CGM-JEPA public corpus + BIG IDEAs Dexcom files (CGMacros is never used here).
Evaluation: CGMacros Dexcom series (one value per 5-minute slot), lab HbA1c and logged meals.

Writes to work/: pretrain_windows.npz, cgmacros_days.npz, cgmacros_labels.csv,
meal_examples.npz, meal_examples.csv.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from common import CGMACROS, NUT, PRETRAIN, WORK, day_windows

# ---- pretraining corpus
co = pd.read_csv(PRETRAIN / "cgm_initial_cohort.csv")
PX, PM, PS = [], [], []
for s, grp in co.groupby("subject"):
    for dt, x, m in day_windows(grp.timestamp, grp.glucose_value):
        PX.append(x); PM.append(m); PS.append("co_" + str(s))
for f in sorted((PRETRAIN / "big_ideas").glob("Dexcom_*.csv")):
    d = pd.read_csv(f); d = d[d["Event Type"] == "EGV"]
    g = pd.to_numeric(d["Glucose Value (mg/dL)"].replace({"Low": 40, "High": 400}), errors="coerce")
    for dt, x, m in day_windows(d["Timestamp (YYYY-MM-DDThh:mm:ss)"], g):
        PX.append(x); PM.append(m); PS.append("bi_" + f.stem[-3:])
PX, PM, PS = np.stack(PX), np.stack(PM), np.array(PS)
np.savez_compressed(WORK / "pretrain_windows.npz", x=PX, m=PM, subj=PS)
print("pretrain windows:", len(PX), "subjects:", len(set(PS)), "observed:", round(float(PM.mean()), 3),
      "| BIG IDEAs windows:", int(np.char.startswith(PS, "bi_").sum()))

# ---- CGMacros day windows and labels (the release interpolates to 1 min; keep one value per 5-min slot)
bio = pd.read_csv(CGMACROS / "bio.csv")
a1c = dict(zip(bio.subject.astype(int), bio["A1c PDL (Lab)"].astype(float)))
DX, DM, DS, DD = [], [], [], []
for sd in sorted(CGMACROS.glob("CGMacros-0*")):
    sid = int(sd.name[-3:]); d = pd.read_csv(sd / f"{sd.name}.csv"); d["t"] = pd.to_datetime(d.Timestamp)
    d5 = d[d.t.dt.minute % 5 == 0]
    for dt, x, m in day_windows(d5.t, d5["Dexcom GL"]):
        DX.append(x); DM.append(m); DS.append(sid); DD.append(dt)
DX, DM, DS = np.stack(DX), np.stack(DM), np.array(DS); DD = np.array(DD, dtype="datetime64[D]")
np.savez_compressed(WORK / "cgmacros_days.npz", x=DX, m=DM, subj=DS, date=DD.astype(str))
lab = pd.DataFrame({"subject": list(a1c), "a1c": list(a1c.values())})
lab["dysgly"] = (lab.a1c >= 5.7).astype(int)
lab.to_csv(WORK / "cgmacros_labels.csv", index=False)
print("CGMacros day windows:", len(DX), "subjects:", len(set(DS)),
      "days/subject median:", int(pd.Series(DS).value_counts().median()), "observed:", round(float(DM.mean()), 3))
print("labels: n =", len(lab), "HbA1c>=5.7:", int(lab.dysgly.sum()))

# ---- meal-response examples: 24 h before each meal, 2-h response after it
rows, XW, MW, PF = [], [], [], []
for sd in sorted(CGMACROS.glob("CGMacros-0*")):
    sid = int(sd.name[-3:]); d = pd.read_csv(sd / f"{sd.name}.csv"); d["t"] = pd.to_datetime(d.Timestamp)
    d5 = d[(d.t.dt.minute % 5 == 0) & d["Dexcom GL"].between(39, 401)]
    t0 = d.t.min().normalize(); nslot = int((d.t.max() - t0).total_seconds() // 300) + 1
    g = np.zeros(nslot, np.float32); mk = np.zeros(nslot, np.float32)
    k = ((d5.t - t0).dt.total_seconds() // 300).astype(int).values
    g[k] = d5["Dexcom GL"].values; mk[k] = 1
    ml = d[d["Meal Type"].notna()].copy()
    ml[NUT] = ml[NUT].apply(pd.to_numeric, errors="coerce").fillna(0)
    ml["slot"] = ((ml.t - t0).dt.total_seconds() // 300).astype(int)
    mealgrid = np.zeros((nslot, 5), np.float32)
    for _, r in ml.iterrows():
        mealgrid[r.slot] += r[NUT].values.astype(np.float32)
    sl = ml.slot.values
    for r in ml.itertuples():
        s = r.slot
        if s < 288 or s + 24 >= nslot: continue                      # need 24 h before and 2 h after
        if r.Calories < 10: continue                                  # meals of at least 10 kcal
        if ((sl > s) & (sl <= s + 24)).any(): continue                # no other meal within 2 h
        pre = np.where(mk[s - 3:s + 1] > 0)[0]
        if len(pre) == 0: continue                                    # pre-meal reading within 15 min
        ref = g[s - 3:s + 1][pre[-1]]
        post_m = mk[s:s + 25]
        if post_m.mean() < 0.8: continue                              # >= 80% coverage after the meal
        post = g[s:s + 25].copy(); tt = np.arange(25) * 5 / 60.0
        o = post_m > 0
        rise = post[o] - ref
        peak = float(rise.max()); iauc = float(np.trapezoid(np.clip(rise, 0, None), tt[o]))
        xw, mw = g[s - 288:s].copy(), mk[s - 288:s].copy()
        if mw.mean() < 0.7: continue                                  # >= 70% coverage in the 24 h before
        st = t0 + pd.Timedelta(minutes=5 * (s - 288))
        start_idx = int((st.hour * 60 + st.minute) // 5)
        pf = mealgrid[s - 288:s].reshape(24, 12, 5).sum(1)            # prior meals per hourly patch
        rows.append(dict(subject=sid, start_idx=start_idx, ref=float(ref), peak_rise=peak, iauc=iauc,
                         **{f"meal_{c.lower()}": float(getattr(r, c)) for c in NUT}))
        XW.append(xw); MW.append(mw); PF.append(pf)
meal_df = pd.DataFrame(rows)
np.savez_compressed(WORK / "meal_examples.npz", x=np.stack(XW), m=np.stack(MW), prior=np.stack(PF))
meal_df.to_csv(WORK / "meal_examples.csv", index=False)
print("meal examples:", len(meal_df), "subjects:", meal_df.subject.nunique(),
      "per subject median:", int(meal_df.subject.value_counts().median()))
