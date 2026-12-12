"""Figures for the report: method overview, GlucoFM reproduction, and the two GlucoSpan modules.

Reads results/*.csv written by scripts 02-05 and a few work/ arrays (for the small
real-data thumbnails in the overview). Writes PNGs to figures/.

    python scripts/06_make_figures.py
"""
from __future__ import annotations

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from common import WORK, RESULTS, FIGURES

# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arimo", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
})
INK, MID, LIGHT, FAINT = "#222222", "#6b6b6b", "#bdbdbd", "#ececec"
STATE, EVENT, MEAL, NEW = "#2c6fb7", "#e08a1e", "#2f9e6e", "#7b3fa0"   # Okabe-Ito-like, colour-blind safe

# ===================================================================== Fig. 1 - overview
W, H = 6.6, 4.66
fig = plt.figure(figsize=(W, H))
cv = fig.add_axes([0, 0, 1, 1]); cv.set_xlim(0, W); cv.set_ylim(0, H); cv.axis("off")


def inset(x, y, w, h):
    """An axes at canvas position (inches), without frame."""
    a = fig.add_axes([x / W, y / H, w / W, h / H]); a.axis("off"); return a


def block(x, y, w, h, title, sub=None, kind="std"):
    """A small block. kind: std (thin grey), frozen (dashed grey), new (trained here)."""
    ec = {"std": MID, "frozen": MID, "new": NEW}[kind]
    ls = "--" if kind == "frozen" else "-"
    lw = 0.9 if kind == "new" else 0.6
    cv.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="white", ec=ec, lw=lw, ls=ls, zorder=2))
    cv.text(x + w / 2, y + h - 0.06, title, ha="center", va="top", fontsize=7.4,
            color=NEW if kind == "new" else INK, fontweight="bold", linespacing=1.05, zorder=3)
    if sub:
        cv.text(x + w / 2, y + 0.05, sub, ha="center", va="bottom", fontsize=6.8, color=MID, zorder=3)
    # drawing area for the thumbnail
    return x + 0.07, y + (0.19 if sub else 0.07), w - 0.14, h - 0.47 - (0.12 if sub else 0)


def arrow(x0, y0, x1, y1, color=INK, ls="-", lw=0.7, rad=0.0):
    cv.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                 color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))


def row_heading(y, letter, text):
    cv.text(0.06, y, letter, fontsize=9, fontweight="bold", va="center", color=INK)
    cv.text(0.24, y, text, fontsize=7.6, va="center", color=INK)


def causal_gauss(x, m, sigma=5.04, radius=15):
    k = np.exp(-0.5 * (np.arange(radius + 1) / sigma) ** 2)[::-1]
    num = np.convolve(np.r_[np.zeros(radius), x * m], k, "valid")
    den = np.convolve(np.r_[np.zeros(radius), m.astype(float)], k, "valid")
    return num / np.maximum(den, 1e-6)


def cells(ax, vals, cmap, vmin=None, vmax=None, hatch_mask=None, edge="white"):
    vals = np.atleast_2d(vals)
    ax.imshow(vals, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    r, c = vals.shape
    for i in range(r + 1):
        ax.axhline(i - 0.5, color=edge, lw=0.5)
    for j in range(c + 1):
        ax.axvline(j - 0.5, color=edge, lw=0.5)
    if hatch_mask is not None:
        for j in np.where(hatch_mask)[0]:
            ax.add_patch(Rectangle((j - 0.5, -0.5), 1, r, fc=FAINT, ec="white", lw=0.5, hatch="////"))
    ax.set_xlim(-0.5, c - 0.5); ax.set_ylim(r - 0.5, -0.5)


# real data for the thumbnails
pre = np.load(WORK / "pretrain_windows.npz")
cgm = np.load(WORK / "cgmacros_days.npz")
meal = np.load(WORK / "meal_examples.npz"); meal_tab = pd.read_csv(WORK / "meal_examples.csv")
emb = np.load(WORK / "cgmacros_day_emb.npy")
rep = pd.read_csv(RESULTS / "reproduction_glucofm_cgmacros.csv")

# a pretraining day with a gap; a CGMacros participant with 5 consecutive days; a meal with history
cov = pre["m"].mean(1)
i_pre = int(np.where((cov > 0.82) & (cov < 0.9))[0][3])
xd, md = pre["x"][i_pre].astype(float), pre["m"][i_pre].astype(bool)
s0 = cgm["subj"][0]; days_s0 = np.where(cgm["subj"] == s0)[0][:5]
has_hist = np.where((meal["prior"][:, :, 1] > 0).sum(1) >= 3)[0]
i_meal = int(has_hist[np.argmax(meal_tab.loc[has_hist, "meal_carbs"].values)])

nb, gap, x0 = 6, 0.19, 0.08
bw = (W - 2 * x0 - (nb - 1) * gap) / nb
bh = 0.98
bx = [x0 + k * (bw + gap) for k in range(nb)]


def chain(y, n, color=INK):
    for k in range(n - 1):
        arrow(bx[k] + bw + 0.02, y + bh / 2, bx[k + 1] - 0.02, y + bh / 2, color=color)


# ---------------- row a: reproduction
ya = 3.28
row_heading(ya + bh + 0.17, "a", "Reproduce GlucoFM: pretrain on public CGM, freeze, probe on CGMacros (never seen in pretraining)")
t = np.arange(288)
# a1 day on grid with mask
gx, gy, gw, gh = block(bx[0], ya, bw, bh, "CGM day on\n5-min grid", "1,383 public days")
a = inset(gx, gy + 0.09, gw, gh - 0.09)
xx = np.where(md, xd, np.nan); a.plot(t, xx, color=INK, lw=0.6); a.set_xlim(0, 287)
a = inset(gx, gy, gw, 0.055)
a.imshow(md[None, :], aspect="auto", cmap=matplotlib.colors.ListedColormap([FAINT, MID]), interpolation="nearest")
# a2 state / event split
gx, gy, gw, gh = block(bx[1], ya, bw, bh, "State / event\nsplit", r"learned $\sigma$ filter")
xn = (xd - xd[md].mean()) / xd[md].std()
st = causal_gauss(xn, md); ev = np.where(md, xn - st, np.nan)
a = inset(gx, gy + gh * 0.45, gw, gh * 0.55)
a.plot(t, np.where(md, xn, np.nan), color=LIGHT, lw=0.6); a.plot(t, np.where(md, st, np.nan), color=STATE, lw=0.9); a.set_xlim(0, 287)
a = inset(gx, gy, gw, gh * 0.42)
a.axhline(0, color=FAINT, lw=0.5); a.plot(t, ev, color=EVENT, lw=0.6); a.set_xlim(0, 287)
# a3 dual-stream patch tokens
gx, gy, gw, gh = block(bx[2], ya, bw, bh, "Dual-stream\npatch tokens", "24 hourly patches")
a = inset(gx, gy + gh * 0.55, gw, gh * 0.33)
sp = np.nanmean(np.where(md, st, np.nan).reshape(24, 12), 1); ep = np.nanstd(ev.reshape(24, 12), 1)
cells(a, sp[None, :], "Blues", np.nanmin(sp) - 1, np.nanmax(sp) + 0.3)
a2 = inset(gx, gy + gh * 0.12, gw, gh * 0.33)
cells(a2, np.nan_to_num(ep)[None, :], "Oranges", -0.05, np.nanmax(ep) * 1.2)
# a4 masked latent prediction
gx, gy, gw, gh = block(bx[3], ya, bw, bh, "Masked latent\nprediction", "3-layer Transformer")
mask = np.random.default_rng(3).random(24) < 0.55
a = inset(gx, gy + gh * 0.70, gw, gh * 0.25)
cells(a, np.linspace(0.35, 0.75, 24)[None, :], "Greys", 0, 1, hatch_mask=mask)
a = inset(gx, gy + gh * 0.02, gw, gh * 0.25)
cells(a, np.where(mask, 0.6, 0.0)[None, :], matplotlib.colors.LinearSegmentedColormap.from_list("t", ["white", NEW]), 0, 1)
cv.text(bx[3] + bw / 2, gy + gh * 0.485, "↓ predict EMA targets", ha="center", va="center", fontsize=6.4, color=MID)
# a5 frozen embedding
gx, gy, gw, gh = block(bx[4], ya, bw, bh, "Frozen day\nembedding", r"$z\in\mathbb{R}^{128}$", kind="frozen")
a = inset(gx, gy + gh * 0.25, gw, gh * 0.45)
zz = emb[days_s0[0]][:16]; cells(a, zz[None, :], "Greys", zz.min() - 0.3 * np.ptp(zz), zz.max())
# a6 probe vs paper
gx, gy, gw, gh = block(bx[5], ya, bw, bh, "Linear probe\n(App. D.1)", "○ paper  ● ours")
a = inset(gx + 0.02, gy + 0.02, gw - 0.02, gh - 0.02)
for k, r in rep.reset_index().iterrows():
    a.plot([k, k], [r.paper_roc, r.ours_roc], color=LIGHT, lw=0.8)
    a.plot(k, r.paper_roc, "o", mfc="white", mec=INK, ms=3.2, mew=0.7)
    a.plot(k, r.ours_roc, "o", color=STATE, ms=3.2)
a.set_ylim(30, 88); a.set_xlim(-0.6, 3.6)
for k, lab in enumerate(["DM", "IR", "HL", "Ob"]):
    a.text(k, 31, lab, ha="center", va="bottom", fontsize=6.2, color=MID)
chain(ya, 6)

# ---------------- row b: multi-day
yb = 1.90
row_heading(yb + bh + 0.17, "b", "Multi-day module: a day-level Transformer reads K consecutive frozen day embeddings in order")
gx, gy, gw, gh = block(bx[0], yb, bw, bh, "K consecutive\ndays", r"$K\in\{1,3,5,7\}$")
a = inset(gx, gy + 0.03, gw, gh - 0.03)
seq = np.concatenate([np.where(cgm["m"][i], cgm["x"][i], np.nan)[::6] for i in days_s0])
a.plot(seq, color=INK, lw=0.5)
for k in range(1, 5):
    a.axvline(k * 48 - 0.5, color=LIGHT, lw=0.5)
a.set_xlim(0, len(seq) - 1)
gx, gy, gw, gh = block(bx[1], yb, bw, bh, "Frozen GlucoFM\nper day", r"$z_1,\ldots,z_K$", kind="frozen")
a = inset(gx + 0.1, gy + 0.02, gw - 0.2, gh - 0.02)
Z = emb[days_s0][:, :14]; cells(a, (Z - Z.mean(0)) / (Z.std(0) + 1e-6), "RdBu_r", -2.2, 2.2)
gx, gy, gw, gh = block(bx[2], yb, bw, bh, "Day-level\nTransformer", "1 layer, 4 heads", kind="new")
a = inset(gx + 0.12, gy + 0.02, gw - 0.24, gh - 0.02)
att = 0.25 + 0.75 * np.exp(-0.6 * np.abs(np.subtract.outer(np.arange(5), np.arange(5))))   # pictogram
cells(a, att, matplotlib.colors.LinearSegmentedColormap.from_list("p", ["white", NEW]), 0, 1.15)
gx, gy, gw, gh = block(bx[3], yb, bw, bh, "Attention\npooling", "weights over days", kind="new")
a = inset(gx + 0.1, gy + 0.02, gw - 0.2, gh - 0.02)
a.bar(np.arange(5), [0.14, 0.18, 0.27, 0.19, 0.22], color=NEW, alpha=0.75, width=0.62); a.set_ylim(0, 0.3)
a.axhline(0, color=MID, lw=0.5)
gx, gy, gw, gh = block(bx[4], yb, bw, bh, "Participant\nscore", "mean over runs")
a = inset(gx + 0.06, gy + 0.03, gw - 0.12, gh - 0.03)
u = np.linspace(-4, 4, 100); a.plot(u, 1 / (1 + np.exp(-u)), color=INK, lw=0.8)
a.axhline(0.5, color=FAINT, lw=0.5)
gx, gy, gw, gh = block(bx[5], yb, bw, bh, "HbA1c ≥ 5.7%", "44 people")
cv.text(bx[5] + bw / 2, yb + bh * 0.47, "AUROC", ha="center", va="center", fontsize=7.4, color=INK)
chain(yb, 6)
# baseline bypass: mean of z -> logistic
arrow(bx[1] + bw / 2, yb - 0.01, bx[4] + bw / 2, yb - 0.01, color=MID, ls=(0, (2.5, 1.5)), rad=0.08)
cv.text((bx[1] + bx[4] + bw) / 2, yb - 0.25, r"baseline: mean of $z_1,\ldots,z_K$ $\rightarrow$ logistic probe (as in GlucoFM)",
        ha="center", va="center", fontsize=6.6, color=MID)

# ---------------- row c: meal-aware event stream
yc = 0.34
row_heading(yc + bh + 0.17, "c", "Meal-aware module: meal nutrients enter the event stream, hour by hour, before the Transformer")
gx, gy, gw, gh = block(bx[0], yc, bw, bh, "24 h before\nthe meal", "logged meals ▲")
a = inset(gx, gy + 0.03, gw, gh - 0.03)
xm, mm = meal["x"][i_meal].astype(float), meal["m"][i_meal].astype(bool)
a.plot(t, np.where(mm, xm, np.nan), color=INK, lw=0.55)
lo = np.nanmin(np.where(mm, xm, np.nan))
for p in np.where(meal["prior"][i_meal, :, 1] > 0)[0]:
    a.plot(p * 12 + 6, lo - 8, "^", color=MEAL, ms=3)
a.plot(287, lo - 8, "^", color=MEAL, ms=4.2, mec=INK, mew=0.5)
a.set_xlim(0, 292); a.set_ylim(lo - 16, None)
gx, gy, gw, gh = block(bx[1], yc, bw, bh, "Hourly nutrients\n" r"$n_p$ and $n_t$", "log(1+x), 5 nutrients")
a = inset(gx, gy + 0.03, gw, gh - 0.03)
carbs = np.log1p(meal["prior"][i_meal, :, 1]); up = np.log1p(meal_tab.loc[i_meal, "meal_carbs"])
a.bar(np.arange(24), carbs, color=MEAL, alpha=0.55, width=0.8)
a.bar(24.2, up, color=MEAL, width=0.9, ec=INK, lw=0.5)
a.axhline(0, color=MID, lw=0.5); a.set_xlim(-1, 25.2)
gx, gy, gw, gh = block(bx[2], yc, bw, bh, "Gated event\nadapter", "gate init σ(−2)", kind="new")
a = inset(gx, gy + gh * 0.70, gw, gh * 0.24)
cells(a, np.nan_to_num(ep)[None, :], "Oranges", -0.05, np.nanmax(ep) * 1.2)
a = inset(gx, gy + gh * 0.02, gw, gh * 0.24)
cells(a, carbs[None, :], matplotlib.colors.LinearSegmentedColormap.from_list("g", ["white", MEAL]), 0, carbs.max() + 0.5)
cv.text(bx[2] + bw / 2, gy + gh * 0.48, r"$E_p\;+\;\sigma(g)\,W n_p$", ha="center", va="center",
        fontsize=6.8, color=INK)
gx, gy, gw, gh = block(bx[3], yc, bw, bh, "Frozen GlucoFM\nTransformer", "pooled tokens", kind="frozen")
a = inset(gx, gy + gh * 0.3, gw, gh * 0.32)
cells(a, np.linspace(0.3, 0.7, 24)[None, :], "Greys", 0, 1)
gx, gy, gw, gh = block(bx[4], yc, bw, bh, "MLP head", r"adds $n_t$, glucose $g_0$", kind="new")
a = inset(gx + 0.12, gy + 0.02, gw - 0.24, gh - 0.02)
for k, nl in enumerate([4, 6, 2]):
    yy = np.linspace(0, 1, nl + 2)[1:-1]
    a.plot(np.full(nl, k), yy, "o", color=NEW if k else LIGHT, ms=2.4)
    if k:
        prev = np.linspace(0, 1, [4, 6, 2][k - 1] + 2)[1:-1]
        for y1 in prev:
            for y2 in yy:
                a.plot([k - 1, k], [y1, y2], color=FAINT, lw=0.4, zorder=0)
a.set_xlim(-0.3, 2.3); a.set_ylim(0, 1)
gx, gy, gw, gh = block(bx[5], yc, bw, bh, "2-h meal\nresponse", "peak rise, iAUC")
a = inset(gx + 0.02, gy + 0.03, gw - 0.04, gh - 0.03)
tt = np.linspace(0, 120, 100); yy = 40 * (tt / 45) * np.exp(1 - tt / 45)          # pictogram of a response
a.fill_between(tt, 0, yy, color=MEAL, alpha=0.18, lw=0); a.plot(tt, yy, color=INK, lw=0.8)
a.axhline(0, color=MID, lw=0.5); a.annotate("", (45, 40), (45, 0), arrowprops=dict(arrowstyle="<->", lw=0.5, color=MID))
a.set_xlim(-3, 123); a.set_ylim(-4, 46)
chain(yc, 6)
arrow(bx[1] + bw / 2, yc - 0.01, bx[4] + bw / 2, yc - 0.01, color=MID, ls=(0, (2.5, 1.5)), rad=0.08)
cv.text((bx[1] + bx[4] + bw) / 2, yc - 0.25, r"baseline (late fusion): $n_t$ joins only at the head; event stream unchanged",
        ha="center", va="center", fontsize=6.6, color=MID)

# legend line
ly = 4.58
cv.add_patch(Rectangle((3.15, ly - 0.05), 0.2, 0.1, fc="white", ec=NEW, lw=0.9))
cv.text(3.4, ly, "trained in this project", fontsize=6.6, va="center", color=MID)
cv.add_patch(Rectangle((4.55, ly - 0.05), 0.2, 0.1, fc="white", ec=MID, lw=0.6, ls="--"))
cv.text(4.8, ly, "frozen", fontsize=6.6, va="center", color=MID)
for xk, c, lab in [(5.3, STATE, "state"), (5.75, EVENT, "event"), (6.22, MEAL, "meal")]:
    cv.plot([xk, xk + 0.12], [ly, ly], color=c, lw=1.6); cv.text(xk + 0.15, ly, lab, fontsize=6.6, va="center", color=MID)
fig.savefig(FIGURES / "fig1_overview.png")
plt.close(fig)

# ===================================================================== Fig. 2 - reproduction
TASKS = {"diabetes_3class": "Diabetes\n(3 classes)", "insulin_resistance": "Insulin\nresistance",
         "hyperlipidemia": "Hyper-\nlipidaemia", "obesity": "Obesity"}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.15), gridspec_kw=dict(wspace=0.32))
for ax, met, lab in zip(axs, ["roc", "pr"], ["ROC-AUC (%)", "PR-AUC (%)"]):
    for k, r in rep.reset_index().iterrows():
        ax.plot([k - 0.18, k + 0.18], [r[f"paper_{met}"]] * 2, color=INK, lw=1.4, solid_capstyle="butt")
        ax.errorbar(k, r[f"ours_{met}"], yerr=r[f"ours_{met}_sd"], fmt="o", color=STATE, ms=4.2, elinewidth=0.8, capsize=0)
        ax.errorbar(k + 0.26, r[f"summaries_{met}"], yerr=r[f"summaries_{met}_sd"], fmt="s", color=LIGHT,
                    mec=MID, mew=0.5, ms=3.2, elinewidth=0.7, ecolor=MID, capsize=0)
    ax.set_xticks(range(len(rep))); ax.set_xticklabels([TASKS[t] for t in rep.task], fontsize=7)
    ax.set_ylabel(lab); ax.set_xlim(-0.5, len(rep) - 0.4)
    lo = min(rep[f"ours_{met}"].min(), rep[f"paper_{met}"].min(), rep[f"summaries_{met}"].min())
    hi = max(rep[f"ours_{met}"].max(), rep[f"paper_{met}"].max(), rep[f"summaries_{met}"].max())
    ax.set_ylim(np.floor((lo - 6) / 10) * 10, np.ceil((hi + 4) / 10) * 10)
    ax.tick_params(axis="x", length=0)
axs[0].text(-0.13, 1.04, "a", transform=axs[0].transAxes, fontweight="bold", fontsize=9)
axs[1].text(-0.13, 1.04, "b", transform=axs[1].transAxes, fontweight="bold", fontsize=9)
h = [plt.Line2D([], [], color=INK, lw=1.4), plt.Line2D([], [], marker="o", color=STATE, ls="", ms=4.2),
     plt.Line2D([], [], marker="s", color=LIGHT, mec=MID, ls="", ms=3.2)]
fig.legend(h, ["GlucoFM paper (Table 3)", "our reproduction", "5 daily CGM summaries"], ncol=3,
           loc="upper center", bbox_to_anchor=(0.5, 1.07))
fig.savefig(FIGURES / "fig_reproduction.png")
plt.close(fig)


# ===================================================================== Fig. 2 - GlucoFM vs GlucoSpan
W2, H2 = 6.6, 3.72
fig = plt.figure(figsize=(W2, H2))
cv = fig.add_axes([0, 0, 1, 1]); cv.set_xlim(0, W2); cv.set_ylim(0, H2); cv.axis("off")


def inset2(x, y, w, h):
    a = fig.add_axes([x / W2, y / H2, w / W2, h / H2]); a.axis("off"); return a


def box2(x, y, w, h, label, kind="std", fs=6.8):
    ec = {"std": MID, "frozen": MID, "new": NEW}[kind]
    cv.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc="white", ec=ec,
                                lw=0.9 if kind == "new" else 0.6, ls="--" if kind == "frozen" else "-", zorder=2))
    cv.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, zorder=3,
            color=NEW if kind == "new" else INK, linespacing=1.1)


def tokens(x, y, n, color, w=0.055, gap=0.012, alpha=None, vals=None):
    for k in range(n):
        a = 0.35 + 0.6 * (vals[k] if vals is not None else (k % 3) / 2)
        cv.add_patch(Rectangle((x + k * (w + gap), y), w, w, fc=color, alpha=a if alpha is None else alpha, ec="none", zorder=2))
    return x + n * (w + gap) - gap


def arr(x0, y0, x1, y1, color=INK, ls="-", rad=0.0, lw=0.6):
    cv.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=5.5, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=1))


def mini_trace(x, y, w, h, i_day, meals=False):
    a = inset2(x, y, w, h)
    xx = np.where(cgm["m"][i_day], cgm["x"][i_day], np.nan)[::4]
    a.plot(xx, color=INK, lw=0.5); a.set_xlim(0, len(xx) - 1)
    if meals:
        lo = np.nanmin(xx)
        for p in [18, 30, 46, 62]:
            a.plot(p, lo - 12, "^", color=MEAL, ms=2.6)
        a.set_ylim(lo - 22, None)


colx = {"fm": 0.55, "ours": 3.6}           # left edge of each column
cw = 2.9
cv.text(colx["fm"] + cw / 2, H2 - 0.12, "GlucoFM (existing)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK)
cv.text(colx["ours"] + cw / 2, H2 - 0.12, "GlucoSpan (ours)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=NEW)
cv.plot([3.47, 3.47], [0.1, H2 - 0.25], color=FAINT, lw=0.8)

# ------------- row 1: across days
r1 = 2.0                                   # bottom of row-1 drawing area (height 1.35)
cv.text(0.12, r1 + 0.7, "Across days", rotation=90, ha="center", va="center", fontsize=8, fontweight="bold")
for col in ("fm", "ours"):
    x0 = colx[col]
    for k, yy in enumerate([r1 + 1.0, r1 + 0.62, r1 + 0.24]):
        mini_trace(x0, yy, 0.5, 0.2, days_s0[k])
        cv.text(x0 - 0.03, yy + 0.1, ["d$_1$", "d$_2$", "d$_K$"][k], ha="right", va="center", fontsize=6.4, color=MID)
        arr(x0 + 0.52, yy + 0.1, x0 + 0.66, yy + 0.1)
    box2(x0 + 0.665, r1 + 0.2, 0.39, 1.08, "GlucoFM\nencoder", "frozen", fs=6.0)
    for k, yy in enumerate([r1 + 1.06, r1 + 0.68, r1 + 0.3]):
        arr(x0 + 1.06, yy + 0.03, x0 + 1.17, yy + 0.03)
        zz = emb[days_s0[k]][:5]; zz = (zz - zz.min()) / (np.ptp(zz) + 1e-6)
        tokens(x0 + 1.19, yy, 5, INK, vals=zz)
        cv.text(x0 + 1.54, yy + 0.03, ["z$_1$", "z$_2$", "z$_K$"][k], fontsize=6.2, va="center", color=MID)
    if col == "fm":
        cx, cy = x0 + 1.95, r1 + 0.71
        for yy in [r1 + 1.09, r1 + 0.71, r1 + 0.33]:
            arr(x0 + 1.68, yy, cx - 0.12, cy, color=MID)
        cv.add_patch(matplotlib.patches.Circle((cx, cy), 0.12, fc="white", ec=MID, lw=0.6, zorder=2))
        cv.text(cx, cy, "mean", fontsize=5.4, ha="center", va="center", zorder=3)
        arr(cx + 0.13, cy, x0 + 2.18, cy)
        box2(x0 + 2.2, cy - 0.15, 0.42, 0.3, "logistic", fs=6.4)
        arr(x0 + 2.63, cy, x0 + 2.74, cy); cv.text(x0 + 2.76, cy, r"$\hat y$", fontsize=7, va="center")
        cv.text(x0, r1 - 0.12, "Days encoded independently, then averaged:\norder and day-to-day change are discarded.",
                fontsize=6.6, va="top", color=MID, linespacing=1.2)
    else:
        box2(x0 + 1.76, r1 + 0.2, 0.46, 1.08, "", "new")
        cv.text(x0 + 1.99, r1 + 1.31, "day-level Transformer", ha="center", va="bottom", fontsize=6.4, color=NEW)
        for (ya_, yb_) in [(r1 + 0.95, r1 + 0.6), (r1 + 0.6, r1 + 0.3), (r1 + 0.95, r1 + 0.3)]:
            cv.add_patch(FancyArrowPatch((x0 + 1.87, ya_), (x0 + 1.87, yb_), arrowstyle="<->", mutation_scale=4, color=NEW,
                                         lw=0.5, connectionstyle="arc3,rad=0.6", zorder=3))
        for yy in [r1 + 0.95, r1 + 0.6, r1 + 0.3]:
            cv.add_patch(matplotlib.patches.Circle((x0 + 1.87, yy), 0.025, fc=NEW, ec="none", zorder=4))
        cv.text(x0 + 2.07, r1 + 0.75, "+ day\nposition", fontsize=5.8, ha="center", va="center", color=NEW)
        for yy in [r1 + 1.09, r1 + 0.71, r1 + 0.33]:
            arr(x0 + 1.65, yy, x0 + 1.75, yy)
        arr(x0 + 2.23, r1 + 0.71, x0 + 2.31, r1 + 0.71)
        box2(x0 + 2.32, r1 + 0.56, 0.36, 0.3, "attn\npool", "new", fs=6.0)
        arr(x0 + 2.69, r1 + 0.71, x0 + 2.76, r1 + 0.71); cv.text(x0 + 2.78, r1 + 0.71, r"$\hat y$", fontsize=7, va="center")
        cv.text(x0, r1 - 0.12, "Days read as an ordered sequence:\nthe model can weigh days and use their order.",
                fontsize=6.6, va="top", color=MID, linespacing=1.2)

# ------------- row 2: meals
r2 = 0.38
cv.text(0.12, r2 + 0.62, "Meals", rotation=90, ha="center", va="center", fontsize=8, fontweight="bold")
ev_vals = np.nan_to_num(ep) / (np.nanmax(ep) + 1e-6)
for col in ("fm", "ours"):
    x0 = colx[col]
    mini_trace(x0, r2 + 0.62, 0.55, 0.42, days_s0[1], meals=(col == "ours"))
    cv.text(x0, r2 + 1.1, "24 h of CGM" + (" + meals" if col == "ours" else ""), ha="left", fontsize=6.2, color=MID)
    arr(x0 + 0.57, r2 + 0.83, x0 + 0.69, r2 + 0.94); arr(x0 + 0.57, r2 + 0.83, x0 + 0.69, r2 + 0.72)
    xe = tokens(x0 + 0.95, r2 + 0.92, 10, STATE, w=0.045, gap=0.01)
    tokens(x0 + 0.95, r2 + 0.68, 10, EVENT, w=0.045, gap=0.01, vals=[v.mean() for v in np.array_split(ev_vals, 10)])
    cv.text(x0 + 0.71, r2 + 0.945, "state", fontsize=5.8, color=STATE, va="center")
    cv.text(x0 + 0.71, r2 + 0.705, "event", fontsize=5.8, color=EVENT, va="center")
    if col == "ours":
        nb_ = np.array([np.log1p(v.sum()) for v in np.array_split(meal["prior"][i_meal, :, 1], 10)]); nb_ = nb_ / (nb_.max() + 1e-6)
        for k in range(10):
            if nb_[k] > 0:
                xk = x0 + 0.95 + k * 0.055 + 0.022
                cv.add_patch(Rectangle((xk - 0.0225, r2 + 0.33), 0.045, 0.045, fc=MEAL, alpha=0.35 + 0.6 * nb_[k], ec="none"))
                arr(xk, r2 + 0.385, xk, r2 + 0.665, color=MEAL, lw=0.6)
        cv.text(x0 + 0.95, r2 + 0.31, r"hourly meals $n_p$, gate $\sigma(g)$", fontsize=5.9, color=MEAL, va="top")
    arr(xe + 0.03, r2 + 0.82, xe + 0.13, r2 + 0.82)
    box2(xe + 0.14, r2 + 0.6, 0.47, 0.45, "GlucoFM\nTransformer", "frozen", fs=5.8)
    arr(xe + 0.62, r2 + 0.82, xe + 0.7, r2 + 0.82)
    tokens(xe + 0.71, r2 + 0.8, 3, INK, w=0.045, gap=0.01, vals=[0.2, 0.9, 0.5]); cv.text(xe + 0.75, r2 + 0.9, "z", fontsize=6.2, color=MID)
    arr(xe + 0.88, r2 + 0.82, xe + 0.96, r2 + 0.82)
    box2(xe + 0.97, r2 + 0.66, 0.34, 0.32, "head", "new" if col == "ours" else "std", fs=6.4)
    cv.add_patch(Rectangle((xe + 1.09, r2 + 0.33), 0.1, 0.07, fc=MEAL, ec="none"))
    arr(xe + 1.14, r2 + 0.41, xe + 1.14, r2 + 0.65, color=MEAL)
    cv.text(xe + 1.21, r2 + 0.36, r"$n_t$, $g_0$", fontsize=6.0, va="center", color=MEAL)
    arr(xe + 1.32, r2 + 0.82, xe + 1.39, r2 + 0.82); cv.text(xe + 1.4, r2 + 0.82, r"$\hat y$", fontsize=7, va="center")
    txt = ("Meal added after encoding (late fusion): the\nencoder never sees when or what was eaten." if col == "fm" else
           "Meals enter the event stream at their hour,\nbefore the Transformer mixes the day.")
    cv.text(x0, r2 + 0.2, txt, fontsize=6.6, va="top", color=MID, linespacing=1.2)
fig.savefig(FIGURES / "fig_comparison.png")
plt.close(fig)

# ===================================================================== data and pretraining
hist = pd.read_csv(RESULTS / "pretrain_history.csv")
fig, axs = plt.subplots(1, 3, figsize=(6.6, 1.9), gridspec_kw=dict(wspace=0.45))
ax = axs[0]
dpp = pd.Series(pre["subj"]).value_counts().values; dcg = pd.Series(cgm["subj"]).value_counts().values
bins = 2.0 ** np.arange(-0.5, 6.5, 0.5)
ax.hist(dpp, bins=bins, color=MID, alpha=0.8, label="pretraining (429)")
ax.hist(dcg, bins=bins, histtype="step", color=STATE, lw=1.1, label="CGMacros (45)")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
ax.set_xlabel("valid days per person"); ax.set_ylabel("people"); ax.legend(loc="upper right", fontsize=6.6)
ax.text(-0.32, 1.04, "a", transform=ax.transAxes, fontweight="bold", fontsize=9)
ax = axs[1]
ax.scatter(meal_tab.meal_carbs, meal_tab.iauc, s=3, color=MEAL, alpha=0.35, lw=0)
ax.set_xlim(-5, 200); ax.set_xlabel("meal carbohydrate (g)"); ax.set_ylabel("2-h iAUC (mg/dL·h)")
ax.text(-0.32, 1.04, "b", transform=ax.transAxes, fontweight="bold", fontsize=9)
ax = axs[2]
ax.plot(hist.epoch, hist.loss, color=INK, lw=1.0); ax.set_xlabel("pretraining epoch"); ax.set_ylabel("training loss")
ax2 = ax.twinx(); ax2.plot(hist.epoch, hist.sigma, color=STATE, lw=1.0, ls=(0, (3, 1.5)))
ax2.set_ylabel("filter bandwidth σ (steps)", color=STATE); ax2.tick_params(axis="y", colors=STATE)
ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(STATE)
ax.text(-0.32, 1.04, "c", transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig(FIGURES / "fig_data_pretraining.png")
plt.close(fig)

# ===================================================================== GlucoSpan module results
A1 = pd.read_csv(RESULTS / "aim1_multiday_auroc_by_seed.csv")
B1 = pd.read_csv(RESULTS / "aim1_dayenc_bootstrap.csv")
A2 = pd.read_csv(RESULTS / "aim2_meal_response_by_seed.csv")
B2 = pd.read_csv(RESULTS / "aim2_mae_difference_bootstrap.csv")

fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.2), gridspec_kw=dict(wspace=0.38, width_ratios=[1, 1.1]))
ax = axs[0]
sty = {"summary": (LIGHT, "s", "5 CGM summaries"), "mean": (MID, "o", "mean of day embeddings (GlucoFM)"),
       "dayenc": (NEW, "o", "day-level encoder (GlucoSpan)")}
g = A1.groupby(["model", "K"]).auroc.agg(["mean", "std"]).reset_index()
for j, (mname, (c, mk, lab)) in enumerate(sty.items()):
    d = g[g.model == mname]; off = (j - 1) * 0.12
    ax.errorbar(d.K + off, d["mean"], yerr=d["std"], color=MID if mname == "summary" else c, marker=mk, mfc=c,
                mec=MID if mname == "summary" else c, ms=3.8, lw=1.0, elinewidth=0.7, capsize=0, label=lab)
ax.set_xticks([1, 3, 5, 7]); ax.set_xlabel("consecutive days K"); ax.set_ylabel("participant AUROC")
ax.set_ylim(0.66, 0.9); ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=1, fontsize=6.6, handletextpad=0.3)
ax.text(-0.25, 1.04, "a", transform=ax.transAxes, fontweight="bold", fontsize=9)
ax = axs[1]
for j, (cmp_, c, lab) in enumerate([("dayenc - mean", NEW, "minus mean of embeddings"), ("dayenc - summary", MID, "minus CGM summaries")]):
    d = B1[B1.comparison == cmp_]
    yy = np.arange(len(d)) + (0.15 if j == 0 else -0.15)
    ax.errorbar(d["diff"], yy, xerr=[d["diff"] - d.lo, d.hi - d["diff"]], fmt="o", color=c, ms=3.8, elinewidth=0.9, capsize=0, label=lab)
ax.axvline(0, color=MID, lw=0.6, ls=(0, (2, 2)))
ax.set_yticks(range(4)); ax.set_yticklabels([f"K = {k}" for k in [1, 3, 5, 7]]); ax.tick_params(axis="y", length=0)
ax.invert_yaxis(); ax.set_xlabel("Δ AUROC, day-level encoder minus baseline")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, fontsize=6.6, handletextpad=0.2, columnspacing=0.8)
ax.text(-0.2, 1.04, "b", transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig(FIGURES / "fig_aim1.png")
plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.15), gridspec_kw=dict(wspace=0.12, width_ratios=[1, 1, 1.25]))
order = ["embedding", "nutrition", "late_fusion_prior", "late_fusion", "meal_event"]
names = {"embedding": "embedding + $g_0$", "nutrition": "nutrients + $g_0$", "late_fusion_prior": "late fusion + history",
         "late_fusion": "late fusion (GlucoFM)", "meal_event": "meal-aware stream (GlucoSpan)"}
for ax, tg, lab in [(axs[0], "iauc", "MAE, iAUC (mg/dL·h)"), (axs[1], "peak_rise", "MAE, peak rise (mg/dL)")]:
    g2 = A2[A2.target == tg].groupby("model").mae.agg(["mean", "std"])
    for k, mname in enumerate(order):
        c = NEW if mname == "meal_event" else MID
        ax.errorbar(g2.loc[mname, "mean"], k, xerr=g2.loc[mname, "std"], fmt="o", color=c, ms=4, elinewidth=0.8, capsize=0)
    ax.set_xlabel(lab); ax.set_ylim(-0.6, len(order) - 0.4); ax.tick_params(axis="y", length=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[m] for m in order] if ax is axs[0] else [])
axs[0].get_yticklabels()[-1].set_color(NEW)
axs[0].text(-1.05, 1.04, "a", transform=axs[0].transAxes, fontweight="bold", fontsize=9)
axs[1].text(-0.08, 1.04, "b", transform=axs[1].transAxes, fontweight="bold", fontsize=9)
ax = axs[2]
cmps = [("meal_event - late_fusion", "GlucoSpan − late fusion"), ("meal_event - late_fusion_prior", "GlucoSpan − LF + history"),
        ("late_fusion_prior - late_fusion", "LF + history − LF")]
for j, (tg, c, mk, lab) in enumerate([("iauc", NEW, "o", "iAUC"), ("peak_rise", MID, "s", "peak rise")]):
    for k, (cmp_, _) in enumerate(cmps):
        r = B2[(B2.comparison == cmp_) & (B2.target == tg)].iloc[0]
        ax.errorbar(r.mae_diff, k + (j - 0.5) * 0.28, xerr=[[r.mae_diff - r.lo], [r.hi - r.mae_diff]], fmt=mk, color=c,
                    ms=3.6, elinewidth=0.9, capsize=0, label=lab if k == 0 else None)
ax.axvline(0, color=MID, lw=0.6, ls=(0, (2, 2)))
ax.set_yticks([]); ax.spines["left"].set_visible(False)
for k, (_, lab) in enumerate(cmps):
    ax.text(0.02, k - 0.36, lab, transform=ax.get_yaxis_transform(), fontsize=6.6, color=INK, va="center")
ax.set_ylim(len(cmps) - 0.5, -0.6); ax.set_xlabel("Δ MAE (paired bootstrap, 95% CI)")
ax.legend(loc="upper right", fontsize=6.6, handletextpad=0.2)
ax.text(0.0, 1.04, "c", transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig(FIGURES / "fig_aim2.png")
plt.close(fig)
print("wrote", *sorted(p.name for p in FIGURES.glob("*.png")))
