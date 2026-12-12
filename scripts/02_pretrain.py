"""Step 2: pretrain GlucoFM (paper architecture) on the public corpus, CPU, 120 epochs.

About 6 minutes on 2 CPU threads. Writes work/glucofm_encoder_public.pt (online encoder)
and results/pretrain_history.csv.
"""
import json
import math
import pathlib
import sys
import time
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch

from common import RESULTS, WORK
from glucofm.config import Config
from glucofm.model import GlucoFM

warnings.filterwarnings("ignore")
torch.set_num_threads(2)
cfg = Config(); EPOCHS, BS, SEED = 120, 128, 0
torch.manual_seed(SEED); np.random.seed(SEED)
d = np.load(WORK / "pretrain_windows.npz"); X = torch.tensor(d["x"]); M = torch.tensor(d["m"]); N = len(X)
model = GlucoFM(cfg)
sig = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith(".rho")]
oth = [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith(".rho")]
opt = torch.optim.AdamW([{"params": oth, "lr": 1e-4, "weight_decay": 1e-2},
                         {"params": sig, "lr": 1e-3, "weight_decay": 0.0}])
base = [g["lr"] for g in opt.param_groups]
spe = math.ceil(N / BS); total = EPOCHS * spe; warm = int(0.05 * total)
hist = []
g = torch.Generator().manual_seed(SEED + 1000)


def patch_mask(B, P=24):
    """Mask 50-60% of the 24 hourly patches of each window."""
    k = (torch.empty(B).uniform_(0.5, 0.6, generator=g) * P).round().long()
    pm = torch.zeros(B, P)
    for i in range(B):
        pm[i, torch.randperm(P, generator=g)[:k[i]]] = 1
    return pm


step = 0; t0 = time.time()
for ep in range(EPOCHS):
    model.train(); perm = torch.randperm(N); tot = 0.0
    for b in range(spe):
        idx = perm[b * BS:(b + 1) * BS]
        sc = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * min((step - warm) / max(total - warm, 1), 1)))
        for gr, bl in zip(opt.param_groups, base):
            gr["lr"] = bl * sc                                       # 5% warm-up, cosine decay
        out = model(X[idx], M[idx], torch.zeros(len(idx), dtype=torch.long), patch_mask(len(idx)))
        opt.zero_grad(); out["loss"].backward(); torch.nn.utils.clip_grad_norm_(oth + sig, 1.0); opt.step()
        mom = 1.0 - (1.0 - 0.997) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1)))   # EMA 0.997 -> 1
        model.update_target(mom); tot += out["loss"].item() * len(idx); step += 1
    hist.append({"epoch": ep + 1, "loss": tot / N, "sigma": float(model.online.filter.sigma)})
    if (ep + 1) % 10 == 0:
        print(f"ep {ep + 1} loss {hist[-1]['loss']:.4f} sigma {hist[-1]['sigma']:.2f} ({time.time() - t0:.0f}s)", flush=True)
torch.save({"online": model.online.state_dict(), "hist": hist, "windows": N}, WORK / "glucofm_encoder_public.pt")
pd.DataFrame(hist).to_csv(RESULTS / "pretrain_history.csv", index=False)
print("done; final loss", round(hist[-1]["loss"], 4))
