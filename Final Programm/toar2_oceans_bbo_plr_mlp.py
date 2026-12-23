# %% [markdown]
# # Biogeography-Based Hyperparameter Optimization of a Multi-Target MLP with Periodic-Linear-ReLU Embeddings for Predicting Multiple Ozone Metrics
#
# **Data:** TOAR-II Oceans Working Group data, version 250203 (5 files: aircraft up to 5000 m,
# ozonesondes up to 5000 m, ships and buoys, polar sites, coastal sites).
#
# **Idea in one paragraph.** The raw files hold single ozone observations (ppb) from very
# different platforms. We group them into *samples*: one sample = one platform (site or
# mission) x one TOAR sub-region x one year-month x one 1-km altitude band. For each sample
# we compute **10 ozone metrics** (mean, median, standard deviation, 5th/25th/75th/95th
# percentiles, maximum, daytime mean, night-time mean) and **predictors** that describe where,
# when, how high and under which air-mass history the ozone was measured. A single multi-target
# MLP predicts all 10 metrics at once. Numeric predictors are encoded with **PLR embeddings**
# (Periodic -> Linear -> ReLU, Gorishniy et al. 2022), and the 9 most important hyperparameters
# are tuned with **Biogeography-Based Optimization (BBO, Simon 2008)**, compared with random
# search at the same budget and with untuned baselines.
#
# **How to use this file**
# * Run it as a script: `python toar2_oceans_bbo_plr_mlp.py`. All printed output is written back
#   into this file, in the commented **RESULTS** block at the bottom (each section has a description).
# * Or open it cell by cell (`# %%` markers work in VS Code / Spyder / PyCharm), or use the
#   companion notebook `toar2_oceans_bbo_plr_mlp.ipynb`, which has the same cells and their outputs.

# %% [markdown]
# ## Cell 1 - Imports, settings and output capture
# Sets the data folder, the search budget and the random seed. When the file runs as a script,
# everything printed is also kept in memory so it can be written into this file at the end.
# Set `QUICK = True` for a short smoke test (about 15 minutes instead of about an hour).

# %%
import io
import math
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

IN_NOTEBOOK = "ipykernel" in sys.modules

DATA_DIR = r"C:\Users\sweth\Downloads\3rd Sem\New Project and Internship\fully downloaded new data"
QUICK = False
SEED = 42

if not IN_NOTEBOOK:  # command-line overrides: --data PATH, --quick
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--quick", action="store_true")
    a, _ = ap.parse_known_args()
    DATA_DIR, QUICK = a.data, a.quick or QUICK

CFG = (dict(pop=4, gens=2, max_epochs=20, patience=4, final_seeds=2) if QUICK else
       dict(pop=8, gens=5, max_epochs=60, patience=6, final_seeds=3))
CFG.update(elites=2, mutation_max=0.15, threads=int(os.environ.get("N_THREADS", 4)))
torch.set_num_threads(CFG["threads"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()


class Tee(io.TextIOBase):
    """Write to the console and keep a copy for the RESULTS block."""
    def __init__(self, stream):
        self.stream, self.buf = stream, io.StringIO()
    def write(self, s):
        self.stream.write(s); self.stream.flush(); self.buf.write(s)
        return len(s)
    def flush(self):
        self.stream.flush()


if not IN_NOTEBOOK:
    TEE = Tee(sys.stdout)
    sys.stdout = TEE


def section(title, description):
    """Print a section header followed by a plain-language description."""
    print("\n" + "=" * 78)
    print(title)
    print("-" * 78)
    for line in description.strip().splitlines():
        print("  " + line.strip())
    print("-" * 78)


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


section("0. SETTINGS", "Data folder, search budget and hardware used for this run.")
print(f"Data folder: {DATA_DIR}")
print(f"Mode: {'QUICK' if QUICK else 'FULL'} | config: {CFG} | device: {DEVICE}")

# %% [markdown]
# ## Cell 2 - Load the five TOAR-II Oceans files
# Each file starts with a metadata/inventory header of variable length; the reader finds the
# column-name line (the first line containing `O3[`) and reads from there. Columns are renamed to a
# common short schema (`lat`, `lon`, `alt`, `o3`, `co`, `land_h`, ...). Missing values are `NaN`.
# * Ships and buoys have no altitude column, so altitude is set to 10 m (typical inlet height).
# * Ozonesondes use geopotential height as altitude.
# * Region labels are stripped of stray spaces (e.g. `"R1 "` -> `"R1"`).

# %%
FILES = {
    "airborne":   "toar2_oceans_airborne_data_5000m_250203.csv",
    "ozonesonde": "toar2_oceans_ozonesondedata_250203.csv",
    "ship_buoy":  "toar2_oceans_ship_buoy_data_250203.csv",
    "polar":      os.path.join("toar2_oceans_polarsites_250203", "toar2_oceans_polarsites_250203.csv"),
    "coastal":    os.path.join("toar2_oceans_coastalsites_250203", "toar2_oceans_coastalsites_250203.csv"),
}


def read_toar(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        header_row = next(i for i, line in enumerate(fh) if "O3[" in line)
    return pd.read_csv(path, skiprows=header_row, low_memory=False, na_values=["NaN", "NA"],
                       encoding="utf-8", encoding_errors="replace")


def standardise(d, source):
    ren = {}
    for c in d.columns:
        lc = c.lower()
        if lc.startswith("lat["): ren[c] = "lat"
        elif lc.startswith("lon1"): ren[c] = "lon"
        elif lc.startswith("alt[") or lc.startswith("geopoth"): ren[c] = "alt"
        elif lc.startswith("o3["): ren[c] = "o3"
        elif lc.startswith("co["): ren[c] = "co"
        elif lc.startswith("last_airmass"): ren[c] = "land_h"
        elif lc == "decimal_ut_hours": ren[c] = "ut"
    d = d.rename(columns=ren)
    d["platform"] = (d["site"] if "site" in d else d["mission"]).astype(str).str.strip().str.lower()
    if "alt" not in d:
        d["alt"] = 10.0
    if "co" not in d:
        d["co"] = np.nan
    d["source"] = source
    keep = ["source", "platform", "region", "subregion", "yr", "mo", "ut",
            "lat", "lon", "alt", "o3", "co", "land_h"]
    d = d[keep].copy()
    for c in ("region", "subregion"):
        d[c] = d[c].astype(str).str.strip()
    return d


section(
    "1. RAW DATA LOADED",
    """Rows read from each file, the years covered and the ozone range (ppb).
    Rows without ozone, region or time are dropped. Negative ozone values
    (instrument noise around zero) are clipped to 0.""",
)
frames = []
for src, rel in FILES.items():
    t = time.time()
    d = standardise(read_toar(os.path.join(DATA_DIR, rel)), src)
    n0 = len(d)
    d = d.dropna(subset=["o3", "yr", "mo", "ut", "lat", "lon"])
    d = d[d.region.ne("nan")]
    d["o3"] = d["o3"].clip(lower=0)
    frames.append(d)
    print(f"{src:<11} rows={n0:>9,} kept={len(d):>9,} platforms={d.platform.nunique():>3} "
          f"years={int(d.yr.min())}-{int(d.yr.max())} O3 median={d.o3.median():5.1f} ppb "
          f"({time.time() - t:4.1f}s)")
raw = pd.concat(frames, ignore_index=True)
del frames
print(f"\nTotal observations: {len(raw):,}")
print("Note: the polar-sites file contains exactly 1,048,546 data rows (the Excel row limit), "
      "so it\nholds only the first sites of its inventory "
      f"({', '.join(sorted(raw.loc[raw.source == 'polar', 'platform'].unique()))}).")

# %% [markdown]
# ## Cell 3 - Build samples and the 10 ozone metrics
# Observations are grouped by **source x platform x sub-region x year x month x altitude band**
# (bands of 1000 m: 0-1, 1-2, 2-3, 3-4, 4-5 km). Groups with fewer than 10 observations are dropped.
#
# **Targets (10 ozone metrics, ppb):** mean, median, std, p05, p25, p75, p95, max,
# day mean (06-18 local solar time) and night mean (18-06). Local solar time = UT + longitude/15.
# Day or night mean is left missing when that half of the day has fewer than 3 observations
# (common for sondes and aircraft, which fly mostly in daytime); missing targets are **masked**
# in the loss, not imputed.
#
# **Predictors:** mean latitude, longitude (as sin/cos), mean altitude, month (sin/cos), year,
# mean hours since last land contact of the air mass, fraction of observations with land contact
# within 120 h, mean CO (if measured) + a CO-missing flag, fraction of daytime observations,
# log number of observations, plus one-hot source and TOAR region.

# %%
MIN_OBS = 10
raw["alt"] = raw["alt"].fillna(raw.groupby("platform")["alt"].transform("median")).fillna(10.0)
raw["alt_band"] = (raw["alt"].clip(0, 4999) // 1000).astype(int)
raw["lst"] = (raw["ut"] + raw["lon"] / 15.0) % 24
raw["is_day"] = raw["lst"].between(6, 18, inclusive="left")
raw["land_recent"] = (raw["land_h"] < 120).astype(float)
raw.loc[raw["land_h"].isna(), "land_recent"] = np.nan
raw["lon_rad"] = np.deg2rad(raw["lon"])
raw["lon_s"], raw["lon_c"] = np.sin(raw["lon_rad"]), np.cos(raw["lon_rad"])
raw["o3_day"] = raw["o3"].where(raw["is_day"])
raw["o3_night"] = raw["o3"].where(~raw["is_day"])

KEYS = ["source", "platform", "region", "subregion", "yr", "mo", "alt_band"]
g = raw.groupby(KEYS, sort=False, observed=True)
s = g.agg(
    n_obs=("o3", "size"), lat=("lat", "mean"), lon_s=("lon_s", "mean"), lon_c=("lon_c", "mean"),
    alt=("alt", "mean"), land_h=("land_h", "mean"), land_recent=("land_recent", "mean"),
    co=("co", "mean"), frac_day=("is_day", "mean"),
    o3_mean=("o3", "mean"), o3_median=("o3", "median"), o3_std=("o3", "std"),
    o3_max=("o3", "max"), o3_day_mean=("o3_day", "mean"), o3_night_mean=("o3_night", "mean"),
    n_day=("o3_day", "count"), n_night=("o3_night", "count"),
).reset_index()
q = g["o3"].quantile([0.05, 0.25, 0.75, 0.95]).unstack()
q.columns = ["o3_p05", "o3_p25", "o3_p75", "o3_p95"]
s = s.merge(q.reset_index(), on=KEYS)
s = s[s.n_obs >= MIN_OBS].reset_index(drop=True)
s.loc[s.n_day < 3, "o3_day_mean"] = np.nan
s.loc[s.n_night < 3, "o3_night_mean"] = np.nan
del raw, g

TARGETS = ["o3_mean", "o3_median", "o3_std", "o3_p05", "o3_p25", "o3_p75", "o3_p95",
           "o3_max", "o3_day_mean", "o3_night_mean"]

# Normalise the circular-mean longitude vector and derive the remaining predictors.
r = np.hypot(s.lon_s, s.lon_c) + 1e-9
s["lon_s"], s["lon_c"] = s.lon_s / r, s.lon_c / r
s["mo_s"], s["mo_c"] = np.sin(2 * np.pi * (s.mo - 1) / 12), np.cos(2 * np.pi * (s.mo - 1) / 12)
s["co_missing"] = s.co.isna().astype(float)
s["log_n"] = np.log(s.n_obs)

section(
    "2. SAMPLES AND OZONE METRICS",
    f"""One sample = source x platform x sub-region x year x month x 1-km altitude
    band with at least {MIN_OBS} observations. Below: samples per source and
    altitude band, then the distribution of each target (ppb) and how often it is
    missing (day/night means need at least 3 observations in that half-day).""",
)
print(f"Samples: {len(s):,}  (from {s.n_obs.sum():,} observations)")
print("\nSamples per source and altitude band (km):")
print(pd.crosstab(s.source, s.alt_band, margins=True).to_string())
print(f"\n{'target':<15}{'missing %':>10}{'min':>9}{'median':>9}{'mean':>9}{'max':>9}")
for t in TARGETS:
    v = s[t]
    print(f"{t:<15}{100 * v.isna().mean():>10.1f}{v.min():>9.2f}{v.median():>9.2f}"
          f"{v.mean():>9.2f}{v.max():>9.2f}")

# %% [markdown]
# ## Cell 4 - Train / validation / test split and preprocessing
# Neighbouring months of the same platform are strongly correlated, so a random row split would
# leak information. Instead, whole **platform-year blocks** are assigned to train (70 %),
# validation (15 %) or test (15 %). Validation is used for early stopping and as the BBO fitness;
# test is used only once, at the end.
#
# Numeric predictors are standardised with train statistics (missing land-contact/CO values are
# filled with the train median; the CO-missing flag keeps that information). Targets are
# standardised per metric (log1p first for the skewed `o3_std`).

# %%
NUM_COLS = ["lat", "lon_s", "lon_c", "alt", "mo_s", "mo_c", "yr", "land_h", "land_recent",
            "co", "frac_day", "log_n"]
CAT_COLS = ["source", "region"]
LOG_TARGETS = ["o3_std"]

block = s.platform + "_" + s.yr.astype(int).astype(str)
rng_split = np.random.default_rng(SEED)
ub = block.unique()
u = rng_split.random(len(ub))
assign = dict(zip(ub, np.where(u < 0.70, "train", np.where(u < 0.85, "val", "test"))))
s["split"] = block.map(assign)
tr, va, te = (s[s.split == k].reset_index(drop=True) for k in ("train", "val", "test"))

NUM_FILL = tr[NUM_COLS].median()
NUM_MU = tr[NUM_COLS].fillna(NUM_FILL).mean()
NUM_SD = tr[NUM_COLS].fillna(NUM_FILL).std() + 1e-8
CAT_LEVELS = {c: sorted(tr[c].unique()) for c in CAT_COLS}


def to_model_space(y):
    y = y.copy()
    for j, t in enumerate(TARGETS):
        if t in LOG_TARGETS:
            y[:, j] = np.log1p(np.clip(y[:, j], 0, None))
    return y


Y_tr = tr[TARGETS].to_numpy(np.float64)
Y_MU = np.nanmean(to_model_space(Y_tr), 0)
Y_SD = np.nanstd(to_model_space(Y_tr), 0) + 1e-8


def from_model_space(z):
    y = z * Y_SD + Y_MU
    for j, t in enumerate(TARGETS):
        if t in LOG_TARGETS:
            y[:, j] = np.expm1(y[:, j])
    return np.clip(y, 0, None)


def make_tensors(d):
    xn = ((d[NUM_COLS].fillna(NUM_FILL) - NUM_MU) / NUM_SD).to_numpy(np.float64)
    xc = np.concatenate([np.stack([(d[c] == lv).to_numpy() for lv in CAT_LEVELS[c]], 1)
                         for c in CAT_COLS] + [d[["co_missing"]].to_numpy()], 1).astype(np.float64)
    y = d[TARGETS].to_numpy(np.float64)
    m = ~np.isnan(y)
    z = np.nan_to_num((to_model_space(y) - Y_MU) / Y_SD)
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    return f(xn), f(xc), f(z), f(m), y, m


DATA = {k: make_tensors(d) for k, d in (("train", tr), ("val", va), ("test", te))}
N_NUM, N_CAT, N_OUT = DATA["train"][0].shape[1], DATA["train"][1].shape[1], len(TARGETS)

section(
    "3. SPLIT AND MODEL INPUTS",
    """Platform-year blocks are kept together, so the test set contains
    platform-years the model never saw. Sizes of each split and the input layout.""",
)
for k, d in (("train", tr), ("val", va), ("test", te)):
    print(f"{k:<6} samples={len(d):>6,}  platform-years={d.platform.add(d.yr.astype(str)).nunique():>5}  "
          f"by source={d.source.value_counts().to_dict()}")
print(f"\nNumeric predictors (PLR-embedded, {N_NUM}): {NUM_COLS}")
print(f"One-hot/binary predictors ({N_CAT}): source {CAT_LEVELS['source']}, "
      f"region {CAT_LEVELS['region']}, co_missing")
print(f"Targets ({N_OUT}): {TARGETS}")

# %% [markdown]
# ## Cell 5 - Model: PLR embeddings + multi-target MLP, training and metrics
# **PLR embedding** of a numeric feature x: `v = [sin(2*pi*c*x), cos(2*pi*c*x)]` with K trainable
# frequencies c (initialised from N(0, sigma)), then a feature-specific Linear layer to d_emb
# dimensions and a ReLU. All feature embeddings are concatenated with the one-hot block and fed
# to an MLP (n_layers x [Linear -> ReLU -> Dropout]) with one output per ozone metric.
#
# Training: AdamW, masked MSE over the observed targets, early stopping on validation loss.
# Evaluation: R2, RMSE and MAE per metric in ppb, only where the metric is observed.

# %%
class PLREmbedding(nn.Module):
    """Periodic -> Linear -> ReLU embedding, one independent embedding per feature."""
    def __init__(self, n_features, n_frequencies, sigma, d_embedding):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
        self.weight = nn.Parameter(torch.empty(n_features, 2 * n_frequencies, d_embedding))
        self.bias = nn.Parameter(torch.zeros(n_features, d_embedding))
        bound = 1 / math.sqrt(2 * n_frequencies)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x):                                       # x: (B, F)
        v = 2 * math.pi * self.freq[None] * x[..., None]        # (B, F, K)
        v = torch.cat([torch.sin(v), torch.cos(v)], -1)         # (B, F, 2K)
        v = torch.einsum("bfk,fkd->bfd", v, self.weight) + self.bias
        return torch.relu(v).flatten(1)                          # (B, F*D)


class MultiTargetMLP(nn.Module):
    def __init__(self, hp, use_plr=True):
        super().__init__()
        self.use_plr = use_plr
        if use_plr:
            self.emb = PLREmbedding(N_NUM, hp["n_freq"], hp["sigma"], hp["d_emb"])
            d_in = N_NUM * hp["d_emb"] + N_CAT
        else:
            d_in = N_NUM + N_CAT
        layers = []
        for _ in range(hp["n_layers"]):
            layers += [nn.Linear(d_in, hp["width"]), nn.ReLU(), nn.Dropout(hp["dropout"])]
            d_in = hp["width"]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d_in, N_OUT)

    def forward(self, xn, xc):
        h = self.emb(xn) if self.use_plr else xn
        return self.head(self.body(torch.cat([h, xc], 1)))


def masked_mse(pred, z, m):
    return (((pred - z) ** 2) * m).sum() / m.sum().clamp_min(1)


@torch.no_grad()
def evaluate_loss(model, split):
    xn, xc, z, m, *_ = DATA[split]
    model.eval()
    return masked_mse(model(xn, xc), z, m).item()


def train_model(hp, seed, use_plr=True):
    """AdamW + early stopping on validation masked MSE; returns (model, best val loss, best epoch)."""
    set_seed(seed)
    model = MultiTargetMLP(hp, use_plr).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    xn, xc, z, m, *_ = DATA["train"]
    n = xn.shape[0]
    best, best_state, wait, best_ep = float("inf"), None, 0, 0
    for ep in range(CFG["max_epochs"]):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, hp["batch"]):
            idx = perm[i:i + hp["batch"]]
            loss = masked_mse(model(xn[idx], xc[idx]), z[idx], m[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        vl = evaluate_loss(model, "val")
        if vl < best - 1e-5:
            best, wait, best_ep = vl, 0, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= CFG["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best, best_ep


@torch.no_grad()
def predict(model, split):
    xn, xc, *_ = DATA[split]
    model.eval()
    return from_model_space(model(xn, xc).cpu().numpy())


def metrics(y_true, mask, y_pred):
    rows = []
    for j, t in enumerate(TARGETS):
        k = mask[:, j]
        yt, yp = y_true[k, j], y_pred[k, j]
        ss_res, ss_tot = ((yt - yp) ** 2).sum(), ((yt - yt.mean()) ** 2).sum()
        rows.append(dict(target=t, n=int(k.sum()), R2=1 - ss_res / ss_tot,
                         RMSE=math.sqrt(ss_res / k.sum()), MAE=np.abs(yt - yp).mean()))
    return pd.DataFrame(rows).set_index("target")


section("4. MODEL CHECK", "One forward pass with default settings, to confirm shapes and size.")
_hp = dict(n_layers=3, width=256, dropout=0.1, lr=1e-3, wd=1e-5, batch=256, n_freq=16, sigma=0.1, d_emb=16)
_m = MultiTargetMLP(_hp).to(DEVICE)
print(f"Output shape for 4 samples: {tuple(_m(DATA['train'][0][:4], DATA['train'][1][:4]).shape)}; "
      f"parameters: {sum(p.numel() for p in _m.parameters()):,}")
del _m

# %% [markdown]
# ## Cell 6 - Search space and Biogeography-Based Optimization (BBO)
# Each **habitat** is a vector in [0,1]^9 that decodes to one hyperparameter configuration;
# its **HSI** (habitat suitability index) is the validation loss after training (lower = better).
#
# One BBO generation:
# 1. Rank habitats by HSI. Rank k gets emigration rate `mu_k = (n-k)/n` and immigration rate
#    `lambda_k = 1 - mu_k` (good habitats share features, poor ones receive them).
# 2. **Migration:** for each variable of habitat i, with probability lambda_i copy that variable
#    from a habitat chosen by roulette wheel on mu.
# 3. **Mutation:** with probability `m_max * (1 - P_k/P_max)` (P_k ~ mu_k * lambda_k, the
#    species-count probability) add Gaussian noise (sd 0.2) to the variable.
# 4. **Elitism:** the 2 best habitats are kept unchanged; only changed habitats are re-trained.

# %%
SPACE = [
    ("n_layers", "int", 1, 4),
    ("width", "int_log", 64, 512),
    ("dropout", "float", 0.0, 0.4),
    ("lr", "log", 2e-4, 5e-3),
    ("wd", "log", 1e-6, 1e-2),
    ("batch", "choice", [256, 512, 1024], None),
    ("n_freq", "int", 4, 48),
    ("sigma", "log", 0.01, 2.0),
    ("d_emb", "int", 4, 32),
]
D = len(SPACE)


def decode(u):
    hp = {}
    for x, (name, kind, lo, hi) in zip(np.clip(u, 0, 1), SPACE):
        if kind == "int":
            hp[name] = int(round(lo + x * (hi - lo)))
        elif kind == "int_log":
            hp[name] = int(round(math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo)))))
        elif kind == "float":
            hp[name] = float(lo + x * (hi - lo))
        elif kind == "log":
            hp[name] = float(math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))))
        else:
            hp[name] = lo[min(int(x * len(lo)), len(lo) - 1)]
    return hp


def fmt_hp(hp):
    return (f"L={hp['n_layers']} W={hp['width']} drop={hp['dropout']:.2f} lr={hp['lr']:.1e} "
            f"wd={hp['wd']:.1e} bs={hp['batch']} K={hp['n_freq']} sigma={hp['sigma']:.3f} d_emb={hp['d_emb']}")


EVAL_LOG = {"BBO": [], "Random search": []}


def fitness(u, algo):
    hp = decode(u)
    t = time.time()
    _, vl, ep = train_model(hp, SEED)
    EVAL_LOG[algo].append(vl)
    print(f"    [{algo} eval {len(EVAL_LOG[algo]):>3}] val_loss={vl:.4f} epochs={ep:>3} "
          f"({time.time() - t:5.1f}s) | {fmt_hp(hp)}")
    return vl


def bbo(pop_size, gens, rng):
    habitats = rng.random((pop_size, D))
    hsi = np.array([fitness(h, "BBO") for h in habitats])
    history = []
    for gen in range(gens):
        order = np.argsort(hsi)
        habitats, hsi = habitats[order], hsi[order]
        history.append((gen, hsi[0], hsi.mean()))
        print(f"  >> Generation {gen}: best HSI={hsi[0]:.4f}  mean HSI={hsi.mean():.4f}")
        k = np.arange(pop_size)
        mu = (pop_size - k) / pop_size
        lam = 1 - mu
        prob = mu * lam + 1e-12
        mut = CFG["mutation_max"] * (1 - prob / prob.max())
        new = habitats.copy()
        for i in range(pop_size):
            for d in range(D):
                if rng.random() < lam[i]:
                    w = mu.copy(); w[i] = 0
                    new[i, d] = habitats[rng.choice(pop_size, p=w / w.sum()), d]
                if rng.random() < mut[i]:
                    new[i, d] = np.clip(new[i, d] + rng.normal(0, 0.2), 0, 1)
        new[:CFG["elites"]] = habitats[:CFG["elites"]]
        new_hsi = hsi.copy()
        for i in range(CFG["elites"], pop_size):
            new_hsi[i] = hsi[i] if np.allclose(new[i], habitats[i]) else fitness(new[i], "BBO")
        habitats, hsi = new, new_hsi
    order = np.argsort(hsi)
    history.append((gens, hsi[order[0]], hsi.mean()))
    print(f"  >> Final population: best HSI={hsi[order[0]]:.4f}  mean HSI={hsi.mean():.4f}")
    return habitats[order[0]], hsi[order[0]], history

# %% [markdown]
# ## Cell 7 - Run BBO
# Trains every habitat of the initial population and of each generation. Each printed line is one
# trained configuration: its validation loss (HSI), the epoch where early stopping kept the best
# weights, the training time and the decoded hyperparameters. This is the slowest cell.

# %%
section(
    "5. BIOGEOGRAPHY-BASED OPTIMIZATION (BBO) OF PLR-MLP HYPERPARAMETERS",
    f"""Each line is one habitat (configuration) trained on the train split;
    val_loss = masked MSE on standardised targets of the validation split = HSI
    (lower is better). Population {CFG['pop']}, generations {CFG['gens']},
    elites {CFG['elites']}, max epochs {CFG['max_epochs']}, patience {CFG['patience']}.""",
)
t_bbo = time.time()
best_u, best_val, bbo_hist = bbo(CFG["pop"], CFG["gens"], np.random.default_rng(SEED))
t_bbo = time.time() - t_bbo
BBO_HP = decode(best_u)
print(f"\nBBO finished in {t_bbo / 60:.1f} min with {len(EVAL_LOG['BBO'])} evaluations.")
print(f"Best BBO configuration: {fmt_hp(BBO_HP)} (val_loss={best_val:.4f})")

# %% [markdown]
# ## Cell 8 - Random-search baseline with the same budget
# Draws as many uniformly random configurations as BBO evaluated, trained the same way.
# This answers: *does the guided BBO search find better settings than undirected search?*

# %%
budget = len(EVAL_LOG["BBO"])
section(
    "6. RANDOM-SEARCH BASELINE (SAME EVALUATION BUDGET)",
    f"""{budget} random configurations from the same search space, same training
    procedure and seed, so the only difference to BBO is how candidates are chosen.""",
)
rng_rs = np.random.default_rng(SEED + 1)
rs_best_u, rs_best_val = None, float("inf")
t_rs = time.time()
for _ in range(budget):
    u_rs = rng_rs.random(D)
    v = fitness(u_rs, "Random search")
    if v < rs_best_val:
        rs_best_u, rs_best_val = u_rs, v
t_rs = time.time() - t_rs
RS_HP = decode(rs_best_u)
print(f"\nRandom search finished in {t_rs / 60:.1f} min.")
print(f"Best random-search configuration: {fmt_hp(RS_HP)} (val_loss={rs_best_val:.4f})")

section(
    "7. CONVERGENCE: BEST VALIDATION LOSS FOUND SO FAR",
    """Best-so-far HSI after a given number of evaluations for BBO and random
    search, and BBO's best and mean population HSI per generation (lower is better).""",
)
cb, cr = np.minimum.accumulate(EVAL_LOG["BBO"]), np.minimum.accumulate(EVAL_LOG["Random search"])
print(f"{'evals':>6}{'BBO best':>12}{'RS best':>12}")
for i in sorted(set(np.linspace(0, budget - 1, min(budget, 10)).astype(int))):
    print(f"{i + 1:>6}{cb[i]:>12.4f}{cr[i]:>12.4f}")
print(f"\n{'generation':>10}{'best HSI':>12}{'mean HSI':>12}")
for gen, b, mn in bbo_hist:
    print(f"{gen:>10}{b:>12.4f}{mn:>12.4f}")

# %% [markdown]
# ## Cell 9 - Convergence plot (notebook only)
# Best validation loss found so far versus number of trained configurations. A curve that drops
# faster and lower means a more efficient search. (In script mode this cell is skipped, because
# a plot cannot be stored as text; the table above has the same numbers.)

# %%
if IN_NOTEBOOK:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(1, budget + 1)
    ax.plot(x, cb, color="#257de0", lw=2, label="BBO")
    ax.plot(x, cr, color="#f47230", lw=2, label="Random search")
    ax.set_xlabel("Trained configurations")
    ax.set_ylabel("Best validation loss so far")
    ax.set_title("Hyperparameter search convergence", loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## Cell 10 - Final multi-seed evaluation on the test set
# Each model is retrained with several seeds and scored once on the untouched test split, in ppb:
# * **Climatology** - the train mean of each metric for the same source, region and month
#   (a strong, physically meaningful baseline);
# * **Plain MLP** - default hyperparameters, raw numeric inputs (no PLR);
# * **PLR-MLP default** - PLR embeddings, default hyperparameters;
# * **PLR-MLP random search** and **PLR-MLP BBO** - the tuned settings from Cells 7-8.

# %%
DEFAULT_HP = dict(n_layers=3, width=256, dropout=0.1, lr=1e-3, wd=1e-5, batch=256,
                  n_freq=16, sigma=0.1, d_emb=16)
MODELS = [("Plain MLP (default HP, no PLR)", DEFAULT_HP, False),
          ("PLR-MLP (default HP)", DEFAULT_HP, True),
          ("PLR-MLP (random-search HP)", RS_HP, True),
          ("PLR-MLP (BBO HP)", BBO_HP, True)]
y_te, m_te = DATA["test"][4], DATA["test"][5]

section(
    "8. FINAL TEST-SET EVALUATION (MULTI-SEED)",
    f"""Each neural model is retrained {CFG['final_seeds']} times (different seeds) and
    evaluated on the test split. 'mean R2' = R2 averaged over the 10 ozone metrics,
    shown as mean +/- std over seeds. Climatology = train mean per
    source x region x month (falls back to source x month, then the overall mean).""",
)
clim = te[["source", "region", "mo"]].copy()
for t in TARGETS:
    c1 = tr.groupby(["source", "region", "mo"])[t].mean().rename("c1")
    c2 = tr.groupby(["source", "mo"])[t].mean().rename("c2")
    tmp = te[["source", "region", "mo"]].join(c1, on=["source", "region", "mo"]).join(c2, on=["source", "mo"])
    clim[t] = tmp.c1.fillna(tmp.c2).fillna(tr[t].mean())
RESULTS = {"Climatology (source x region x month)": [metrics(y_te, m_te, clim[TARGETS].to_numpy())]}
print(f"{'Climatology (source x region x month)':<40} mean R2={RESULTS['Climatology (source x region x month)'][0].R2.mean():.4f}")
PRED = {}
for name, hp, plr in MODELS:
    RESULTS[name], preds = [], []
    for sd in range(CFG["final_seeds"]):
        model, vl, ep = train_model(hp, 1000 + sd, use_plr=plr)
        p = predict(model, "test")
        preds.append(p)
        RESULTS[name].append(metrics(y_te, m_te, p))
    PRED[name] = np.mean(preds, 0)
    r2s = [r.R2.mean() for r in RESULTS[name]]
    print(f"{name:<40} mean R2={np.mean(r2s):.4f} +/- {np.std(r2s):.4f}  "
          f"(params={sum(p.numel() for p in model.parameters()):,}, last seed best epoch {ep})")

# %% [markdown]
# ## Cell 11 - Comparison tables
# Summary over all metrics, per-metric results of the BBO-tuned model, and R2 of every model for
# every metric. The ensemble row averages the predictions of the BBO model's seeds.

# %%
section(
    "9. MODEL COMPARISON SUMMARY (TEST SET)",
    """Averaged over the 10 ozone metrics and over seeds. All metrics are in ppb,
    so RMSE and MAE are directly comparable between rows. Higher R2 is better;
    lower RMSE/MAE is better.""",
)
ens = metrics(y_te, m_te, PRED["PLR-MLP (BBO HP)"])
RESULTS["PLR-MLP (BBO HP), seed ensemble"] = [ens]
print(f"{'model':<40}{'mean R2':>9}{'std':>8}{'RMSE ppb':>10}{'MAE ppb':>9}")
for name, runs in RESULTS.items():
    r2 = [r.R2.mean() for r in runs]
    print(f"{name:<40}{np.mean(r2):>9.4f}{np.std(r2):>8.4f}"
          f"{np.mean([r.RMSE.mean() for r in runs]):>10.3f}{np.mean([r.MAE.mean() for r in runs]):>9.3f}")

section(
    "10. PER-METRIC TEST RESULTS OF THE BBO-TUNED PLR-MLP",
    """Seed-averaged R2, RMSE and MAE (ppb) per ozone metric; n = test samples where
    the metric is observed; dR2 columns = gain over the plain MLP and over climatology.""",
)
avg = lambda runs: sum(runs) / len(runs)
bbo_df = avg(RESULTS["PLR-MLP (BBO HP)"])
bbo_df["dR2 vs plain MLP"] = bbo_df.R2 - avg(RESULTS["Plain MLP (default HP, no PLR)"]).R2
bbo_df["dR2 vs climatology"] = bbo_df.R2 - RESULTS["Climatology (source x region x month)"][0].R2
bbo_df["n"] = bbo_df.n.astype(int)
with pd.option_context("display.width", 140, "display.float_format", "{:.4f}".format):
    print(bbo_df.to_string())

section("11. R2 PER METRIC FOR EVERY MODEL", "Seed-averaged test R2; rows = ozone metrics, columns = models.")
short = {"Climatology (source x region x month)": "Clim", "Plain MLP (default HP, no PLR)": "MLP",
         "PLR-MLP (default HP)": "PLR-def", "PLR-MLP (random-search HP)": "PLR-RS",
         "PLR-MLP (BBO HP)": "PLR-BBO", "PLR-MLP (BBO HP), seed ensemble": "BBO-ens"}
R2TAB = pd.DataFrame({short[k]: avg([r.R2 for r in v]) for k, v in RESULTS.items()})
with pd.option_context("display.width", 140, "display.float_format", "{:.4f}".format):
    print(R2TAB.to_string())
single = R2TAB.drop(columns=["BBO-ens"])
print(f"\nMetrics where the BBO PLR-MLP (single model) has the best R2: "
      f"{(single.idxmax(1) == 'PLR-BBO').sum()} / {len(single)}")

# %% [markdown]
# ## Cell 12 - Results by measurement source
# R2 of the BBO seed ensemble for the mean ozone metric, separately for each data source and
# altitude band. Shows where the model is reliable (e.g. long-term surface sites) and where it is
# weaker (e.g. short aircraft campaigns).

# %%
section(
    "12. TEST RESULTS BY SOURCE (BBO PLR-MLP SEED ENSEMBLE, o3_mean)",
    """R2 / RMSE (ppb) for the mean ozone of each test sample, split by measurement
    source and by altitude band. Small groups (n < 30) are less reliable.""",
)
pm = PRED["PLR-MLP (BBO HP)"][:, TARGETS.index("o3_mean")]
ym = y_te[:, TARGETS.index("o3_mean")]
for col in ("source", "alt_band"):
    print(f"\n{col:<12}{'n':>7}{'R2':>9}{'RMSE':>9}{'MAE':>9}")
    for key, idx in te.groupby(col).indices.items():
        yt, yp = ym[idx], pm[idx]
        r2 = 1 - ((yt - yp) ** 2).sum() / max(((yt - yt.mean()) ** 2).sum(), 1e-9)
        print(f"{str(key):<12}{len(idx):>7}{r2:>9.3f}{math.sqrt(((yt - yp) ** 2).mean()):>9.2f}"
              f"{np.abs(yt - yp).mean():>9.2f}")

# %% [markdown]
# ## Cell 13 - Predicted vs observed plots (notebook only)
# One panel per ozone metric for the BBO seed ensemble on the test set. Points on the dashed
# diagonal are perfect predictions.

# %%
if IN_NOTEBOOK:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2))
    P = PRED["PLR-MLP (BBO HP)"]
    for j, (ax, t) in enumerate(zip(axes.ravel(), TARGETS)):
        k = m_te[:, j]
        ax.scatter(y_te[k, j], P[k, j], s=4, alpha=0.35, color="#257de0", linewidths=0)
        lo, hi = 0, np.nanpercentile(y_te[k, j], 99.5) * 1.05
        ax.plot([lo, hi], [lo, hi], ls="--", color="#666666", lw=1)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(f"{t}  R2={bbo_df.loc[t, 'R2']:.2f}", fontsize=9, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.supxlabel("Observed (ppb)"); fig.supylabel("Predicted (ppb)")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## Cell 14 - Run information and saving the output into this script
# Prints the chosen hyperparameters, timings and library versions. In script mode it then writes
# everything printed during the run into the RESULTS block at the bottom of this file
# (replacing the block from the previous run).

# %%
section("13. RUN INFORMATION", "Hyperparameters, timings and software versions for reproducibility.")
print(f"Run finished:  {datetime.now():%Y-%m-%d %H:%M:%S}")
print(f"Total runtime: {(time.time() - T0) / 60:.1f} min (BBO {t_bbo / 60:.1f} min, random search {t_rs / 60:.1f} min)")
print(f"Mode: {'QUICK' if QUICK else 'FULL'} | config: {CFG}")
print(f"Default HP:       {fmt_hp(DEFAULT_HP)}")
print(f"Random-search HP: {fmt_hp(RS_HP)}")
print(f"BBO HP:           {fmt_hp(BBO_HP)}")
print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, numpy {np.__version__}, pandas {pd.__version__}")


def write_results_into_script():
    sys.stdout = TEE.stream
    path = os.path.abspath(__file__)
    start = "# " + "=" * 30 + " RESULTS (auto-generated) START " + "=" * 14
    end = "# " + "=" * 30 + " RESULTS (auto-generated) END " + "=" * 16
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    if start in lines:
        lines = lines[:lines.index(start)]
    while lines and lines[-1] == "":
        lines.pop()
    out = [start,
           "# Output of the most recent script run. Every section starts with a short",
           "# description of what it shows. Re-running the script replaces this block.",
           "#"]
    out += [("# " + ln).rstrip() for ln in TEE.buf.getvalue().strip("\n").split("\n")]
    out.append(end)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines + ["", ""] + out) + "\n")
    print(f"\nResults written into {os.path.basename(path)} (bottom of the file).")


if not IN_NOTEBOOK:
    write_results_into_script()


# ============================== RESULTS (auto-generated) START ==============
# Output of the most recent script run. Every section starts with a short
# description of what it shows. Re-running the script replaces this block.
#
# ==============================================================================
# 0. SETTINGS
# ------------------------------------------------------------------------------
#   Data folder, search budget and hardware used for this run.
# ------------------------------------------------------------------------------
# Data folder: C:\Users\sweth\Downloads\3rd Sem\New Project and Internship\fully downloaded new data
# Mode: FULL | config: {'pop': 8, 'gens': 5, 'max_epochs': 60, 'patience': 6, 'final_seeds': 3, 'elites': 2, 'mutation_max': 0.15, 'threads': 2} | device: cpu
#
# ==============================================================================
# 1. RAW DATA LOADED
# ------------------------------------------------------------------------------
#   Rows read from each file, the years covered and the ozone range (ppb).
#   Rows without ozone, region or time are dropped. Negative ozone values
#   (instrument noise around zero) are clipped to 0.
# ------------------------------------------------------------------------------
# airborne    rows=  424,005 kept=  424,005 platforms= 55 years=1987-2020 O3 median= 41.0 ppb ( 1.6s)
# ozonesonde  rows=  666,471 kept=  666,469 platforms= 30 years=1967-2023 O3 median= 38.2 ppb ( 5.3s)
# ship_buoy   rows=  208,291 kept=  208,291 platforms= 68 years=1977-2022 O3 median= 23.9 ppb ( 1.0s)
# polar       rows=1,048,546 kept=1,048,546 platforms=  4 years=1973-2021 O3 median= 28.6 ppb ( 5.5s)
# coastal     rows=3,650,257 kept=3,650,257 platforms= 21 years=1957-2022 O3 median= 29.3 ppb (31.3s)
#
# Total observations: 5,997,568
# Note: the polar-sites file contains exactly 1,048,546 data rows (the Excel row limit), so it
# holds only the first sites of its inventory (alert, barrow, southpole, syowa).
#
# ==============================================================================
# 2. SAMPLES AND OZONE METRICS
# ------------------------------------------------------------------------------
#   One sample = source x platform x sub-region x year x month x 1-km altitude
#   band with at least 10 observations. Below: samples per source and
#   altitude band, then the distribution of each target (ppb) and how often it is
#   missing (day/night means need at least 3 observations in that half-day).
# ------------------------------------------------------------------------------
# Samples: 39,573  (from 5,976,741 observations)
#
# Samples per source and altitude band (km):
# alt_band        0     1     2     3     4    All
# source
# airborne      284   269   274   284   292   1403
# coastal      4412     0   430   598     0   5440
# ozonesonde   5705  5889  5938  6309  6306  30147
# polar         957     0   557     0     0   1514
# ship_buoy    1069     0     0     0     0   1069
# All         12427  6158  7199  7191  6598  39573
#
# target          missing %      min   median     mean      max
# o3_mean               0.0     1.24    35.58    36.63    90.70
# o3_median             0.0     0.20    35.45    36.43    92.90
# o3_std                0.0     0.11     5.55     6.50    48.78
# o3_p05                0.0     0.00    27.13    27.58    84.81
# o3_p25                0.0     0.00    31.75    32.11    87.00
# o3_p75                0.0     0.60    39.80    40.95   111.54
# o3_p95                0.0     3.99    44.72    46.24   192.82
# o3_max                0.0     4.00    47.35    49.33   296.44
# o3_day_mean           9.2     1.02    35.91    36.90    90.70
# o3_night_mean        63.5     0.00    31.35    31.51    88.82
#
# ==============================================================================
# 3. SPLIT AND MODEL INPUTS
# ------------------------------------------------------------------------------
#   Platform-year blocks are kept together, so the test set contains
#   platform-years the model never saw. Sizes of each split and the input layout.
# ------------------------------------------------------------------------------
# train  samples=27,533  platform-years=  944  by source={'ozonesonde': 20947, 'coastal': 3877, 'polar': 1036, 'airborne': 839, 'ship_buoy': 834}
# val    samples= 6,158  platform-years=  201  by source={'ozonesonde': 4795, 'coastal': 738, 'airborne': 316, 'polar': 200, 'ship_buoy': 109}
# test   samples= 5,882  platform-years=  206  by source={'ozonesonde': 4405, 'coastal': 825, 'polar': 278, 'airborne': 248, 'ship_buoy': 126}
#
# Numeric predictors (PLR-embedded, 12): ['lat', 'lon_s', 'lon_c', 'alt', 'mo_s', 'mo_c', 'yr', 'land_h', 'land_recent', 'co', 'frac_day', 'log_n']
# One-hot/binary predictors (16): source ['airborne', 'coastal', 'ozonesonde', 'polar', 'ship_buoy'], region ['R1', 'R10', 'R11', 'R2', 'R3', 'R4', 'R5', 'R7', 'R8', 'R9'], co_missing
# Targets (10): ['o3_mean', 'o3_median', 'o3_std', 'o3_p05', 'o3_p25', 'o3_p75', 'o3_p95', 'o3_max', 'o3_day_mean', 'o3_night_mean']
#
# ==============================================================================
# 4. MODEL CHECK
# ------------------------------------------------------------------------------
#   One forward pass with default settings, to confirm shapes and size.
# ------------------------------------------------------------------------------
# Output shape for 4 samples: (4, 10); parameters: 194,186
#
# ==============================================================================
# 5. BIOGEOGRAPHY-BASED OPTIMIZATION (BBO) OF PLR-MLP HYPERPARAMETERS
# ------------------------------------------------------------------------------
#   Each line is one habitat (configuration) trained on the train split;
#   val_loss = masked MSE on standardised targets of the validation split = HSI
#   (lower is better). Population 8, generations 5,
#   elites 2, max epochs 60, patience 6.
# ------------------------------------------------------------------------------
#     [BBO eval   1] val_loss=0.2166 epochs= 15 ( 35.2s) | L=3 W=159 drop=0.34 lr=1.9e-03 wd=2.4e-06 bs=1024 K=37 sigma=0.644 d_emb=8
#     [BBO eval   2] val_loss=0.2062 epochs= 39 ( 45.5s) | L=2 W=138 drop=0.37 lr=1.6e-03 wd=2.0e-03 bs=512 K=14 sigma=0.189 d_emb=6
#     [BBO eval   3] val_loss=0.2040 epochs= 50 (128.2s) | L=3 W=238 drop=0.30 lr=6.3e-04 wd=7.6e-03 bs=1024 K=38 sigma=0.028 d_emb=17
#     [BBO eval   4] val_loss=0.2199 epochs= 23 ( 28.2s) | L=1 W=88 drop=0.27 lr=2.2e-03 wd=7.4e-03 bs=256 K=20 sigma=0.120 d_emb=9
#     [BBO eval   5] val_loss=0.2075 epochs= 36 ( 39.6s) | L=1 W=172 drop=0.09 lr=1.7e-03 wd=5.6e-05 bs=1024 K=35 sigma=0.052 d_emb=27
#     [BBO eval   6] val_loss=0.2159 epochs=  9 ( 25.8s) | L=3 W=143 drop=0.12 lr=1.8e-03 wd=3.6e-06 bs=256 K=4 sigma=0.647 d_emb=23
#     [BBO eval   7] val_loss=0.2066 epochs= 17 ( 79.2s) | L=3 W=325 drop=0.18 lr=1.2e-03 wd=3.6e-06 bs=256 K=33 sigma=0.121 d_emb=20
#     [BBO eval   8] val_loss=0.2054 epochs= 15 ( 63.2s) | L=3 W=240 drop=0.22 lr=1.2e-03 wd=1.6e-05 bs=256 K=23 sigma=0.031 d_emb=15
#   >> Generation 0: best HSI=0.2040  mean HSI=0.2103
#     [BBO eval   9] val_loss=0.2123 epochs= 37 ( 56.3s) | L=3 W=143 drop=0.37 lr=1.6e-03 wd=2.0e-03 bs=512 K=14 sigma=0.028 d_emb=8
#     [BBO eval  10] val_loss=0.2093 epochs= 11 ( 35.7s) | L=2 W=325 drop=0.18 lr=1.2e-03 wd=3.6e-06 bs=256 K=14 sigma=0.647 d_emb=6
#     [BBO eval  11] val_loss=0.2091 epochs= 44 ( 48.0s) | L=1 W=172 drop=0.09 lr=1.7e-03 wd=2.0e-03 bs=1024 K=37 sigma=0.052 d_emb=27
#     [BBO eval  12] val_loss=0.2028 epochs= 21 ( 43.3s) | L=3 W=143 drop=0.12 lr=1.2e-03 wd=3.6e-06 bs=256 K=4 sigma=0.052 d_emb=6
#     [BBO eval  13] val_loss=0.2160 epochs= 23 ( 37.5s) | L=3 W=159 drop=0.30 lr=1.2e-03 wd=3.6e-06 bs=1024 K=38 sigma=0.644 d_emb=6
#     [BBO eval  14] val_loss=0.2204 epochs= 29 ( 26.5s) | L=1 W=98 drop=0.30 lr=1.9e-03 wd=7.4e-03 bs=1024 K=35 sigma=0.121 d_emb=15
#   >> Generation 1: best HSI=0.2028  mean HSI=0.2099
#     [BBO eval  15] val_loss=0.2052 epochs= 15 ( 49.4s) | L=3 W=240 drop=0.22 lr=1.2e-03 wd=1.6e-05 bs=256 K=23 sigma=0.031 d_emb=17
#     [BBO eval  16] val_loss=0.2043 epochs= 27 ( 36.4s) | L=3 W=159 drop=0.09 lr=1.7e-03 wd=2.0e-03 bs=1024 K=14 sigma=0.052 d_emb=15
#     [BBO eval  17] val_loss=0.2095 epochs=  8 ( 28.6s) | L=2 W=325 drop=0.18 lr=1.2e-03 wd=3.6e-06 bs=256 K=14 sigma=0.647 d_emb=15
#     [BBO eval  18] val_loss=0.2070 epochs= 34 ( 38.0s) | L=3 W=159 drop=0.12 lr=1.7e-03 wd=3.6e-06 bs=1024 K=4 sigma=0.028 d_emb=6
#     [BBO eval  19] val_loss=0.2118 epochs= 19 ( 37.1s) | L=3 W=143 drop=0.30 lr=1.2e-03 wd=1.6e-05 bs=256 K=14 sigma=0.121 d_emb=6
#     [BBO eval  20] val_loss=0.2181 epochs= 30 ( 27.6s) | L=1 W=143 drop=0.30 lr=1.2e-03 wd=1.7e-05 bs=256 K=4 sigma=0.121 d_emb=4
#   >> Generation 2: best HSI=0.2028  mean HSI=0.2079
#     [BBO eval  21] val_loss=0.2023 epochs= 24 ( 33.7s) | L=3 W=159 drop=0.09 lr=1.7e-03 wd=2.0e-03 bs=1024 K=23 sigma=0.052 d_emb=15
#     [BBO eval  22] val_loss=0.2047 epochs= 19 ( 56.9s) | L=3 W=240 drop=0.09 lr=1.2e-03 wd=1.6e-05 bs=256 K=23 sigma=0.052 d_emb=17
#     [BBO eval  23] val_loss=0.2033 epochs= 22 ( 79.9s) | L=3 W=325 drop=0.12 lr=6.3e-04 wd=3.6e-06 bs=256 K=14 sigma=0.052 d_emb=15
#     [BBO eval  24] val_loss=0.2031 epochs= 24 ( 45.4s) | L=3 W=238 drop=0.22 lr=1.2e-03 wd=3.6e-06 bs=1024 K=14 sigma=0.028 d_emb=15
#     [BBO eval  25] val_loss=0.2143 epochs= 11 ( 28.3s) | L=3 W=159 drop=0.30 lr=1.2e-03 wd=3.6e-06 bs=256 K=14 sigma=0.647 d_emb=17
#     [BBO eval  26] val_loss=0.2043 epochs= 22 ( 31.9s) | L=2 W=178 drop=0.22 lr=1.7e-03 wd=1.7e-05 bs=256 K=4 sigma=0.052 d_emb=4
#   >> Generation 3: best HSI=0.2023  mean HSI=0.2048
#     [BBO eval  27] val_loss=0.2002 epochs= 26 ( 47.4s) | L=3 W=238 drop=0.22 lr=1.7e-03 wd=3.6e-06 bs=1024 K=14 sigma=0.028 d_emb=15
#     [BBO eval  28] val_loss=0.2038 epochs= 16 ( 61.9s) | L=3 W=325 drop=0.09 lr=1.2e-03 wd=3.6e-06 bs=256 K=4 sigma=0.052 d_emb=15
#     [BBO eval  29] val_loss=0.2098 epochs= 30 ( 62.8s) | L=3 W=143 drop=0.30 lr=6.3e-04 wd=7.6e-03 bs=256 K=38 sigma=0.028 d_emb=17
#     [BBO eval  30] val_loss=0.2043 epochs= 59 ( 46.6s) | L=2 W=143 drop=0.22 lr=1.2e-03 wd=3.6e-06 bs=1024 K=14 sigma=0.052 d_emb=15
#     [BBO eval  31] val_loss=0.2030 epochs= 34 ( 59.6s) | L=3 W=143 drop=0.09 lr=1.2e-03 wd=2.0e-03 bs=256 K=14 sigma=0.052 d_emb=6
#     [BBO eval  32] val_loss=0.2013 epochs= 28 ( 78.0s) | L=3 W=351 drop=0.09 lr=1.2e-03 wd=3.6e-06 bs=1024 K=14 sigma=0.075 d_emb=15
#   >> Generation 4: best HSI=0.2002  mean HSI=0.2034
#     [BBO eval  33] val_loss=0.2011 epochs= 41 ( 44.5s) | L=3 W=143 drop=0.09 lr=1.7e-03 wd=2.0e-03 bs=1024 K=4 sigma=0.075 d_emb=15
#     [BBO eval  34] val_loss=0.2028 epochs= 21 ( 38.6s) | L=3 W=143 drop=0.12 lr=1.2e-03 wd=3.6e-06 bs=256 K=4 sigma=0.052 d_emb=6
#     [BBO eval  35] val_loss=0.2051 epochs= 14 ( 28.8s) | L=3 W=159 drop=0.22 lr=1.7e-03 wd=2.0e-03 bs=256 K=4 sigma=0.028 d_emb=6
#     [BBO eval  36] val_loss=0.2034 epochs= 19 ( 73.2s) | L=3 W=325 drop=0.22 lr=1.2e-03 wd=3.6e-06 bs=256 K=14 sigma=0.028 d_emb=15
#     [BBO eval  37] val_loss=0.2044 epochs= 51 ( 53.0s) | L=3 W=143 drop=0.09 lr=1.2e-03 wd=3.6e-06 bs=1024 K=14 sigma=0.052 d_emb=6
#     [BBO eval  38] val_loss=0.2071 epochs= 24 ( 50.8s) | L=3 W=238 drop=0.30 lr=1.7e-03 wd=2.0e-03 bs=1024 K=38 sigma=0.028 d_emb=15
#   >> Final population: best HSI=0.2002  mean HSI=0.2032
#
# BBO finished in 30.5 min with 38 evaluations.
# Best BBO configuration: L=3 W=238 drop=0.22 lr=1.7e-03 wd=3.6e-06 bs=1024 K=14 sigma=0.028 d_emb=15 (val_loss=0.2002)
#
# ==============================================================================
# 6. RANDOM-SEARCH BASELINE (SAME EVALUATION BUDGET)
# ------------------------------------------------------------------------------
#   38 random configurations from the same search space, same training
#   procedure and seed, so the only difference to BBO is how candidates are chosen.
# ------------------------------------------------------------------------------
#     [Random search eval   1] val_loss=0.2068 epochs= 30 ( 45.4s) | L=3 W=70 drop=0.01 lr=3.0e-03 wd=2.2e-04 bs=256 K=37 sigma=0.040 d_emb=16
#     [Random search eval   2] val_loss=0.2056 epochs= 23 ( 72.9s) | L=2 W=467 drop=0.36 lr=4.9e-04 wd=1.3e-05 bs=512 K=4 sigma=0.051 d_emb=31
#     [Random search eval   3] val_loss=0.2802 epochs= 13 ( 33.4s) | L=4 W=195 drop=0.19 lr=4.2e-03 wd=2.4e-04 bs=1024 K=48 sigma=0.012 d_emb=7
#     [Random search eval   4] val_loss=0.2077 epochs= 30 ( 41.9s) | L=3 W=83 drop=0.14 lr=5.3e-04 wd=1.6e-04 bs=256 K=24 sigma=0.190 d_emb=7
#     [Random search eval   5] val_loss=0.2020 epochs= 22 ( 43.2s) | L=2 W=183 drop=0.12 lr=7.7e-04 wd=4.6e-05 bs=256 K=30 sigma=0.015 d_emb=20
#     [Random search eval   6] val_loss=0.2102 epochs= 35 ( 38.4s) | L=1 W=196 drop=0.34 lr=5.1e-04 wd=2.1e-06 bs=256 K=23 sigma=0.256 d_emb=8
#     [Random search eval   7] val_loss=0.2058 epochs= 42 ( 47.4s) | L=1 W=369 drop=0.18 lr=1.3e-03 wd=1.6e-03 bs=1024 K=42 sigma=0.055 d_emb=9
#     [Random search eval   8] val_loss=0.2173 epochs= 40 ( 31.3s) | L=1 W=146 drop=0.24 lr=1.2e-03 wd=3.3e-03 bs=1024 K=26 sigma=0.019 d_emb=18
#     [Random search eval   9] val_loss=0.2013 epochs= 28 (122.2s) | L=4 W=400 drop=0.27 lr=1.7e-03 wd=2.1e-03 bs=1024 K=31 sigma=0.084 d_emb=15
#     [Random search eval  10] val_loss=0.2080 epochs= 11 ( 33.8s) | L=2 W=400 drop=0.26 lr=2.9e-03 wd=1.0e-04 bs=512 K=35 sigma=0.396 d_emb=10
#     [Random search eval  11] val_loss=0.2137 epochs= 57 ( 70.9s) | L=4 W=102 drop=0.26 lr=6.4e-04 wd=1.3e-05 bs=1024 K=34 sigma=0.045 d_emb=24
#     [Random search eval  12] val_loss=0.2407 epochs= 10 ( 17.0s) | L=3 W=136 drop=0.37 lr=4.5e-03 wd=1.2e-05 bs=1024 K=13 sigma=0.032 d_emb=26
#     [Random search eval  13] val_loss=0.2105 epochs= 16 ( 47.8s) | L=4 W=180 drop=0.13 lr=5.0e-04 wd=6.5e-05 bs=512 K=44 sigma=0.525 d_emb=29
#     [Random search eval  14] val_loss=0.2153 epochs= 18 ( 29.5s) | L=3 W=157 drop=0.38 lr=1.4e-03 wd=6.5e-05 bs=1024 K=37 sigma=0.206 d_emb=18
#     [Random search eval  15] val_loss=0.2101 epochs= 24 ( 50.7s) | L=4 W=184 drop=0.22 lr=4.1e-03 wd=7.0e-03 bs=512 K=23 sigma=0.022 d_emb=7
#     [Random search eval  16] val_loss=0.3959 epochs= 59 ( 48.1s) | L=2 W=65 drop=0.34 lr=4.1e-04 wd=4.3e-06 bs=512 K=32 sigma=0.012 d_emb=8
#     [Random search eval  17] val_loss=0.2140 epochs= 19 ( 67.1s) | L=4 W=228 drop=0.37 lr=3.9e-04 wd=1.6e-03 bs=256 K=31 sigma=0.709 d_emb=9
#     [Random search eval  18] val_loss=0.2089 epochs= 22 ( 27.0s) | L=1 W=245 drop=0.19 lr=1.1e-03 wd=6.0e-04 bs=1024 K=32 sigma=0.817 d_emb=31
#     [Random search eval  19] val_loss=0.2057 epochs= 17 ( 29.1s) | L=4 W=145 drop=0.10 lr=3.2e-03 wd=2.1e-05 bs=1024 K=13 sigma=0.025 d_emb=16
#     [Random search eval  20] val_loss=0.2195 epochs= 44 ( 51.4s) | L=2 W=76 drop=0.38 lr=5.7e-04 wd=2.9e-06 bs=256 K=7 sigma=0.195 d_emb=26
#     [Random search eval  21] val_loss=0.2075 epochs= 40 ( 48.8s) | L=3 W=147 drop=0.31 lr=7.7e-04 wd=1.1e-06 bs=512 K=9 sigma=0.022 d_emb=8
#     [Random search eval  22] val_loss=0.2079 epochs= 22 ( 24.4s) | L=2 W=127 drop=0.23 lr=4.0e-03 wd=2.2e-04 bs=1024 K=47 sigma=0.163 d_emb=7
#     [Random search eval  23] val_loss=0.2085 epochs= 10 ( 27.2s) | L=1 W=369 drop=0.25 lr=9.8e-04 wd=8.3e-04 bs=256 K=42 sigma=0.456 d_emb=19
#     [Random search eval  24] val_loss=0.2018 epochs= 20 ( 44.9s) | L=3 W=220 drop=0.18 lr=1.0e-03 wd=1.1e-06 bs=512 K=47 sigma=0.100 d_emb=8
#     [Random search eval  25] val_loss=0.2106 epochs= 17 ( 25.9s) | L=3 W=161 drop=0.07 lr=9.1e-04 wd=3.8e-06 bs=1024 K=25 sigma=0.540 d_emb=7
#     [Random search eval  26] val_loss=0.2140 epochs= 13 ( 33.1s) | L=1 W=374 drop=0.17 lr=2.4e-03 wd=2.5e-06 bs=256 K=44 sigma=0.019 d_emb=19
#     [Random search eval  27] val_loss=0.2151 epochs= 12 ( 18.4s) | L=2 W=120 drop=0.02 lr=1.8e-03 wd=1.6e-06 bs=512 K=28 sigma=1.729 d_emb=28
#     [Random search eval  28] val_loss=0.2008 epochs= 34 ( 85.4s) | L=2 W=348 drop=0.14 lr=2.2e-04 wd=6.7e-06 bs=256 K=18 sigma=0.168 d_emb=14
#     [Random search eval  29] val_loss=0.2109 epochs=  7 ( 26.1s) | L=3 W=184 drop=0.10 lr=3.1e-03 wd=4.3e-05 bs=256 K=29 sigma=0.226 d_emb=21
#     [Random search eval  30] val_loss=0.2113 epochs= 10 ( 27.4s) | L=3 W=153 drop=0.07 lr=4.0e-03 wd=3.9e-04 bs=256 K=13 sigma=0.086 d_emb=21
#     [Random search eval  31] val_loss=0.2208 epochs= 26 ( 29.1s) | L=4 W=105 drop=0.28 lr=4.0e-03 wd=3.5e-05 bs=1024 K=11 sigma=0.092 d_emb=12
#     [Random search eval  32] val_loss=0.2071 epochs= 56 ( 50.0s) | L=2 W=116 drop=0.31 lr=1.2e-03 wd=1.5e-03 bs=512 K=19 sigma=0.056 d_emb=11
#     [Random search eval  33] val_loss=0.2070 epochs= 13 ( 66.9s) | L=3 W=403 drop=0.07 lr=2.3e-04 wd=1.7e-06 bs=256 K=26 sigma=0.585 d_emb=14
#     [Random search eval  34] val_loss=0.2122 epochs= 28 ( 84.8s) | L=2 W=410 drop=0.37 lr=2.6e-04 wd=1.0e-05 bs=1024 K=39 sigma=1.232 d_emb=27
#     [Random search eval  35] val_loss=0.2139 epochs= 15 ( 42.6s) | L=2 W=191 drop=0.28 lr=1.9e-03 wd=1.8e-04 bs=256 K=47 sigma=0.062 d_emb=5
#     [Random search eval  36] val_loss=0.2000 epochs= 29 ( 73.4s) | L=3 W=202 drop=0.24 lr=2.5e-03 wd=2.5e-06 bs=1024 K=37 sigma=0.036 d_emb=20
#     [Random search eval  37] val_loss=0.2104 epochs= 24 ( 61.0s) | L=4 W=156 drop=0.28 lr=2.1e-03 wd=2.0e-03 bs=512 K=32 sigma=0.183 d_emb=17
#     [Random search eval  38] val_loss=0.2147 epochs= 31 ( 49.5s) | L=2 W=160 drop=0.16 lr=4.0e-04 wd=1.3e-06 bs=512 K=30 sigma=1.325 d_emb=20
#
# Random search finished in 29.5 min.
# Best random-search configuration: L=3 W=202 drop=0.24 lr=2.5e-03 wd=2.5e-06 bs=1024 K=37 sigma=0.036 d_emb=20 (val_loss=0.2000)
#
# ==============================================================================
# 7. CONVERGENCE: BEST VALIDATION LOSS FOUND SO FAR
# ------------------------------------------------------------------------------
#   Best-so-far HSI after a given number of evaluations for BBO and random
#   search, and BBO's best and mean population HSI per generation (lower is better).
# ------------------------------------------------------------------------------
#  evals    BBO best     RS best
#      1      0.2166      0.2068
#      5      0.2040      0.2020
#      9      0.2040      0.2013
#     13      0.2028      0.2013
#     17      0.2028      0.2013
#     21      0.2023      0.2013
#     25      0.2023      0.2013
#     29      0.2002      0.2008
#     33      0.2002      0.2008
#     38      0.2002      0.2000
#
# generation    best HSI    mean HSI
#          0      0.2040      0.2103
#          1      0.2028      0.2099
#          2      0.2028      0.2079
#          3      0.2023      0.2048
#          4      0.2002      0.2034
#          5      0.2002      0.2032
#
# ==============================================================================
# 8. FINAL TEST-SET EVALUATION (MULTI-SEED)
# ------------------------------------------------------------------------------
#   Each neural model is retrained 3 times (different seeds) and
#   evaluated on the test split. 'mean R2' = R2 averaged over the 10 ozone metrics,
#   shown as mean +/- std over seeds. Climatology = train mean per
#   source x region x month (falls back to source x month, then the overall mean).
# ------------------------------------------------------------------------------
# Climatology (source x region x month)    mean R2=0.4046
# Plain MLP (default HP, no PLR)           mean R2=0.7878 +/- 0.0008  (params=141,578, last seed best epoch 13)
# PLR-MLP (default HP)                     mean R2=0.7877 +/- 0.0002  (params=194,186, last seed best epoch 15)
# PLR-MLP (random-search HP)               mean R2=0.7815 +/- 0.0013  (params=154,400, last seed best epoch 15)
# PLR-MLP (BBO HP)                         mean R2=0.7879 +/- 0.0012  (params=168,428, last seed best epoch 24)
#
# ==============================================================================
# 9. MODEL COMPARISON SUMMARY (TEST SET)
# ------------------------------------------------------------------------------
#   Averaged over the 10 ozone metrics and over seeds. All metrics are in ppb,
#   so RMSE and MAE are directly comparable between rows. Higher R2 is better;
#   lower RMSE/MAE is better.
# ------------------------------------------------------------------------------
# model                                     mean R2     std  RMSE ppb  MAE ppb
# Climatology (source x region x month)      0.4046  0.0000     9.952    7.123
# Plain MLP (default HP, no PLR)             0.7878  0.0008     5.581    3.885
# PLR-MLP (default HP)                       0.7877  0.0002     5.583    3.882
# PLR-MLP (random-search HP)                 0.7815  0.0013     5.665    3.966
# PLR-MLP (BBO HP)                           0.7879  0.0012     5.575    3.895
# PLR-MLP (BBO HP), seed ensemble            0.7925  0.0000     5.507    3.837
#
# ==============================================================================
# 10. PER-METRIC TEST RESULTS OF THE BBO-TUNED PLR-MLP
# ------------------------------------------------------------------------------
#   Seed-averaged R2, RMSE and MAE (ppb) per ozone metric; n = test samples where
#   the metric is observed; dR2 columns = gain over the plain MLP and over climatology.
# ------------------------------------------------------------------------------
#                   n     R2   RMSE    MAE  dR2 vs plain MLP  dR2 vs climatology
# target
# o3_mean        5882 0.8654 4.8962 3.4991            0.0010              0.4183
# o3_median      5882 0.8518 5.1992 3.6604            0.0005              0.4086
# o3_std         5882 0.4563 2.8734 1.9668           -0.0011              0.1867
# o3_p05         5882 0.7931 5.7245 4.1569           -0.0018              0.3292
# o3_p25         5882 0.8345 5.2347 3.7446           -0.0013              0.3701
# o3_p75         5882 0.8400 5.8234 4.0611            0.0024              0.4237
# o3_p95         5882 0.7869 7.6161 5.1852            0.0030              0.4155
# o3_max         5882 0.7462 8.9767 6.0197           -0.0002              0.4359
# o3_day_mean    5278 0.8637 5.0214 3.6259            0.0019              0.4180
# o3_night_mean  2199 0.8414 4.3835 3.0344           -0.0031              0.4279
#
# ==============================================================================
# 11. R2 PER METRIC FOR EVERY MODEL
# ------------------------------------------------------------------------------
#   Seed-averaged test R2; rows = ozone metrics, columns = models.
# ------------------------------------------------------------------------------
#                 Clim    MLP  PLR-def  PLR-RS  PLR-BBO  BBO-ens
# target
# o3_mean       0.4472 0.8644   0.8639  0.8602   0.8654   0.8696
# o3_median     0.4432 0.8513   0.8504  0.8469   0.8518   0.8561
# o3_std        0.2696 0.4574   0.4581  0.4443   0.4563   0.4624
# o3_p05        0.4639 0.7949   0.7905  0.7852   0.7931   0.7982
# o3_p25        0.4644 0.8357   0.8331  0.8282   0.8345   0.8390
# o3_p75        0.4163 0.8376   0.8383  0.8355   0.8400   0.8442
# o3_p95        0.3714 0.7839   0.7871  0.7814   0.7869   0.7910
# o3_max        0.3103 0.7464   0.7481  0.7396   0.7462   0.7504
# o3_day_mean   0.4458 0.8619   0.8612  0.8583   0.8637   0.8678
# o3_night_mean 0.4134 0.8445   0.8459  0.8351   0.8414   0.8466
#
# Metrics where the BBO PLR-MLP (single model) has the best R2: 4 / 10
#
# ==============================================================================
# 12. TEST RESULTS BY SOURCE (BBO PLR-MLP SEED ENSEMBLE, o3_mean)
# ------------------------------------------------------------------------------
#   R2 / RMSE (ppb) for the mean ozone of each test sample, split by measurement
#   source and by altitude band. Small groups (n < 30) are less reliable.
# ------------------------------------------------------------------------------
#
# source            n       R2     RMSE      MAE
# airborne        248    0.743     6.33     4.98
# coastal         825    0.907     3.58     2.67
# ozonesonde     4405    0.859     4.98     3.54
# polar           278    0.698     3.26     2.45
# ship_buoy       126    0.675     5.64     4.00
#
# alt_band          n       R2     RMSE      MAE
# 0              1928    0.849     4.11     2.94
# 1               920    0.852     4.38     3.22
# 2              1005    0.839     4.80     3.49
# 3              1067    0.814     5.25     3.77
# 4               962    0.789     5.94     4.19
#
# ==============================================================================
# 13. RUN INFORMATION
# ------------------------------------------------------------------------------
#   Hyperparameters, timings and software versions for reproducibility.
# ------------------------------------------------------------------------------
# Run finished:  2026-12-09 21:28:10
# Total runtime: 73.6 min (BBO 30.5 min, random search 29.5 min)
# Mode: FULL | config: {'pop': 8, 'gens': 5, 'max_epochs': 60, 'patience': 6, 'final_seeds': 3, 'elites': 2, 'mutation_max': 0.15, 'threads': 2}
# Default HP:       L=3 W=256 drop=0.10 lr=1.0e-03 wd=1.0e-05 bs=256 K=16 sigma=0.100 d_emb=16
# Random-search HP: L=3 W=202 drop=0.24 lr=2.5e-03 wd=2.5e-06 bs=1024 K=37 sigma=0.036 d_emb=20
# BBO HP:           L=3 W=238 drop=0.22 lr=1.7e-03 wd=3.6e-06 bs=1024 K=14 sigma=0.028 d_emb=15
# Python 3.14.2, torch 2.14.0+cpu, numpy 2.4.6, pandas 3.0.3
# ============================== RESULTS (auto-generated) END ================
