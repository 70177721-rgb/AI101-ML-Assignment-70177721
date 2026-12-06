# %% [markdown]
# # B2 — Predicting Wine Critic Scores from Tasting Notes and Metadata
# Regression on WineEnthusiast reviews (Kaggle `zynicide/wine-reviews`, file winemag-data-130k-v2.csv). The Hugging Face mirror
# `spawn99/wine-reviews` (`python download_data.py B2`) re-packs BOTH Kaggle files (130k-v2 + first150k, 280,901 rows); the 130k-v2
# rows are exactly those with a non-null `title` (the 150k file has no title/taster columns) -> 129,971 rows. Seed = 42.

# %%
import json, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.svm import LinearSVR
from sklearn.dummy import DummyRegressor
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
SEED = 42; np.random.seed(SEED)
FIG = Path("figures"); FIG.mkdir(exist_ok=True); R = {}

# %% [markdown]
# ## 3. Load and de-duplicate BEFORE splitting

# %%
import glob
allrows = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/data/*.parquet"))], ignore_index=True)
raw = allrows[allrows.title.notna()].reset_index(drop=True)   # = winemag-data-130k-v2
R["n_raw"] = len(raw); dupcols = ["description", "title", "points", "price", "winery", "variety", "taster_name"]
R["n_exact_dup"] = int(raw.duplicated().sum()); R["n_desc_dup"] = int(raw.duplicated(subset=["description"]).sum())
df = raw.drop_duplicates(subset=["description"]).reset_index(drop=True)   # identical tasting note = same review
print(R["n_raw"], "rows; exact duplicates", R["n_exact_dup"], "; duplicate descriptions", R["n_desc_dup"], "->", len(df))
R["n"] = len(df)

# %% [markdown]
# ## 4. EDA

# %%
df["log_price"] = np.log(df.price); df["desc_len"] = df.description.str.split().str.len()
R["points"] = dict(mean=round(df.points.mean(), 3), sd=round(df.points.std(), 3), min=int(df.points.min()), max=int(df.points.max()))
R["price_missing_pct"] = round(df.price.isna().mean() * 100, 2)
R["r_logprice"] = round(df[["points", "log_price"]].corr().iloc[0, 1], 4); R["r_desclen"] = round(df[["points", "desc_len"]].corr().iloc[0, 1], 4)
R["top_countries"] = df.country.value_counts().head(10).to_dict(); R["top_varieties"] = df.variety.value_counts().head(10).to_dict()
R["desc_len_words"] = dict(mean=round(df.desc_len.mean(), 1), median=float(df.desc_len.median()))
print(R["points"], R["price_missing_pct"], R["r_logprice"], R["r_desclen"])
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
ax[0].hist(df.points, bins=np.arange(79.5, 101), color="#4C72B0"); ax[0].set_xlabel("points"); ax[0].set_ylabel("count"); ax[0].set_title("Points")
ax[1].hist(df.log_price.dropna(), bins=50, color="#55A868"); ax[1].set_xlabel("log(price USD)"); ax[1].set_title(f"log price (r with points = {R['r_logprice']:.2f})")
s = df.sample(8000, random_state=SEED); ax[2].scatter(s.log_price, s.points + np.random.uniform(-.3, .3, len(s)), s=2, alpha=.3); ax[2].set_xlabel("log(price)"); ax[2].set_ylabel("points"); ax[2].set_title("Points vs log price")
ax[3].scatter(s.desc_len, s.points + np.random.uniform(-.3, .3, len(s)), s=2, alpha=.3, color="#C44E52"); ax[3].set_xlabel("description length (words)"); ax[3].set_ylabel("points"); ax[3].set_title(f"Points vs length (r={R['r_desclen']:.2f})")
plt.tight_layout(); plt.savefig(FIG / "eda.png", dpi=150); plt.show()

# %% [markdown]
# ## 5.2 Split 80/10/10 after de-duplication

# %%
tr, tmp = train_test_split(df, test_size=0.2, random_state=SEED); va, te = train_test_split(tmp, test_size=0.5, random_state=SEED)
R["split"] = [len(tr), len(va), len(te)]; ytr, yva, yte = tr.points.values, va.points.values, te.points.values; print(R["split"])
CAT = ["country", "province", "variety", "winery", "taster_name"]
for d in (tr, va, te): d[CAT] = d[CAT].fillna("Missing")

def pre(kind):
    meta = [("price", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), ["log_price"]),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), CAT)]   # rare categories -> "infrequent" (Other)
    text = [("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True), "description")]
    return ColumnTransformer({"meta": meta, "text": text, "both": meta + text}[kind])

def ev(y, p): return dict(MAE=mean_absolute_error(y, p), RMSE=mean_squared_error(y, p) ** .5, R2=r2_score(y, p))

# %% [markdown]
# ## 5.3 Models — hyper-parameters picked on validation MAE

# %%
cands = {
    "Mean baseline": [DummyRegressor()],
    "Ridge": [Ridge(alpha=a) for a in [0.3, 1, 3]],
    "LinearSVR": [LinearSVR(C=c, epsilon=0, loss="squared_epsilon_insensitive", dual=False, max_iter=5000, random_state=SEED) for c in [0.03, 0.1]],
    "LightGBM": [lgb.LGBMRegressor(n_estimators=n, learning_rate=0.1, num_leaves=l, colsample_bytree=0.3, subsample=0.8, subsample_freq=1, random_state=SEED, verbose=-1) for n, l in [(1500, 63)]],
}
fitted, R["val"], R["params"] = {}, {}, {}
for name, lst in cands.items():
    best = None
    for est in lst:
        t = time.time(); m = Pipeline([("pre", pre("both")), ("m", est)]).fit(tr, ytr); mae = mean_absolute_error(yva, m.predict(va))
        print(f"{name:14s} {est.get_params().get('alpha', est.get_params().get('C', ''))} val MAE {mae:.4f} ({time.time()-t:.0f}s)")
        if best is None or mae < best[0]: best = (mae, m, est)
    fitted[name] = best[1]; R["val"][name] = round(best[0], 4)
    R["params"][name] = {k: v for k, v in best[2].get_params().items() if k in ["alpha", "C", "n_estimators", "num_leaves", "learning_rate", "colsample_bytree"]}

# %% [markdown]
# ## 6.1 Test results (once) for every model

# %%
P = {n: m.predict(te) for n, m in fitted.items()}
res = pd.DataFrame({n: ev(yte, p) for n, p in P.items()}).T.round(4); display(res); R["test"] = res.to_dict(orient="index")
best_name = min(R["val"], key=R["val"].get); R["best"] = best_name; print("best by validation:", best_name)

# %% [markdown]
# ## Ablation — metadata-only vs text-only vs combined (Ridge and best model)

# %%
abl = {}
for fam in sorted({"Ridge", best_name}):
    for kind in ["meta", "text", "both"]:
        m = Pipeline([("pre", pre(kind)), ("m", clone(fitted[fam].named_steps["m"]))]).fit(tr, ytr)
        abl[f"{fam} | {kind}"] = ev(yte, m.predict(te))
abl = pd.DataFrame(abl).T.round(4); display(abl); R["ablation"] = abl.to_dict(orient="index")

# %% [markdown]
# ## Residuals and MAE per points band

# %%
p = P[best_name]; bands = pd.cut(yte, [79, 84, 89, 94, 100], labels=["80-84", "85-89", "90-94", "95-100"])
band = pd.DataFrame({"band": bands, "err": np.abs(yte - p), "bias": p - yte}).groupby("band", observed=True).agg(n=("err", "size"), MAE=("err", "mean"), mean_bias=("bias", "mean")).round(3)
display(band); R["band"] = band.reset_index().to_dict(orient="records")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].scatter(yte + np.random.uniform(-.3, .3, len(yte)), p - yte, s=2, alpha=.25); ax[0].axhline(0, color="k", lw=.8)
ax[0].set_xlabel("true points (jittered)"); ax[0].set_ylabel("predicted − true"); ax[0].set_title(f"Residuals: {best_name}")
ax[1].bar(band.index.astype(str), band.MAE, color="#4C72B0"); ax[1].set_xlabel("true points band"); ax[1].set_ylabel("MAE (points)"); ax[1].set_title("MAE per points band")
plt.tight_layout(); plt.savefig(FIG / "residuals.png", dpi=160); plt.show()
R["pred_sd"], R["true_sd"] = round(float(np.std(p)), 3), round(float(np.std(yte)), 3)

# %% [markdown]
# ## Words that push the score up / down (Ridge, text-only model so coefficients are comparable)

# %%
rt = Pipeline([("pre", pre("text")), ("m", clone(fitted["Ridge"].named_steps["m"]))]).fit(tr, ytr)
coef = pd.Series(rt.named_steps["m"].coef_, index=[n.replace("txt__", "") for n in rt.named_steps["pre"].get_feature_names_out()]).sort_values()
R["words_up"] = coef.tail(15).iloc[::-1].round(2).to_dict(); R["words_down"] = coef.head(15).round(2).to_dict(); print(R["words_up"], R["words_down"])

# %% [markdown]
# ## What if we had NOT de-duplicated? Same pipeline, raw data split the same way

# %%
rw = raw.copy(); rw["log_price"] = np.log(rw.price); rw[CAT] = rw[CAT].fillna("Missing")
rtr, rtmp = train_test_split(rw, test_size=0.2, random_state=SEED); rva, rte = train_test_split(rtmp, test_size=0.5, random_state=SEED)
leak = rte.description.isin(set(rtr.description)).mean(); R["leak_frac"] = round(float(leak), 4)
m = Pipeline([("pre", pre("both")), ("m", clone(fitted["Ridge"].named_steps["m"]))]).fit(rtr, rtr.points)
R["nodedup_ridge"] = {k: round(v, 4) for k, v in ev(rte.points, m.predict(rte)).items()}
print("test rows whose text also appears in train:", leak, "Ridge without dedup:", R["nodedup_ridge"], "with dedup:", R["test"]["Ridge"])

# %%
Path("results.json").write_text(json.dumps(R, indent=1, default=str)); print(json.dumps(R, indent=1, default=str)[:3500])
