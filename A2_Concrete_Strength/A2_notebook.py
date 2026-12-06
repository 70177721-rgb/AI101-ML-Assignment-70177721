# %% [markdown]
# # A2 — Predicting Concrete Compressive Strength
# Supervised regression on UCI Concrete Compressive Strength (id 165, Yeh 1998). Seed = 42.
# Data: run `python download_data.py A2` from the repo root (writes `data/concrete.csv`).

# %%
import json, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, FunctionTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
SEED = 42; np.random.seed(SEED)
FIG = Path("figures"); FIG.mkdir(exist_ok=True); R = {}

# %% [markdown]
# ## 3. Dataset

# %%
df = pd.read_csv("data/concrete.csv")
df.columns = ["cement", "slag", "flyash", "water", "superplast", "coarse", "fine", "age", "strength"]
print(df.shape, "missing:", int(df.isna().sum().sum()), "exact duplicate rows:", int(df.duplicated().sum()))
R["n_raw"] = len(df); R["n_dup"] = int(df.duplicated().sum())
display(df.describe().T.round(2))
R["target"] = dict(mean=round(df.strength.mean(), 2), sd=round(df.strength.std(), 2), min=round(df.strength.min(), 2), max=round(df.strength.max(), 2))
R["age_skew"] = round(float(df.age.skew()), 3)

# %% [markdown]
# ## 4. EDA — histograms, correlation with target, strength vs age and vs w/c ratio

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].hist(df.age, bins=30, color="#4C72B0"); ax[0].set_xlabel("age (days)"); ax[0].set_ylabel("count"); ax[0].set_title(f"Age (skew={df.age.skew():.2f})")
ax[1].scatter(df.age, df.strength, s=6, alpha=.5); ax[1].set_xscale("log"); ax[1].set_xlabel("age (days, log)"); ax[1].set_ylabel("strength (MPa)"); ax[1].set_title("Strength vs age")
ax[2].scatter(df.water / df.cement, df.strength, s=6, alpha=.5, color="#C44E52"); ax[2].set_xlabel("water / cement ratio"); ax[2].set_ylabel("strength (MPa)"); ax[2].set_title("Strength vs w/c")
plt.tight_layout(); plt.savefig(FIG / "eda.png", dpi=160); plt.show()
corr_t = df.corr()["strength"].drop("strength").sort_values(ascending=False).round(3)
display(corr_t.to_frame("r with strength")); R["corr_target"] = corr_t.to_dict()
fig, ax = plt.subplots(2, 4, figsize=(13, 5))
for a, c in zip(ax.ravel(), df.columns[:8]): a.hist(df[c], bins=25); a.set_title(c, fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "hists.png", dpi=120); plt.show()

# %% [markdown]
# ## Feature engineering — water/cement ratio and log(age)

# %%
def add_feats(X):
    X = X.copy(); X["wc_ratio"] = X.water / X.cement; X["log_age"] = np.log(X.age); return X
X = df.drop(columns="strength"); y = df.strength
print("r(w/c, strength) =", round(np.corrcoef(X.water / X.cement, y)[0, 1], 3), " r(log age, strength) =", round(np.corrcoef(np.log(X.age), y)[0, 1], 3))
R["r_wc"] = round(float(np.corrcoef(X.water / X.cement, y)[0, 1]), 3); R["r_logage"] = round(float(np.corrcoef(np.log(X.age), y)[0, 1]), 3)

# %% [markdown]
# ## 5.2 Split — 80/20 with fixed seed; 5-fold CV on the training set for tuning

# %%
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
cv = KFold(5, shuffle=True, random_state=SEED); R["n_train"], R["n_test"] = len(Xtr), len(Xte)
FE = FunctionTransformer(add_feats)

def make(name, fe):
    pre = [("fe", FE)] if fe else []
    if name == "Linear": return Pipeline(pre + [("sc", StandardScaler()), ("m", LinearRegression())]), {}
    if name == "Poly+Ridge": return Pipeline(pre + [("sc", StandardScaler()), ("poly", PolynomialFeatures()), ("sc2", StandardScaler()), ("m", Ridge())]), {"poly__degree": [2, 3], "m__alpha": [0.1, 1, 10, 100]}
    if name == "RandomForest": return Pipeline(pre + [("m", RandomForestRegressor(random_state=SEED, n_jobs=-1))]), {"m__n_estimators": [300, 600], "m__max_depth": [None, 12, 20], "m__min_samples_leaf": [1, 2]}
    if name == "GradBoost": return Pipeline(pre + [("m", GradientBoostingRegressor(random_state=SEED))]), {"m__n_estimators": [300, 600, 1000], "m__max_depth": [3, 4, 5], "m__learning_rate": [0.03, 0.1], "m__subsample": [0.8]}
    if name == "MLP": return Pipeline(pre + [("sc", StandardScaler()), ("m", MLPRegressor(max_iter=5000, early_stopping=True, random_state=SEED))]), {"m__hidden_layer_sizes": [(64, 32), (128, 64)], "m__alpha": [1e-3, 1e-1, 1], "m__learning_rate_init": [1e-3, 3e-3]}

# %% [markdown]
# ## 5.3 Tuning and 6.1 Results — every model with and without engineered features

# %%
rows, R["params"], best = [], {}, {}
for fe in [False, True]:
    for name in ["Linear", "Poly+Ridge", "RandomForest", "GradBoost", "MLP"]:
        t = time.time(); pipe, grid = make(name, fe)
        gs = GridSearchCV(pipe, grid or {"m__fit_intercept": [True]}, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(Xtr, ytr)
        cvs = -cross_val_score(gs.best_estimator_, Xtr, ytr, cv=cv, scoring="neg_root_mean_squared_error")
        p = gs.predict(Xte); key = f"{name}{' +FE' if fe else ''}"; best[key] = gs.best_estimator_
        rows.append(dict(model=name, FE=fe, cv_rmse=cvs.mean(), cv_sd=cvs.std(), MAE=mean_absolute_error(yte, p),
                         RMSE=mean_squared_error(yte, p) ** .5, R2=r2_score(yte, p)))
        R["params"][key] = {k.split("__")[1]: str(v) for k, v in gs.best_params_.items() if "fit_intercept" not in k}
        print(f"{key:18s} CV RMSE {cvs.mean():.3f}±{cvs.std():.3f} | test MAE {rows[-1]['MAE']:.3f} RMSE {rows[-1]['RMSE']:.3f} R2 {rows[-1]['R2']:.4f} ({time.time()-t:.0f}s)")
res = pd.DataFrame(rows).round(4); display(res); R["results"] = res.to_dict(orient="records")

# %%
best_key = min(best, key=lambda k: res.loc[(res.model + res.FE.map({True: " +FE", False: ""})) == k, "cv_rmse"].item())
R["best"] = best_key; print("best by CV RMSE:", best_key)
p = best[best_key].predict(Xte); resid = yte - p
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(yte, p, s=10, alpha=.7); ax[0].plot([0, 85], [0, 85], "k--", lw=.8)
ax[0].set_xlabel("actual strength (MPa)"); ax[0].set_ylabel("predicted (MPa)"); ax[0].set_title(f"Predicted vs actual: {best_key}")
sc = ax[1].scatter(p, resid, c=np.log(Xte.age), s=10, cmap="viridis"); ax[1].axhline(0, color="k", lw=.8)
ax[1].set_xlabel("predicted (MPa)"); ax[1].set_ylabel("residual (MPa)"); ax[1].set_title("Residuals (colour = log age)"); plt.colorbar(sc, ax=ax[1])
plt.tight_layout(); plt.savefig(FIG / "pred_resid.png", dpi=160); plt.show()

# %% [markdown]
# ## Error analysis — where are the largest errors?

# %%
bins = pd.cut(Xte.age, [0, 7, 28, 90, 400], labels=["1-7", "8-28", "29-90", "91-365"])
err = pd.DataFrame({"age_band": bins, "abs_err": resid.abs()}).groupby("age_band", observed=True).abs_err.agg(["count", "mean"]).round(3)
display(err); R["err_by_age"] = err.reset_index().to_dict(orient="records")
lin_p = best["Linear"].predict(Xte); lin_err = pd.DataFrame({"age_band": bins, "abs_err": (yte - lin_p).abs()}).groupby("age_band", observed=True).abs_err.mean().round(3)
R["lin_err_by_age"] = lin_err.to_dict()
worst = Xte.assign(actual=yte, pred=p.round(1), err=resid.round(1)).reindex(resid.abs().sort_values(ascending=False).index).head(5)
display(worst)
gb = best["GradBoost +FE"].named_steps["m"]
imp = pd.Series(gb.feature_importances_, index=add_feats(Xtr.head()).columns).sort_values(ascending=False).round(4)
display(imp.to_frame("GB+FE importance")); R["importance"] = imp.to_dict()
# Linear-model residual check: non-linearity (curvature in residual vs age)
print("Linear model residual mean by age band:", pd.Series(yte - lin_p).groupby(bins, observed=True).mean().round(2).to_dict())
R["lin_resid_mean_by_age"] = pd.Series(yte - lin_p).groupby(bins, observed=True).mean().round(2).to_dict()

# %%
Path("results.json").write_text(json.dumps(R, indent=1, default=str)); print(json.dumps(R, indent=1, default=str)[:3000])
