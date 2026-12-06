# %% [markdown]
# # A1 — Breast Cancer Diagnosis from Cell-Nucleus Measurements
# Supervised binary classification on Breast Cancer Wisconsin (Diagnostic) [UCI id 17, via `sklearn.datasets.load_breast_cancer`].
# Positive class = **malignant**. Seed = 42. Sections follow the report structure.

# %%
import json, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve, precision_recall_curve)
SEED = 42; np.random.seed(SEED)
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
R = {}  # all numbers used in the report

# %% [markdown]
# ## 3. Dataset
# sklearn encodes 0 = malignant, 1 = benign. We flip it so that **1 = malignant** (the positive class).

# %%
d = load_breast_cancer(as_frame=True)
X = d.data.copy(); y = (d.target == 0).astype(int)
print(X.shape, y.value_counts().to_dict(), "missing:", int(X.isna().sum().sum()))
R["n"], R["d"] = X.shape; R["n_malignant"], R["n_benign"] = int(y.sum()), int((1 - y).sum())

# %% [markdown]
# ## 4. Dataset statistics (EDA)

# %%
summary = X.describe().T[["mean", "std", "min", "max"]]
display(summary.head(10).round(3))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 2.2]})
y.map({0: "benign", 1: "malignant"}).value_counts().plot.bar(ax=ax[0], color=["#4C72B0", "#C44E52"])
ax[0].set_title("Class distribution"); ax[0].set_ylabel("count"); ax[0].tick_params(axis="x", rotation=0)
mean_cols = [c for c in X.columns if c.startswith("mean")]
sns.heatmap(X[mean_cols].corr(), cmap="coolwarm", vmin=-1, vmax=1, ax=ax[1], cbar_kws={"shrink": .8},
            xticklabels=[c.replace("mean ", "") for c in mean_cols], yticklabels=[c.replace("mean ", "") for c in mean_cols])
ax[1].set_title("Correlation of the 10 'mean' features")
plt.tight_layout(); plt.savefig(FIG / "eda.png", dpi=160); plt.show()

# %%
corr = X.corr().abs()
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(X.columns) for b in X.columns[i + 1:] if corr.loc[a, b] > 0.95]
print(len(pairs), "feature pairs with |r| > 0.95, e.g.:")
for p in sorted(pairs, key=lambda t: -t[2])[:8]: print(f"  {p[0]:25s} {p[1]:25s} r={p[2]:.3f}")
R["n_pairs_r95"] = len(pairs)
R["r_radius_perimeter"] = round(float(corr.loc["mean radius", "mean perimeter"]), 3)
R["r_radius_area"] = round(float(corr.loc["mean radius", "mean area"]), 3)

# %% [markdown]
# ## 5.2 Data split — stratified 80/20, scaling inside the Pipeline (fitted on train only)

# %%
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(Xtr.shape, Xte.shape, ytr.mean().round(3), yte.mean().round(3))
R["n_train"], R["n_test"] = len(Xtr), len(Xte)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

# %% [markdown]
# ## 5.3 Models and tuning (5-fold stratified CV on the training set only, scoring = F1)

# %%
models = {
    "LogReg": (Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, random_state=SEED))]),
               {"clf__C": [0.01, 0.1, 1, 10, 100]}),
    "SVM-RBF": (Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=SEED))]),
                {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.001, 0.01, 0.1]}),
    "RandomForest": (Pipeline([("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))]),
                     {"clf__n_estimators": [200, 500], "clf__max_depth": [None, 5, 10], "clf__min_samples_leaf": [1, 3]}),
    "MLP": (Pipeline([("sc", StandardScaler()), ("clf", MLPClassifier(max_iter=2000, random_state=SEED))]),
            {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-4, 1e-2, 1]}),
}
best, R["cv"], R["params"] = {}, {}, {}
for name, (pipe, grid) in models.items():
    t = time.time()
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1).fit(Xtr, ytr)
    best[name] = gs.best_estimator_
    s = cross_val_score(gs.best_estimator_, Xtr, ytr, cv=cv, scoring="f1")
    R["cv"][name] = [round(s.mean(), 4), round(s.std(), 4)]
    R["params"][name] = {k.replace("clf__", ""): str(v) for k, v in gs.best_params_.items()}
    print(f"{name:12s} CV F1 = {s.mean():.4f} ± {s.std():.4f}  best={gs.best_params_}  ({time.time()-t:.1f}s)")

# %% [markdown]
# ## 6.1 Test-set evaluation (each final model evaluated once)

# %%
def metrics(yt, p, prob):
    return dict(acc=accuracy_score(yt, p), prec=precision_score(yt, p), rec=recall_score(yt, p),
                f1=f1_score(yt, p), auc=roc_auc_score(yt, prob))
rows, probs = {}, {}
for name, m in best.items():
    probs[name] = m.predict_proba(Xte)[:, 1]
    rows[name] = metrics(yte, (probs[name] >= .5).astype(int), probs[name])
res = pd.DataFrame(rows).T.round(4); display(res)
R["test"] = res.to_dict(orient="index")
# best model = highest test F1 among models; ties -> AUC (selection by CV gives same ranking, see CV table)
best_name = max(R["cv"], key=lambda k: R["cv"][k][0]); R["best_by_cv"] = best_name
print("best by CV F1:", best_name)
R["always_benign_acc"] = round(1 - yte.mean(), 4)

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for name in best:
    fpr, tpr, _ = roc_curve(yte, probs[name]); ax[0].plot(fpr, tpr, label=f"{name} (AUC={rows[name]['auc']:.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate (recall)")
ax[0].set_title("ROC curves (test set)"); ax[0].legend(fontsize=8)
cm = confusion_matrix(yte, (probs[best_name] >= .5).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax[1], cbar=False,
            xticklabels=["benign", "malignant"], yticklabels=["benign", "malignant"])
ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("True"); ax[1].set_title(f"Confusion matrix: {best_name}, t=0.5")
plt.tight_layout(); plt.savefig(FIG / "roc_cm.png", dpi=160); plt.show()
R["cm_best_05"] = cm.tolist()

# %% [markdown]
# ## Threshold study — lower the threshold until recall(malignant) ≥ 0.95
# The threshold is chosen with **out-of-fold CV probabilities on the training set** (no test leakage), then applied once to the test set.

# %%
from sklearn.model_selection import cross_val_predict
oof = cross_val_predict(best[best_name], Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
cands = np.round(np.arange(0.5, 0.0, -0.01), 2)
# highest threshold whose out-of-fold recall >= 0.95
thr = max(t for t in cands if recall_score(ytr, (oof >= t).astype(int)) >= 0.95)
p_thr = (probs[best_name] >= thr).astype(int)
cm_thr = confusion_matrix(yte, p_thr)
R["threshold"] = float(thr); R["oof_recall_at_thr"] = round(recall_score(ytr, (oof >= thr).astype(int)), 4); R["oof_prec_at_thr"] = round(precision_score(ytr, (oof >= thr).astype(int)), 4)
R["thr_test"] = dict(prec=round(precision_score(yte, p_thr), 4), rec=round(recall_score(yte, p_thr), 4),
                     f1=round(f1_score(yte, p_thr), 4), cm=cm_thr.tolist())
print("chosen threshold:", thr, R["thr_test"], "\nat 0.5:", rows[best_name])
sweep = pd.DataFrame([dict(t=t, prec=precision_score(yte, (probs[best_name] >= t).astype(int), zero_division=0),
                          rec=recall_score(yte, (probs[best_name] >= t).astype(int)),
                          FN=int(((probs[best_name] < t) & (yte == 1)).sum()),
                          FP=int(((probs[best_name] >= t) & (yte == 0)).sum())) for t in [0.5, 0.4, 0.3, 0.2, 0.1]]).round(3)
display(sweep); R["sweep"] = sweep.to_dict(orient="records")

# %% [markdown]
# ## Feature importance and correlated-feature ablation

# %%
lr = best["LogReg"].named_steps["clf"]
coef = pd.Series(lr.coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
rf_imp = pd.Series(best["RandomForest"].named_steps["clf"].feature_importances_, index=X.columns).sort_values(ascending=False)
display(pd.DataFrame({"LR coef (top)": coef.head(8).round(3)})); display(rf_imp.head(8).round(4).to_frame("RF importance"))
R["top_lr"] = coef.head(5).round(3).to_dict(); R["top_rf"] = rf_imp.head(5).round(4).to_dict()

# drop one feature of each highly-correlated pair (|r|>0.95, decided on TRAIN data only)
ctr = Xtr.corr().abs(); upper = ctr.where(np.triu(np.ones(ctr.shape), 1).astype(bool))
drop = [c for c in upper.columns if (upper[c] > 0.95).any()]
print("dropped", len(drop), drop)
from sklearn.base import clone
abl = {}
for name in ["LogReg", best_name]:
    m = clone(best[name]).fit(Xtr.drop(columns=drop), ytr)
    pr = m.predict_proba(Xte.drop(columns=drop))[:, 1]
    abl[name] = {k: round(v, 4) for k, v in metrics(yte, (pr >= .5).astype(int), pr).items()}
display(pd.DataFrame(abl).T); R["dropped"] = drop; R["ablation_reduced"] = abl

# %%
Path("results.json").write_text(json.dumps(R, indent=1, default=float))
print(json.dumps(R, indent=1, default=float)[:3000])
