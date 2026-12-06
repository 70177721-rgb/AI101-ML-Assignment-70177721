# %% [markdown]
# # A3 — Dry Bean Variety Recognition from Shape Features
# 7-class classification on UCI Dry Bean (id 602, Koklu & Ozkan 2020). Seed = 42. Primary metric: macro-F1.
# Data: `python download_data.py A3` → `data/dry_bean.csv`.

# %%
import json, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.feature_selection import f_classif
SEED = 42; np.random.seed(SEED)
FIG = Path("figures"); FIG.mkdir(exist_ok=True); R = {}

# %% [markdown]
# ## 3–4. Dataset and statistics

# %%
df = pd.read_csv("data/dry_bean.csv")
print(df.shape, "missing:", int(df.isna().sum().sum()), "duplicates:", int(df.duplicated().sum()))
R["n_raw"], R["n_dup"] = len(df), int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)          # exact duplicates removed before splitting
X, y = df.drop(columns="Class"), df["Class"]
counts = y.value_counts(); display(counts.to_frame("count")); R["n"] = len(df); R["counts"] = counts.to_dict(); R["d"] = X.shape[1]

# %%
F, _ = f_classif(X, y); top5 = pd.Series(F, index=X.columns).sort_values(ascending=False).head(5)
R["top5_anova"] = top5.round(1).to_dict(); print(top5)
fig, ax = plt.subplots(1, 5, figsize=(16, 3.6))
for a, c in zip(ax, top5.index):
    sns.boxplot(data=df, x="Class", y=c, ax=a, fliersize=1, order=sorted(counts.index)); a.tick_params(axis="x", rotation=60, labelsize=7); a.set_title(c, fontsize=9); a.set_xlabel("")
plt.tight_layout(); plt.savefig(FIG / "boxplots.png", dpi=130); plt.show()
plt.figure(figsize=(7, 6)); sns.heatmap(X.corr(), cmap="coolwarm", vmin=-1, vmax=1); plt.title("Feature correlation"); plt.tight_layout(); plt.savefig(FIG / "corr.png", dpi=130); plt.show()
R["n_pairs_r95"] = int(((X.corr().abs() > .95).sum().sum() - X.shape[1]) / 2)

# %% [markdown]
# ## 5.2 Split — stratified 70/15/15, scaler fitted on train only

# %%
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=SEED)
R["split"] = [len(Xtr), len(Xva), len(Xte)]; print(R["split"])
sc = StandardScaler().fit(Xtr)
pca2 = PCA(2, random_state=SEED).fit(sc.transform(Xtr)); Z = pca2.transform(sc.transform(Xtr))
plt.figure(figsize=(6.2, 4.6))
for c in sorted(counts.index): m = ytr.values == c; plt.scatter(Z[m, 0], Z[m, 1], s=3, label=c, alpha=.6)
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("2-D PCA of training set"); plt.legend(markerscale=4, fontsize=8); plt.tight_layout(); plt.savefig(FIG / "pca2.png", dpi=160); plt.show()
R["pca2_var"] = round(float(pca2.explained_variance_ratio_.sum()), 4)

# %% [markdown]
# ## 5.3 Models — hyperparameters chosen on the validation set (macro-F1)

# %%
def P(clf): return Pipeline([("sc", StandardScaler()), ("clf", clf)])
space = {
    "LogReg": (P(LogisticRegression(max_iter=5000, random_state=SEED)), {"clf__C": [0.1, 1, 10, 100]}),
    "SVM-RBF": (P(SVC(random_state=SEED)), {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1]}),
    "RandomForest": (P(RandomForestClassifier(random_state=SEED, n_jobs=-1)), {"clf__n_estimators": [300], "clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 3]}),
    "MLP": (P(MLPClassifier(max_iter=1000, early_stopping=True, random_state=SEED)), {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": [1e-4, 1e-2]}),
}
sel, R["params"], R["val_f1"] = {}, {}, {}
for name, (pipe, grid) in space.items():
    t = time.time(); scores = []
    for g in ParameterGrid(grid):
        m = clone(pipe).set_params(**g).fit(Xtr, ytr); scores.append((f1_score(yva, m.predict(Xva), average="macro"), g))
    f, g = max(scores, key=lambda s: s[0]); sel[name] = clone(pipe).set_params(**g).fit(Xtr, ytr)
    R["params"][name] = {k.replace("clf__", ""): str(v) for k, v in g.items()}; R["val_f1"][name] = round(f, 4)
    print(f"{name:12s} val macro-F1 {f:.4f} {g} ({time.time()-t:.0f}s)")

# %% [markdown]
# ## Class weighting: None vs 'balanced' (LogReg and SVM, chosen hyper-parameters)

# %%
cw = {}
for name in ["LogReg", "SVM-RBF"]:
    for w in [None, "balanced"]:
        m = clone(sel[name]).set_params(clf__class_weight=w).fit(Xtr, ytr); pv = m.predict(Xva); pt = m.predict(Xte)
        cw[f"{name} cw={w}"] = dict(val_f1=f1_score(yva, pv, average="macro"), test_acc=accuracy_score(yte, pt), test_f1=f1_score(yte, pt, average="macro"))
cwdf = pd.DataFrame(cw).T.round(4); display(cwdf); R["class_weight"] = cwdf.to_dict(orient="index")

# %% [markdown]
# ## 6.1 Test set (used once)

# %%
rows, preds = {}, {}
for name, m in sel.items():
    preds[name] = m.predict(Xte)
    rows[name] = dict(acc=accuracy_score(yte, preds[name]), macro_f1=f1_score(yte, preds[name], average="macro"), weighted_f1=f1_score(yte, preds[name], average="weighted"))
res = pd.DataFrame(rows).T.round(4); display(res); R["test"] = res.to_dict(orient="index")
best_name = max(R["val_f1"], key=R["val_f1"].get); R["best"] = best_name; print("best (by validation):", best_name)
rep = classification_report(yte, preds[best_name], output_dict=True, digits=4); print(classification_report(yte, preds[best_name], digits=4))
R["per_class"] = {c: dict(precision=round(rep[c]["precision"], 4), recall=round(rep[c]["recall"], 4)) for c in sorted(counts.index)}
labs = sorted(counts.index); cm = confusion_matrix(yte, preds[best_name], labels=labs)
plt.figure(figsize=(6, 5)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labs, yticklabels=labs, cbar=False)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Confusion matrix (test): {best_name}"); plt.tight_layout(); plt.savefig(FIG / "cm.png", dpi=160); plt.show()
off = [(labs[i], labs[j], int(cm[i, j])) for i in range(7) for j in range(7) if i != j]
R["top_confusions"] = sorted(off, key=lambda t: -t[2])[:5]; print(R["top_confusions"])
R["cm"] = cm.tolist(); R["labels"] = labs

# %% [markdown]
# ## Why Sira/Dermason/Seker/Barbunya-Cali get confused — compare feature means

# %%
grp = df.groupby("Class")[list(top5.index)].mean().round(4); display(grp); R["class_means_top5"] = grp.to_dict(orient="index")

# %% [markdown]
# ## Dimensionality — best model on the first k PCA components (PCA fitted on train)

# %%
kk, pcs = [1, 2, 3, 4, 6, 8, 12, 16], {}
for k in kk:
    m = Pipeline([("sc", StandardScaler()), ("pca", PCA(k, random_state=SEED)), ("clf", clone(sel[best_name].named_steps["clf"]))]).fit(Xtr, ytr)
    pcs[k] = dict(val=f1_score(yva, m.predict(Xva), average="macro"), test=f1_score(yte, m.predict(Xte), average="macro"))
pcdf = pd.DataFrame(pcs).T.round(4); display(pcdf); R["pca_k"] = pcdf.to_dict(orient="index")
full = pcdf.loc[16, "test"]; need = min(k for k in kk if pcdf.loc[k, "test"] >= 0.98 * full); R["k98"] = need
cum = np.cumsum(PCA(16).fit(sc.transform(Xtr)).explained_variance_ratio_); R["cumvar"] = {k: round(float(cum[k - 1]), 4) for k in kk}
plt.figure(figsize=(5.5, 3.8)); plt.plot(pcdf.index, pcdf.test, "o-", label="test"); plt.plot(pcdf.index, pcdf.val, "s--", label="validation")
plt.axhline(0.98 * full, color="gray", ls=":", label="98% of k=16"); plt.xlabel("number of PCA components k"); plt.ylabel("macro-F1")
plt.title(f"Macro-F1 vs k ({best_name})"); plt.legend(); plt.tight_layout(); plt.savefig(FIG / "pca_k.png", dpi=160); plt.show()
print("components needed for 98% of best macro-F1:", need)

# %%
Path("results.json").write_text(json.dumps(R, indent=1, default=str)); print(json.dumps(R, indent=1, default=str)[:3000])
