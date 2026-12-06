# %% [markdown]
# # B3 — Predicting Star Ratings of E-Commerce Clothing Reviews
# 5-class ordinal classification (Kaggle `nicapotato/womens-ecommerce-clothing-reviews`; same CSV mirrored on Hugging Face,
# `python download_data.py B3`). Primary metric: macro-F1. Seed = 42.
# **Leakage rule:** `Recommended IND` is never used as an input — the customer fills it in at the same moment as the rating.

# %%
import json, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
import lightgbm as lgb
SEED = 42; np.random.seed(SEED)
FIG = Path("figures"); FIG.mkdir(exist_ok=True); R = {}

# %% [markdown]
# ## 3. Clean: drop empty review text, merge title + text

# %%
df = pd.read_csv("data/Womens Clothing E-Commerce Reviews.csv", index_col=0)
R["n_raw"] = len(df); df = df[df["Review Text"].notna() & (df["Review Text"].str.strip() != "")].copy(); R["n"] = len(df)
df["text"] = (df["Title"].fillna("") + ". " + df["Review Text"]).str.strip(". ")
df["log_pfc"] = np.log1p(df["Positive Feedback Count"]); df["n_words"] = df.text.str.split().str.len()
CAT = ["Division Name", "Department Name", "Class Name"]; df[CAT] = df[CAT].fillna("Missing")
print(R["n_raw"], "->", R["n"]); R["corr_recommended_rating"] = round(df[["Recommended IND", "Rating"]].corr().iloc[0, 1], 4)
R["rec_rate_by_rating"] = df.groupby("Rating")["Recommended IND"].mean().round(3).to_dict()

# %% [markdown]
# ## 4. EDA

# %%
R["rating_dist"] = df.Rating.value_counts().sort_index().to_dict(); R["len_by_rating"] = df.groupby("Rating").n_words.median().to_dict()
R["age"] = dict(mean=round(df.Age.mean(), 1), sd=round(df.Age.std(), 1)); R["dept_mean"] = df.groupby("Department Name").Rating.mean().round(3).to_dict()
R["vocab_words_mean"] = round(df.n_words.mean(), 1)
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
df.Rating.value_counts().sort_index().plot.bar(ax=ax[0], color="#4C72B0"); ax[0].set_xlabel("rating"); ax[0].set_ylabel("count"); ax[0].set_title("Rating distribution"); ax[0].tick_params(axis="x", rotation=0)
sns.boxplot(data=df, x="Rating", y="n_words", ax=ax[1], fliersize=1); ax[1].set_ylabel("review length (words)"); ax[1].set_title("Length per rating")
ax[2].hist(df.Age, bins=40, color="#55A868"); ax[2].set_xlabel("age"); ax[2].set_title("Age distribution")
pd.crosstab(df["Department Name"], df.Rating, normalize="index").plot.barh(stacked=True, ax=ax[3], colormap="RdYlGn", legend=False)
ax[3].set_xlabel("share of ratings"); ax[3].set_ylabel(""); ax[3].set_title("Ratings by department")
plt.tight_layout(); plt.savefig(FIG / "eda.png", dpi=150); plt.show()

# %% [markdown]
# ## 5.2 Split — stratified 70/15/15

# %%
tr, tmp = train_test_split(df, test_size=0.3, stratify=df.Rating, random_state=SEED); va, te = train_test_split(tmp, test_size=0.5, stratify=tmp.Rating, random_state=SEED)
R["split"] = [len(tr), len(va), len(te)]; ytr, yva, yte = tr.Rating.values, va.Rating.values, te.Rating.values
NUM = ["Age", "log_pfc", "n_words"]
def pre(kind):
    st = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)]
    tx = [("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True), "text")]
    return ColumnTransformer({"struct": st, "text": tx, "both": st + tx}[kind])
def ev(y, p): return dict(acc=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"), weighted_f1=f1_score(y, p, average="weighted"), ord_MAE=np.mean(np.abs(np.asarray(y) - np.asarray(p))))

# %% [markdown]
# ## 5.3 Models, with and without class weighting (hyper-parameters chosen on validation macro-F1)

# %%
grid = {
    "LogReg": lambda w: [LogisticRegression(C=c, class_weight=w, max_iter=3000, random_state=SEED) for c in [1, 4, 16]],
    "LinearSVM": lambda w: [LinearSVC(C=c, class_weight=w, random_state=SEED) for c in [0.05, 0.2, 1]],
    "LightGBM": lambda w: [lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31, class_weight=w, colsample_bytree=0.3, subsample=0.8, subsample_freq=1, random_state=SEED, verbose=-1)],
}
fitted, R["val"], R["params"] = {}, {}, {}
for name, mk in grid.items():
    for w in [None, "balanced"]:
        best = None
        for clf in mk(w):
            t = time.time(); m = Pipeline([("pre", pre("both")), ("clf", clf)]).fit(tr, ytr); f = f1_score(yva, m.predict(va), average="macro")
            if best is None or f > best[0]: best = (f, m, clf)
        key = f"{name} ({'balanced' if w else 'unweighted'})"; fitted[key] = best[1]; R["val"][key] = round(best[0], 4)
        R["params"][key] = {k: v for k, v in best[2].get_params().items() if k in ["C", "n_estimators", "num_leaves", "learning_rate"]}
        print(f"{key:26s} val macro-F1 {best[0]:.4f} ({time.time()-t:.0f}s last fit)")

# %% [markdown]
# ## 6.1 Test results (once)

# %%
P = {k: m.predict(te) for k, m in fitted.items()}
res = pd.DataFrame({k: ev(yte, p) for k, p in P.items()}).T.round(4); display(res); R["test"] = res.to_dict(orient="index")
best_name = max(R["val"], key=R["val"].get); R["best"] = best_name; print("best by validation:", best_name)
R["per_class_recall"] = dict(zip(range(1, 6), recall_score(yte, P[best_name], average=None).round(4).tolist()))
cm = confusion_matrix(yte, P[best_name], labels=[1, 2, 3, 4, 5]); R["cm"] = cm.tolist()
cmn = cm / cm.sum(1, keepdims=True)
plt.figure(figsize=(5, 4.2)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=range(1, 6), yticklabels=range(1, 6))
plt.xlabel("Predicted rating"); plt.ylabel("True rating"); plt.title(f"5x5 confusion (test): {best_name}", fontsize=9); plt.tight_layout(); plt.savefig(FIG / "cm.png", dpi=160); plt.show()
adj = {f"{i}<->{i+1}": int(cm[i - 1, i] + cm[i, i - 1]) for i in range(1, 5)}; R["adjacent_confusions"] = adj; print(adj)
R["off_by_one_share_of_errors"] = round(sum(adj.values()) / (cm.sum() - np.trace(cm)), 4)

# %% [markdown]
# ## Ablation — structured-only vs text-only vs combined (best model)

# %%
abl = {}
for kind in ["struct", "text", "both"]:
    m = Pipeline([("pre", pre(kind)), ("clf", clone(fitted[best_name].named_steps["clf"]))]).fit(tr, ytr); abl[kind] = ev(yte, m.predict(te))
abl = pd.DataFrame(abl).T.round(4); display(abl); R["ablation"] = abl.to_dict(orient="index")

# %% [markdown]
# ## Re-framing to 3 classes (neg 1–2, neutral 3, pos 4–5)

# %%
to3 = lambda r: np.where(r <= 2, 0, np.where(r == 3, 1, 2))
m3 = Pipeline([("pre", pre("both")), ("clf", clone(fitted[best_name].named_steps["clf"]))]).fit(tr, to3(ytr)); p3 = m3.predict(te)
R["three_class"] = dict(acc=round(accuracy_score(to3(yte), p3), 4), macro_f1=round(f1_score(to3(yte), p3, average="macro"), 4),
                        recall=dict(zip(["neg", "neu", "pos"], recall_score(to3(yte), p3, average=None).round(4).tolist())))
R["five_collapsed_to_3"] = dict(acc=round(accuracy_score(to3(yte), to3(P[best_name])), 4), macro_f1=round(f1_score(to3(yte), to3(P[best_name]), average="macro"), 4))
print(R["three_class"], R["five_collapsed_to_3"])

# %% [markdown]
# ## Three misclassified reviews (3-class model)

# %%
wrong = te.assign(true3=to3(yte), pred3=p3)[to3(yte) != p3]
ex = pd.concat([wrong[(wrong.true3 == 2) & (wrong.pred3 == 0)].head(1), wrong[(wrong.true3 == 0) & (wrong.pred3 == 2)].head(1), wrong[(wrong.true3 == 1)].head(1)])
R["misclassified"] = [dict(rating=int(r.Rating), pred=["neg", "neu", "pos"][r.pred3], text=r.text[:300]) for r in ex.itertuples()]
for e in R["misclassified"]: print(e, "\n")

# %%
Path("results.json").write_text(json.dumps(R, indent=1, default=str)); print(json.dumps(R, indent=1, default=str)[:3500])
