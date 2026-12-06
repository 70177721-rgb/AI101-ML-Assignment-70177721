# %% [markdown]
# # B1 — Detecting Fraudulent Job Postings (EMSCAD)
# Imbalanced binary classification on mixed structured + text data. Positive class = fraudulent. Seed = 42.
# Data: Kaggle `shivamb/real-or-fake-fake-jobposting-prediction` (identical CSV mirrored on Hugging Face; `python download_data.py B1`).

# %%
import json, re, time, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.base import clone
from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score, roc_auc_score,
                             confusion_matrix, precision_recall_curve, accuracy_score)
import lightgbm as lgb
SEED = 42; np.random.seed(SEED)
FIG = Path("figures"); FIG.mkdir(exist_ok=True); R = {}

# %% [markdown]
# ## 3–4. Dataset and EDA

# %%
df = pd.read_csv("data/fake_job_postings.csv")
print(df.shape); R["n"] = len(df); R["n_fraud"] = int(df.fraudulent.sum()); R["fraud_rate"] = round(df.fraudulent.mean(), 4)
miss = (df.isna().mean() * 100).round(1).sort_values(ascending=False); display(miss.to_frame("% missing")); R["missing"] = miss.to_dict()
TEXT = ["title", "company_profile", "description", "requirements", "benefits"]
CAT = ["employment_type", "required_experience", "required_education", "industry", "function", "country"]
BIN = ["telecommuting", "has_company_logo", "has_questions"]
df["country"] = df.location.fillna("").str.split(",").str[0].replace("", np.nan)
df["text"] = df[TEXT].fillna("").agg(" ".join, axis=1)
df["text_len"] = df.text.str.len(); df["word_count"] = df.text.str.split().str.len()
display(df.groupby("fraudulent")[["text_len", "word_count"]].median())
R["median_len"] = df.groupby("fraudulent").text_len.median().to_dict()
R["fraud_by_logo"] = df.groupby("has_company_logo").fraudulent.mean().round(4).to_dict()
R["fraud_by_emp"] = df.groupby(df.employment_type.fillna("Missing")).fraudulent.mean().round(4).to_dict()
print(R["fraud_by_logo"], R["fraud_by_emp"])

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
miss.head(10).iloc[::-1].plot.barh(ax=ax[0], color="#4C72B0"); ax[0].set_xlabel("% missing"); ax[0].set_title("Missing values (top 10 columns)")
for lab, c in [(0, "#4C72B0"), (1, "#C44E52")]:
    ax[1].hist(np.log10(df.loc[df.fraudulent == lab, "text_len"] + 1), bins=40, alpha=.6, density=True, color=c, label=["real", "fraud"][lab])
ax[1].set_xlabel("log10(text length, chars)"); ax[1].set_ylabel("density"); ax[1].legend(); ax[1].set_title("Text length per class")
(df.groupby(df.employment_type.fillna("Missing")).fraudulent.mean() * 100).sort_values().plot.barh(ax=ax[2], color="#C44E52")
ax[2].set_xlabel("fraud rate (%)"); ax[2].set_title("Fraud rate by employment type")
plt.tight_layout(); plt.savefig(FIG / "eda.png", dpi=160); plt.show()

# %% [markdown]
# ## Structured features: flags, top-category one-hot, missingness indicators, text length/word count

# %%
def clean(s): return re.sub(r"\s+", " ", re.sub(r"(https?://\S+|#URL_\w+#|#EMAIL_\w+#|#PHONE_\w+#)", " urltoken ", s.lower()))
df["text_clean"] = df.text.map(clean)
for c in ["company_profile", "requirements", "benefits", "salary_range", "department"]:
    df[f"miss_{c}"] = df[c].isna().astype(int)
df[CAT] = df[CAT].fillna("Missing")
df["log_len"] = np.log1p(df.text_len); df["log_words"] = np.log1p(df.word_count)
NUM = BIN + [f"miss_{c}" for c in ["company_profile", "requirements", "benefits", "salary_range", "department"]] + ["log_len", "log_words"]

# %% [markdown]
# ## 5.2 Split — stratified 70/15/15

# %%
tr, tmp = train_test_split(df, test_size=0.30, stratify=df.fraudulent, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.fraudulent, random_state=SEED)
R["split"] = [len(tr), len(va), len(te)]; R["split_fraud"] = [int(tr.fraudulent.sum()), int(va.fraudulent.sum()), int(te.fraudulent.sum())]
ytr, yva, yte = tr.fraudulent.values, va.fraudulent.values, te.fraudulent.values; print(R["split"], R["split_fraud"])
R["always_real_acc"] = round(1 - yte.mean(), 4)

def pre(kind):
    struct = [("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CAT)]
    text = [("txt", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2, sublinear_tf=True, stop_words="english"), "text_clean")]
    return ColumnTransformer({"struct": struct, "text": text, "both": struct + text}[kind])

def scores_of(m, X):
    return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)

def pick_threshold(yv, sv):
    p, r, t = precision_recall_curve(yv, sv); f = 2 * p * r / (p + r + 1e-12); i = int(np.nanargmax(f[:-1])); return float(t[i])

def evaluate(yt, st, thr):
    pr = (st >= thr).astype(int)
    return dict(prec=precision_score(yt, pr, zero_division=0), rec=recall_score(yt, pr), f1=f1_score(yt, pr),
                pr_auc=average_precision_score(yt, st), roc_auc=roc_auc_score(yt, st), acc=accuracy_score(yt, pr))

# %% [markdown]
# ## 5.3 Models (class weights on train only; small hyper-parameter search on validation PR-AUC; threshold chosen on validation F1)

# %%
cands = {
    "LogReg": [LogisticRegression(C=c, class_weight="balanced", max_iter=3000, solver="liblinear", random_state=SEED) for c in [1, 4, 16]],
    "LinearSVM": [LinearSVC(C=c, class_weight="balanced", random_state=SEED) for c in [0.05, 0.2, 1]],
    "LightGBM": [lgb.LGBMClassifier(n_estimators=n, learning_rate=0.05, num_leaves=l, scale_pos_weight=(1 - ytr.mean()) / ytr.mean(),
                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=SEED, verbose=-1)
                 for n, l in [(400, 31), (800, 63)]],
}
fitted, R["val"], R["params"], R["thr"] = {}, {}, {}, {}
for name, lst in cands.items():
    best = None
    for clf in lst:
        t = time.time(); m = Pipeline([("pre", pre("both")), ("clf", clf)]).fit(tr, ytr); sv = scores_of(m, va)
        ap = average_precision_score(yva, sv)
        if best is None or ap > best[0]: best = (ap, m, clf)
        print(f"{name:9s} {str(clf.get_params().get('C', clf.get_params().get('num_leaves'))):6s} val PR-AUC {ap:.4f} ({time.time()-t:.0f}s)")
    ap, m, clf = best; fitted[name] = m; R["val"][name] = round(ap, 4)
    R["params"][name] = {k: v for k, v in clf.get_params().items() if k in ["C", "n_estimators", "num_leaves", "learning_rate"]}
    R["thr"][name] = pick_threshold(yva, scores_of(m, va))

# %% [markdown]
# ## 6.1 Test results (once)

# %%
rows, S = {}, {}
for name, m in fitted.items():
    S[name] = scores_of(m, te); rows[name] = evaluate(yte, S[name], R["thr"][name])
res = pd.DataFrame(rows).T.round(4); display(res); R["test"] = res.to_dict(orient="index")
best_name = max(R["val"], key=R["val"].get); R["best"] = best_name; print("best by validation PR-AUC:", best_name)
cm = confusion_matrix(yte, (S[best_name] >= R["thr"][best_name]).astype(int)); R["cm"] = cm.tolist()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for name in fitted:
    p, r, _ = precision_recall_curve(yte, S[name]); ax[0].plot(r, p, label=f"{name} (AP={rows[name]['pr_auc']:.3f})")
ax[0].axhline(yte.mean(), color="gray", ls=":", label="chance"); ax[0].set_xlabel("Recall (fraud)"); ax[0].set_ylabel("Precision (fraud)"); ax[0].set_title("Precision-recall (test)"); ax[0].legend(fontsize=8)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax[1], xticklabels=["real", "fraud"], yticklabels=["real", "fraud"])
ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("True"); ax[1].set_title(f"{best_name}, threshold from validation")
plt.tight_layout(); plt.savefig(FIG / "pr_cm.png", dpi=160); plt.show()

# %% [markdown]
# ## Ablation — structured-only vs text-only vs combined (best model family, same test set)

# %%
abl = {}
for kind in ["struct", "text", "both"]:
    m = Pipeline([("pre", pre(kind)), ("clf", clone(fitted[best_name].named_steps["clf"]))]).fit(tr, ytr)
    thr = pick_threshold(yva, scores_of(m, va)); abl[kind] = evaluate(yte, scores_of(m, te), thr)
abl = pd.DataFrame(abl).T.round(4); display(abl); R["ablation"] = abl.to_dict(orient="index")

# %% [markdown]
# ## Interpretation — n-grams and structured features most indicative of fraud (Logistic Regression coefficients)

# %%
lr = fitted["LogReg"]; names = lr.named_steps["pre"].get_feature_names_out(); coef = pd.Series(lr.named_steps["clf"].coef_[0], index=names)
txt = coef[coef.index.str.startswith("txt__")].sort_values(); st = coef[~coef.index.str.startswith("txt__")].sort_values()
R["top_fraud_ngrams"] = [s.replace("txt__", "") for s in txt.tail(15).index[::-1]]
R["top_real_ngrams"] = [s.replace("txt__", "") for s in txt.head(10).index]
R["top_fraud_struct"] = {k.split("__", 1)[1]: round(v, 3) for k, v in st.tail(8).iloc[::-1].items()}
R["top_real_struct"] = {k.split("__", 1)[1]: round(v, 3) for k, v in st.head(5).items()}
print(R["top_fraud_ngrams"], "\n", R["top_fraud_struct"], "\n", R["top_real_struct"])

# %% [markdown]
# ## False positives (real postings flagged as fraud by the best model)

# %%
fp = te[(S[best_name] >= R["thr"][best_name]) & (yte == 0)].assign(score=S[best_name][(S[best_name] >= R["thr"][best_name]) & (yte == 0)])
fp = fp.sort_values("score", ascending=False)
show = fp[["title", "country", "employment_type", "industry", "has_company_logo", "miss_company_profile", "salary_range", "score"]].head(5)
display(show); R["fp_examples"] = show.astype(str).to_dict(orient="records"); R["n_fp"] = len(fp)

# %%
Path("results.json").write_text(json.dumps(R, indent=1, default=str)); print(json.dumps(R, indent=1, default=str)[:3500])
