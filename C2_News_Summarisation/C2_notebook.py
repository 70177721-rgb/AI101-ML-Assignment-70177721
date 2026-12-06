# %% [markdown]
# # C2 — Abstractive Summarisation of BBC News Articles (XSum)
# Baseline Lead-1; Model 1 = BiGRU encoder + Bahdanau attention + GRU decoder trained from scratch;
# Model 2 = `t5-small` fine-tuned for 3 epochs. 20k/1k/1k sampled from the official splits. Seed = 42.
# Hardware: local NVIDIA RTX 4060 Laptop GPU (8 GB).

# %%
import json, re, time, random, numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from datasets import load_dataset
from rouge_score import rouge_scorer
import sentencepiece as spm
SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
dev = torch.device("cuda"); FIG = Path("figures"); FIG.mkdir(exist_ok=True); CK = Path("checkpoints"); CK.mkdir(exist_ok=True)
R = {"gpu": torch.cuda.get_device_name(0)}

# %% [markdown]
# ## 3. Sample 20k / 1k / 1k from the official splits with a fixed seed

# %%
ds = load_dataset("EdinburghNLP/xsum"); R["official"] = {k: len(v) for k, v in ds.items()}
sub = {k: ds[k].shuffle(seed=SEED).select(range(n)).to_pandas() for k, n in [("train", 20000), ("validation", 1000), ("test", 1000)]}
for d in sub.values(): d["document"] = d.document.str.strip(); d["summary"] = d.summary.str.strip()
tr, va, te = sub["train"], sub["validation"], sub["test"]; print(R["official"], {k: len(v) for k, v in sub.items()})

# %% [markdown]
# ## 4. Statistics — lengths, compression ratio, novel bigrams

# %%
def toks(s): return re.findall(r"\w+", s.lower())
def stat(x): x = np.array(x); return dict(mean=round(x.mean(), 1), median=float(np.median(x)), p95=float(np.percentile(x, 95)))
al, sl = tr.document.map(lambda s: len(s.split())), tr.summary.map(lambda s: len(s.split()))
R["article_len"], R["summary_len"] = stat(al), stat(sl); R["compression"] = round(float((al / sl).median()), 2)
def novel(doc, summ):
    d = toks(doc); s = toks(summ); db = set(zip(d, d[1:])); sb = list(zip(s, s[1:])); return np.mean([b not in db for b in sb]) if sb else 0
R["novel_bigrams_pct"] = round(100 * float(np.mean([novel(d, s) for d, s in zip(tr.document, tr.summary)])), 2)
R["novel_unigrams_pct"] = round(100 * float(np.mean([np.mean([w not in set(toks(d)) for w in toks(s)]) for d, s in zip(tr.document, tr.summary)])), 2)
R["articles_over_400_words_pct"] = round(100 * float((al > 400).mean()), 1); print(R)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
ax[0].hist(al.clip(upper=2000), bins=60, color="#4C72B0"); ax[0].axvline(400, color="r", ls="--", label="truncation (≈400)"); ax[0].set_xlabel("article length (words, clipped at 2000)"); ax[0].set_ylabel("articles"); ax[0].legend(); ax[0].set_title("Article length (train subset)")
ax[1].hist(sl, bins=40, color="#55A868"); ax[1].set_xlabel("summary length (words)"); ax[1].set_title("Reference summary length")
plt.tight_layout(); plt.savefig(FIG / "eda.png", dpi=160); plt.show()

# %% [markdown]
# ## Baseline — Lead-1 (first sentence/line of the article)

# %%
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
def rouge(hyps, refs):
    s = [scorer.score(r, h) for h, r in zip(hyps, refs)]
    return {k: round(100 * float(np.mean([x[k].fmeasure for x in s])), 2) for k in ["rouge1", "rouge2", "rougeL"]} | {"avg_len": round(float(np.mean([len(h.split()) for h in hyps])), 1)}
def lead1(doc): first = doc.split("\n")[0]; return re.split(r"(?<=[.!?])\s+", first)[0]
hyp_lead = [lead1(d) for d in te.document]; R["test"] = {"Lead-1": rouge(hyp_lead, te.summary)}; print(R["test"])

# %% [markdown]
# ## Model 1 — GRU encoder–decoder with Bahdanau attention (shared SentencePiece 16k; article ≤ 400, summary ≤ 40 tokens)

# %%
Path("checkpoints/sp.txt").write_text("\n".join(list(tr.document) + list(tr.summary)), encoding="utf-8")
spm.SentencePieceTrainer.train(input="checkpoints/sp.txt", model_prefix="checkpoints/sp", vocab_size=16000, model_type="bpe", pad_id=0, unk_id=1, bos_id=2, eos_id=3,
                               input_sentence_size=300000, shuffle_input_sentence=True)
sp = spm.SentencePieceProcessor(model_file="checkpoints/sp.model"); V = 16000; SL, TL = 400, 40
enc_cache = {k: ([sp.encode(s)[:SL] + [3] for s in d.document], [[2] + sp.encode(s)[:TL - 2] + [3] for s in d.summary]) for k, d in sub.items()}
R["sp_doc_tokens_mean"] = round(float(np.mean([len(sp.encode(s)) for s in tr.document[:3000]])), 1)
R["truncated_docs_pct"] = round(100 * float(np.mean([len(sp.encode(s)) > SL for s in tr.document[:3000]])), 1)
def batches(k, bs, shuffle):
    S, T = enc_cache[k]; idx = np.random.permutation(len(S)) if shuffle else np.arange(len(S))
    pad = lambda L: torch.tensor([x + [0] * (max(map(len, L)) - len(x)) for x in L], device=dev)
    for i in range(0, len(idx), bs): yield pad([S[j] for j in idx[i:i + bs]]), pad([T[j] for j in idx[i:i + bs]])

class Seq2Seq(nn.Module):
    def __init__(s, V, E=256, H=512, A=256, drop=0.3):
        super().__init__(); s.emb = nn.Embedding(V, E, padding_idx=0)
        s.enc = nn.GRU(E, H, batch_first=True, bidirectional=True); s.bridge = nn.Linear(2 * H, H)
        s.Wk = nn.Linear(2 * H, A, bias=False); s.Wq = nn.Linear(H, A); s.v = nn.Linear(A, 1, bias=False)
        s.dec = nn.GRUCell(E + 2 * H, H); s.pre = nn.Linear(H + 2 * H + E, E); s.drop = nn.Dropout(drop)
    def logits(s, x): return s.pre(x) @ s.emb.weight.T          # tied output embedding
    def encode(s, src):
        mem, _ = s.enc(s.drop(s.emb(src))); mask = src != 0
        h = torch.tanh(s.bridge((mem * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True))); return mem, s.Wk(mem), mask, h
    def step(s, tok, h, mem, keys, mask):
        e = s.drop(s.emb(tok)); a = F.softmax(s.v(torch.tanh(keys + s.Wq(h).unsqueeze(1))).squeeze(-1).masked_fill(~mask, -1e9), -1)
        ctx = (a.unsqueeze(-1) * mem).sum(1); h = s.dec(torch.cat([e, ctx], -1), h); return s.logits(s.drop(torch.cat([h, ctx, e], -1))), h, a
    def forward(s, src, tin):
        mem, keys, mask, h = s.encode(src); out = []
        for t in range(tin.size(1)): lg, h, _ = s.step(tin[:, t], h, mem, keys, mask); out.append(lg)
        return torch.stack(out, 1)

def run(model, k, train, opt=None, bs=32):
    model.train(train); tot = n = 0
    for S, T in batches(k, bs, train):
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(S, T[:, :-1]); loss = F.cross_entropy(lg.float().reshape(-1, V), T[:, 1:].reshape(-1), ignore_index=0)
        if train: opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        m = (T[:, 1:] != 0).sum().item(); tot += loss.item() * m; n += m
    return tot / n
torch.manual_seed(SEED); m1 = Seq2Seq(V).to(dev); opt = torch.optim.Adam(m1.parameters(), lr=1e-3); sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=0)
h1, best, bad, t0 = {"train": [], "val": []}, 1e9, 0, time.time()
for ep in range(15):
    h1["train"].append(run(m1, "train", True, opt)); h1["val"].append(run(m1, "validation", False)); sch.step(h1["val"][-1])
    print(f"ep{ep+1:2d} train {h1['train'][-1]:.4f} val {h1['val'][-1]:.4f} ({time.time()-t0:.0f}s)"); torch.save(m1.state_dict(), CK / "gru_last.pt")
    if h1["val"][-1] < best - 1e-3: best, bad = h1["val"][-1], 0; torch.save(m1.state_dict(), CK / "gru_best.pt")
    else:
        bad += 1
        if bad >= 2: break
m1.load_state_dict(torch.load(CK / "gru_best.pt")); R["m1"] = dict(time_s=round(time.time() - t0, 1), epochs=len(h1["val"]), best_val=round(best, 4), params=sum(p.numel() for p in m1.parameters()))

@torch.no_grad()
def m1_generate(k="test", bs=64):
    m1.eval(); out = []
    for S, _ in batches(k, bs, False):
        mem, keys, mask, h = m1.encode(S); tok = torch.full((len(S),), 2, device=dev); res = []
        for _ in range(TL):
            lg, h, _ = m1.step(tok, h, mem, keys, mask); tok = lg.argmax(-1); res.append(tok)
        out += [sp.decode(r[:r.index(3)] if 3 in r else r) for r in torch.stack(res, 1).tolist()]
    return out
hyp_m1 = m1_generate(); R["test"]["Model 1 GRU+attn (greedy)"] = rouge(hyp_m1, te.summary); print(R["test"])

# %% [markdown]
# ## Model 2 — fine-tune t5-small (3 epochs, AdamW 3e-4, batch 16, input 512 / target 64 tokens, bf16)

# %%
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup
tok = AutoTokenizer.from_pretrained("t5-small"); t5 = AutoModelForSeq2SeqLM.from_pretrained("t5-small").to(dev)
def t5_batches(d, bs, shuffle, max_in=512):
    idx = np.random.permutation(len(d)) if shuffle else np.arange(len(d))
    for i in range(0, len(idx), bs):
        b = d.iloc[idx[i:i + bs]]; x = tok(["summarize: " + s for s in b.document], max_length=max_in, truncation=True, padding=True, return_tensors="pt").to(dev)
        y = tok(list(b.summary), max_length=64, truncation=True, padding=True, return_tensors="pt").input_ids.to(dev); y[y == tok.pad_token_id] = -100
        yield x, y
EP, BS = 3, 16; opt2 = torch.optim.AdamW(t5.parameters(), lr=3e-4, weight_decay=0.01)
sch2 = get_linear_schedule_with_warmup(opt2, 200, EP * (len(tr) // BS + 1)); h2, t0 = {"train": [], "val": []}, time.time()
for ep in range(EP):
    t5.train(); tot = n = 0
    for x, y in t5_batches(tr, BS, True):
        with torch.autocast("cuda", dtype=torch.bfloat16): loss = t5(**x, labels=y).loss
        opt2.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(t5.parameters(), 1.0); opt2.step(); sch2.step(); tot += loss.item(); n += 1
    h2["train"].append(tot / n); t5.eval(); tot = n = 0
    with torch.no_grad():
        for x, y in t5_batches(va, 32, False):
            with torch.autocast("cuda", dtype=torch.bfloat16): tot += t5(**x, labels=y).loss.item(); n += 1
    h2["val"].append(tot / n); print(f"t5 ep{ep+1} train {h2['train'][-1]:.4f} val {h2['val'][-1]:.4f} ({time.time()-t0:.0f}s)")
    t5.save_pretrained(CK / "t5_last")
R["m2"] = dict(time_s=round(time.time() - t0, 1), epochs=EP, params=sum(p.numel() for p in t5.parameters()))

@torch.no_grad()
def t5_generate(d, max_in=512, bs=32):
    t5.eval(); out = []
    for i in range(0, len(d), bs):
        x = tok(["summarize: " + s for s in d.document[i:i + bs]], max_length=max_in, truncation=True, padding=True, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = t5.generate(**x, num_beams=4, no_repeat_ngram_size=3, max_new_tokens=60, early_stopping=True)
        out += tok.batch_decode(g, skip_special_tokens=True)
    return out
hyp_t5 = t5_generate(te); R["test"]["Model 2 t5-small FT (beam 4)"] = rouge(hyp_t5, te.summary)
hyp_t5_128 = t5_generate(te, max_in=128); R["truncation_t5_128"] = rouge(hyp_t5_128, te.summary)
display(pd.DataFrame(R["test"]).T); print("t5 with input truncated to 128 tokens:", R["truncation_t5_128"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(range(1, len(h1["train"]) + 1), h1["train"], "o-", label="train"); ax[0].plot(range(1, len(h1["val"]) + 1), h1["val"], "s-", label="validation"); ax[0].set_title("Model 1 (GRU + attention)")
ax[1].plot(range(1, EP + 1), h2["train"], "o-", label="train"); ax[1].plot(range(1, EP + 1), h2["val"], "s-", label="validation"); ax[1].set_title("Model 2 (t5-small fine-tune)")
for a in ax: a.set_xlabel("epoch"); a.set_ylabel("cross-entropy loss"); a.legend()
plt.tight_layout(); plt.savefig(FIG / "loss.png", dpi=160); plt.show()

# %% [markdown]
# ## Analysis helpers — repetition in Model 1, how much of the reference lies beyond the truncation point, examples

# %%
def rep(s): w = s.split(); tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]; return len(tri) != len(set(tri)) or any(a == b for a, b in zip(w, w[1:]))
R["repetition_rate"] = {"Model 1": round(float(np.mean([rep(h) for h in hyp_m1])), 3), "Model 2": round(float(np.mean([rep(h) for h in hyp_t5])), 3), "reference": round(float(np.mean([rep(h) for h in te.summary])), 3)}
R["distinct_outputs_m1"] = len(set(hyp_m1))
def found(doc, summ, limit=None):
    d = set(toks(" ".join(doc.split()[:limit]) if limit else doc)); s = [w for w in toks(summ) if len(w) > 3]; return np.mean([w in d for w in s]) if s else 1
R["ref_content_words_in_first400"] = round(100 * float(np.mean([found(d, s, 400) for d, s in zip(te.document, te.summary)])), 2)
R["ref_content_words_in_full"] = round(100 * float(np.mean([found(d, s) for d, s in zip(te.document, te.summary)])), 2)
print(R["repetition_rate"], R["distinct_outputs_m1"], R["ref_content_words_in_first400"], R["ref_content_words_in_full"])
R["examples"] = [dict(article=te.document[i][:300].replace("\n", " "), ref=te.summary[i], m1=hyp_m1[i], m2=hyp_t5[i]) for i in range(5)]
for e in R["examples"]: print(json.dumps(e, indent=1), "\n")

# %% [markdown]
# ## Hallucination audit — 20 Model 2 summaries printed for manual reading; we also flag numbers / capitalised names absent from the article

# %%
aud = []
for i in range(20):
    doc = te.document[i]; caps_ = set(re.findall(r"\b[A-Z][a-z]+\b", hyp_t5[i])) - {"The", "A", "An", "In", "It", "He", "She", "They", "This", "BBC"}
    nums = set(re.findall(r"\d+", hyp_t5[i])); miss = sorted([w for w in caps_ if w not in doc] + [n for n in nums if n not in doc])
    aud.append(dict(i=i, summary=hyp_t5[i], unsupported_tokens=miss)); print(i, "|", hyp_t5[i], "| unsupported:", miss, "\n   REF:", te.summary[i], "\n   ART:", doc[:400].replace("\n", " "), "\n")
R["audit20"] = aud; R["audit20_flagged"] = sum(1 for a in aud if a["unsupported_tokens"])
pd.DataFrame(aud).to_csv("hallucination_audit.csv", index=False)

# %%
Path("results.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8"); print(json.dumps({k: v for k, v in R.items() if k not in ["audit20", "examples"]}, indent=1, default=str))
