# %% [markdown]
# # C1 — English-to-Urdu Neural Machine Translation (OPUS-100 en–ur)
# Model 1: BiGRU encoder + Bahdanau attention + GRU decoder trained from scratch (PyTorch, SentencePiece BPE 8k).
# Model 2: pretrained `Helsinki-NLP/opus-mt-en-ur` (MarianMT), evaluated zero-shot on the same 2,000 test pairs.
# Hardware: local NVIDIA RTX 4060 Laptop GPU (8 GB). Seed = 42.

# %%
import json, re, time, random, numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from datasets import load_dataset
import sentencepiece as spm, sacrebleu
SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
dev = torch.device("cuda"); FIG = Path("figures"); FIG.mkdir(exist_ok=True); CK = Path("checkpoints"); CK.mkdir(exist_ok=True)
R = {"gpu": torch.cuda.get_device_name(0)}

# %% [markdown]
# ## 3. Load and clean (counts after every filter)

# %%
ds = load_dataset("Helsinki-NLP/opus-100", "en-ur")
tr = pd.DataFrame([x["translation"] for x in ds["train"]]); va = pd.DataFrame([x["translation"] for x in ds["validation"]]); te = pd.DataFrame([x["translation"] for x in ds["test"]])
R["raw"] = dict(train=len(tr), validation=len(va), test=len(te)); print(R["raw"])
URDU = re.compile(r"[؀-ۿ]")
steps = [("raw", tr)]
tr = tr.assign(en=tr.en.str.strip(), ur=tr.ur.str.strip()); tr = tr[(tr.en != "") & (tr.ur != "")]; steps.append(("non-empty", tr))
tr = tr.drop_duplicates(["en", "ur"]); steps.append(("de-duplicated", tr))
le, lu = tr.en.str.split().str.len(), tr.ur.str.split().str.len()
tr = tr[(np.maximum(le, lu) / np.minimum(le, lu)) <= 3]; steps.append(("length ratio <= 3", tr))
le, lu = tr.en.str.split().str.len(), tr.ur.str.split().str.len()
tr = tr[(le <= 30) & (lu <= 30)]; steps.append(("<= 30 tokens", tr))
tr = tr[tr.ur.map(lambda s: bool(URDU.search(s)))]; steps.append(("target has Urdu script", tr))
tr = tr[~tr.en.isin(set(te.en))]; steps.append(("source not in test set", tr))
R["clean_steps"] = {n: len(d) for n, d in steps}; print(R["clean_steps"])
tr = tr.sample(n=min(100_000, len(tr)), random_state=SEED).reset_index(drop=True); R["train_used"] = len(tr)

# %% [markdown]
# ## 4. Statistics

# %%
def wl(s): return s.str.split().str.len()
stats = {lang: dict(mean=round(wl(tr[lang]).mean(), 2), median=float(wl(tr[lang]).median())) for lang in ["en", "ur"]}
voc = {lang: set(w for s in tr[lang] for w in s.lower().split()) for lang in ["en", "ur"]}
oov = {lang: round(float(np.mean([w not in voc[lang] for s in te[lang] for w in s.lower().split()])), 4) for lang in ["en", "ur"]}
R["len"] = stats; R["vocab_words"] = {k: len(v) for k, v in voc.items()}; R["oov_test_word"] = oov; print(stats, R["vocab_words"], oov)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
ax[0].hist([wl(tr.en), wl(tr.ur)], bins=range(1, 32), label=["English", "Urdu"]); ax[0].set_xlabel("sentence length (words)"); ax[0].set_ylabel("pairs"); ax[0].legend(); ax[0].set_title("Length distribution (cleaned train)")
ax[1].bar(list(R["clean_steps"].keys()), list(R["clean_steps"].values()), color="#4C72B0"); ax[1].tick_params(axis="x", rotation=35, labelsize=7); ax[1].set_ylabel("pairs"); ax[1].set_title("Pairs left after each filter")
plt.tight_layout(); plt.savefig(FIG / "eda.png", dpi=160); plt.show()

# %% [markdown]
# ## Tokenisation — SentencePiece BPE, 8k vocab per language, trained on the training subset only
# Sub-words remove the <unk> problem for Urdu's rich morphology while keeping sequences short.

# %%
for lang in ["en", "ur"]:
    Path(f"checkpoints/{lang}.txt").write_text("\n".join(tr[lang]), encoding="utf-8")
    spm.SentencePieceTrainer.train(input=f"checkpoints/{lang}.txt", model_prefix=f"checkpoints/sp_{lang}", vocab_size=8000, model_type="bpe",
                                   character_coverage=1.0, pad_id=0, unk_id=1, bos_id=2, eos_id=3, input_sentence_size=200000, shuffle_input_sentence=True, seed_sentencepiece_size=200000)
sp = {l: spm.SentencePieceProcessor(model_file=f"checkpoints/sp_{l}.model") for l in ["en", "ur"]}
ML = 48
def enc(l, s, bos=False): ids = sp[l].encode(s)[:ML - 2]; return ([2] if bos else []) + ids + [3]
R["sp_len"] = {l: round(float(np.mean([len(sp[l].encode(s)) for s in tr[l][:5000]])), 2) for l in ["en", "ur"]}
R["sp_unk_test"] = {l: round(float(np.mean([t == 1 for s in te[l] for t in sp[l].encode(s)])), 5) for l in ["en", "ur"]}; print(R["sp_len"], R["sp_unk_test"])

def batches(df, bs, shuffle):
    idx = np.random.permutation(len(df)) if shuffle else np.arange(len(df))
    for i in range(0, len(idx), bs):
        sub = df.iloc[idx[i:i + bs]]; S = [enc("en", s) for s in sub.en]; T = [enc("ur", s, bos=True) for s in sub.ur]
        pad = lambda L: torch.tensor([x + [0] * (max(map(len, L)) - len(x)) for x in L])
        yield pad(S).to(dev), pad(T).to(dev)

# %% [markdown]
# ## Model 1 — BiGRU encoder, Bahdanau (additive) attention, GRU decoder, teacher forcing

# %%
class Seq2Seq(nn.Module):
    def __init__(s, Vs, Vt, E=256, H=512, A=256, drop=0.3):
        super().__init__(); s.es = nn.Embedding(Vs, E, padding_idx=0); s.et = nn.Embedding(Vt, E, padding_idx=0)
        s.enc = nn.GRU(E, H, batch_first=True, bidirectional=True); s.bridge = nn.Linear(2 * H, H)
        s.Wk = nn.Linear(2 * H, A, bias=False); s.Wq = nn.Linear(H, A); s.v = nn.Linear(A, 1, bias=False)
        s.dec = nn.GRUCell(E + 2 * H, H); s.out = nn.Linear(H + 2 * H + E, Vt); s.drop = nn.Dropout(drop)
    def encode(s, src):
        mem, _ = s.enc(s.drop(s.es(src))); mask = src != 0
        h = torch.tanh(s.bridge((mem * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True))); return mem, s.Wk(mem), mask, h
    def step(s, tok, h, mem, keys, mask):
        e = s.drop(s.et(tok)); sc = s.v(torch.tanh(keys + s.Wq(h).unsqueeze(1))).squeeze(-1).masked_fill(~mask, -1e9)
        a = F.softmax(sc, -1); ctx = (a.unsqueeze(-1) * mem).sum(1); h = s.dec(torch.cat([e, ctx], -1), h)
        return s.out(s.drop(torch.cat([h, ctx, e], -1))), h, a
    def forward(s, src, tgt_in):
        mem, keys, mask, h = s.encode(src); outs = []
        for t in range(tgt_in.size(1)): lg, h, _ = s.step(tgt_in[:, t], h, mem, keys, mask); outs.append(lg)
        return torch.stack(outs, 1)

def run_epoch(model, df, train, opt=None, bs=128):
    model.train(train); tot = n = 0
    for S, T in batches(df, bs, train):
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(S, T[:, :-1]); loss = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), T[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.1 if train else 0)
        if train: opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        k = (T[:, 1:] != 0).sum().item(); tot += loss.item() * k; n += k
    return tot / n

torch.manual_seed(SEED); model = Seq2Seq(8000, 8000).to(dev); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=0)
hist, best, bad, t0 = {"train": [], "val": []}, 1e9, 0, time.time()
for ep in range(20):
    hist["train"].append(run_epoch(model, tr, True, opt)); hist["val"].append(run_epoch(model, va, False)); sch.step(hist["val"][-1])
    print(f"ep{ep+1:2d} train {hist['train'][-1]:.4f} val {hist['val'][-1]:.4f} ({time.time()-t0:.0f}s)"); torch.save(model.state_dict(), CK / "gru_last.pt")
    if hist["val"][-1] < best - 1e-3: best, bad = hist["val"][-1], 0; torch.save(model.state_dict(), CK / "gru_best.pt")
    else:
        bad += 1
        if bad >= 3: break
model.load_state_dict(torch.load(CK / "gru_best.pt")); R["train_time_s"] = round(time.time() - t0, 1); R["epochs"] = len(hist["val"]); R["best_val_loss"] = round(best, 4)
R["n_params"] = sum(p.numel() for p in model.parameters())
plt.figure(figsize=(5, 3.4)); plt.plot(range(1, len(hist["train"]) + 1), hist["train"], "o-", label="train (label-smoothed)"); plt.plot(range(1, len(hist["val"]) + 1), hist["val"], "s-", label="validation")
plt.xlabel("epoch"); plt.ylabel("cross-entropy per token"); plt.title("Model 1 loss curves"); plt.legend(); plt.tight_layout(); plt.savefig(FIG / "loss.png", dpi=160); plt.show()

# %% [markdown]
# ## Decoding: greedy vs beam search (k = 4, length-normalised)

# %%
@torch.no_grad()
def greedy(src_list, bs=200):
    model.eval(); out = []
    for i in range(0, len(src_list), bs):
        S = [enc("en", s) for s in src_list[i:i + bs]]; S = torch.tensor([x + [0] * (max(map(len, S)) - len(x)) for x in S], device=dev)
        mem, keys, mask, h = model.encode(S); tok = torch.full((len(S),), 2, device=dev); res = []
        for _ in range(ML):
            lg, h, _ = model.step(tok, h, mem, keys, mask); tok = lg.argmax(-1); res.append(tok)
        for row in torch.stack(res, 1).tolist(): out.append(sp["ur"].decode(row[:row.index(3)] if 3 in row else row))
    return out

@torch.no_grad()
def beam(src, k=4, alpha=0.7):
    model.eval(); S = torch.tensor([enc("en", src)], device=dev); mem, keys, mask, h = model.encode(S)
    beams = [(0.0, [2], h, [])]; done = []
    for _ in range(ML):
        toks = torch.tensor([b[1][-1] for b in beams], device=dev); H = torch.cat([b[2] for b in beams])
        n = len(beams); lg, H2, a = model.step(toks, H, mem.expand(n, -1, -1), keys.expand(n, -1, -1), mask.expand(n, -1))
        lp = F.log_softmax(lg.float(), -1); cand = []
        for bi in range(n):
            v, ix = lp[bi].topk(k)
            for val, idx in zip(v.tolist(), ix.tolist()): cand.append((beams[bi][0] + val, beams[bi][1] + [idx], bi))
        cand.sort(key=lambda c: -c[0]); beams = []
        for sc, seq, bi in cand:
            (done if seq[-1] == 3 else beams).append((sc, seq, H2[bi:bi + 1], []))
            if len(beams) == k: break
        if len(done) >= k or not beams: break
    done += beams; best = max(done, key=lambda d: d[0] / (((5 + len(d[1])) / 6) ** alpha))
    return sp["ur"].decode([t for t in best[1][1:] if t != 3])

@torch.no_grad()
def attention_map(src, hyp_ids):
    S = torch.tensor([enc("en", src)], device=dev); mem, keys, mask, h = model.encode(S); A = []; tok = torch.tensor([2], device=dev)
    for t in hyp_ids: _, h, a = model.step(tok, h, mem, keys, mask); A.append(a[0].cpu().numpy()); tok = torch.tensor([t], device=dev)
    return np.array(A)

src, ref = te.en.tolist(), te.ur.tolist()
t = time.time(); hyp_g = greedy(src); R["greedy_time_s"] = round(time.time() - t, 1)
t = time.time(); hyp_b = [beam(s) for s in src]; R["beam_time_s"] = round(time.time() - t, 1)

# %% [markdown]
# ## Model 2 — pretrained MarianMT (Helsinki-NLP/opus-mt-en-ur), beam 4

# %%
from transformers import MarianMTModel, MarianTokenizer
tok_m = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ur"); mm = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-ur").to(dev).eval()
t = time.time(); hyp_m = []
with torch.no_grad():
    for i in range(0, len(src), 32):
        b = tok_m(src[i:i + 32], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        hyp_m += tok_m.batch_decode(mm.generate(**b, num_beams=4, max_new_tokens=128), skip_special_tokens=True)
R["marian_time_s"] = round(time.time() - t, 1); R["marian_params"] = sum(p.numel() for p in mm.parameters())

# %% [markdown]
# ## 6.1 Results — sacreBLEU and chrF on the 2,000 test pairs

# %%
def mt_score(h): return dict(BLEU=round(sacrebleu.corpus_bleu(h, [ref]).score, 2), chrF=round(sacrebleu.corpus_chrf(h, [ref]).score, 2))
R["test"] = {"Model 1 GRU+attn (greedy)": mt_score(hyp_g), "Model 1 GRU+attn (beam 4)": mt_score(hyp_b), "Model 2 MarianMT (beam 4)": mt_score(hyp_m)}
display(pd.DataFrame(R["test"]).T)
blen = pd.cut(te.en.str.split().str.len(), [0, 5, 10, 20, 1000], labels=["1-5", "6-10", "11-20", "21+"])
byl = {}
for b in blen.cat.categories:
    m = (blen == b).values
    byl[b] = dict(n=int(m.sum()), **{k: round(sacrebleu.corpus_bleu([h for h, x in zip(H, m) if x], [[r for r, x in zip(ref, m) if x]]).score, 2)
                                      for k, H in [("greedy", hyp_g), ("beam4", hyp_b), ("Marian", hyp_m)]})
byl = pd.DataFrame(byl).T; display(byl); R["bleu_by_len"] = byl.to_dict(orient="index")
ax = byl[["greedy", "beam4", "Marian"]].plot.bar(figsize=(5.2, 3.4), rot=0); ax.set_xlabel("source length (words)"); ax.set_ylabel("sacreBLEU"); ax.set_title("BLEU by source-length bucket")
plt.tight_layout(); plt.savefig(FIG / "bleu_by_len.png", dpi=160); plt.show()

# %% [markdown]
# ## Error analysis (automatic proxies)

# %%
def rep_rate(h):  # share of outputs containing an immediately repeated word or a repeated 3-gram
    def rep(s):
        w = s.split(); tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
        return any(a == b for a, b in zip(w, w[1:])) or len(tri) != len(set(tri))
    return round(float(np.mean([rep(s) for s in h])), 4)
def latin(h): return round(float(np.mean([bool(re.search(r"[A-Za-z]{3,}", s)) for s in h])), 4)
def lratio(h): return round(float(np.mean([len(a.split()) for a in h]) / np.mean([len(r.split()) for r in ref])), 3)
R["errors"] = {n: dict(repetition=rep_rate(h), untranslated_latin=latin(h), length_ratio=lratio(h), empty=int(sum(1 for s in h if not s.strip())))
               for n, h in [("greedy", hyp_g), ("beam4", hyp_b), ("Marian", hyp_m)]}
R["ref_stats"] = dict(repetition=rep_rate(ref), latin=latin(ref)); display(pd.DataFrame(R["errors"]).T)
R["test_noise_ref_no_urdu"] = int(sum(1 for r in ref if not URDU.search(r)))

# %% [markdown]
# ## Ten example translations and two attention heat-maps (Urdu shaped with arabic-reshaper + python-bidi)

# %%
import arabic_reshaper
from bidi.algorithm import get_display
plt.rcParams["font.family"] = ["Segoe UI", "Arial", "DejaVu Sans"]
def U(s): return get_display(arabic_reshaper.reshape(s))
rng = np.random.RandomState(SEED); cand_idx = [i for i in range(len(src)) if 4 <= len(src[i].split()) <= 12 and URDU.search(ref[i])]
ex = list(rng.choice(cand_idx, 10, replace=False)); R["examples"] = [dict(src=src[i], ref=ref[i], m1=hyp_b[i], m2=hyp_m[i]) for i in ex]
pd.DataFrame(R["examples"]).to_csv("examples.csv", index=False, encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(13, 6.2)); ax.axis("off")
cells = [[e["src"][:60], U(e["ref"][:55]), U(e["m1"][:55]), U(e["m2"][:55])] for e in R["examples"]]
tb = ax.table(cellText=cells, colLabels=["Source (English)", "Reference", "Model 1 (GRU, beam 4)", "Model 2 (MarianMT)"], loc="center", cellLoc="left", colWidths=[.31, .23, .23, .23])
tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.75); plt.tight_layout(); plt.savefig(FIG / "examples.png", dpi=170, bbox_inches="tight"); plt.show()
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for a, i in zip(axs, ex[:2]):
    hyp_ids = sp["ur"].encode(hyp_b[i])[:20]; A = attention_map(src[i], hyp_ids)
    a.imshow(A, cmap="viridis", aspect="auto"); a.set_xticks(range(len(enc("en", src[i])))); a.set_xticklabels([sp["en"].id_to_piece(t) for t in enc("en", src[i])], rotation=80, fontsize=7)
    a.set_yticks(range(len(hyp_ids))); a.set_yticklabels([U(sp["ur"].id_to_piece(t).replace("▁", "")) for t in hyp_ids], fontsize=8)
    a.set_xlabel("source sub-words"); a.set_ylabel("generated Urdu sub-words")
plt.tight_layout(); plt.savefig(FIG / "attention.png", dpi=160); plt.show()

# %%
Path("results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str), encoding="utf-8"); print(json.dumps(R, indent=1, ensure_ascii=False, default=str)[:4000])
