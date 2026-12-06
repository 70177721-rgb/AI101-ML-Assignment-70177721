# %% [markdown]
# # C3 — Image Captioning with a CNN Encoder and an LSTM Decoder (Flickr8k)
# Image → text seq2seq. Frozen ImageNet ResNet-50 encoder (features cached), PyTorch decoders.
# Data: Flickr8k (Hodosh et al. 2013; Kaggle `adityajn105/flickr8k`). The Hugging Face copy `jxie/flickr8k`
# (`python download_data.py C3`) ships the standard Karpathy image split: 6,000 / 1,000 / 1,000 images, 5 captions each.
# Hardware: local NVIDIA RTX 4060 Laptop GPU (8 GB). Seed = 42.

# %%
import json, time, re, io, random, math, numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from collections import Counter
from PIL import Image
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
FIG = Path("figures"); FIG.mkdir(exist_ok=True); CK = Path("checkpoints"); CK.mkdir(exist_ok=True); R = {"gpu": torch.cuda.get_device_name(0)}

# %% [markdown]
# ## 3. Load the data (split by image: all five captions of an image stay in the same split)

# %%
splits = {s: pd.concat([pd.read_parquet(p) for p in sorted(Path("data/data").glob(f"{s}-*.parquet"))], ignore_index=True)
          for s in ["train", "validation", "test"]}
for s, d in splits.items(): print(s, d.shape)
R["split_images"] = {s: len(d) for s, d in splits.items()}
CAP = [f"caption_{i}" for i in range(5)]

# %% [markdown]
# ## 4. Statistics and preprocessing — lowercase, strip punctuation, <start>/<end>, min-frequency 5 (train only)

# %%
def clean(c): return " ".join(re.sub(r"[^a-z ]", " ", c.lower()).split())
caps = {s: [[clean(c) for c in row] for row in d[CAP].values] for s, d in splits.items()}
lens = np.array([len(c.split()) for cs in caps["train"] for c in cs])
cnt = Counter(w for cs in caps["train"] for c in cs for w in c.split())
MINF = 5; vocab = ["<pad>", "<start>", "<end>", "<unk>"] + sorted([w for w, n in cnt.items() if n >= MINF]); w2i = {w: i for i, w in enumerate(vocab)}
R["captions_train"] = int(len(lens)); R["len"] = dict(mean=round(lens.mean(), 2), median=float(np.median(lens)), p95=float(np.percentile(lens, 95)), max=int(lens.max()))
R["vocab_before"] = len(cnt); R["vocab_after"] = len(vocab); R["top_words"] = cnt.most_common(12)
print(R["len"], R["vocab_before"], "->", R["vocab_after"], R["top_words"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].hist(lens, bins=range(1, 36), color="#4C72B0"); ax[0].set_xlabel("caption length (words)"); ax[0].set_ylabel("count"); ax[0].set_title("Caption length (train)")
w, n = zip(*[t for t in cnt.most_common(20)]); ax[1].bar(w, n, color="#55A868"); ax[1].tick_params(axis="x", rotation=70); ax[1].set_ylabel("frequency"); ax[1].set_title("20 most frequent words")
plt.tight_layout(); plt.savefig(FIG / "eda.png", dpi=160); plt.show()
MAXLEN = 22   # tokens incl. <start>/<end>; covers > 95% of captions
def encode(c): ids = [1] + [w2i.get(w, 3) for w in c.split()][:MAXLEN - 2] + [2]; return ids + [0] * (MAXLEN - len(ids))

# %% [markdown]
# ## Encoder — frozen ResNet-50 (ImageNet). Cache pooled (2048) and spatial (7×7×2048) features once.

# %%
import torchvision
from torchvision import transforms
feat_path = Path("checkpoints/feats_resnet50.pt")
if not feat_path.exists():
    cnn = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2).to(dev).eval()
    body = nn.Sequential(*list(cnn.children())[:-2])
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    feats = {}; t = time.time()
    for s, d in splits.items():
        pooled, spatial = [], []
        for i in range(0, len(d), 64):
            x = torch.stack([tf(Image.open(io.BytesIO(im["bytes"])).convert("RGB")) for im in d.image.values[i:i + 64]]).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                fm = body(x)                                     # B,2048,7,7
            pooled.append(fm.float().mean((2, 3)).cpu()); spatial.append(fm.flatten(2).transpose(1, 2).half().cpu())
        feats[s] = (torch.cat(pooled), torch.cat(spatial))
    torch.save(feats, feat_path); R["feat_time_s"] = round(time.time() - t, 1)
feats = torch.load(feat_path); print({s: (v[0].shape, v[1].shape) for s, v in feats.items()})

# %% [markdown]
# ## Datasets (one training example = one (image, caption) pair; teacher forcing)

# %%
class CapDS(torch.utils.data.Dataset):
    def __init__(self, s): self.s = s; self.items = [(i, torch.tensor(encode(c))) for i, cs in enumerate(caps[s]) for c in cs]
    def __len__(self): return len(self.items)
    def __getitem__(self, k): i, c = self.items[k]; return feats[self.s][0][i], feats[self.s][1][i], c
dl = {s: torch.utils.data.DataLoader(CapDS(s), batch_size=128, shuffle=(s == "train"), num_workers=0) for s in ["train", "validation"]}

# %% [markdown]
# ## Model 1 — "merge" architecture; Model 2 — Show-Attend-Tell (additive attention over the 7×7 grid)

# %%
V, E, H = len(vocab), 256, 512
class Merge(nn.Module):
    """image -> dense; prefix -> embedding -> LSTM; add -> dense -> softmax (Tanti et al. merge model)."""
    def __init__(s):
        super().__init__(); s.img = nn.Sequential(nn.Dropout(.5), nn.Linear(2048, H), nn.ReLU())
        s.emb = nn.Embedding(V, E, padding_idx=0); s.drop = nn.Dropout(.5); s.lstm = nn.LSTM(E, H, batch_first=True)
        s.out = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, V))
    def forward(s, pooled, spatial, inp):
        h, _ = s.lstm(s.drop(s.emb(inp))); return s.out(h + s.img(pooled).unsqueeze(1))
    def init(s, pooled, spatial): return dict(img=s.img(pooled), st=None)
    def step(s, state, tok):
        h, st = s.lstm(s.emb(tok).unsqueeze(1), state["st"]); return F.log_softmax(s.out(h[:, 0] + state["img"]), -1), dict(img=state["img"], st=st), None

class Attend(nn.Module):
    def __init__(s, A=256):
        super().__init__(); s.enc = nn.Linear(2048, H); s.ea = nn.Linear(H, A); s.ha = nn.Linear(H, A); s.va = nn.Linear(A, 1)
        s.emb = nn.Embedding(V, E, padding_idx=0); s.cell = nn.LSTMCell(E + H, H); s.h0 = nn.Linear(H, H); s.c0 = nn.Linear(H, H)
        s.gate = nn.Linear(H, H); s.drop = nn.Dropout(.5); s.out = nn.Linear(H + H + E, V)
    def init(s, pooled, spatial):
        enc = torch.relu(s.enc(spatial)); m = enc.mean(1); return dict(enc=enc, ep=s.ea(enc), h=torch.tanh(s.h0(m)), c=torch.tanh(s.c0(m)))
    def step(s, st, tok, drop=False):
        e = s.emb(tok); a = F.softmax(s.va(torch.tanh(st["ep"] + s.ha(st["h"]).unsqueeze(1))).squeeze(-1), -1)
        ctx = torch.sigmoid(s.gate(st["h"])) * (a.unsqueeze(-1) * st["enc"]).sum(1)
        h, c = s.cell(torch.cat([e, ctx], -1), (st["h"], st["c"]))
        logit = s.out(torch.cat([s.drop(h) if drop else h, ctx, e], -1))
        return (logit if drop else F.log_softmax(logit, -1)), dict(st, h=h, c=c), a
    def forward(s, pooled, spatial, inp):
        st = s.init(pooled, spatial); outs = []
        for t in range(inp.size(1)): lg, st, _ = s.step(st, inp[:, t], drop=True); outs.append(lg)
        return torch.stack(outs, 1)

# %% [markdown]
# ## Training — Adam, lr 3e-4 → ReduceLROnPlateau, batch 128, max 20 epochs, early stopping (patience 3) on validation loss; checkpoint every epoch

# %%
def train(model, name, epochs=20, patience=3):
    model.to(dev); opt = torch.optim.Adam(model.parameters(), lr=3e-4); sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=1)
    hist, best, bad, t0 = {"train": [], "val": []}, 1e9, 0, time.time()
    for ep in range(epochs):
        for split in ["train", "validation"]:
            model.train(split == "train"); tot = n = 0
            for pooled, spatial, c in dl[split]:
                pooled, spatial, c = pooled.to(dev), spatial.to(dev).float(), c.to(dev)
                with torch.set_grad_enabled(split == "train"):
                    logit = model(pooled, spatial, c[:, :-1]); loss = F.cross_entropy(logit.reshape(-1, V), c[:, 1:].reshape(-1), ignore_index=0)
                if split == "train": opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step()
                tot += loss.item() * len(c); n += len(c)
            hist["train" if split == "train" else "val"].append(tot / n)
        sch.step(hist["val"][-1]); print(f"{name} ep{ep+1:2d} train {hist['train'][-1]:.4f} val {hist['val'][-1]:.4f} ({time.time()-t0:.0f}s)")
        torch.save(model.state_dict(), CK / f"{name}_last.pt")
        if hist["val"][-1] < best - 1e-4: best, bad = hist["val"][-1], 0; torch.save(model.state_dict(), CK / f"{name}_best.pt")
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(torch.load(CK / f"{name}_best.pt")); return hist, round(time.time() - t0, 1)
torch.manual_seed(SEED); m1 = Merge(); h1, R["time_merge_s"] = train(m1, "merge")
torch.manual_seed(SEED); m2 = Attend(); h2, R["time_attend_s"] = train(m2, "attend")
R["epochs"] = {"merge": len(h1["val"]), "attend": len(h2["val"])}; R["best_val_loss"] = {"merge": round(min(h1["val"]), 4), "attend": round(min(h2["val"]), 4)}
R["params"] = {"merge": sum(p.numel() for p in m1.parameters()), "attend": sum(p.numel() for p in m2.parameters())}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for a, h, n in [(ax[0], h1, "Model 1: merge"), (ax[1], h2, "Model 2: attention")]:
    a.plot(range(1, len(h["train"]) + 1), h["train"], "o-", label="train"); a.plot(range(1, len(h["val"]) + 1), h["val"], "s-", label="validation")
    a.set_xlabel("epoch"); a.set_ylabel("cross-entropy loss"); a.set_title(n); a.legend()
plt.tight_layout(); plt.savefig(FIG / "loss.png", dpi=160); plt.show()

# %% [markdown]
# ## Decoding — greedy and beam search (k = 3, 5), length-normalised log-probability

# %%
@torch.no_grad()
def decode(model, s, k=1, bs=100):
    model.eval(); out = []
    for i in range(0, len(feats[s][0]), bs):
        pooled, spatial = feats[s][0][i:i + bs].to(dev), feats[s][1][i:i + bs].float().to(dev)
        for j in range(len(pooled)):
            st = model.init(pooled[j:j + 1], spatial[j:j + 1]); beams = [(0.0, [1], st)]; done = []
            for _ in range(MAXLEN - 1):
                toks = torch.tensor([b[1][-1] for b in beams], device=dev)
                bst = {key: (torch.cat([b[2][key] for b in beams]) if torch.is_tensor(beams[0][2][key]) else
                             (None if beams[0][2][key] is None else tuple(torch.cat([b[2][key][q] for b in beams], 1) for q in range(2))))
                       for key in beams[0][2]}
                lp, nst, _ = model.step(bst, toks)
                cand = []
                for bi, (sc, seq, _) in enumerate(beams):
                    v, ix = lp[bi].topk(k)
                    for val, idx in zip(v.tolist(), ix.tolist()): cand.append((sc + val, seq + [idx], bi))
                cand.sort(key=lambda c: -c[0]); beams = []
                for sc, seq, bi in cand:
                    one = {key: (nst[key][bi:bi + 1] if torch.is_tensor(nst[key]) else (None if nst[key] is None else tuple(x[:, bi:bi + 1] for x in nst[key]))) for key in nst}
                    (done if seq[-1] == 2 else beams).append((sc, seq, one))
                    if len(beams) == k: break
                if len(done) >= k or not beams: break
            done += beams; best = max(done, key=lambda d: d[0] / (len(d[1]) - 1))
            out.append(" ".join(vocab[t] for t in best[1][1:] if t not in (0, 1, 2)))
    return out
refs = [[c.split() for c in cs] for cs in caps["test"]]; sm = SmoothingFunction().method1
def bleu(hyps):
    H = [h.split() for h in hyps]
    return {f"BLEU-{n}": round(corpus_bleu(refs, H, weights=tuple([1 / n] * n + [0] * (4 - n)), smoothing_function=sm), 4) for n in range(1, 5)}
gen, R["test"] = {}, {}
for mn, m in [("Merge", m1), ("Attention", m2)]:
    for k in [1, 3, 5]:
        t = time.time(); g = decode(m, "test", k); key = f"{mn} | {'greedy' if k == 1 else f'beam k={k}'}"; gen[key] = g
        R["test"][key] = dict(**bleu(g), distinct_words=len({w for c in g for w in c.split()}), unique_captions=len(set(g)), avg_len=round(np.mean([len(c.split()) for c in g]), 2))
        print(key, R["test"][key], f"{time.time()-t:.0f}s")
R["ref_distinct_words_test"] = len({w for cs in caps["test"] for c in cs for w in c.split()})
display(pd.DataFrame(R["test"]).T)

# %% [markdown]
# ## Error analysis — six examples (three good, three poor) by sentence-BLEU of the best configuration

# %%
from nltk.translate.bleu_score import sentence_bleu
best_key = max(R["test"], key=lambda k: R["test"][k]["BLEU-4"]); R["best"] = best_key; bg = gen[best_key]
sb = np.array([sentence_bleu(refs[i], bg[i].split(), smoothing_function=sm) for i in range(len(bg))])
order = np.argsort(sb); pick = list(order[::-1][:3]) + list(order[:3])
fig, ax = plt.subplots(2, 3, figsize=(13, 9.5))
for a, i in zip(ax.ravel(), pick):
    a.imshow(Image.open(io.BytesIO(splits["test"].image.values[i]["bytes"]))); a.axis("off")
    import textwrap; W = lambda t: "\n".join(textwrap.wrap(t, 48))
    a.set_title(f"GEN: {W(bg[i])}\nREF: {W(caps['test'][i][0])}\nsent-BLEU={sb[i]:.2f}", fontsize=8, loc="left")
plt.tight_layout(); plt.savefig(FIG / "examples.png", dpi=110); plt.show()
R["examples"] = [dict(gen=bg[i], ref=caps["test"][i][0], bleu=round(float(sb[i]), 3)) for i in pick]
top_caps = Counter(bg).most_common(5); R["most_common_generated"] = top_caps; print(top_caps)
# gender / counting / colour heuristics on the generated captions vs references
def has(ws, c): return any(w in c.split() for w in ws)
men, women = ["man", "men", "boy", "boys", "he"], ["woman", "women", "girl", "girls", "she", "lady"]
gen_g = [("m" if has(men, c) else "w" if has(women, c) else "-") for c in bg]
ref_g = [("m" if sum(has(men, r) for r in cs) >= 3 else "w" if sum(has(women, r) for r in cs) >= 3 else "-") for cs in caps["test"]]
pairs = Counter((r, g) for r, g in zip(ref_g, gen_g)); R["gender_pairs"] = {f"ref={r},gen={g}": n for (r, g), n in pairs.items()}
colors = ["black", "white", "red", "blue", "brown", "green", "yellow", "pink", "orange"]
wrong_col = sum(1 for i, c in enumerate(bg) for col in colors if col in c.split() and not any(col in r.split() for r in caps["test"][i]))
R["colour_words_unsupported"] = wrong_col; R["colour_words_total"] = sum(1 for c in bg for col in colors if col in c.split())
nums = ["two", "three", "four", "group"]
R["count_words_unsupported"] = sum(1 for i, c in enumerate(bg) for n_ in nums if n_ in c.split() and not any(n_ in r.split() for r in caps["test"][i]))
R["count_words_total"] = sum(1 for c in bg for n_ in nums if n_ in c.split())
print(R["gender_pairs"], R["colour_words_unsupported"], R["colour_words_total"], R["count_words_unsupported"], R["count_words_total"])

# %%
Path("results.json").write_text(json.dumps(R, indent=1, default=str)); print(json.dumps(R, indent=1, default=str)[:4000])
