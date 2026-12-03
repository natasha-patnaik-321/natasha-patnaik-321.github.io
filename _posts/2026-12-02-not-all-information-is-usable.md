---
title: Not All Information Is Usable.
excerpt: A representation learning view of cosine similarity search over text embeddings.
date: 2026-12-02
---

{% include toc %}

{% raw %}

## Motivation

My motivation for writing this came from a somewhat counterintuitive
idea: The [Data Processing Inequality
(DPI)](https://en.wikipedia.org/wiki/Data_processing_inequality), says
that compressing a learned data representation can only decrease the
amount of information it carries about the original data (or, to be
precise, it can’t increase it). Yet we routinely use autoencoders,
contrastive learning, and related methods to get low-dimensional,
general-purpose representations, and in practice these turn out to be
useful starting points for many downstream tasks…

More formally, when we embed texts, the resulting vectors are learned
representations of the information contained in the data. Some of this
information may be useful for the downstream tasks we care about, and
some may not. For example, consider search tasks: if we want to measure
the relative similarity between two texts, we can calculate the cosine
similarity between their embeddings. But it’s crucial to understand that
there are two separate quantities:

1.  How much information each embedding contains about the task (for
    search, this is the [mutual
    information](https://en.wikipedia.org/wiki/Mutual_information)
    between the query embedding and the correct document embedding).
2.  How much of that task-specific information a given decoder or
    similarity measure can actually extract, making it usable for
    downstream applications. After some literature review, I learned
    that [Xu et al. (2020)](https://arxiv.org/abs/2002.10689) previously
    studied this quantity and called it *usable information*.

This distinction has interesting implications for learning data
representations. It implies that even as compression decreases the
amount of task-relevant information available in the embedding, it can
actually increase the amount of usable information, by removing
directions that drown out the relevant signal. We can explore and better
understand this idea with an empirical demonstration in a concrete,
everyday setting.

## Question and Data

**Question:** How much of the information in a text embedding can cosine
similarity search actually use? And when we compress the embedding, even
as the amount of information it contains decreases, does the amount of
usable information increase?

**Dataset:** [SciFact, from the BEIR
benchmark](https://huggingface.co/datasets/BeIR/scifact), loaded from
Hugging Face (CC BY-SA 4.0). It contains $$N = 5{,}183$$ abstracts from
research articles (documents) and 1,109 scientific claims (queries).
Each claim is labeled with its relevant abstract(s), mostly evidence
that supports or refutes it. We keep claims with exactly one correct
abstract, so each claim has one right answer among all 5,183 candidates.

We’ll look at cosine-similarity search over text embeddings from this
dataset. The data processing is just simple compression (deleting PCA
directions).

## Part 1 of 2: Background and intuition

We’ll measure information in bits, where you can think of each bit as
the answer to a yes/no question. Assume there is only one correct answer
per query. Each well-chosen question halves the remaining candidate
answers, so $$k$$ questions can tell apart $$2^k$$ equally likely
options.

**Baseline.** For the SciFact dataset, before we select a claim (query)
to search with, every abstract is equally likely to be the correct one,
so finding the right answer requires
$$\log_2 N = \log_2 5{,}183 \approx 12.34$$ questions, or bits.

**InfoNCE Loss.** Once we pick a claim $$c$$ to search with, we can get
updated probabilities for each abstract being the correct one:
$$q(\text{abstract} \mid \text{claim})$$. We can convert the cosine
similarity scores between the claim and each abstract $$a_j$$ into a
probability. Just use a softmax with temperature $$\tau$$:

$$

q(a_j \mid c) = \frac{\exp\big(\cos(c, a_j)/\tau\big)}{\sum_{k=1}^{N} \exp\big(\cos(c, a_k)/\tau\big)}

$$

For a single claim, the number of questions still needed to find the
correct abstract is its surprise, denoted $$-\log_2 q(a^*_c \mid c)$$,
where $$a^*_c$$ is the correct abstract for claim $$c$$. Averaging over
all claims gives the cross-entropy of the search, which is exactly the
InfoNCE Loss:

$$

\text{InfoNCE Loss} = \frac{1}{|C|} \sum_{c \in C} -\log_2 q(a^*_c \mid c)

$$

**Usable information.** Think of cosine similarity search as narrowing
down the candidate abstracts. The correct abstract then gets probability
$$q(a^*_c \mid c)$$. Pinning down something with probability
$$q(a^*_c \mid c)$$ still takes an additional
$$-\log_2 q(a^*_c \mid c)$$ yes/no questions. So the InfoNCE Loss counts
the number of questions that cosine search leaves unanswered.
Subtracting it from the baseline $$\log_2 N$$ questions we started with
gives us the amount of usable information, measured in bits:

$$

\text{Usable Information} = \log_2 N - \text{InfoNCE Loss}

$$

**Mutual information.** Denoted $$I(\text{claim}; \text{abstract})$$,
this is the number of questions the best possible decoder or similarity
search over embeddings would answer. We can’t measure it directly, but
InfoNCE gives a floor:

$$

\log_2 N - \text{InfoNCE Loss} \le I(\text{claim}; \text{abstract})

$$

In other words, for our cosine similarity search, the amount of usable
information can never exceed the amount of mutual information between
claims and abstracts.

## Part 2 of 2: Computational experiment

Code for this experiment was written with the help of Claude code.

### Setup

<details markdown="1">
<summary>Show code</summary>

``` python
import os, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
import torch

SEED = 0
rng = np.random.default_rng(SEED)

# Embedding is the only heavy step; run it on the GPU when there is one.
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Embedding on: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))

MODELS = {
    "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",  # trained contrastively, 384 numbers per text
    "BERT":   "bert-base-uncased",                       # not trained contrastively, 768 numbers per text
}
BITS_PER_NUMBER = 32                 # float32 storage
REMOVE_M = [0, 1, 2, 3, 5, 10, 20]   # top PCA directions to delete (0 = center only)
CACHE = "cache"                      # embedding is the slow step, so save the results
os.makedirs(CACHE, exist_ok=True)

def unit(X):
    # Normalize so every vector gets length 1.
    return X / np.linalg.norm(X, axis=1, keepdims=True)

# One fixed color per model; quiet axes so the data stands out.
COLORS = {"MiniLM": "#116b0c", "BERT": "#9620cd"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 200, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
})

def label_ends(ax, ends, min_gap=0.05):
    # Name each line at its right end; nudge labels apart so they never overlap.
    lo, hi = ax.get_ylim()
    ends = sorted(ends, key=lambda e: e[2])
    for i in range(1, len(ends)):
        if ends[i][2] - ends[i - 1][2] < min_gap * (hi - lo):
            ends[i] = (ends[i][0], ends[i][1], ends[i - 1][2] + min_gap * (hi - lo))
    for name, x, y in ends:
        ax.annotate(name, (x, y), xytext=(10, 0), textcoords="offset points", va="center",
                    color=TEXT, annotation_clip=False)
```

</details>

### Step 1: Load the data

Load the SciFact dataset and keep only the claims with exactly one
correct abstract. Split this set of (claim, abstract) pairs in half: one
half for tuning the temperature $$\tau$$, the other for measuring usable
information.

<details markdown="1">
<summary>Show code</summary>

``` python
from datasets import load_dataset, concatenate_datasets

corpus  = load_dataset("BeIR/scifact", "corpus", split="corpus")     # the abstracts
queries = load_dataset("BeIR/scifact", "queries", split="queries")   # the claims
q = load_dataset("BeIR/scifact-qrels")                               # labels: which abstract answers which claim
qrels = concatenate_datasets([q[s] for s in q]).to_pandas()          # train + test labels together
qrels = qrels[qrels["score"] > 0].astype({"query-id": str, "corpus-id": str})

abstract_ids = [str(i) for i in corpus["_id"]]
abstracts = [f"{t} {x}".strip() for t, x in zip(corpus["title"], corpus["text"])]  # title + text, standard BEIR practice
row = {a: i for i, a in enumerate(abstract_ids)}                     # abstract id -> row in the embedding matrix
claim_text = dict(zip(map(str, queries["_id"]), queries["text"]))

# Keep claims with exactly one correct abstract, so every claim has a single right answer.
n_correct = qrels.groupby("query-id")["corpus-id"].nunique()
pairs = qrels[qrels["query-id"].isin(n_correct[n_correct == 1].index)].drop_duplicates("query-id")
pairs = pairs[pairs["query-id"].isin(list(claim_text)) & pairs["corpus-id"].isin(list(row))]

claims = [claim_text[c] for c in pairs["query-id"]]
gold = pairs["corpus-id"].map(row).to_numpy()                        # row of each claim's correct abstract
N = len(abstracts)
LOG2_N = np.log2(N)                                                  # questions needed before reading a claim

# Tune τ on one half; report on the other, so no number is fit to the data it reports.
perm = rng.permutation(len(claims))
tune, test = perm[: len(perm) // 2], perm[len(perm) // 2 :]
```

</details>

<details markdown="1">
<summary>Show code</summary>

``` python
# What the filtering kept and dropped.
n_multi = int((n_correct > 1).sum())
n_unlabeled = len(set(claim_text) - set(qrels["query-id"]))
n_other = len(claim_text) - len(pairs) - n_multi - n_unlabeled
matched_before = set(qrels["corpus-id"]) & set(row)                  # abstracts labeled for any claim
matched_after = set(pairs["corpus-id"])                              # abstracts labeled for a kept claim
lost = sorted(matched_before - matched_after, key=lambda s: s.zfill(12))

print(f"Kept {len(pairs)} (claim, abstract) pairs: {len(tune)} for tuning, {len(test)} for testing.")
print(f"Not used: {len(claim_text) - len(pairs)} of {len(claim_text)} claims "
      f"({n_multi} with more than one correct abstract, {n_unlabeled} with no label"
      + (f", {n_other} other" if n_other else "") + ").")
print(f"\nAbstracts: {N} total. {len(matched_before)} matched a claim before filtering; {len(matched_after)} still do.")

print(f"\nAll {N} abstracts stay in the search as candidates; {N - len(matched_after)} have no matching claim.")
print(f"Baseline: log2 N = {LOG2_N:.2f} bits.")

# The full list is long, so save it rather than print it.
pd.Series(sorted(set(abstract_ids) - matched_after, key=lambda s: s.zfill(12)), name="abstract_id") \
  .to_csv(f"{CACHE}/abstracts_without_claim.csv", index=False)
```

</details>

    Kept 1009 (claim, abstract) pairs: 504 for tuning, 505 for testing.
    Not used: 100 of 1109 claims (100 with more than one correct abstract, 0 with no label).

    Abstracts: 5183 total. 667 matched a claim before filtering; 534 still do.

    All 5183 abstracts stay in the search as candidates; 4649 have no matching claim.
    Baseline: log2 N = 12.34 bits.

<details markdown="1">
<summary>Show code</summary>

``` python
# A few test claims with the start of their correct abstract.
pd.set_option("display.max_colwidth", 140)
pd.DataFrame({
    "claim": [claims[i] for i in test[:3]],
    "correct abstract (start)": [abstracts[gold[i]][:140] + "…" for i in test[:3]],
})
```

</details>

|  | claim | correct abstract (start) |
|----|----|----|
| 0 | Upon developing tyrosine-kinase inhibitor resistance, new mutations in epidermal growth factor receptors emerge and cause treatment fail... | Acquired EGFR C797S mutation mediates resistance to AZD9291 in non–small cell lung cancer harboring EGFR T790M Here we studied cell-free... |
| 1 | Chenodeoxycholic acid treatment increases brown adipose tissue activity. | The Bile Acid Chenodeoxycholic Acid Increases Human Brown Adipose Tissue Activity. The interest in brown adipose tissue (BAT) as a targe... |
| 2 | Cost effectiveness evaluations based on cRCT data accurately reflect prices for patients in actual clinical practice. | A Comparison of Cost Effectiveness Using Data from Randomized Trials or Actual Clinical Practice: Selective Cox-2 Inhibitors as an Examp... |

### Step 2: Embed claims and abstracts

Embed every abstract (title + text) and every claim with two pre-trained
models:
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
(384 numbers per text, trained contrastively) and [BERT-base
(uncased)](https://huggingface.co/google-bert/bert-base-uncased),
mean-pooled over tokens (768 numbers per text, not trained
contrastively). Normalize every vector to unit length.

<details markdown="1">
<summary>Show code</summary>

``` python
def load_model(name):
    from sentence_transformers import SentenceTransformer, models
    if name == "BERT":
        # Load only BERT's encoder. Its pretraining heads (the masked-word predictor and the
        # next-sentence classifier) are not used, which is why the load report lists them as UNEXPECTED.
        word = models.Transformer(MODELS[name], max_seq_length=512)
        # BERT has no single sentence vector, so average its token vectors (mean pooling; padding excluded).
        pool = models.Pooling(word.get_embedding_dimension(), pooling_mode="mean")
        return SentenceTransformer(modules=[word, pool], device=DEVICE)
    return SentenceTransformer(MODELS[name], device=DEVICE)    # MiniLM reads at most 256 tokens per text

EMB = {}
for name in MODELS:
    paths = {t: f"{CACHE}/{name}_{t}_{N}_{len(claims)}.npy" for t in ("abstracts", "claims")}
    if not all(os.path.exists(p) for p in paths.values()):   # a GPU makes this ~1–2 min
        model = load_model(name)
        for t, texts in (("abstracts", abstracts), ("claims", claims)):
            np.save(paths[t], model.encode(texts, batch_size=64, convert_to_numpy=True, show_progress_bar=True))
        del model                                             # free GPU memory before the next model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    EMB[name] = {t: unit(np.load(p)) for t, p in paths.items()}   # unit length: cosine = dot product
    assert EMB[name]["abstracts"].dtype == np.float32   # storage on the x-axis assumes 32-bit floats
    print(f"{name}: {EMB[name]['abstracts'].shape[1]} numbers per text")
```

</details>

### Step 3: Fit PCA on the abstracts

For each embedding model, center the resulting abstract embeddings and
fit PCA on them. Apply the same mean and directions to the claims.

<details markdown="1">
<summary>Show code</summary>

``` python
def fit_pca(A):
    # Fit on the abstracts only: the corpus is what a search system stores.
    mu = A.mean(0)
    _, s, Vt = np.linalg.svd(A - mu, full_matrices=False)    # rows of Vt: directions, most variance first
    return mu, Vt, s**2 / (s**2).sum()                         # share of variance per direction

PCA = {name: fit_pca(E["abstracts"]) for name, E in EMB.items()}
```

</details>

### Step 4: Compress, then score with cosine

Taking these raw embeddings as the baseline, we now look at what happens
when we “compress” them. For each compression variant, compute the
cosine similarity between every claim embedding and all 5,183 abstract
embeddings:

1)  keep only the top $$k$$ PCA directions, for $$k = 2, 4, 8, \dots$$

2)  delete the top $$m$$ PCA directions, for $$m = 0$$ (centered only),
    $$5, 10, 15, 20, \dots$$.

<details markdown="1">
<summary>Show code</summary>

``` python
# Claims get the same mean and directions as the abstracts: one fixed transform for every text.
def keep_top(X, mu, Vt, k):
    return unit((X - mu) @ Vt[:k].T)    # store k numbers per text instead of all of them

def remove_top(X, mu, Vt, m):
    return unit((X - mu) @ Vt[m:].T)    # delete the m highest-variance directions (m = 0: center only)

def variants(name):
    """Every version of one model's embeddings: (compression type, value, numbers per text, claims, abstracts)."""
    Q, A = EMB[name]["claims"], EMB[name]["abstracts"]
    mu, Vt, _ = PCA[name]
    d = A.shape[1]
    yield "raw", d, d, Q, A
    for k in sorted({2**p for p in range(1, int(np.log2(d)) + 1)} | {d}):     # 2, 4, 8, …, d
        yield "keep top k", k, k, keep_top(Q, mu, Vt, k), keep_top(A, mu, Vt, k)
    for m in REMOVE_M:
        yield "remove top m", m, d - m, remove_top(Q, mu, Vt, m), remove_top(A, mu, Vt, m)

def cosine_scores(Q, A):
    return Q @ A.T    # unit vectors, so the dot product is the cosine: claims × all N abstracts
```

</details>

### Step 5: Measure usable information

Pick $$\tau$$ to minimize the InfoNCE Loss on the tuning half. Then
compute the InfoNCE Loss and usable information,
$$\log_2 N - \text{InfoNCE Loss}$$, on the test half. Also record
recall@1 as a sanity check.

<details markdown="1">
<summary>Show code</summary>

``` python
def surprise_bits(S, gold, tau):
    """Per-claim surprise −log2 q(a*_c | c), with q = softmax(cos / τ) over all N abstracts."""
    Z = S / tau
    return (logsumexp(Z, axis=1) - Z[np.arange(len(gold)), gold]) / np.log(2)   # nats → bits

def infonce_loss_bits(S, gold, tau):
    return surprise_bits(S, gold, tau).mean()      # InfoNCE Loss = average surprise over claims

def best_tau(S, gold):
    # The loss is convex in 1/τ, so a 1-D search finds the best τ.
    # τ → ∞ makes q uniform (InfoNCE Loss = log2 N), so the best τ never does worse than the baseline.
    f = lambda log_beta: infonce_loss_bits(S, gold, np.exp(-log_beta))
    return float(np.exp(-minimize_scalar(f, bounds=(np.log(1e-2), np.log(1e4)), method="bounded").x))

# Sanity check: a search that ignores the claim (huge τ → uniform q) still needs all log2 N questions.
S = cosine_scores(EMB["MiniLM"]["claims"], EMB["MiniLM"]["abstracts"])
print(f"uniform q: InfoNCE Loss = {infonce_loss_bits(S, gold, 1e6):.3f} bits (log2 N = {LOG2_N:.3f})")
```

</details>

<details markdown="1">
<summary>Show code</summary>

``` python
rows, SURPRISE = [], {}
for name in MODELS:
    for compression_type, value, dims, Q, A in variants(name):
        S = cosine_scores(Q, A)
        tau = best_tau(S[tune], gold[tune])                   # fit τ on the tuning half only
        s = surprise_bits(S[test], gold[test], tau)           # report on the test half
        SURPRISE[(name, compression_type, value)] = s                     # kept for paired comparisons in Table 1
        rows.append({
            "model": name, "compression type": compression_type, "value": value, "dims": dims, "tau": tau,
            "InfoNCE Loss, tune (bits)": infonce_loss_bits(S[tune], gold[tune], tau),  # used only to choose m
            "InfoNCE Loss (bits)": s.mean(),
            "recall@1": (S[test].argmax(1) == gold[test]).mean(),   # sanity check; does not depend on τ
        })

res = pd.DataFrame(rows)
res["storage (bits)"] = res["dims"] * BITS_PER_NUMBER
res["usable (bits)"] = LOG2_N - res["InfoNCE Loss (bits)"]     # a lower bound on I(claim; abstract)
res.to_csv(f"{CACHE}/results.csv", index=False)
res.round(3)
```

</details>

## Results and Challenges

Figure 1 plots usable information ($$\log_2 N - \text{InfoNCE Loss}$$,
in bits) against storage per embedding ($$k \times 32$$ bits, on a log
scale). Moving from left to right along the x-axis means less storage,
i.e., more compression. Hollow markers show the raw embeddings
(uncompressed and uncentered), and the dashed line marks the
$$\log_2 N = 12.34$$-bit ceiling. The result matches what the DPI might
lead us to intuitively expect at first glance: keeping only the top
$$k$$ PCA directions lowers usable information. MiniLM falls from 8.85
bits (raw) to about 1 bit at $$k = 2$$, while BERT falls only from 2.79
to about 0.8 bits. One limitation is that the gap below the ceiling
mixes information that is present, albeit unused, with information that
the embeddings never contained to begin with.

<details markdown="1">
<summary>Show code</summary>

``` python
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ends = []
for name in MODELS:
    r = res[(res.model == name) & (res["compression type"] == "keep top k")]
    raw = res[(res.model == name) & (res["compression type"] == "raw")].iloc[0]
    ax.plot(r["storage (bits)"], r["usable (bits)"], "-o", color=COLORS[name], lw=1.5, ms=6, label=f"{name}, top k")
    ax.plot(raw["storage (bits)"], raw["usable (bits)"], "o", mfc="white", mec=COLORS[name], mew=1.5, ms=8,
            label=f"{name}, raw")
    ends.append((name, r["storage (bits)"].iloc[0], r["usable (bits)"].iloc[0]))   # smallest k: right end once flipped
ax.axhline(LOG2_N, color=TEXT_2, ls="--", lw=1)
ax.text(0.01, LOG2_N, f" ceiling: log₂N = {LOG2_N:.2f} bits", transform=ax.get_yaxis_transform(),
        va="bottom", color=TEXT_2)
ax.set_xscale("log", base=2)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
ax.invert_xaxis()                                      # most storage on the left; more compressed to the right
ax.set_ylim(0, LOG2_N + 1)
label_ends(ax, ends)
ax.set_xlabel("Storage per text (bits) = k × 32   (more compressed →)")
ax.set_ylabel("Usable information (bits)\nlog₂N − InfoNCE Loss")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
          handletextpad=0.4, columnspacing=1.2)
plt.show()
```

</details>

![Figure 1: Usable information (log₂N − InfoNCE Loss) when keeping only the top k PCA directions. Hollow markers: the raw embeddings.](/images/blog/not-all-information-is-usable/fig-keep-top-k.png)

**Figure 1:** Usable information (log₂N − InfoNCE Loss) when keeping only
the top k PCA directions. Hollow markers: the raw embeddings.

Why do the curves differ in shape? Picture the 5,183 abstract embeddings
as a cloud of points around their mean vector. Each PCA direction is an
axis through this cloud, and its *share of the variance* is how much of
the cloud’s spread lies along that axis (see Table 1 below). Under an
even spread, the top $$k$$ of $$d$$ directions would hold $$k/d$$ of it.
Following [Mu et al. (2018)](https://arxiv.org/abs/1702.01417), we call
a direction “dominant” if it holds far more than this, and
“non-dominant” if it holds far less. Because cosine similarity sums
contributions across all directions, dominant directions heavily
influence every similarity score, but they are not necessarily useful:
abstracts can differ a lot along a direction for reasons unrelated to
which claim they match.

<details markdown="1">
<summary>Show code</summary>

``` python
from IPython.display import Markdown

# Build the table as markdown so the numbers always match this run.
# One row per (model, k): "the top k directions hold X% of the variance; an even spread would give Y%".
lines = ["| Model | Top *k* directions | Share of variance they hold | Share under an even spread (*k*/*d*) |",
         "|---|--:|--:|--:|"]
for name, (_, _, var) in PCA.items():
    d = len(var)
    for i, k in enumerate((1, 5, 20)):
        model = f"{name} (*d* = {d})" if i == 0 else ""      # name each model once
        lines.append(f"| {model} | {k} | {var[:k].sum():.0%} | {k / d:.1%} |")
Markdown("\n".join(lines))
```

</details>

**Table 1:** Share of the abstracts’ variance held by each model’s top k PCA
directions. If the variance were spread evenly over all d directions,
the top k would hold k/d of it.

| Model | Top *k* directions | Share of variance they hold | Share under an even spread (*k*/*d*) |
|----|---:|---:|---:|
| MiniLM (*d* = 384) | 1 | 8% | 0.3% |
|  | 5 | 20% | 1.3% |
|  | 20 | 41% | 5.2% |
| BERT (*d* = 768) | 1 | 26% | 0.1% |
|  | 5 | 48% | 0.7% |
|  | 20 | 69% | 2.6% |

MiniLM is moderately uneven: its top direction holds 8% of the variance
(vs. 0.3% under an even spread), and its top 20 hold 41% (vs. 5.2%). Its
usable information still drops steadily in Figure 1, so the signal that
tells abstracts apart is spread across many directions, both dominant
and non-dominant.

BERT’s variance spread is much more uneven: its top direction alone
holds 26% of the variance (vs. 0.1%), and its top 20 hold 69%
(vs. 2.6%). These few dominant directions heavily influence every
BERT-based cosine similarity score, so removing non-dominant directions
barely changes the scores, which is why its curve in Figure 1 is nearly
flat. This raises a counterintuitive possibility: if BERT’s dominant
directions are drowning out useful signal in the non-dominant ones, then
deleting the dominant directions, rather than keeping them, should raise
usable information. Figure 2 checks this idea.

<details markdown="1">
<summary>Show code</summary>

``` python
# Evenly spaced grid of m directions for removal
M_REMOVAL = list(range(0, 201, 5))
N_BOOT = 1000                                          # resamples of the test claims
boot_rng = np.random.default_rng(SEED)

removal_rows = []
for name in MODELS:
    Q, A = EMB[name]["claims"], EMB[name]["abstracts"]
    mu, Vt, _ = PCA[name]
    Zq, Za = (Q - mu) @ Vt.T, (A - mu) @ Vt.T          # rotate once into PCA coordinates; deleting = dropping columns
    base = SURPRISE[(name, "raw", A.shape[1])]         # per-claim surprise of the raw embedding, test half
    idx = boot_rng.integers(0, len(base), (N_BOOT, len(base)))   # resampled sets of test claims (reused for every m)
    usable_raw = LOG2_N - base.mean()                  # raw usable information: the baseline for the % change
    usable_raw_boot = LOG2_N - base[idx].mean(1)       # ...recomputed on each resample
    for m in [m for m in M_REMOVAL if m < A.shape[1] - 1]:
        S = cosine_scores(unit(Zq[:, m:]), unit(Za[:, m:]))
        tau = best_tau(S[tune], gold[tune])                       # τ re-tuned for each m, on the tuning half
        diff = base - surprise_bits(S[test], gold[test], tau)     # per-claim bits gained vs. raw (same claims)
        gain_boot = diff[idx].mean(1)                             # bits gained on each resampled set of claims
        pct_boot = 100 * gain_boot / usable_raw_boot              # % change on each resampled set of claims
        lo, hi = np.percentile(pct_boot, [2.5, 97.5])
        lo_bits, hi_bits = np.percentile(gain_boot, [2.5, 97.5])
        removal_rows.append({"model": name, "m": m, "gain (bits)": diff.mean(), "lo (bits)": lo_bits, "hi (bits)": hi_bits,
                             "change (%)": 100 * diff.mean() / usable_raw, "lo (%)": lo, "hi (%)": hi})

removal_experiment = pd.DataFrame(removal_rows)
removal_experiment.to_csv(f"{CACHE}/removal_experiment.csv", index=False)
removal_experiment.round(3)
```

</details>

<details markdown="1">
<summary>Show code</summary>

``` python
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)   # one panel per model, separate y-axes
for ax, name in zip(axes, MODELS):
    f = removal_experiment[removal_experiment.model == name]
    ax.fill_between(f["m"], f["lo (%)"], f["hi (%)"], color=COLORS[name], alpha=0.18, lw=0)   # 95% interval
    ax.plot(f["m"], f["change (%)"], "-o", color=COLORS[name], lw=1.5, ms=6)   # same line and markers as Figure 1
    ax.axhline(0, color=TEXT_2, lw=1)                              # above 0: deleting helped; below: it hurt
    ax.set_title(name, loc="left", color=TEXT)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%"))
    ax.set_xlabel("Top PCA directions deleted, m\n(m = 0 is centered only; more compressed →)")
axes[0].set_xticks(range(0, removal_experiment["m"].max() + 1, 50))   # linear axis: distance ∝ storage removed
axes[0].set_xlim(-5, removal_experiment["m"].max() + 5)
axes[0].set_ylabel("Change in usable information\nvs. raw embedding (%)")
fig.tight_layout()
plt.show()
```

</details>

![Figure 2: Percent change in usable information (log₂N − InfoNCE Loss) after deleting the top m PCA directions, relative to each model’s raw embedding, on the same test claims. Shaded bands: 95% bootstrap intervals, from resampling the test claims with replacement. τ is re-tuned for each m on the tuning half of dataset; the PCA fit is held fixed.](/images/blog/not-all-information-is-usable/fig-remove-top-m.png)

**Figure 2:** Percent change in usable information (log₂N − InfoNCE Loss)
after deleting the top m PCA directions, relative to each model’s raw
embedding, on the same test claims. Shaded bands: 95% bootstrap
intervals, from resampling the test claims with replacement. τ is
re-tuned for each m on the tuning half of dataset; the PCA fit is held
fixed.

Figure 2 shows the counterintuitive result, but only for BERT. The left
panel shows MiniLM and the right panel shows BERT. Each plots the
*relative* change in usable information, i.e., the percent change from
the raw embedding’s usable information (y-axis), as we delete the top
$$m$$ PCA directions (x-axis: $$m = 0, 5, \dots, 200$$, where $$m = 0$$
is centered only). Shaded bands show 95% bootstrap intervals over the
test claims. Deleting BERT’s top 5–10 directions first lowers usable
information, relative to the raw embeddings, by up to 24.2% at
$$m = 10$$ (an absolute drop of approx. 0.68 bits). This suggests the
very top directions do carry some useful information for cosine
similarity search. However, from $$m = 20$$ to $$m = 140$$, the
compressed embedding yields more bits of usable information than the raw
embedding. The gain peaks at $$m = 35$$: a relative gain of 34.5%, or an
absolute gain of approx. 0.97 bits. MiniLM shows no such effect: every
deletion lowers its usable information, steadily, from a relative drop
of 1.4% (0.13 bits) at $$m = 0$$ to about 49% (4.3 bits) at $$m = 200$$.

The most probable explanation for this difference between BERT and
MiniLM embeddings has to do with how the models were pre-trained. The
MiniLM model was trained contrastively, whereas the BERT model was
pre-trained on masked language modeling. [Wang & Isola
(2020)](https://arxiv.org/abs/2005.10242) showed that contrastive
training optimizes *alignment* (matching pairs of embeddings point the
same way), which suggests that MiniLM’s embeddings were already
organized for cosine similarity search: matching claims and abstracts
point the same way, so even its top directions carry relevant signal. So
every deletion only removes usable information for our similarity search
task. On the other hand, BERT was never trained to make cosine
similarity a meaningful measure, so a few dominant directions (most
likely unrelated to which claim matches which abstract) dominate its
cosine similarity scores. Therefore, deleting these dominant directions
from the BERT embeddings allows more usable information to be extracted
by the similarity search.

## References

Mu, J., Bhat, S., & Viswanath, P. (2018). All-but-the-Top: Simple and
Effective Postprocessing for Word Representations. arXiv:1702.01417.
https://arxiv.org/abs/1702.01417

Wang, T., & Isola, P. (2020). Understanding Contrastive Representation
Learning through Alignment and Uniformity on the Hypersphere.
arXiv:2005.10242. https://doi.org/10.48550/arXiv.2005.10242

Xu, Y., Zhao, S., Song, J., Stewart, R., & Ermon, S. (2020). A Theory of
Usable Information Under Computational Constraints. arXiv:2002.10689.
https://arxiv.org/abs/2002.10689

Data: SciFact via BEIR, CC BY-SA 4.0, filtered to claims with exactly
one correct abstract.

Models: `all-MiniLM-L6-v2` and `bert-base-uncased` via Hugging Face.

{% endraw %}
