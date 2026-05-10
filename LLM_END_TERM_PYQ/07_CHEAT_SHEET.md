# 🎯 LLM END-TERM CHEAT SHEET — Master Reference

> **Exam: May 10 2026, 7 AM departure. This is your one-page-per-topic study guide.**

---

## §1 ATTENTION COMPLEXITY (TIER S)

### Vanilla full attention
- Q, K, V each = T × D
- Compute Z = QKᵀ: **O(T²·D)**
- Memory for Z: **O(T²)**
- Softmax(Z): O(T²) more
- A·V: O(T²·D)
- **Per sample memory** (MHA, n_h heads): 3 × T × D × n_h = 3 × T × D_model
- **For batch B**: B × 3 × T × D_model
- **For Z matrix (batch)**: B × n_h × T²

### Sub-quadratic variants — ALL go from T²·D → c·T·D (or T²·D/n)

| Variant | Complexity | Memory |
|---|---|---|
| Strided local (window c) | **O(c·T·D)** | O(c·T) |
| Random local | O(c·T·D) | O(c·T) |
| Block sparse (n blocks) | **O(T²·D/n)** | O(T²/n) |
| Flash attention | O(T²·D) compute, **but tiny I/O** | O(T) for output + L,M stats |
| LSH | O(T·log T·D) | similar |

### Block sparse — concrete formulas
- T length, n blocks → each block (T/n)×(T/n)
- Active entries (per row block, identity perm): **(T/n)²**
- **Total non-zero (n blocks): T²/n**
- **Sparsity %: 1 − 1/n** (e.g., n=4 → 75%, n=5 → 80%, n=8 → 87.5%)
- **Permutations possible for n blocks: n!**
- **Proper permutation grid**: each row + col has exactly ONE filled block

### Strided attention QKᵀ entry counting
- Each row attends to its window of size based on c
- Apr 25 Q15: T=32, c=5 → **164 entries**
- Dec 24 Q25: T=16, c=5 → **74 entries**
- Formula varies; for "stride c" interpretation that worked: count valid (i,j) with |j-i| ≤ c

### Flash attention — 3 key steps
1. **Tiling**: split Q,K,V into blocks fitting SRAM
2. **Recomputation**: don't store T×T intermediate; use stats L, M
3. **Kernel fusion**: read once, do mul+softmax+mask+dropout, write once
→ Reduces HBM↔SRAM I/O. Stores only output + (L, M) stats.

---

## §2 INFERENCE OPTIMIZATION — KV CACHE (TIER S)

### KV CACHE FORMULA (MEMORIZE!)
```
KV_cache_per_token (bytes) = 2 × L × H × d_head × precision_bytes
```
- `2` = one each for K and V
- `L` = num layers
- `H` = num heads
- `d_head` = per-head dimension
- `precision_bytes` = 4 (FP32), 2 (FP16/BF16), 1 (INT8)

**Worked:**
- GPT-3 (L=96, H=96, d_head=128, FP32): 2×96×96×128×4 = **9.4 MB/token**
- Dec 25 Q22 (L=32, H=16, d_head=128, FP16): 2×32×16×128×2 = **262144 bytes**

**For total cache: × num_tokens × batch_size**

### KV cache solutions
| Solution | What | Trade-off |
|---|---|---|
| **MHA (vanilla)** | Each Q has own K, V | Max memory |
| **MQA (Multi-Query)** | All Q share ONE K, V | Min memory, big perf drop, ~5% retraining |
| **GQA (Grouped-Query)** | Q groups share K, V (e.g., Q1-5 share, Q6-10 share) | Sweet spot, near-MHA perf |
| **PagedAttention** | Dynamic block alloc (vs fixed) | Memory-level only, can stack with above |
| **Window/Local attention** | Bounded context | Forgets distant tokens |

⚠️ **KV caching NOT useful for BERT** (encoder-only, no autoregressive inference)

---

## §3 POSITIONAL ENCODING (TIER S — MOST QUESTIONS)

### Decision tree
```
Need PE?
├─ ABSOLUTE (encodes position itself)
│   ├─ FIXED → Sinusoidal (Vaswani) — sin/cos different freqs
│   └─ LEARNABLE → BERT, GPT, BART, OPT
│       ⚠️ FAILS for length > train length (no learned vector)
│
└─ RELATIVE (encodes distance j−i)
    ├─ FIXED
    │   ├─ Shaw — adds R_{j-i} (sinusoidal) at attention
    │   └─ ALiBi — −α|i−j| linear penalty (NO learnable!)
    │       BEST for length extrapolation (flat perplexity to 16K)
    └─ LEARNABLE
        ├─ T5 bias — single learnable scalar, clipped at 128
        ├─ Transformer-XL — learnable u, v vectors + sinusoidal R_{j-i}
        └─ RoPE — rotation by m·θ; angle = relative dist (used in LLaMA, PaLM)
            (technically not "learnable params" but injects per-layer)
```

### Key formulas

**Sinusoidal** (fixed, additive at input layer):
- p_i added to token embedding x_i: h_i = x_i + p_i

**Shaw RPE** (at attention):
```
e_ij = x_i W_Q (x_j W_K + R_{j-i})ᵀ
```
- R is fixed sinusoidal matrix
- Clipping at K: distances > K mapped to K (allows length generalization)

**Transformer-XL** (4-term decomposition):
```
e_ij = x_i W_Q W_Kᵀ x_jᵀ      ← word-word (real info)
     + x_i W_Q R_{j-i}ᵀ        ← word-pos (relative)
     + u W_Kᵀ x_jᵀ             ← u learnable
     + v W_Kᵀ R_{j-i}ᵀ         ← v learnable
```

**T5 bias**: just adds learnable scalar α_{j-i} to attention score; clipped at 128

**RoPE** (rotation):
- Embedding split into d/2 pairs of 2D
- Each pair (x_1, x_2) rotated by angle m·θ:
  - x_1' = x_1 cos(mθ) − x_2 sin(mθ)
  - x_2' = x_1 sin(mθ) + x_2 cos(mθ)
- For 90° rotation: [4, 0] → **[0, 4]** ✓ (Dec 25 Q9)
- Inner product depends only on (x_i, x_j, j−i)
- **No new params for longer sequences** (length-flexible!)

**ALiBi** (linear penalty, no learnable):
```
e_ij = x_i W_Q W_Kᵀ x_jᵀ + m_h · (j − i)
```
- For head h: **m_h = 1/2^h** (h = 0, 1, ..., H-1)
- Aug 25 Q21: H=4, h=2 → m = 1/4
- Pure scoreᵢⱼ formulation: **scoreᵢⱼ = QᵢKⱼᵀ − α|i−j|** (Dec 25 Q14)

### Vector counts
- **APE needs: T vectors** (one per position)
- **RPE needs: 2T−1 vectors** (distances from −(T−1) to +(T−1))
- **Pairs at distance d in length-T seq: T − d**

### Length extrapolation ranking (best → worst)
1. **ALiBi** — flat perplexity to 16K
2. **NoPE** — surprisingly good (causal mask implicit)
3. **T5 bias** — decent
4. **RoPE** — degrades but slowly
5. **Sinusoidal (fixed APE)** — fails fast
6. **Learnable APE** — crashes immediately past train length

### Naive RPE numerical (Aug 25 Q19)
```
h_i = x_i + Σ_{j=0}^{T-1} p_{j-i}
```

---

## §4 DECODING STRATEGIES (TIER A)

| Strategy | Deterministic? | Diversity |
|---|---|---|
| Greedy | YES | None |
| Beam search (width=1) | YES | None |
| Beam search (width>1) | YES | Small |
| Top-K (K≥2) | NO | Yes |
| Top-P (any P<1) | NO | Yes |
| Top-P/K with temperature | NO | Tunable |

### Top-P (nucleus) — given dist, find min P or count tokens
**Procedure:**
1. Sort probs descending
2. Cumulative sum
3. **Min P** = cumulative sum needed to include target token
4. **Count of tokens** = smallest k such that cumsum[k] ≥ P

**Aug 25 Q8**: dist [0.06,0.20,0.14,0.06,0.09,0.08,0.05,0.15,0.06,0.11], P=0.7
- Sorted: 0.20, 0.15, 0.14, 0.11, 0.09, 0.08, ...
- Cumulative: 0.20, 0.35, 0.49, 0.60, 0.69, **0.77** ✓ → **6 tokens**

**Apr 25 Q17**: For "hilly" (0.08), need P ≥ 0.6+0.15+0.08 = **0.83**

### Temperature scaling
- T=1: original distribution
- T<1: sharper (more deterministic, but still stochastic if Top-P/K)
- T>1: flatter (more random)
- Top-K with temp: temp doesn't change which tokens are eligible (just probs within them)
  - Dec 25 Q2: Top-K=2 → eligible tokens = top 2 logits regardless of T

### "Different output each run" — pick stochastic ones:
- Top-K (K≥2) ✓
- Top-P (P<1) ✓
- Greedy / Beam=1 / Beam>1 → deterministic ✗

---

## §5 TOKENIZATION (TIER A)

### BPE / WordPiece basics
- **Initial vocabulary** = all unique characters + special tokens (e.g., </w>)
- **WordPiece score**: log P(merged)/(P(left) × P(right))
- **BPE score**: just frequency count of pair

### Steps to compute first merge
1. Append </w> to each word
2. Initial vocab = unique chars + </w>
3. Count all adjacent pairs across all words (weighted by word frequency)
4. **Highest score → first merge** (ties broken by occurrence order in vocab)
5. After merge, retokenize — now the merged pair is a new token

### Common patterns from PYQs
- **Tokenize "10000000" with vocab containing "10"**: merges greedy → "10", "0", "0", "0", "0", "0" pattern
- **After 1 merge "no"** in "nose</w>": "no, s, e, </w>"
- **After 2 merges with "la", "er"** in "later</w>": "la, t, er, </w>"

### SentencePiece / Viterbi
- Score = sum of log-probs over chosen segmentation
- **Pick segmentation with HIGHEST sum** (least negative)
- Aug 25 Q2: "sunshine" → [su, nshine] (-0.7) > [sun, shine] (-1.2) > [sunshine] (-1.6)

---

## §6 ATTENTION NUMERICAL COMPUTATION (TIER A)

### Step-by-step for compute attention given E, W_Q, W_K, W_V, W_O
1. Get token embeddings: h_i = E[token_idx_i]  (+ position if APE)
2. Q = H × W_Q, K = H × W_K, V = H × W_V (where H is matrix of h's)
3. Z = Q × Kᵀ (and / √d_k if scaled)
4. A = softmax(Z) row-wise
5. Output = A × V × W_O (if W_O exists)
6. For one word's representation: take its row from output

### Common question patterns
- "Sum of elements in representation of word X" → compute output row, sum entries
- "Attention score word X → word Y" → A[i, j] entry
- "Attention is highest for which key" → argmax in A row

### Apr 24 Q22 / Aug 25 Q11 patterns
- Permute input order → row indices change → compute against new attention matrix

---

## §7 CLM / TEACHER FORCING / TRAINING (TIER B)

### CLM (Causal Language Modeling)
- Loss: L(θ) = Σ_t log P(x_{t+1} | x_1, ..., x_t; θ)
- Decoder-only models (GPT)
- **Constraint enforced by**: **masked self-attention layer** (triangular mask)

### Teacher forcing
- **At training**: use ground-truth x_1..x_t to predict x_{t+1} (NOT model's own predictions)
- **At inference**: NOT used (ground truth unknown)
- **Exposure bias**: train/inference mismatch — model unfamiliar with its own errors

### Pre-train vs fine-tune
| | Pre-train | Fine-tune |
|---|---|---|
| Initialization | Random | Pre-trained weights |
| Data | Unlabeled massive corpus | Small labeled dataset |
| Objective | CLM (GPT) / MLM (BERT) | Task-specific (e.g., classification) |
| GPT-3 | 175B params, decoder-only, APE, composite dataset | — |
| T5 | text-to-text → no extra head needed; just map labels |

### BERT applications
- **Classification (4-class)**: feed [CLS] token embedding into linear layer
- **NER (entity extraction)**: token-level prediction (e.g., disease names)
- **Span extraction**: predict start/end token positions

### Adapter layers
- Freeze pretrained, add small layer (e.g., 1024→10), train only adapter
- ~10MB extra, fast train, good for domain adaptation

---

## §8 ARCHITECTURE & PARAMS (TIER B-C)

### Transformer encoder layer params (per layer)
- W_Q, W_K, W_V, W_O: 4 × (d_model × d_model) = 4 d_model²
- FFN: 2 × (d_model × d_ff) = 2 d_model · d_ff (+ biases)
- LayerNorm: 2 × 2d_model

### Encoder stack distinct W matrices
- Per layer: 3 (W_Q, W_K, W_V) × n_heads
- Total: **3 × n_heads × n_layers** (e.g., 3×8×6 = 144)

### Sinusoidal APE
- **NO additional params** when increasing T (formula-based)
- Apr 24 Q15: T 256→512 → **0 additional params**

### BatchNorm vs LayerNorm
- Both add **2H trainable params** (γ scale + β shift)
- BN normalizes across batch; LN across features
- Dec 25 Q3: H=512 → both add 1024

### BART encoder doubling sequence L→2L
- **Self-attention FLOPs ×4** (T² scaling)
- **FFN FLOPs ×2** (T linear scaling)

---

## §9 DATA / SCALING (TIER C)

### C4 dataset filters (drop these)
- Foreign languages (German, Spanish)
- Code (Python, Java, etc.)
- Lorem ipsum / placeholder
- JS boilerplate ("Please enable JavaScript")
- Duplicates
- Misspellings (e.g., "indipendent")

### Scaling laws (Chinchilla form)
```
L(N, D) = [(N_c/N)^(α_N/α_D) + D_c/D]^α_D
```
- N = model params, D = dataset tokens
- Optimal: scale model + data **proportionally** (not just one)

### GPT-3 facts
- 175B params
- **Decoder-only** (NOT enc-dec)
- **APE positional encoding**
- **Composite dataset** (Common Crawl + Wikipedia + books)

---

## §10 VISUAL QUESTIONS — PATTERN RECOGNITION

### Causal mask (Aug 25 Q3)
```
[ 0   −∞  −∞  −∞ ]
[ 0    0  −∞  −∞ ]
[ 0    0   0  −∞ ]
[ 0    0   0   0 ]
```
Lower-triangular zeros, upper-triangular −∞.

### Attention pattern grids (Aug 25 Q4)
- **Strided Local**: diagonal band only, fixed window
- **Random Local**: scattered random positions per row
- **Sparse Block**: large square blocks
- **Local + Global**: diagonal band + a few full rows (sentinel tokens attend to everyone)

### Block attention permutation (Apr 25 Q26, Aug 25 Q13)
- **Proper permutation** = each row + col has exactly ONE block
- To identify π: for each row block r, find which col block has filled square → π(r) = that col block
- E.g., mask shows row 0 → col 0, row 1 → col 3, row 2 → col 4, row 3 → col 2, row 4 → col 1 → π = (0, 3, 4, 2, 1)

---

## §11 INSTRUCTOR HINTS (FROM TRANSCRIPT)

> Direct quotes / paraphrases of what to expect:

1. **"Very important to understand complexities for various attention mechanisms"** — drill all variants
2. **"KV cache size for batch can be asked"** — memorize formula AND batch scaling
3. **"Small examples — calculate values for positional encodings"** — RoPE rotation, ALiBi penalty, T5 scalar
4. **"Locality-sensitive hashing — go through it"** — concept only, don't memorize formulas
5. **"Low-rank approximation — 30 min read"** — concept only
6. **"Adapter layer — important to know"** — concept only, NOT exam direct
7. **"Multi-query, grouped-query attention"** — instructor stressed twice; HIGH likelihood to appear

---

## §12 TONIGHT'S STUDY ORDER (suggested)

Given exam is tomorrow 7 AM:

### Hour 1 — TIER S anchors
- Read §1, §2, §3 of this sheet
- Drill 5 numerical: KV cache, block sparsity %, RoPE rotation, ALiBi penalty, naive RPE sum

### Hour 2 — TIER A
- Read §4, §5, §6
- Practice: Top-P count, Top-P min, attention score from given matrices

### Hour 3 — TIER B + visual
- Read §7, §8, §10
- Look at Apr 25 Q25, Aug 25 Q4, Aug 25 Q12 visuals — train pattern recognition

### Hour 4 — Drill old PYQs
- Run Dec 25 paper as mock (you have answer key) → score yourself
- Re-do any Aug 25 numerical you got wrong

### Hour 5 — Light review
- Re-read formulas list
- Sleep 6+ hours minimum

---

## TOP 10 FORMULAS — MEMORIZE COLD

```
1. Vanilla attention compute:    O(T²·d)
2. Vanilla attention memory:     O(T²)
3. Block attention compute:      O(T²·d / n)
4. Block attention sparsity:     1 − 1/n
5. KV cache/token (bytes):       2 × L × H × d_head × precision
6. APE vectors needed:           T
7. RPE vectors needed:           2T − 1
8. Pairs at distance d:          T − d
9. ALiBi attention:              QᵢKⱼᵀ − α|i−j|, m_h = 1/2^h
10. Naive RPE:                   h_i = x_i + Σⱼ p_{j−i}
```

## TOP 10 ONE-LINERS

```
1. RoPE → 2D rotation, depends on j−i, no new params for longer seq
2. ALiBi → no learnable, best length extrapolation
3. NoPE → causal mask alone implicitly encodes order
4. KV cache useless for BERT (encoder-only)
5. APE crashes when input > train length
6. Top-K=2 means top 2 logits eligible; temperature doesn't change which
7. CLM enforced by masked self-attention layer
8. Teacher forcing not used at inference → exposure bias
9. C4 = English only, deduplicated, no code/boilerplate
10. Adapter layer = freeze base + train tiny new layer
```
