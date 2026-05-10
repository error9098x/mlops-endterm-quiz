# Revision Transcript Extraction (Course Team, May 8 2026)

Two instructors covered **Week 11 + Week 12** explicitly as end-term focus. Weeks 8/9/10 = coding (not in revision).

## WEEK 11 — Attention Complexity & Inference Optimization

### 1. Vanilla full attention complexity
- Q, K, V are each T × D
- Z = Q·Kᵀ → **compute O(T²·D)**, **memory O(T²)**
- Softmax(Z) → another T² ops → A is T×T
- A·V → final output

**Memory for single sample (MHA):** 3 × T × D × NH = 3 × T × D_model
**For batch B:** B × 3 × T × D_model
**For Z matrix:** B × NH × T²

> **Instructor: "for the exam point of view it is very important to understand these complexities for various type of attention mechanisms... and space complexity as well."**

### 2. Sub-quadratic attention variants — all reduce T²·D → T·c·D

| Variant | Idea | Compute complexity |
|---|---|---|
| Strided local | Attend to ±c neighbors (window c) | T·c·D |
| Random local | Random c tokens per row | T·c·D |
| Block/sparse | Divide into n blocks, mask permutations | T²·D / n |
| Flash attention | Tiling + recompute + kernel fusion | T·c·D, less I/O |
| LSH (locality-sensitive hashing) | Group similar tokens (mentioned, must-read) | — |
| Low-rank approximation | (mentioned, must-read) | — |

### 3. Block attention specifics
- Q, K each split into n blocks; result Z has n² blocks
- Mask M_ij based on permutation π → only attend to selected pairs
- Identity permutation = each token attends self (most important)
- Compute: T²·D / n (lower n more block, sparser, faster, but more info loss)

### 4. Flash attention 3 steps
1. **Tiling**: split Q,K,V into blocks that fit in SRAM
2. **Recomputation**: don't store T×T intermediate, use statistical params (L, M) so blockwise softmax sums to 1 across concatenation; recompute when needed for backprop
3. **Kernel fusion**: read once, do mul + softmax + mask + dropout in SRAM, write once

→ Reduces HBM↔SRAM I/O. Stores only final output + softmax stats (L, M).

### 5. KV caching during inference
- Problem: re-computing K, V for all past tokens at each step
- Solution: cache K, V; only compute new K_t, V_t per step

**Formula (instructor flagged as critical):**
```
KV_cache_per_token (bytes) = 2 × num_layers × num_heads × head_dim × precision_bytes
```
- The leading **2** = one each for K and V
- GPT-3 example: 2 × 96 × 96 × 128 × 4 = **9.4 MB / token**
- 2K context → ~19 GB just for cache → GPU memory bottleneck

### 6. Solutions to KV cache bottleneck

**Architecture-level:**
- **Multi-Query Attention (MQA):** one K, one V shared by ALL Q heads. Maximum memory savings, ~5% retraining needed, big perf drop.
- **Grouped-Query Attention (GQA):** queries grouped (e.g. Q1–Q5 share one K,V; Q6–Q10 share another). Sweet spot — perf ≈ MHA, memory savings significant.

**Memory-level:**
- **PagedAttention:** dynamic block allocation in GPU memory (vs fixed contiguous reservation). Frees unused blocks for other tasks. Like OS virtual memory paging.

### 7. Adapter layers (instructor said "must know concept")
- Freeze pretrained model parameters
- Add small adapter layer (e.g., 1024 → 10 projection) on top
- Train ONLY adapter params on domain data
- Only ~10MB extra model size, much faster training
- Used for domain adaptation (medical, etc.)

> Instructor: "not about exam directly, but important to know since you're finishing LLM course."

---

## WEEK 12 — Positional Encoding

### 1. Why PE is needed
Transformers process in parallel → lose word order (unlike RNN/LSTM)

### 2. Taxonomy

|  | Fixed | Learnable |
|---|---|---|
| **Absolute** | Sinusoidal (original transformer) | BERT, GPT, BART, OPT |
| **Relative** | Shaw (sinusoidal R_{j-i}) | T5 bias, Transformer-XL, ALiBi |

### 3. Absolute PE — Sinusoidal (Vaswani)
- Add position vector p_i to token embedding x_i: **h_i = x_i + p_i**
- p_i computed using sin/cos of varying frequencies (even/odd dims)
- Fixed (not learnable)
- Sin/cos chosen because: linear relations preserve structure (p_{i+k} is linear function of p_i); stable values (vs raw 1,2,3,...)

### 4. Limitations of absolute PE (KEY for exam)
- **GPT-2 grammatical acceptance test**: shift sentence by 100/500 positions, perplexity degrades → learned embeddings DON'T capture relative structure
- **Length extrapolation fails**: trained on 512 tokens, can't generate 1024 because no learned vector for position 513–1024
- **Math generalization fails**: 4-digit addition → 12-digit addition impossible (no carry-forward generalization)

### 5. Relative PE
- Distance-based: pairwise relationships (i to j = j-i)
- Need 2T-1 embeddings (vs T for AP)
- Decompose pre-attention E_ij = (Q_i)(K_j)ᵀ into 4 terms:
  - word-word (only term with real info)
  - word-pos
  - pos-word
  - pos-pos (only constant — also has info)
- Middle two terms uniformly distributed → drop them
- **Inject position info at ATTENTION layer** (not input layer)

### 6. Variants of relative PE
- **Shaw**: add fixed sinusoidal R_{j-i} to E_ij; clip distance at K (e.g., K=16) so model generalizes to lengths > T
- **Transformer-XL**: replace p_i·W_q by learnable u, v vectors; R_{j-i} sinusoidal; learnable scalars
- **T5 bias**: just add a learnable scalar (shared across layers); clipped at 128. Simplest; no learnable vectors.

### 7. RoPE (Rotary Position Embedding)
- Goal: inner product (q·kᵀ) should depend only on (x_i, x_j, j-i) — relative distance "baked in" to angle
- Treat 2D pairs of embedding as complex numbers
- Multiply by rotation: **e^(im·θ) = cos(mθ) + i·sin(mθ)**
- Magnitude preserved; angle = relative distance (m-n)θ
- For d-dim: split into d/2 pairs of 2D rotations
- Injected at every layer; NOT applied to V vector
- Hermitian transpose used because complex numbers
- Used in: RoFormer, LLaMA, PaLM

### 8. ALiBi (winner for length generalization)
- Add **negative linear penalty** to attention score based on |i-j|: bias = -m × |i-j|
- m is per-head fixed slope (NOT learnable)
- Far tokens get more negative score → effectively local attention
- **No learnable parameters** at all
- Best length extrapolation: flat perplexity even at 16K tokens

### 9. NoPE
- Just causal mask, no PE at all
- Surprisingly: highest MRR in some benchmarks
- Causal mask itself implicitly encodes order

### 10. Comparison summary (likely exam table)

| Method | Type | Learnable? | Layer | Operation | Length gen? |
|---|---|---|---|---|---|
| Sinusoidal | Abs | No | Input | Add | Bad |
| Learned (BERT) | Abs | Yes | Input | Add | Worst |
| Shaw | Rel | No | Every layer | Add | Better |
| T5 bias | Rel | Yes (scalar) | Every layer | Add | Better |
| Transformer-XL | Rel | Yes (vector) | Every layer | Add | Good |
| RoPE | Rel | No | Every layer | Multiply (rotate) | Decent |
| ALiBi | Rel | No | Every layer | Add (negative) | Best |
| NoPE | — | — | — | — | Surprisingly good |

---

## EXPLICIT INSTRUCTOR HINTS

1. **"For the exam point of view it is very important to understand these complexities for various type of attention mechanisms"** — memorize T²D vs T·c·D for every variant.
2. **KV cache formula with all parameters** — be ready to compute given num_layers, num_heads, head_dim, precision.
3. **"Size for certain batch can be asked"** — practice memory calculations with batch dimensions.
4. **"Small examples can be asked — given small example calculate certain values that we calculate in certain encoding technique"** — numerical PE problems on sinusoidal/RoPE/ALiBi/T5 likely.
5. Locality-sensitive hashing + low-rank approximation — read briefly.
6. Adapter layer — conceptual only.
