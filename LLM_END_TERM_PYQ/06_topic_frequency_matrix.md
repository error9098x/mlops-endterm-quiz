# Cross-Reference: Topic Frequency × Instructor Emphasis

Across **5 PYQs** (Apr24, Dec24, Apr25, Aug25, Dec25) and **revision transcript**.

## Topic frequency table (count of questions per paper)

| Topic | Apr24 | Dec24 | Apr25 | Aug25 | Dec25 | TOTAL Qs | Total Marks (est) | Transcript? |
|---|---|---|---|---|---|---|---|---|
| **Position encoding (APE/RPE/RoPE/ALiBi/NoPE)** | 2 | 2 | 4 | 7 | 8 | **23** | ~50+ | ★★★ HUGE |
| **Attention complexity & sparse/block** | 2 | 4 | 5 | 4 | 5 | **20** | ~40+ | ★★★ HUGE |
| **Tokenization (BPE/WordPiece/SentencePiece)** | 2 | 5 | 5 | 1 | 1 | **14** | ~35 | medium |
| **Decoding strategies (greedy/beam/top-k/top-p)** | 3 | 1 | 3 | 1 | 2 | **10** | ~22 | low |
| **Attention numerical computation** | 5 | 1 | 0 | 4 | 0 | **10** | ~22 | high |
| **Param counting (transformer)** | 2 | 0 | 0 | 0 | 1 | **3** | ~9 | low |
| **CLM/teacher forcing** | 0 | 1 | 1 | 1 | 4 | **7** | ~10 | medium |
| **KV caching** | 0 | 0 | 1 | 0 | 1 | **2** | ~4 | ★★★ flagged |
| **Pre-train vs fine-tune (BERT/GPT/T5)** | 1 | 3 | 1 | 1 | 2 | **8** | ~18 | low |
| **Scaling laws** | 0 | 0 | 2 | 0 | 0 | **2** | ~4 | low |
| **C4/data filtering** | 0 | 1 | 1 | 0 | 0 | **2** | ~4 | low |
| **Norm (BatchNorm/LayerNorm)** | 0 | 0 | 0 | 0 | 1 | **1** | ~2 | low |

## Visual question recurrence

- **Apr 25 Q25-27**: Block attention permutation grids
- **Aug 25 Q3**: Causal mask matrix variants
- **Aug 25 Q4**: Match attention pattern grids → variant names (Strided/Sparse/Random/Local+Global)
- **Aug 25 Q12-13**: Block attention mask image, identify π

→ **EXPECT 1-3 visual mask/grid questions on the actual exam.** Practice reading patterns!

## What instructor flagged but PYQs DON'T cover much yet

| Instructor flag | PYQ coverage | Risk level |
|---|---|---|
| **KV cache numerical computation** | Only Dec 25 Q22 + Apr 25 Q5 | ★★★ HIGH RISK — barely tested but instructor stressed it |
| **Locality-sensitive hashing** | Never tested | ★★ MEDIUM RISK |
| **Low-rank approximation** | Aug 25 Q6 (concept only) | ★★ MEDIUM |
| **Adapter layers** | Never tested | ★ LOW (instructor said "not for exam") |
| **Multi-query / Grouped-query attention** | Never tested directly! | ★★★ HIGH RISK |
| **PagedAttention** | Never tested | ★★ MEDIUM |
| **Flash attention** | Never tested as numerical | ★★ MEDIUM |
| **Memory calculation per batch** | Never tested with full batch dim | ★★ MEDIUM |

## What PYQs cover but transcript de-emphasizes

| Topic | Why low priority |
|---|---|
| BPE/WordPiece tokenization mechanics | Heavy in old PYQs but transcript says weeks 8/9/10 (coding) — may still appear |
| Scaling laws | Only Apr 25 — not in transcript |
| C4 dataset rules | Old PYQs only |
| Param counting (transformer) | Apr 24 only — likely older syllabus |

## TIER LIST — what to drill TONIGHT

### TIER S (almost certainly tested, high marks)
1. **Positional encoding comparison** (APE/RPE/RoPE/ALiBi/NoPE) — properties, formulas, when to use
2. **Attention complexity** for variants: full T²d, strided c·T·d, block T²d/n, flash
3. **KV cache formula**: `2 × L × H × d_head × precision`
4. **Numerical PE computation** (RoPE rotation, ALiBi penalty, Shaw clipping)
5. **Block attention** — permutations, mask matrix, sparsity %, identify π from grid

### TIER A (very likely)
6. **Decoding strategies** — which give different output (Top-K, Top-P, sampling) vs deterministic (greedy, beam=1)
7. **Top-P cumulative computation** — given dist, find min P or count tokens
8. **Attention numerical** — given Q,K,V matrices, compute attention scores
9. **GQA / MQA / MHA** — distinguish, when used (NEW — instructor stressed)
10. **Causal mask matrix recognition** (visual)

### TIER B (likely)
11. **WordPiece scoring** — given corpus, compute initial vocab, first merge, tokenize
12. **CLM / teacher forcing** — train vs inference distinction, exposure bias
13. **BERT applications** — [CLS] for classification, NER for entity extraction
14. **Sparse pattern recognition** (visual) — match to variant name

### TIER C (worth knowing)
15. **Param counting** — encoder layer params formula
16. **C4 filtering rules**
17. **Scaling laws formula** (Chinchilla)
18. **GPT-3 facts** (decoder-only, APE, composite data)

### TIER D (skip if low time)
19. Transformer-XL exact 4-term formula
20. Adapter layer details
21. LSH details
