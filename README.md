# Retrospective Value Cache Editing in Autoregressive Language Models

**Sparse Causal Interventions and the Functional Dissociation of Salience and Relational Binding**

**Author:** unco3 (*Independent Researcher, Japan*)  
**Language:** English | [日本語 (README.ja.md)](README.ja.md)  
**Paper:** [Preprint PDF (12 pages)](paper/manuscript.pdf) | **License:** [MIT](LICENSE) | **Cite:** [CITATION.cff](CITATION.cff)

---

## TL;DR

Can an autoregressive LLM retroactively update its **past Key-Value (KV) cache** using its own self-generated intermediate memo—with **frozen weights**, **no additional training**, and **0 KiB of extra KV cache at answer time**?

- **4.0 KiB edits → `+7.72 pt` accuracy**: On `Qwen2.5-7B-Instruct` (200 unseen worlds, 3,200 evaluations/arm), editing just **2 of 112 KV heads** (`L16 H0`, `L17 H3`) at the **last 2 tokens** of each record (**4,096 B = 4.0 KiB**) recovers **88.2%** of full passage replay (`+8.75 pt` at `+2,510.5 KiB` extra KV) with **zero degradation** on unrelated facts.
- **Single-head functional double dissociation**: Inside the single 128-dimensional head `L16 H0`, orthogonal update directions ($D_\parallel$ vs. $D_\perp$) selectively govern **candidate salience** versus **queryable relational binding** ($t=+6.38, p < 10^{-4}$). This dissociation replicates in `Llama-3.1-8B-Instruct` (English).
- **Natural-prose confirmation (200 worlds, fixed 2 heads)**: Fixing `L16 H0 + L17 H3` without re-search across 4 natural-prose genres passes all 4 Holm–Bonferroni primary tests (`+1.81 pt` full prose, `+0.97 pt` on 6.0 KiB sentence-final tokens), outperforming verbatim memo retention (`M_on`) by **`+5.88 pt`**.

![Overview of Retrospective Value Cache Editing](paper/figures/fig1_overview.png)
*Figure 1: Pipeline overview. A self-generated memo $M$ is replayed over passage $P$ to extract $\Delta V$ (7.5 ms extract, excluding memo generation), written sparsely into $P$'s Value cache (`L16 H0 + L17 H3`, clause-final `last2`, 4.0 KiB), and discarded before answering (0 KiB extra retained KV).*

---

## Key Results

### 1. Extreme Localization: 2 of 112 KV Heads & 4.0 KiB (`seed=202615`, 200 Fresh Worlds)

| Condition (`M_off`, N=3,200) | Edited Heads / Positions | Edited Size | Answer-Time Extra KV | Acc | $\Delta$Acc [95% CI] | $p_{\text{50k}}$ | Unrelated `p2` |
|---|---|---:|---:|---:|---:|---:|---:|
| `BASE` | None | 0 B | 0 KiB | 41.16% | — | — | 96.0% |
| `L16..19` Full | 16 heads / `item_tail` | ~112.8 KiB | 0 KiB | 46.94% | +5.78 pt [+4.0, +7.5] | 0.00002 | 95.0% |
| **Minus 2 Heads (Knockout)** | **14 heads (excl. `L16 H0, L17 H3`)** | **~98.7 KiB** | **0 KiB** | **41.19%** | **+0.03 pt [-0.8, +0.9]** | **1.00000** | 94.2% |
| `L16 H0` Random (Control) | 1 head (matched L2) | 7.0 KiB | 0 KiB | 41.59% | +0.44 pt [-0.8, +1.6] | 0.50035 | 96.2% |
| **`L16 H0` Alone** | **1 head (`0.89%` of KV heads)** | **7.0 KiB** | **0 KiB** | **46.66%** | **+5.50 pt [+3.9, +7.1]** | **0.00002** | **96.0%** |
| **2 Heads (`β=2.0`)** | **2 heads / `item_tail`** | **14.1 KiB** | **0 KiB** | **49.56%** | **+8.41 pt [+6.4, +10.4]** | **0.00002** | **96.2%** |
| **2 Heads × `last2` (`β=2.0`)** | **2 heads / last 2 tok (8 tok)** | **4.0 KiB** | **0 KiB** | **48.88%** | **+7.72 pt [+5.8, +9.6]** | **0.00002** | **97.2%** |
| `Plain_Replay_noM` (Baseline) | Full passage appended | 0 B | +2,510.5 KiB | 49.91% | +8.75 pt [+6.3, +11.3] | 0.00002 | 100.0% |
| `M_on` (Memo Retained) | Self-memo appended | 0 B | +954.8 KiB | 57.47% | +16.31 pt [+13.8, +18.9] | 0.00002 | 97.8% |

![KV-Head Scan, Sufficiency, Knockout, and Position Localization](paper/figures/fig2_localization.png)
*Figure 2: (a) Individual KV-head scan across Qwen2.5-7B `L16..19` vs. Llama-3.1-8B `L12..15` max (`L13 H3`, NS after Bonferroni). (b) Independent 200-world sufficiency, knockout, random-direction control, and sparse position localization.*

---

### 2. Intra-Head Functional Double Dissociation Inside `L16 H0` (128 dims)

Decomposing $\Delta V$ via an uncentered development-set SVD basis ($r=16$, fit strictly on 8 frozen dev worlds) separates orthogonal directions with distinct functional selectivities **inside the single 128-dimensional head `L16 H0`**:

- **$D_\parallel$ (`par_1.36`)**: Selective for **candidate salience** (`dist→gold`: `+138`, `SAL`: `+1.468`, `EIM_off REL`: `+0.008` NS).
- **$D_\perp$ (`svd16_b2`)**: Selective for **queryable relational binding** (`foil→gold`: `+44`, `EIM_off REL`: `+0.046`, $p < 10^{-4}$, `SAL`: `-0.569`).
- **Intra-head $2\times 2$ double dissociation**: $t = +6.38, p < 10^{-4}$ (replicated across models in `Llama-3.1-8B` English, $p = 0.0256$–$0.0291$).

![Intra-Head Double Dissociation and Accuracy-Memory Trade-off](paper/figures/fig3_dissociation_pareto.png)
*Figure 3: (a1–a3) Native-unit functional double dissociation inside `L16 H0` ($N=200$ worlds). (b) Accuracy–Memory trade-off showing answer-time extra retained KV cache (log scale).*

---

### 3. Natural Prose Confirmation (200 Worlds) & Multi-Step Iterative Revision

Fixing `L16 H0 + L17 H3` with **zero head re-search** and **non-oracle sentence-final positions** (`。` + preceding token = 6.0 KiB) on 200 fresh natural-prose worlds (`seed=202640`):

| Condition (Natural Prose 200w, `BASE=84.06%`) | Edited Size | Extra KV | Acc | $\Delta$Acc [95% CI] | $p_{\text{200k}}$ | Holm $p$ |
|---|---:|---:|---:|---:|---:|---:|
| `M_on` (Verbatim Memo Retained) | 0 B | +2,060.2 KiB | 80.00% | **-4.06 pt** [-5.34, -2.81] | 0.000005 | — |
| `VEdit_2h_all_2.00` (Full Prose) | 86.1 KiB | **0 KiB** | **85.88%** | **+1.81 pt** [+0.69, +2.97] | 0.002610 | **0.00783** |
| `VEdit_2h_sent_last2_2.00` (Non-Oracle Last2) | **6.0 KiB** | **0 KiB** | **85.03%** | **+0.97 pt** [+0.22, +1.75] | 0.016515 | **0.03303** |
| `Plain_Replay_noM` (Full Re-read) | 0 B | +9,644.3 KiB | 91.38% | +7.31 pt [+5.53, +9.12] | 0.000005 | — |

A same-length neutral text control confirms that `M_on`'s drop is **content interference** (`-4.30 pt`, $p_{\text{holm}}=0.0157$), whereas retrospective V-editing turns the exact same self-memo into a net gain (`+5.88 pt` over `M_on`, $p_{\text{holm}}=0.00002$).

![Natural Prose 200-World Confirmation, 3-Step Revision, and Closed-Loop Mixed Revision](paper/figures/fig4_prose_iterative.png)
*Figure 4: (a) Natural-prose 200-world confirmation across 4 genres. (b) 3-step iterative revision & wrong-entity memo contamination. (c) Closed-loop mixed revision breakdown showing the candidate failure mode on `Partial` negation reassignment.*

---

## Honest Limitations & Negative Results

- **Model-family dependence**: `Llama-3.1-8B-Instruct` replicates the functional double dissociation and clause-final hub, but scanning all 32 heads in `L12..15` found **0/32** Bonferroni-significant single-head accuracy hubs.
- **Partial negation reassignment**: In closed-loop mixed revision (`Flip` / `Partial` / `NoChange`), negation-based reassignment (`not t1 but d0`) degraded both `Context_Replace` (`-3.87 pt`) and V-editing (`-2.98 pt`), leaving overall mixed-task primary criteria unmet.
- **Static attention bias**: Additive $+\log(4)$ attention bias increased attention mass $3.8\times$ with zero selective relational gain.
- **Full-passage replay ceiling**: On natural prose, `Plain_Replay_noM` (`+7.31 pt`) still achieves higher accuracy than V-editing (`+1.81 pt`) at the cost of `+9.42 MiB` extra KV cache.

---

## Repository Structure

```text
retrospective-value-cache-editing/
├── paper/
│   ├── manuscript.pdf          # Compiled arXiv preprint (12 pages)
│   └── figures/                # Vector PDF and 300-DPI PNG figures (fig1–fig4)
├── src/
│   ├── phase15/                # Core Qwen2.5-7B engine, metrics, tests
│   └── phase2/                 # Confirmatory runners (head dissection, prose, iterative, Llama)
├── protocols/                  # Pre-specified frozen protocols (Phase 5-A/B & 5-C/Confirm-200)
├── results/                    # Summary and statistical test CSVs across all studies
├── scripts/
│   ├── reproduce_minimal.sh    # Fast minimal reproduction (~90s on 1x GPU)
│   └── reproduce_all.sh        # Full confirmatory reproduction commands
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Quick Start & Reproduction

Tested on Python 3.12, CUDA 12.8, PyTorch 2.8.0+cu128, and a single 24–32 GiB GPU (NVIDIA RTX 5090).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
pip install -r requirements.txt
```

Run the minimal reproduction (64-world natural-prose benchmark with fixed `L16 H0 + L17 H3`, ~90s):
```bash
bash scripts/reproduce_minimal.sh
```

Run the full confirmatory suite (exact paper seeds):
```bash
bash scripts/reproduce_all.sh
```

## Citation

If you find this work useful, please cite [CITATION.cff](CITATION.cff):

```bibtex
@misc{unco32026retrospective,
  title={Retrospective Value Cache Editing in Autoregressive Language Models: Sparse Causal Interventions and the Functional Dissociation of Salience and Relational Binding},
  author={unco3},
  year={2026},
  note={Preprint}
}
```
