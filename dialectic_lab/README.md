# The Dialectical Critique Engine (`dialectic_lab/`)
### Post-Training Autopsy (SFT vs. On-Policy & Adversarial DPO) + Split-Brain Neuro-Symbolic Harness

Most "philosophical" or "persona" LLM fine-tunes fail in the exact same way: they train a model that **treats every prompt like a nail**, forcing breathless theoretical jargon onto mundane announcements, inventing film scenes when parametric recall is fuzzy, and collapsing into repetitive rhetorical templates.

This lab documents a **5-iteration empirical engineering progression (`v1 → v5`)** transforming `Qwen2.5-7B-Instruct` from a naive style-mimic into a disciplined critique engine that **earns the right to critique** (`STRONG | CONDITIONAL | ABSTAIN | THEORY`) with **`0%` False Critique Rate**.

---

## 1. Engineering Progression & Live Failure Autopsies (`v1 → v5`)

| Iteration | Hypothesis Tested | What Happened on GPU (L4 `Qwen2.5-7B` 4-bit) | Root Cause & Engineering Fix |
| :--- | :--- | :--- | :--- |
| **`v1`** *(40 SFT + 18 Off-Policy DPO)* | Small hand-crafted SFT + `trl` `DPOTrainer(ref_model=None, lr=5e-5)` | **Severe DPO degeneration:** token stutters (`of of`), invented compounds (`Altersign`), corrupted numbers (`$8,0006`). | 1) Passing a PEFT model with `ref_model=None` disabled the LoRA adapter, using *Stock Qwen* instead of *Stage-1 SFT* as $\pi_{\text{ref}}$ (massive KL whiplash). 2) `lr=5e-5` + off-policy caricatures triggered **likelihood displacement**. |
| **`v2`** *(Dual-Adapter SFT-Anchored On-Policy DPO)* | Freeze Stage-1 SFT via `ref_adapter_name="sft_ref"`, `lr=5e-6`, RPO/NLL anchor (`0.5`), live Stock-Qwen negatives, `train_on_responses_only` | **100% fluent recovery** (zero token corruption, zero academic filler). Exposed **template overfitting** (`"X is not Y"` / `"Notice the exact twist"` in >60% of outputs). | `N=40` SFT trained for 4 epochs memorized a single rhetorical skeleton.Optimizer tweaks cannot fix narrow data support. |
| **`v3`** *(4-Gate Data Factory: 6 Domains × 6 Archetypes)* | Scale corpus via multi-archetype generation + hard linter + `fastembed` cosine dedup (`>0.85` dropped) + 4-axis LLM Judge (`≥4.0/5`) + stem caps (`≤8%`) | **Template hits dropped to `0%`**. Exposed 3 deeper flaws: **DPO verbosity bias**, **plot confabulation** on named films without source text, and **hammer-nail syndrome** (critiquing everything). | Pure essay SFT teaches *how* to sound like a critic, not *when* a critique is unwarranted. |
| **`v4`** *(Multi-Task Epistemic Restraint + Length-Symmetric Adversarial DPO)* | Train explicit `STRONG / CONDITIONAL / ABSTAIN / THEORY` verdicts (`50%` shorter-wins in DPO to break verbosity bias) | **Stage-1 Multi-Task SFT jumped Verdict Accuracy from `36% → 86%`** (`0%` false `STRONG` critiques!). However: 1) **Multi-class DPO regressed accuracy `86% → 57%`**; 2) `7B` exhibited **epistemic flinching** on subtle linguistic equivocations (*Honeydew*); 3) `0.5%` LoRA blurred exact definitions (*Systemic Violence*). | Pushing DPO gradients across mismatched `Verdict:` headers destabilizes calibrated SFT classification logits. Parametric LoRA weights cannot replace structured knowledge retrieval or multi-step premise analysis. |
| **`v5`** *(Split-Brain Compiler Harness + 22 Anti-Confusion Concept Cards)* | Drop Stage-2 DPO; pair **Thinker-Agnostic Analytic Investigator** + **22 Anti-Confusion Concept Cards** + **Specialist SFT Writer** + **Narrow Falsification Auditor** | **`100%` (`14 / 14`) Blind Verdict Accuracy**, **`0%` False Critique Rate**, **`0% → 100%` Conditional Accuracy**, averaging **`2.43` calls** (1-call early exit on `ABSTAIN`). | Separating cold logical equivocation detection (Call 1) from dialectical synthesis (Call 2) eliminates epistemic flinching while locking facts and definitions. |

---

## 2. Scientific Ablation Benchmark (`14` Blind Unseen Cases)

Tested across `4 STRONG` (genuine textual contradictions, e.g., post-acquisition founder redefining `"entrepreneur"` from company ownership to internal personality trait), `4 CONDITIONAL` (real surface tension with missing empirical context), `4 ABSTAIN` (mundane traps: bakery pastry post, Lisbon office opening, library roof maintenance, bugfix changelog), and `2 THEORY` queries:

| Configuration | Verdict Acc | False Critique Rate (Any) | False Critique Rate (`STRONG`) | `STRONG` Recall | `CONDITIONAL` Acc | `THEORY` Acc | Avg LLM Calls | Avg Words (`ABSTAIN` / `STRONG`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Single-Call Baseline** | `71%` | `0%` | `0%` | `100%` | `0%` | `100%` | `1.00` | `95 / 229` |
| **B. Single-Call + Anti-Confusion Concept KB** | `71%` | `0%` | `0%` | `100%` | `0%` | `100%` | `1.00` | `66 / 209` |
| **C. Full Split-Brain Harness (`v5`)** | **`100%`** | **`0%`** | **`0%`** | **`100%`** | **`100%`** | **`100%`** | **`2.43`** | **`84 / 230`** |

### Open-Weights `Qwen2.5-7B` 4-Bit Single-VRAM GPU Ablation (`~5.8 GB` VRAM, Zero Cloud APIs)

| `Qwen2.5-7B` Configuration (Same 14 Blind Cases on L4 GPU) | Verdict Acc | False `STRONG` Rate | `STRONG` | `CONDITIONAL` | `ABSTAIN` | `THEORY` | Key Empirical Observation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0. Stock `Qwen2.5-7B` (Zero-Shot)** | `29%` | `0%` | `0/4` | `2/4` | `2/4` | `0/2` | Misses subtle equivocations; hallucinates pop-psychology definitions |
| **A. Specialist SFT `7B` (Single-Call)** | `71%` | `0%` | `3/4` | `3/4` | `2/4` | `2/2` | Strong baseline, but **flinches** to `CONDITIONAL` on *Honeydew* & blurs *Systemic Violence* |
| **B. Specialist SFT `7B` + Ungated Concept KB** | `57%` | `0%` | `3/4` | `2/4` | `2/4` | `1/2` | **Retrieval distraction:** stuffing theory cards before gating hurts small-model abstention |
| **C. Full Dual-Mind `7B` Split-Brain Engine** | **`86%`** | **`0%`** | **`3/4`** | **`4/4` (`100%`)** | **`3/4`** | **`2/2` (`100%`)** | Solves *Honeydew* semantic slide + exact *Systemic Violence* definition inside one 7B GPU |

### Key Takeaway From the Ablation
* **RAG alone (`B`)** fixes conceptual precision (`THEORY`) by injecting explicit `DISQUALIFYING ANTI-PATTERNS` (e.g., preventing models from equating *the Lacanian Real* with everyday physical poverty, or *subjective violence* with private inner feelings), **but fails `CONDITIONAL` calibration (`0%`)**.
* **The Analytic Front-End (`C`)** performs cold, jargon-free premise and **semantic equivocation** extraction *before* any continental theory is retrieved — unlocking `100%` calibration across `STRONG`, `CONDITIONAL`, and `ABSTAIN` while early-exiting mundane inputs in **1 call**.

---

## 3. Running Locally & on Google Colab GPU

### Local CLI (with Full Analytical Inspector Trace)
```bash
# Inspect extracted literal facts, semantic equivocation, retrieved concept cards, and falsification audit
python3 dialectic_lab/cli.py "Critique this LinkedIn post from a founder whose startup was acquired by Workday: 'Even my 8-year-old asked: Daddy, can you still be an entrepreneur without a startup? I told him entrepreneurship isn't about owning a company—it's a personality trait you carry inside any enterprise.'" --trace

# Test epistemic restraint on a mundane input (exits in 1 call, 0 concepts forced)
python3 dialectic_lab/cli.py "Give a Žižekian critique of a bakery posting: 'New dark chocolate hazelnut torte, baked fresh at 7 AM.'" --trace

# Re-run the 14-case 3-way ablation benchmark
python3 dialectic_lab/engine/run_ablation.py
```

### Single-VRAM Dual-Mind `7B` Colab Notebook
Open **[`dialectical_critic_v5_engine.ipynb`](./dialectical_critic_v5_engine.ipynb)** on an L4 or T4 GPU (`~7–9 min` end-to-end):
1. Trains the Multi-Task Specialist LoRA (`r=16`, `train_on_responses_only`, `packing=False`).
2. Uses PEFT adapter toggling (`with model.disable_adapter():`) to run **Stock `Qwen2.5-7B`** (Analytic Investigator + Narrow Falsification Auditor) and the **Specialist SFT LoRA** (Dialectical Writer) inside the **same 7 GB of VRAM**.
3. Runs the 4-way GPU ablation table and launches a **2-Pane Gradio Web UI** (Critique + Live JSON Analytical Inspector Drawer).

### Optional: Local Primary-Text Indexing (Bring-Your-Own PDF/EPUB)
To augment the 22 built-in Anti-Confusion Concept Cards with primary-text FTS5 retrieval, drop purchased `.pdf` / `.epub` texts into `dialectic_lab/source_texts/` (gitignored) and run:
```bash
python3 dialectic_lab/ingest_books.py
```
