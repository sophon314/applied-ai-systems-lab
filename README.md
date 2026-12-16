# Applied AI Systems Lab — Hybrid RAG, Agentic Routing, Post-Training & Neuro-Symbolic Harnesses

A production-oriented AI engineering monorepo built **from first principles in clean Python** (zero opaque framework wrappers) covering the full modern LLM stack: **Hybrid Retrieval (Dense + BM25 + RRF)**, **Constrained Agentic SQL+RAG Routing**, **Zero-PII Compliance Vaults**, **4-Bit QLoRA / On-Policy DPO Post-Training**, and **Neuro-Symbolic Inference Harnesses**.

---

## Systems Overview & Empirical Benchmarks

| Lab / Module | Core Engineering Focus | Key Empirical Result |
| :--- | :--- | :--- |
| **[`rag_lab/`](./rag_lab)** — *Enterprise Hybrid RAG, Agentic SQL+RAG & PDPL Privacy Vault* | SQLite Hybrid Search (Cosine + Okapi BM25 + RRF), Two-Stage Listwise Reranker, Bilingual EN/AR ONNX vs. Cloud Embedder Benchmark, Constrained-JSON SQL+RAG Router with SQL Self-Repair, Local PII Tokenization/Re-hydration Vault, 4-bit QLoRA Triage Distillation | **QLoRA `Qwen2.5-7B` Triage:** `10% → 70%` Exact All-Field Match (`50% → 100%` Priority) on unseen tickets; **3-Layer Hallucination Gate:** `100%` abstention on near-domain & noise traps |
| **[`dialectic_lab/`](./dialectic_lab)** — *The Dialectical Critique Engine (SFT, DPO Autopsy & Split-Brain Harness)* | Multi-Task Epistemic Restraint SFT (`STRONG / CONDITIONAL / ABSTAIN / THEORY`), On-Policy & Adversarial DPO Failure Autopsy, 22-Card Anti-Confusion Philosophical KB, Single-VRAM Dual-Mind `7B` Split-Brain Inference Harness | **14-Case Blind Ablation:** `71%` (Single-Call) → `71%` (+RAG Only) → **`100%` (`14/14`, `0%` False Critique Rate)** with the Full Split-Brain Harness (`0% → 100%` Conditional calibration) |

---

## Architecture Highlights

### 1. Enterprise Agentic SQL + Hybrid RAG with Zero-PII Egress (`rag_lab/`)

```mermaid
flowchart LR
    U["User Query (EN / AR)"] --> PII["Local PDPL PII Vault\n(Mask Emirates ID, IBAN, Names)"]
    PII --> R["Constrained JSON Router\n(SQL | RAG | Hybrid)"]
    R -->|Structured Ops| SQL["Read-Only SQLite Ops DB\n+ Auto Self-Repair"]
    R -->|Policy & Law| HYB["Hybrid Store\n(Dense Cosine + BM25 + RRF)"]
    HYB --> RR["Listwise LLM Reranker\n+ 3-Layer Abstention Gate"]
    SQL --> GEN["Grounded Synthesis\n+ Citation Verifier"]
    RR --> GEN
    GEN --> REH["Authorized Local\nPII Re-Hydration"]
```

* **No-Black-Box Retrieval:** Implements Okapi BM25, dense cosine similarity, Reciprocal Rank Fusion (RRF), metadata filtering, and two-stage listwise reranking directly over SQLite.
* **Data Residency & UAE PDPL Privacy:** Sensitive identifiers (`Emirates ID`, `UAE IBAN`, `Phone`, `Passport`, and live SQL tenant names) are tokenized locally (`<EMIRATES_ID_1>`, `<PERSON_1>`) *before* any cloud LLM API call and re-hydrated locally only for authorized callers.
* **Local vs. Cloud Embedding Benchmark:** Head-to-head recall, latency, and bilingual Arabic→English retrieval evaluation across `ONNX Multilingual (fastembed)`, `Gemini`, `OpenAI`, and `Ollama`.

### 2. Split-Brain Neuro-Symbolic Critique Engine (`dialectic_lab/`)

> Full engineering case study & `v1 → v5` post-training failure autopsy: **[`dialectic_lab/README.md`](./dialectic_lab/README.md)**

```mermaid
flowchart TD
    IN["Input Artifact, Post, Ad, Film, or Theory Query"] --> C1["Call 1: Analytic Front-End (Thinker-Agnostic IR)\nExtracts Literal Facts, Pivotal Detail & Semantic Equivocation"]
    C1 -->|"Route = ABSTAIN (Early Exit, 1 Call)"| AB["Crisp Grounded Refusal\n(0% Manufactured Theory)"]
    C1 -->|"STRONG | CONDITIONAL | THEORY"| KB["Deterministic Hybrid Theory Retriever (<5ms)\n22 Anti-Confusion Concept Cards + Primary Index"]
    KB --> C2["Call 2: Specialist Dialectical Writer\n(Fine-Tuned Qwen2.5-7B Multi-Task SFT LoRA)"]
    C2 --> C3["Call 3: Narrow Falsification Auditor\n(Fact-Lock + Concept Anti-Pattern + Detail-Anchor Check)"]
    C3 --> OUT["Verified Critique + Analytical Inspector Trace"]
```

* **Earn the Right to Critique:** Rather than training a style-mimic that manufactures philosophical jargon on mundane inputs (e.g., a bakery menu update or a routine office opening), the system calibrates across `STRONG`, `CONDITIONAL`, `ABSTAIN`, and `THEORY`.
* **Single-VRAM Dual-Mind `7B` Execution:** On a single GPU (`~7 GB` VRAM in 4-bit), **Call 1** and **Call 3** run on `Stock Qwen2.5-7B-Instruct` via `model.disable_adapter()` (unbiased analytic JSON extraction & falsification auditing), while **Call 2** activates the trained **Specialist SFT LoRA** (`40M` trainable params).

---

## Repository Structure

```text
.
├── cli.py                                  # Unified CLI for rag_lab (10 commands: ingest, query, ask, eval, benchmark...)
├── rag_lab/                                # Hybrid RAG, Agentic SQL+RAG Router, PDPL PII Vault & Distillation Lab
│   ├── store.py                            # SQLite Hybrid Store (Cosine + Okapi BM25 + RRF)
│   ├── reranker.py                         # Constrained-JSON Listwise Reranker
│   ├── router.py                           # Dynamic Schema/Corpus Agentic Router + SQL Self-Repair
│   ├── privacy.py                          # Local PII Redaction & Re-Hydration Vault
│   ├── eval.py                             # Retrieval Metrics, LLM-as-a-Judge & Embedder Benchmarks
│   └── finetune/                           # Synthetic Teacher-Student Generator & 4-bit QLoRA Trainer
├── colab/
│   └── al_noor_qlora_finetuning.ipynb      # Turnkey Colab GPU notebook: Real Estate SLA Triage QLoRA
├── dialectic_lab/                          # Post-Training (SFT/DPO) & Split-Brain Philosophical Critique Engine
│   ├── README.md                           # Detailed v1->v5 Post-Training Autopsy & Ablation Study
│   ├── cli.py                              # Local Split-Brain Engine CLI (`--mode full|rag|single`, `--trace`)
│   ├── dialectical_critic_v5_engine.ipynb  # Turnkey Colab GPU notebook: Dual-Mind 7B Engine + 4-Way Ablation + Gradio UI
│   ├── engine/                             # 22 Anti-Confusion Concept Cards, Hybrid Retriever, Harness & Ablation Runner
│   ├── factory/                            # Multi-Model Concurrent Data Factory, FastEmbed Dedup & 4-Axis LLM Judge
│   └── data/                               # Copyright-clean curated SFT, Adversarial DPO & 14-Case Blind Benchmark
├── data/                                   # Synthetic UAE Property Management Corpus, Golden Eval Set & Triage Splits
├── ROADMAP.md                              # Systems Architecture Progression Notes
├── requirements.txt                        # Minimal Python Dependencies
└── LICENSE                                 # MIT License
```

---

## Quick Start

### 1. Environment Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # Add GEMINI_API_KEY (or run rag_lab in offline local/ONNX mode)
```

### 2. Run `rag_lab` (Enterprise Hybrid RAG + Agentic SQL Router + PII Vault)
```bash
python3 cli.py ingest
python3 cli.py seed-db

# Hybrid SQL + RAG compliance audit across live leases & Dubai RERA Decree 43/2013
python3 cli.py ask "Review MG-1402 and MG-2108: can we legally raise their rent at renewal, and did we miss notice deadlines?" --rerank

# Verify zero-PII cloud egress (--show-prompt displays masked tokens sent over the wire)
python3 cli.py ask "Is unit PJ-0801 ready for Move-In NOC, and what is the tenant's Emirates ID?" --rerank --redact-pii --show-prompt

# Run retrieval & embedder benchmarks
.venv/bin/python cli.py benchmark-embedders --providers local,onnx,gemini
```

### 3. Run `dialectic_lab` (Split-Brain Philosophical Critique Engine)
```bash
# Dissect an artifact with full Analytical Inspector Trace (IR, Semantic Equivocation, Concept Cards, Audit)
python3 dialectic_lab/cli.py "Paste any corporate memo, ad, film synopsis, or mundane notice..." --trace

# Reproduce the 14-case 3-way scientific ablation benchmark
python3 dialectic_lab/engine/run_ablation.py
```

---

## License

Released under the [MIT License](./LICENSE). All committed datasets and corpora are 100% synthetic or originally authored; local primary-text ingestion utilities (`dialectic_lab/ingest_books.py`) operate strictly on user-supplied local files excluded from version control.
