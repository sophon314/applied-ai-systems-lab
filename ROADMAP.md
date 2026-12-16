# From Architect to UAE AI Consultant: 5-Stage Hands-On Roadmap

Progress tracker from steel-thread RAG fundamentals to production UAE SMB AI consulting.

---

## Stage 1 — Core RAG Mechanics ✅ Completed
- [x] Structure-aware Markdown/PDF chunking with contextual heading breadcrumbs (`rag_lab/ingest.py`)
- [x] Hybrid retrieval: Dense Cosine + Okapi BM25 fused via Reciprocal Rank Fusion (`rag_lab/store.py`)
- [x] Decoupled raw-REST provider adapters (`Gemini`, `OpenAI`, `Anthropic`, `Local/Mock`) + vector-space mismatch guard (`rag_lab/providers.py`)
- [x] Strict inline `[chunk_id]` citation verification + abstention gate + golden retrieval evals (`rag_lab/pipeline.py`, `rag_lab/eval.py`)

---

## Stage 2 — Production-Grade / Advanced RAG & Agentic Workflows ✅ Core Built
- [x] **Two-Stage Reranking (`--rerank`):** Constrained-JSON listwise reranker scoring `(query, candidates)` `0–10` with justifications (`rag_lab/reranker.py`)
- [x] **Bilingual Arabic + English Cross-Lingual Retrieval:** Tested end-to-end (`q10_arabic_rent_notice`: Arabic query → English RERA SOP → cited Arabic answer)
- [x] **Agentic Hybrid SQL + RAG Router (`cli.py ask`):** Constrained-decoding (`responseSchema`) router + dynamic SQLite/corpus introspection + read-only SQLite guard (`mode=ro`) + 1-step SQL self-repair (`rag_lab/ops_db.py`, `rag_lab/router.py`)
- [x] **Glass-Box Prompt Inspector (`--show-prompt`):** Prints exact Call-1 Router JSON + Final Synthesis prompt
- [ ] **Optional Expansion:** Messy scanned Arabic/English PDF table parsing (Docling / VLM page extraction)
- [ ] **Optional Expansion:** Migrate SQLite → **PostgreSQL + `pgvector` + `pg_search` + multi-tenant Row-Level Security (RLS)**
- [ ] **Optional Expansion:** Build a real **MCP Server** exposing Al Noor's parameterized SQL & RAG tools (`get_unit_lease`, `search_policies`)

---

## Stage 3 — Evaluation, Guardrails & UAE Data Residency ✅ Core Built
- [x] **End-to-End LLM-as-a-Judge (`cli.py eval-e2e`):** Automated Faithfulness, Correctness, and Citation Validity auditing (`rag_lab/eval.py`)
- [x] **UAE PDPL Local PII Redaction & Re-Hydration Vault (`--redact-pii`):** Masks Emirates IDs, UAE IBANs, UAE phones, emails, passports, and SQL tenant names locally before external API calls + hard egress assertion (`rag_lab/privacy.py`)
- [x] **Local Open-Weight Neural Embeddings & Benchmark (`cli.py benchmark-embedders`):** Head-to-head comparison of `local` hash vs. `onnx` (`paraphrase-multilingual-MiniLM-L12-v2`, `17.2ms` CPU, Arabic-capable) vs. `gemini-embedding-001` + `ollama` adapter
- [ ] **Optional Expansion:** Layer **Microsoft Presidio + GLiNER** for unstructured prose NER + self-hosted **Langfuse** tracing/prompt registry

---

## Stage 4 — Fine-Tuning & Model Distillation ✅ Core Built
- [x] **RAG vs. Fine-Tuning Decision Matrix & QLoRA Architecture** (documented in [Visual Architect's Guide](https://docs.google.com/document/d/1A05jytpiX7gFxQVEZK8gOr6LziCLAUogAhX4kCBX580/edit))
- [x] **Teacher-Student Synthetic ChatML SFT Generator (`cli.py ft-generate`):** Generates `train.jsonl` / `eval.jsonl` with deterministic rejection-sampling validation (`rag_lab/finetune/dataset_gen.py`)
- [x] **Local CPU Neuro-Symbolic Distillation Benchmark (`cli.py ft-distill-eval`):** Trains local ONNX + Ridge head + deterministic AED rules (`14.2ms`, `100%` financial rules) vs. Cloud Gemini Teacher (`rag_lab/finetune/distill_eval.py`)
- [x] **Production 4-bit QLoRA Script:** Ready-to-run Unsloth / Hugging Face TRL script for `Qwen2.5-7B-Instruct` (`rag_lab/finetune/qlora_train.py`)
- [ ] **Optional Expansion:** Scale dataset (`--count 300`) and run `qlora_train.py` on a free Google Colab T4 GPU + evaluate GGUF/vLLM serving
- [ ] **Optional Expansion:** Domain embedding fine-tuning (`BAAI/bge-m3`) on UAE real estate jargon (`Ejari`, `PDC`, `RDC`, `Empower`)

---

## Stage 5 — Packaging for UAE SMB Consulting 🔜 Next Business Milestone
- [ ] **Client-Facing Channel Integration:** FastAPI service + **WhatsApp Business API** webhook demo (where UAE property managers actually work)
- [ ] **UAE Cloud Deployment Blueprint:** AWS `me-central-1` (UAE) / Azure UAE North / on-prem Ollama + Langfuse architecture template
- [ ] **Commercial Playbook:** 2-week paid Discovery + Golden Eval Audit → 4-week Production Pilot (with measurable KPIs) → Monthly LLMOps Retainer
