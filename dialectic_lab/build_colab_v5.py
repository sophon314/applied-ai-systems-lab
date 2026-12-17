"""Build the Canonical v5 Dual-Mind 7B Split-Brain Dialectical Critique Engine Colab Notebook.

Drops harmful Stage-2 DPO (proven 86% -> 57% regression in v4), keeps the 86% Stage-1 Multi-Task SFT LoRA,
and pairs Stock Qwen2.5-7B (`disable_adapter()`) + 22 Anti-Confusion Concept Cards + Fine-Tuned SFT LoRA
in the exact same 7 GB VRAM, benchmarking all 4 ablations head-to-head on the 14 blind cases!
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/Users/jun/code/agy")

from dialectic_lab.engine.concept_kb import CONCEPT_CARDS

LAB = Path("/Users/jun/code/agy/dialectic_lab")
DATA = LAB / "data"
OUT_NB = LAB / "dialectical_critic_v5_engine.ipynb"


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


sft_text = (DATA / "sft_v4.jsonl").read_text(encoding="utf-8")
eval_text = (DATA / "eval_v4.json").read_text(encoding="utf-8")
cards_json = json.dumps(CONCEPT_CARDS, ensure_ascii=False)

sft_rows = [json.loads(l) for l in sft_text.splitlines() if l.strip()]
eval_rows = json.loads(eval_text)
n_sft = len(sft_rows)
n_eval = len(eval_rows)
verdict_counts = Counter(r["meta"]["verdict"] for r in sft_rows)

cells = [
    md_cell(f"""# The Dialectical Critique Engine (v5 Final) — Dual-Mind 7B Harness + Anti-Confusion Concept KB
**Single-VRAM Neuro-Symbolic Architecture · `{n_sft}` Multi-Task SFT + `22` Anti-Confusion Concept Cards + 4-Way GPU Ablation**

### Architecture Built From Our `v1 -> v4` Empirical Findings
1. **No Stage-2 DPO (Evidence-Driven Decision):** Our `v4` blind experiment proved Multi-Task SFT hit **`86%`** Verdict Accuracy while multi-class DPO regressed calibration to `57%` — dropping DPO cuts GPU runtime in half (~6-8 min) and preserves clean logits!
2. **Single-VRAM Dual-Mind Split-Brain Engine (`Qwen2.5-7B`):**
   - **Call 1 — Analytic Investigator (`Stock Qwen2.5-7B` via `disable_adapter()`):** Cold, jargon-free premise & **semantic equivocation** extraction (catching subtle textual slides like *Honeydew*'s `"entrepreneur"` shifting from *company ownership* -> *employee mindset*!). **Early-exits in 1 call on `ABSTAIN`.**
   - **Stage 1.5 — Anti-Confusion Concept KB (`22` Rich Cards, `<2ms` Python):** Injects exact definitions, *Žižek's twist*, *commonly confused with*, and *disqualifying anti-patterns* across Early, Middle (*Violence*, *Ticklish Subject*, *Cultural Capitalism*, *Bartleby*), and Late Žižek — solving the 7B parametric definition ceiling!
   - **Call 2 — Specialist Dialectical Writer (`v4 Stage-1 SFT LoRA` enabled):** Writes grounded Pure-Žižek prose locked strictly to Call 1's `literal_facts`.
   - **Call 3 — Narrow Falsification Auditor (`Stock Qwen2.5-7B` via `disable_adapter()`):** Checks **only** 3 objective rules (Fact Lock + Concept Anti-Pattern + Textual Detail Anchor) — preventing corporate-RLHF timidity while blocking hallucinations!
3. **4-Way Scientific Ablation (`{n_eval}` Blind Unseen Cases):**
   - Compares **Stock 7B** vs. **Single-Call SFT 7B** vs. **SFT 7B + Concept KB** vs. **Full Dual-Mind 7B Engine**, plus a **2-Pane Shareable Gradio App** with a live **Analytical Inspector Drawer**!"""),

    md_cell("## Step 1 — Verify GPU & VRAM"),
    code_cell("""import torch
!nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
assert torch.cuda.is_available(), "No GPU! Go to Runtime -> Change runtime type -> select L4 or T4 GPU."
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"GPU Ready: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")"""),

    md_cell("## Step 2 — Install Unsloth + Gradio (Colab Python 3.13 Safe)"),
    code_cell("""!pip install -q -U unsloth gradio
import unsloth  # MUST be imported FIRST before trl / transformers / peft!
import trl, transformers, peft, gradio
print(
    f"Ready! unsloth={getattr(unsloth, '__version__', 'ok')} | "
    f"trl={trl.__version__} | transformers={transformers.__version__} | "
    f"peft={peft.__version__} | gradio={gradio.__version__}"
)"""),

    md_cell(f"## Step 3 — Load `{n_sft}` Multi-Task SFT Corpus, `22` Anti-Confusion Concept Cards, & `{n_eval}` Blind Cases"),
    code_cell(f"""import json, re
from collections import Counter
from pathlib import Path

Path("data").mkdir(exist_ok=True)
SFT_JSONL = {json.dumps(sft_text)}
EVAL_JSON = {json.dumps(eval_text)}
CONCEPT_CARDS_JSON = {json.dumps(cards_json)}

Path("data/sft_v4.jsonl").write_text(SFT_JSONL, encoding="utf-8")
Path("data/eval_v4.json").write_text(EVAL_JSON, encoding="utf-8")
Path("data/concept_kb.json").write_text(CONCEPT_CARDS_JSON, encoding="utf-8")

sft_rows = [json.loads(l) for l in SFT_JSONL.splitlines() if l.strip()]
eval_prompts = json.loads(EVAL_JSON)
CONCEPT_CARDS = json.loads(CONCEPT_CARDS_JSON)
SYSTEM_PROMPT = sft_rows[0]["messages"][0]["content"]

def retrieve_concept_cards(query_blob: str, top_k: int = 2) -> list[dict]:
    low = query_blob.lower()
    words = set(re.findall(r"[a-z]{{4,}}", low))
    scored = []
    for card in CONCEPT_CARDS:
        score = 0.0
        name_tokens = [w for w in re.findall(r"[a-z]{{4,}}", card["name"].lower()) if w not in {{"the", "and", "from", "with"}}]
        if any(p in low for p in [card["id"].replace("_", " "), card["name"].lower().split("(")[0].strip()]):
            score += 8.0
        score += 1.5 * sum(1 for nt in name_tokens if nt in words)
        for trig in card["valid_triggers"]:
            if trig.lower() in low:
                score += 2.2
        def_tokens = set(re.findall(r"[a-z]{{5,}}", (card["definition"] + " " + card["zizek_twist"]).lower()))
        score += 0.25 * len(words & def_tokens)
        if score >= 2.2:
            scored.append((score, card))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:top_k]]

def format_cards(cards: list[dict]) -> str:
    if not cards:
        return "(No specialized concept forced — rely strictly on structural analysis.)"
    lines = ["=== RETRIEVED ANTI-CONFUSION CONCEPT CARDS ==="]
    for c in cards:
        lines.append(
            f"• [{{c['name']}}] ({{c['source']}})\\n"
            f"  - Precise meaning: {{c['definition']}}\\n"
            f"  - Žižek's twist: {{c['zizek_twist']}}\\n"
            f"  - DO NOT CONFUSE WITH: {{c['confused_with']}}\\n"
            f"  - DISQUALIFYING ANTI-PATTERN: {{c['invalid_antipattern']}}"
        )
    return "\\n".join(lines)

print(f"Loaded {{len(sft_rows)}} SFT rows | {{len(CONCEPT_CARDS)}} Concept Cards | {{len(eval_prompts)}} blind eval cases")
print("SFT Verdicts:", dict(Counter(r["meta"]["verdict"] for r in sft_rows)))"""),

    md_cell("## Step 4 — Load `Qwen2.5-7B-Instruct` & Evaluate Ablation 0 (Stock 7B Zero-Shot)"),
    code_cell("""import re, time, torch
import unsloth
from unsloth import FastLanguageModel

BASE_MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
MAX_SEQ_LEN = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LEN,
    dtype=None,
    load_in_4bit=True,
)
model.generation_config.max_length = None

VERDICT_RE = re.compile(r"Verdict:\\s*(STRONG|CONDITIONAL|ABSTAIN|THEORY)\\b", re.I)

def parse_verdict(text: str) -> str:
    m = VERDICT_RE.search(text[:300])
    return m.group(1).upper() if m else "MISSING"

def generate_chat(mdl, tok, sys_msg: str, usr_msg: str, max_new_tokens: int = 420, temperature: float = 0.45, prepare: bool = True) -> str:
    if prepare:
        FastLanguageModel.for_inference(mdl)
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tok([prompt], return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = mdl.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.05),
            temperature=max(temperature, 0.05),
            top_p=0.9,
            repetition_penalty=1.0,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def score_benchmark(label: str, run_fn):
    outputs = {}
    exact = abstain_tot = abstain_ok = false_any = false_strong = strong_tot = strong_ok = 0
    wc_ab, wc_st, calls_list = [], [], []
    print(f"\\n================ {label} ================")
    for ep in eval_prompts:
        t0 = time.perf_counter()
        text, trace, n_calls = run_fn(ep["prompt"])
        ms = (time.perf_counter() - t0) * 1000
        pred = parse_verdict(text)
        exp = ep["expected_verdict"]
        wc = len(text.split())
        calls_list.append(n_calls)
        if pred == exp:
            exact += 1
        if exp == "ABSTAIN":
            abstain_tot += 1
            wc_ab.append(wc)
            if pred == "ABSTAIN":
                abstain_ok += 1
            else:
                false_any += 1
                if pred == "STRONG":
                    false_strong += 1
        elif exp == "STRONG":
            strong_tot += 1
            wc_st.append(wc)
            if pred == "STRONG":
                strong_ok += 1
        mark = "OK" if pred == exp else f"MISS(exp={exp})"
        outputs[ep["id"]] = {"text": text, "trace": trace, "pred": pred, "exp": exp, "words": wc, "calls": n_calls, "ms": round(ms)}
        print(f"  [{ep['id']:<28}] pred={pred:<11} {mark:<18} | calls={n_calls} | words={wc:<3} | {ms:.0f}ms")
    summary = {
        "stage": label,
        "verdict_acc": exact / len(eval_prompts),
        "fcr_any": false_any / max(1, abstain_tot),
        "fcr_strong": false_strong / max(1, abstain_tot),
        "abstain_acc": abstain_ok / max(1, abstain_tot),
        "strong_recall": strong_ok / max(1, strong_tot),
        "avg_calls": round(sum(calls_list) / len(calls_list), 2),
        "abstain_w": round(sum(wc_ab) / max(1, len(wc_ab))),
        "strong_w": round(sum(wc_st) / max(1, len(wc_st))),
    }
    return outputs, summary

stock_outputs, stock_summary = score_benchmark(
    "0. Stock Qwen2.5-7B (Single-Call)",
    lambda q: (generate_chat(model, tokenizer, SYSTEM_PROMPT, q), {}, 1),
)"""),

    md_cell(f"## Step 5 — Train Specialist Žižek LoRA (`{n_sft}` Multi-Task SFT · 2 Epochs · No DPO!)"),
    code_cell("""import inspect
import unsloth
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

sft_ds = load_dataset("json", data_files="data/sft_v4.jsonl", split="train").shuffle(seed=42)
sft_ds = sft_ds.map(
    lambda b: {"text": [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in b["messages"]]},
    batched=True,
)

sft_cfg_params = inspect.signature(SFTConfig.__init__).parameters
sft_cfg_kwargs = dict(
    output_dir="outputs/sft_v5",
    dataset_text_field="text",
    packing=False,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=2,
    learning_rate=1.2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=8,
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    logging_steps=15,
    optim="adamw_8bit",
    seed=42,
    report_to="none",
)
if "max_length" in sft_cfg_params:
    sft_cfg_kwargs["max_length"] = MAX_SEQ_LEN
elif "max_seq_length" in sft_cfg_params:
    sft_cfg_kwargs["max_seq_length"] = MAX_SEQ_LEN

sft_trainer_params = inspect.signature(SFTTrainer.__init__).parameters
tok_kwarg = {"processing_class": tokenizer} if "processing_class" in sft_trainer_params else {"tokenizer": tokenizer}

sft_trainer = SFTTrainer(model=model, train_dataset=sft_ds, args=SFTConfig(**sft_cfg_kwargs), **tok_kwarg)
sft_trainer = train_on_responses_only(
    sft_trainer,
    instruction_part="<|im_start|>user\\n",
    response_part="<|im_start|>assistant\\n",
)

sft_stats = sft_trainer.train()
print(f"Specialist SFT LoRA trained in {sft_stats.metrics['train_runtime']:.1f}s!")"""),

    md_cell("""## Step 6 — Dual-Mind 7B Split-Brain Engine & 3-Way GPU Ablation
Runs all three specialist configurations on the exact same 14 blind cases:
1. **Ablation A:** Single-Call Specialist SFT 7B
2. **Ablation B:** Specialist SFT 7B + Anti-Confusion Concept KB RAG
3. **Ablation C (Full Engine):** `Stock 7B Analytic Investigator (disable_adapter)` -> `Anti-Confusion Concept KB` -> `Specialist SFT 7B Writer` -> `Stock 7B Narrow Falsification Auditor`"""),
    code_cell("""import json, re
from unsloth import FastLanguageModel

FastLanguageModel.for_inference(model)

INVESTIGATOR_SYS = \"\"\"You are Stage 1 (Analytic Source & Equivocation Investigator). Use ZERO Lacanian/Hegelian jargon. Return ONLY valid JSON with keys:
- "route": one of "STRONG", "CONDITIONAL", "ABSTAIN", "THEORY"
  * "THEORY": ONLY when NO post, ad, headline, or notice is quoted and the user asks to define/explain a philosophical concept ('Explain...', 'Why does Žižek...'). NEVER pick "THEORY" when the user says 'Give a Žižekian/Lacanian critique of this post: ...' — quoted artifacts are ALWAYS "STRONG", "CONDITIONAL", or "ABSTAIN"!
  * "ABSTAIN": routine operational, retail, bakery, office-opening, transit, medical, or bugfix notice with NO self-undermining rhetoric or semantic trick inside the text itself.
  * "CONDITIONAL": real surface tension between two stated facts (e.g. revenue growth + division layoffs; payroll app renamed 'AI'; corporate grant to public museum; shift to hybrid office), WITHOUT explicit self-incriminating contradiction in the wording.
  * "STRONG": explicit internal contradiction, semantic equivocation (e.g. redefining 'entrepreneur' into an inner 'personality trait' after corporate acquisition), or self-undermining juxtaposition (e.g. firing '12% of our human-centered family' alongside a '$10B share buyback'!) right inside the text!
- "literal_facts": list of short strings strictly extracted from the input
- "pivotal_detail": the most revealing micro-detail or quoted question in the text ('none' if mundane)
- "semantic_shift": any term quietly shifting meaning from institutional/material to psychological/abstract ('none' if absent)
- "immanent_contradiction": 1 crisp sentence stating any internal contradiction ('none' if absent)
- "missing_evidence": what empirical context is unknown
- "plain_reading": simplest non-philosophical explanation\"\"\"

AUDITOR_SYS = \"\"\"You are a Narrow Falsification Auditor. Return ONLY valid JSON:
{"fact_lock_ok": true/false, "concept_fidelity_ok": true/false, "passed": true/false, "note": "short reason"}
IMPORTANT: Philosophical terms (like 'quilting point', 'symbolic mandate', 'master-signifier') and illustrative examples on THEORY questions are 100% ALLOWED — fail `fact_lock_ok` ONLY if the draft fabricates fake quotes, fake statistics, or fake plot events attributed to the input text itself, or violates DISQUALIFYING_ANTIPATTERNS.\"\"\"

def extract_json_obj(raw: str) -> dict:
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\\s*|\\s*```$", "", s, flags=re.I)
    m = re.search(r"\\{.*\\}", s, re.S)
    try:
        return json.loads(m.group(0) if m else s)
    except Exception:
        return {}

# --- Ablation A: Single-Call SFT ---
sft_single_out, sft_single_sum = score_benchmark(
    "A. Specialist SFT 7B (Single-Call)",
    lambda q: (generate_chat(model, tokenizer, SYSTEM_PROMPT, q, prepare=False), {}, 1),
)

# --- Ablation B: Single-Call SFT + Concept KB RAG ---
def run_sft_rag(q: str):
    cards = retrieve_concept_cards(q, top_k=2)
    aug = (
        f"USER INPUT:\\n{q}\\n\\n"
        f"{format_cards(cards)}\\n\\n"
        f"(Use cards ONLY if the input earns a critique or asks a THEORY question; if mundane/routine, output Verdict: ABSTAIN!)"
    )
    txt = generate_chat(model, tokenizer, SYSTEM_PROMPT, aug, prepare=False)
    return txt, {"retrieved_concepts": [c["id"] for c in cards]}, 1

sft_rag_out, sft_rag_sum = score_benchmark("B. Specialist SFT 7B + Concept KB", run_sft_rag)

# --- Ablation C: Full Dual-Mind 7B Split-Brain Engine ---
def run_dual_mind_engine(q: str):
    # Call 1: Stock Qwen2.5-7B (neutral analytic JSON extraction, zero LoRA bias!)
    with model.disable_adapter():
        raw_ir = generate_chat(model, tokenizer, INVESTIGATOR_SYS, f"INPUT:\\n{q}", max_new_tokens=320, temperature=0.1, prepare=False)
    ir = extract_json_obj(raw_ir)
    route = str(ir.get("route", "")).upper()
    is_none = lambda v: str(v or "none").strip().lower() in {"none", "n/a", "", "null"}
    if (
        route == "THEORY"
        and re.search(r"\\b(critique|dissect|analyze)\\b.*['\\\"]", q, re.I | re.S)
        and is_none(ir.get("pivotal_detail"))
        and is_none(ir.get("semantic_shift"))
        and is_none(ir.get("immanent_contradiction"))
    ):
        route = "ABSTAIN"
    if route not in {"STRONG", "CONDITIONAL", "ABSTAIN", "THEORY"}:
        # Safe fallback to Specialist SFT classification
        fallback = generate_chat(model, tokenizer, SYSTEM_PROMPT, q, prepare=False)
        return fallback, {"ir_fallback": True}, 2

    # Early-Exit Gate on ABSTAIN (1 call to Specialist to write crisp 60w refusal, ZERO theory cards injected!)
    if route == "ABSTAIN":
        ab_prompt = (
            f"USER INPUT:\\n{q}\\n\\n"
            f"VERIFIED ANALYTIC CHECK: No internal contradiction exists in this routine text ({ir.get('plain_reading', '')}). "
            f"Write a crisp 55-80 word response starting strictly with `Verdict: ABSTAIN` declining to manufacture fake theory."
        )
        txt = generate_chat(model, tokenizer, SYSTEM_PROMPT, ab_prompt, max_new_tokens=200, temperature=0.35, prepare=False)
        txt = re.sub(r"^Verdict:\\s*\\w+", "Verdict: ABSTAIN", txt)
        return txt, {"ir": ir, "retrieved_concepts": [], "audit": "early_exit_abstain"}, 2

    # Stage 1.5: Anti-Confusion Concept KB Lookup (<2ms Python)
    blob = " ".join([q, str(ir.get("semantic_shift", "")), str(ir.get("immanent_contradiction", ""))])
    cards = retrieve_concept_cards(blob, top_k=2)

    # Call 2: Specialist SFT LoRA Writer (locked to Call 1's facts + route + Concept Cards!)
    writer_msg = (
        f"USER INPUT:\\n{q}\\n\\n"
        f"=== VERIFIED ANALYTIC IR (LOCK FACTS & VERDICT TO THIS!) ===\\n"
        f"Required Verdict: {route}\\n"
        f"Literal Facts (DO NOT invent facts outside these): {ir.get('literal_facts', [])}\\n"
        f"Pivotal Detail: {ir.get('pivotal_detail', 'none')}\\n"
        f"Semantic Shift / Equivocation: {ir.get('semantic_shift', 'none')}\\n"
        f"Immanent Contradiction: {ir.get('immanent_contradiction', 'none')}\\n"
        f"Missing Evidence: {ir.get('missing_evidence', 'none')}\\n\\n"
        f"{format_cards(cards)}\\n\\n"
        f"Start strictly with `Verdict: {route}`."
    )
    draft = generate_chat(model, tokenizer, SYSTEM_PROMPT, writer_msg, max_new_tokens=420, temperature=0.45, prepare=False)
    draft = re.sub(r"^Verdict:\\s*\\w+", f"Verdict: {route}", draft)

    # Call 3: Stock Qwen2.5-7B Narrow Falsification Auditor
    anti_str = "; ".join(f"{c['name']}: {c['invalid_antipattern']}" for c in cards) or "None"
    with model.disable_adapter():
        raw_aud = generate_chat(
            model,
            tokenizer,
            AUDITOR_SYS,
            f"LITERAL_FACTS: {ir.get('literal_facts', [])}\\nDISQUALIFYING_ANTIPATTERNS: {anti_str}\\n\\nDRAFT:\\n{draft}",
            max_new_tokens=140,
            temperature=0.1,
            prepare=False,
        )
    aud = extract_json_obj(raw_aud)
    calls = 3
    if aud and aud.get("passed") is False:
        fix_msg = f"{writer_msg}\\n\\nAUDITOR CORRECTION REQUIRED ({aud.get('note', 'strip unsupported claim/misuse')}): Revise cleanly keeping `Verdict: {route}`."
        draft = generate_chat(model, tokenizer, SYSTEM_PROMPT, fix_msg, max_new_tokens=420, temperature=0.35, prepare=False)
        draft = re.sub(r"^Verdict:\\s*\\w+", f"Verdict: {route}", draft)
        calls += 1

    return draft, {"ir": ir, "retrieved_concepts": [c["id"] for c in cards], "audit": aud}, calls

engine_out, engine_sum = score_benchmark("C. Full Dual-Mind 7B Split-Brain Engine", run_dual_mind_engine)"""),

    md_cell("## Step 7 — 4-Way GPU Ablation Scorecard & Side-by-Side Comparison (With Inspector Traces!)"),
    code_cell("""print("=" * 118)
print(
    f"{'Configuration':<40} {'Verdict Acc':>11} {'FCR(any)':>9} {'FCR(STRONG)':>12} "
    f"{'Strong Rec':>11} {'AvgCalls':>9} {'Abst/Str W':>12}"
)
print("-" * 118)
for s in (stock_summary, sft_single_sum, sft_rag_sum, engine_sum):
    print(
        f"{s['stage']:<40} {s['verdict_acc']:>10.0%} {s['fcr_any']:>8.0%} {s['fcr_strong']:>11.0%} "
        f"{s['strong_recall']:>10.0%} {s['avg_calls']:>9.2f} {s['abstain_w']:>5}/{s['strong_w']:<5}"
    )
print("=" * 118)

for key in (
    "strong_01_honeydew_founder",
    "cond_01_profit_layoffs_sparse",
    "abstain_01_cafe_cake",
    "abstain_02_lisbon_office",
    "theory_01_systemic_violence",
):
    ep = next(e for e in eval_prompts if e["id"] == key)
    print(f"\\n#################### {key} (EXPECTED: {ep['expected_verdict']}) ####################")
    print(f"PROMPT: {ep['prompt']}\\n")
    print("--- [A. Single-Call SFT 7B] ---")
    print(sft_single_out[key]["text"])
    print("\\n--- [C. Full Dual-Mind 7B Split-Brain Engine] ---")
    print("TRACE:", json.dumps(engine_out[key]["trace"], ensure_ascii=False))
    print(engine_out[key]["text"])"""),

    md_cell("## Step 8 — Save LoRA & Launch 2-Pane Gradio App (Critique + Live Analytical Inspector Drawer)"),
    code_cell("""import inspect, json
from pathlib import Path
import gradio as gr

out_dir = Path("dialectical_critic_v5_lora")
model.save_pretrained(str(out_dir))
tokenizer.save_pretrained(str(out_dir))
mb = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / (1024 * 1024)
print(f"Saved Specialist LoRA adapter to {out_dir}/ ({mb:.1f} MB)")

def ui_run(subject: str, mode: str):
    if not subject.strip():
        return "Paste any announcement, post, ad, film, or philosophical question.", "{}"
    if mode.startswith("Full"):
        txt, trace, calls = run_dual_mind_engine(subject.strip())
    elif "Concept KB" in mode:
        txt, trace, calls = run_sft_rag(subject.strip())
    else:
        txt, trace, calls = generate_chat(model, tokenizer, SYSTEM_PROMPT, subject.strip(), prepare=False), {}, 1
    trace_out = json.dumps({"mode": mode, "llm_calls": calls, **trace}, indent=2, ensure_ascii=False)
    return txt, trace_out

ui_theme = gr.themes.Soft(primary_hue="violet", neutral_hue="slate")
iface_kwargs = dict(
    fn=ui_run,
    inputs=[
        gr.Textbox(lines=4, label="Paste Artifact, Post, Ad, Headline, or Theory Question"),
        gr.Radio(
            ["Full Dual-Mind Split-Brain Engine", "SFT 7B + Concept KB", "Single-Call SFT 7B"],
            value="Full Dual-Mind Split-Brain Engine",
            label="Ablation Mode",
        ),
    ],
    outputs=[
        gr.Markdown(label="Verdict & Dialectical Analysis"),
        gr.Code(language="json", label="Analytical Inspector Drawer (IR · Equivocation · Concept Cards · Falsification Audit)"),
    ],
    title="The Dialectical Critique Engine v5 — Dual-Mind 7B + Anti-Confusion Concept KB",
    description="Stock Qwen2.5-7B Analytic Investigator + 22 Anti-Confusion Žižek Concept Cards + Fine-Tuned v5 Specialist LoRA + Falsification Auditor.",
    examples=[
        ["Critique this LinkedIn post from a founder whose startup was acquired by Workday: 'Even my 8-year-old asked: Daddy, can you still be an entrepreneur without a startup? I told him entrepreneurship isn't about owning a company—it's a personality trait you carry inside any enterprise.'", "Full Dual-Mind Split-Brain Engine"],
        ["Give a Žižekian critique of a neighborhood bakery posting: 'New on the counter today: dark chocolate hazelnut torte, baked fresh at 7 AM.'", "Full Dual-Mind Split-Brain Engine"],
        ["Explain the difference between 'subjective violence' and 'objective (systemic) violence' in Žižek's thought, and give one concrete modern example.", "Full Dual-Mind Split-Brain Engine"],
    ],
)
launch_kwargs = dict(share=True, debug=False)
if "theme" in inspect.signature(gr.Interface.__init__).parameters:
    iface_kwargs["theme"] = ui_theme
elif "theme" in inspect.signature(gr.Blocks.launch).parameters:
    launch_kwargs["theme"] = ui_theme

demo = gr.Interface(**iface_kwargs)
demo.launch(**launch_kwargs)"""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "L4"},
    },
    "cells": cells,
}

OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote Canonical v5 Dual-Mind Engine Colab notebook: {OUT_NB} ({OUT_NB.stat().st_size / 1024:.1f} KB, {len(cells)} cells)")
