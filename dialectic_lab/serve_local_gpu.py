"""Run the Dual-Mind 7B Split-Brain Dialectical Critique Engine + 2-Pane Gradio UI locally on an 8 GB+ NVIDIA GPU (e.g. RTX 3060 Ti).

VRAM Footprint (~5.8 GB total on RTX 3060 Ti 8 GB):
  - Qwen2.5-7B-Instruct 4-bit NF4 base weights : ~4.5 GB
  - Specialist v5 Multi-Task SFT LoRA adapter  : ~0.16 GB
  - 2048-token KV cache + CUDA context         : ~1.1 GB

Usage on your RTX 3060 Ti PC:
  pip install -U unsloth gradio
  python dialectic_lab/serve_local_gpu.py --lora ./dialectical_critic_v5_lora
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve Dual-Mind 7B Split-Brain Engine on local GPU (RTX 3060 Ti 8GB+)")
    ap.add_argument("--lora", required=True, help="Path to downloaded dialectical_critic_v5_lora folder")
    ap.add_argument("--base-model", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="Create a public *.gradio.live tunnel")
    args = ap.parse_args()

    import torch
    import unsloth  # noqa: F401 — must be imported before peft/transformers
    from peft import PeftModel
    from unsloth import FastLanguageModel
    import gradio as gr

    from dialectic_lab.engine.retriever import format_knowledge_pack, retrieve_book_passages, retrieve_concept_cards
    from dialectic_lab.factory.fill_canon_gaps import CANONICAL_SYSTEM_PROMPT

    print(f"Loading 4-bit base model {args.base_model} + LoRA {args.lora} onto {torch.cuda.get_device_name(0)}...")
    base_model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    model = PeftModel.from_pretrained(base_model, args.lora)
    model.generation_config.max_length = None
    FastLanguageModel.for_inference(model)

    INVESTIGATOR_SYS = (
        "You are Stage 1 (Analytic Source & Equivocation Investigator). Use ZERO Lacanian/Hegelian jargon. "
        "Return ONLY valid JSON with keys: route (STRONG|CONDITIONAL|ABSTAIN|THEORY — NEVER pick THEORY when a concrete post/ad/notice is quoted!), "
        "literal_facts (list of strings), pivotal_detail, semantic_shift, immanent_contradiction, missing_evidence, plain_reading."
    )
    AUDITOR_SYS = (
        "You are a Narrow Falsification Auditor. Return ONLY valid JSON: "
        '{"fact_lock_ok": true/false, "concept_fidelity_ok": true/false, "passed": true/false, "note": "short reason"}. '
        "Philosophical terms ('quilting point', 'symbolic mandate') and illustrative examples on THEORY questions are 100% ALLOWED — "
        "fail ONLY if the draft fabricates fake quotes/numbers/events attributed to the input artifact or violates DISQUALIFYING_ANTIPATTERNS."
    )

    def gen(sys_msg: str, usr_msg: str, max_tokens: int = 420, temp: float = 0.45) -> str:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=(temp > 0.05),
                temperature=max(temp, 0.05),
                top_p=0.9,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def parse_json(raw: str) -> dict:
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
        m = re.search(r"\{.*\}", s, re.S)
        try:
            return json.loads(m.group(0) if m else s)
        except Exception:
            return {}

    def run_engine(q: str, mode: str) -> tuple[str, str]:
        if not q.strip():
            return "Paste an input above.", "{}"
        if mode == "Single-Call SFT 7B":
            return gen(CANONICAL_SYSTEM_PROMPT, q.strip()), json.dumps({"mode": mode, "llm_calls": 1}, indent=2)

        with model.disable_adapter():
            ir = parse_json(gen(INVESTIGATOR_SYS, f"INPUT:\n{q.strip()}", max_tokens=320, temp=0.1))
        route = str(ir.get("route", "CONDITIONAL")).upper()
        is_none = lambda v: str(v or "none").strip().lower() in {"none", "n/a", "", "null"}
        if route == "THEORY" and is_none(ir.get("pivotal_detail")) and is_none(ir.get("semantic_shift")) and is_none(ir.get("immanent_contradiction")) and re.search(r"['\"]", q):
            route = "ABSTAIN"

        if route == "ABSTAIN":
            ab = gen(
                CANONICAL_SYSTEM_PROMPT,
                f"USER INPUT:\n{q}\n\nVERIFIED ANALYTIC CHECK: Routine notice with zero internal contradiction ({ir.get('plain_reading','')}). Write a crisp 55-80w refusal starting with `Verdict: ABSTAIN`.",
                max_tokens=200,
                temp=0.35,
            )
            return ab, json.dumps({"mode": mode, "llm_calls": 2, "ir": ir, "audit": "early_exit_abstain"}, indent=2, ensure_ascii=False)

        blob = " ".join([q, str(ir.get("semantic_shift", "")), str(ir.get("immanent_contradiction", ""))])
        cards = retrieve_concept_cards(blob, top_k=2)
        books = retrieve_book_passages(blob, top_k=2)
        kb = format_knowledge_pack(cards, books)

        w_msg = (
            f"USER INPUT:\n{q}\n\n=== VERIFIED ANALYTIC IR ===\nRequired Verdict: {route}\n"
            f"Literal Facts: {ir.get('literal_facts', [])}\nPivotal Detail: {ir.get('pivotal_detail', 'none')}\n"
            f"Semantic Shift: {ir.get('semantic_shift', 'none')}\nImmanent Contradiction: {ir.get('immanent_contradiction', 'none')}\n"
            f"Missing Evidence: {ir.get('missing_evidence', 'none')}\n\n{kb}\n\nStart strictly with `Verdict: {route}`."
        )
        draft = re.sub(r"^Verdict:\s*\w+", f"Verdict: {route}", gen(CANONICAL_SYSTEM_PROMPT, w_msg))

        anti = "; ".join(f"{c['name']}: {c['invalid_antipattern']}" for c in cards) or "None"
        with model.disable_adapter():
            aud = parse_json(gen(AUDITOR_SYS, f"REQUIRED_ROUTE: {route}\nLITERAL_FACTS: {ir.get('literal_facts', [])}\nDISQUALIFYING_ANTIPATTERNS: {anti}\n\nDRAFT:\n{draft}", max_tokens=140, temp=0.1))

        calls = 3
        if aud and aud.get("passed") is False:
            draft = re.sub(r"^Verdict:\s*\w+", f"Verdict: {route}", gen(CANONICAL_SYSTEM_PROMPT, f"{w_msg}\n\nAUDITOR FIX ({aud.get('note','')}): Revise cleanly keeping `Verdict: {route}`.", temp=0.35))
            calls += 1

        trace = {"mode": mode, "llm_calls": calls, "ir": ir, "retrieved_concepts": [c["id"] for c in cards], "audit": aud}
        return draft, json.dumps(trace, indent=2, ensure_ascii=False)

    ui_theme = gr.themes.Soft(primary_hue="violet", neutral_hue="slate")
    iface_kwargs = dict(
        fn=run_engine,
        inputs=[
            gr.Textbox(lines=4, label="Paste Artifact, Post, Ad, Headline, or Theory Question"),
            gr.Radio(["Full Dual-Mind Split-Brain Engine", "Single-Call SFT 7B"], value="Full Dual-Mind Split-Brain Engine", label="Mode"),
        ],
        outputs=[
            gr.Markdown(label="Verdict & Dialectical Analysis"),
            gr.Code(language="json", label="Analytical Inspector Drawer (IR · Equivocation · Concept Cards · Audit)"),
        ],
        title="The Dialectical Critique Engine v5 — Local RTX GPU Server (Qwen2.5-7B 4-bit + SFT LoRA)",
    )
    launch_kwargs = dict(server_name="0.0.0.0", server_port=args.port, share=args.share)
    if "theme" in inspect.signature(gr.Interface.__init__).parameters:
        iface_kwargs["theme"] = ui_theme
    elif "theme" in inspect.signature(gr.Blocks.launch).parameters:
        launch_kwargs["theme"] = ui_theme

    gr.Interface(**iface_kwargs).launch(**launch_kwargs)


if __name__ == "__main__":
    main()
