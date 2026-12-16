"""Local Hands-On Model Distillation Experiment (Runs Live on Intel Mac CPU).

What this proves live without needing a GPU cluster:
1. Take the Teacher-generated & deterministically validated `train.jsonl` split.
2. Train a tiny, 100% local Neuro-Symbolic Student right on your laptop CPU:
   - Neural leg: Local 384-dim ONNX embeddings (`paraphrase-multilingual-MiniLM-L12-v2`)
     + L2-regularized linear classification head trained via closed-form ridge regression
     on `train.jsonl` to predict maintenance priority (P1 / P2 / P3) from raw messy text!
   - Symbolic leg: Deterministic Python parser extracts the AED quote & applies exact
     Al Noor financial rules (`payer` + `approval_tier` + `sla_dispatch_hours`).
3. Evaluate BOTH the **Local Distilled Student** and the **Cloud Gemini Teacher** on
   the exact same held-out `eval.jsonl` split and compare Accuracy, Latency, and Cost!
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from ..config import RAGConfig
from ..providers import (
    OnnxLocalEmbeddingProvider,
    build_llm_provider,
)
from .dataset_gen import FINETUNE_DIR, TRIAGE_SYSTEM_PROMPT

PRIORITIES = ("P1", "P2", "P3")
SUMMER_MONTHS_RE = re.compile(r"\b(may|jun|june|jul|july|aug|august|sep|sept|september|oct|october|summer)\b", re.I)
WINTER_MONTHS_RE = re.compile(r"\b(nov|november|dec|december|jan|january|feb|february|mar|march|apr|april|winter)\b", re.I)
AED_RE = re.compile(
    r"(?:AED|Dhs?\.?)\s*([0-9][0-9,]{1,6})|([0-9][0-9,]{1,6})\s*(?:AED|dirhams?|dhs?)",
    re.I,
)

TEACHER_EVAL_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "priority": {"type": "STRING", "enum": ["P1", "P2", "P3"]},
        "payer": {"type": "STRING", "enum": ["TENANT", "LANDLORD"]},
        "approval_tier": {
            "type": "STRING",
            "enum": [
                "NONE",
                "PM_AUTO_APPROVE",
                "LANDLORD_WRITTEN_2_QUOTES",
                "WORK_ORDER_3_QUOTES",
            ],
        },
        "sla_dispatch_hours": {"type": "INTEGER"},
        "short_reason": {"type": "STRING"},
    },
    "required": ["priority", "payer", "approval_tier", "sla_dispatch_hours", "short_reason"],
}


@dataclass
class DistillBenchmarkRow:
    model_label: str
    residency: str
    train_ms: float
    avg_infer_ms: float
    priority_acc: float
    payer_tier_acc: float
    exact_all_acc: float
    est_cost_per_10k: str


def _load_jsonl_split(path: Path) -> list[tuple[str, dict]]:
    if not path.exists():
        raise RuntimeError(f"Dataset not found at {path}. Run `python3 cli.py ft-generate` first.")
    rows: list[tuple[str, dict]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        msgs = rec["messages"]
        user_msg = next(m["content"] for m in msgs if m["role"] == "user")
        label = json.loads(next(m["content"] for m in msgs if m["role"] == "assistant"))
        rows.append((user_msg, label))
    return rows


def _extract_aed_amount(text: str) -> int | None:
    m = AED_RE.search(text)
    if not m:
        return None
    raw = (m.group(1) or m.group(2) or "").replace(",", "")
    try:
        return int(raw)
    except ValueError:
        return None


def _symbolic_financial_rules(cost: int | None, priority: str) -> dict:
    dispatch = {"P1": 2, "P2": 12, "P3": 48}[priority]
    if cost is None:
        return {"payer": "LANDLORD", "approval_tier": "PM_AUTO_APPROVE", "sla_dispatch_hours": dispatch}
    if cost <= 500:
        return {"payer": "TENANT", "approval_tier": "NONE", "sla_dispatch_hours": dispatch}
    if cost <= 1500:
        return {"payer": "LANDLORD", "approval_tier": "PM_AUTO_APPROVE", "sla_dispatch_hours": dispatch}
    if cost <= 5000:
        return {"payer": "LANDLORD", "approval_tier": "LANDLORD_WRITTEN_2_QUOTES", "sla_dispatch_hours": dispatch}
    return {"payer": "LANDLORD", "approval_tier": "WORK_ORDER_3_QUOTES", "sla_dispatch_hours": dispatch}


class LocalDistilledTriageStudent:
    """Tiny local student: ONNX multilingual embeddings + Ridge-trained linear head + symbolic cost rules."""

    def __init__(self, embedder: OnnxLocalEmbeddingProvider, l2_reg: float = 0.5) -> None:
        self.embedder = embedder
        self.l2_reg = l2_reg
        self._weights = None  # shape (D + 3, 3)

    def _featurize(self, texts: list[str]):
        import numpy as np

        embs = np.array(self.embedder.embed_documents(texts), dtype=np.float32)
        # Add 2 lightweight domain signal features (summer/winter cue) + bias term
        extras = []
        for t in texts:
            is_sum = 1.0 if SUMMER_MONTHS_RE.search(t) else 0.0
            is_win = 1.0 if WINTER_MONTHS_RE.search(t) else 0.0
            extras.append([is_sum, is_win, 1.0])
        return np.hstack([embs, np.array(extras, dtype=np.float32)])

    def fit(self, train_rows: list[tuple[str, dict]]) -> float:
        import numpy as np

        t0 = time.perf_counter()
        texts = [t for t, _ in train_rows]
        X = self._featurize(texts)
        Y = np.zeros((len(train_rows), len(PRIORITIES)), dtype=np.float32)
        for i, (_, lbl) in enumerate(train_rows):
            Y[i, PRIORITIES.index(lbl["priority"])] = 1.0

        # Closed-form L2-regularized linear head: W = (X^T X + lambda*I)^-1 X^T Y
        d = X.shape[1]
        reg = self.l2_reg * np.eye(d, dtype=np.float32)
        reg[-1, -1] = 0.0  # Don't regularize bias
        self._weights = np.linalg.solve(X.T @ X + reg, X.T @ Y)
        return round((time.perf_counter() - t0) * 1000, 1)

    def predict(self, text: str) -> tuple[dict, float]:
        import numpy as np

        t0 = time.perf_counter()
        x = self._featurize([text])[0]
        logits = x @ self._weights
        priority = PRIORITIES[int(np.argmax(logits))]
        cost = _extract_aed_amount(text)
        fin = _symbolic_financial_rules(cost, priority)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {"priority": priority, **fin}, elapsed_ms


def run_distillation_benchmark(
    data_dir: Path = FINETUNE_DIR,
    include_cloud_teacher: bool = True,
) -> tuple[list[DistillBenchmarkRow], list[dict]]:
    train_rows = _load_jsonl_split(data_dir / "train.jsonl")
    eval_rows = _load_jsonl_split(data_dir / "eval.jsonl")

    cfg = RAGConfig.from_env()
    embedder = OnnxLocalEmbeddingProvider(cfg.onnx_embed_model)
    student = LocalDistilledTriageStudent(embedder=embedder)
    train_ms = student.fit(train_rows)

    # 1. Evaluate Local Distilled Student on held-out eval.jsonl
    s_prio_ok = 0
    s_fin_ok = 0
    s_all_ok = 0
    s_latencies: list[float] = []
    student_cases: list[dict] = []

    for msg, truth in eval_rows:
        pred, ms = student.predict(msg)
        s_latencies.append(ms)
        p_ok = pred["priority"] == truth["priority"]
        f_ok = (pred["payer"] == truth["payer"]) and (pred["approval_tier"] == truth["approval_tier"])
        a_ok = p_ok and f_ok and (pred["sla_dispatch_hours"] == truth["sla_dispatch_hours"])
        s_prio_ok += int(p_ok)
        s_fin_ok += int(f_ok)
        s_all_ok += int(a_ok)
        student_cases.append(
            {
                "msg": msg[:75] + ("..." if len(msg) > 75 else ""),
                "truth": f"{truth['priority']}/{truth['payer']}/{truth['approval_tier']}",
                "student": f"{pred['priority']}/{pred['payer']}/{pred['approval_tier']}",
                "ok": a_ok,
                "ms": round(ms, 1),
            }
        )

    n = len(eval_rows)
    results = [
        DistillBenchmarkRow(
            model_label="Local Distilled Student (ONNX+Linear+Rules)",
            residency="100% Local CPU",
            train_ms=train_ms,
            avg_infer_ms=round(sum(s_latencies) / n, 1),
            priority_acc=s_prio_ok / n,
            payer_tier_acc=s_fin_ok / n,
            exact_all_acc=s_all_ok / n,
            est_cost_per_10k="~$0.00 (local)",
        )
    ]

    # 2. Optional: Evaluate Cloud Gemini Teacher on the exact same held-out eval.jsonl
    if include_cloud_teacher:
        llm = build_llm_provider(cfg)
        if llm.name != "mock":
            t_prio_ok = 0
            t_fin_ok = 0
            t_all_ok = 0
            t_latencies: list[float] = []
            for idx, (msg, truth) in enumerate(eval_rows):
                if idx > 0:
                    time.sleep(1.5)  # Gentle pacing for free-tier RPM
                t0 = time.perf_counter()
                res = llm.generate(
                    TRIAGE_SYSTEM_PROMPT,
                    msg,
                    temperature=0.0,
                    json_mode=True,
                    response_schema=TEACHER_EVAL_SCHEMA,
                )
                ms = (time.perf_counter() - t0) * 1000
                t_latencies.append(ms)
                pred = json.loads(res.text)
                p_ok = pred["priority"] == truth["priority"]
                f_ok = (pred["payer"] == truth["payer"]) and (
                    pred["approval_tier"] == truth["approval_tier"]
                )
                a_ok = p_ok and f_ok and (int(pred["sla_dispatch_hours"]) == int(truth["sla_dispatch_hours"]))
                t_prio_ok += int(p_ok)
                t_fin_ok += int(f_ok)
                t_all_ok += int(a_ok)

            results.append(
                DistillBenchmarkRow(
                    model_label=f"Cloud Teacher ({llm.model})",
                    residency="Cloud API",
                    train_ms=0.0,
                    avg_infer_ms=round(sum(t_latencies) / n, 1),
                    priority_acc=t_prio_ok / n,
                    payer_tier_acc=t_fin_ok / n,
                    exact_all_acc=t_all_ok / n,
                    est_cost_per_10k="~$2-$15 / 10k",
                )
            )

    return results, student_cases
