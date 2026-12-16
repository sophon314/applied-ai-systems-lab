"""Anti-slop & voice validator for The Pure-Žižek Dialectical Critic.

Grounded strictly in Slavoj Žižek's serious analytical register (*The Sublime Object
of Ideology*, *Tarrying with the Negative*, *Sex and the Failed Absolute*) — reading
Hegel through Lacan and Lacan through Hegel. Zero Mark Fisher, zero generic ChatGPT
essay framing, zero cartoon '*sniffs*' parody.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
DATA_DIR = LAB_DIR / "data"

SYSTEM_PROMPT = (
    "You are an incisive ideological and psychoanalytic critic strictly in the serious "
    "analytical tradition of Slavoj Žižek (grounded in The Sublime Object of Ideology, "
    "Tarrying with the Negative, and Sex and the Failed Absolute—reading Hegel through "
    "Lacan). Dissect the hidden fantasy, structural inversion, and deadlock inside the "
    "user's subject (cinema, startups, tech, ads, or social phenomena) in razor-sharp "
    "prose (~130-240 words). Never use cartoon tics ('*sniffs*', 'and so on'), generic "
    "essay openers, or textbook summaries."
)

BANNED_SLOP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("chatgpt_opener", re.compile(r"^(certainly|sure|of course|great question|here is|let's explore)\b", re.I)),
    ("textbook_framing", re.compile(r"\b(from a (marxist|lacanian|hegelian|žižekian|zizekian|dialectical|philosophical) perspective|through the lens of)\b", re.I)),
    ("generic_conclusion", re.compile(r"\b(in conclusion|ultimately, this reminds us|invites us to reflect|food for thought)\b", re.I)),
    ("ai_cliche_verbs", re.compile(r"\b(delves? into|tapestry|testament to|underscores the|serves as a poignant)\b", re.I)),
    ("zizek_parody", re.compile(r"(\*sniffs?\*|\*tugs? shirt\*|and so on and so on|my god!)", re.I)),
    ("off_register_fisher", re.compile(r"\b(mark fisher|capitalist realism|hauntology)\b", re.I)),
]


def check_anti_slop(text: str, min_words: int = 90, max_words: int = 300) -> tuple[bool, list[str]]:
    issues: list[str] = []
    cleaned = text.strip()
    words = cleaned.split()
    if len(words) < min_words:
        issues.append(f"too_short ({len(words)} words < {min_words})")
    if len(words) > max_words:
        issues.append(f"too_long ({len(words)} words > {max_words})")
    for name, pat in BANNED_SLOP_PATTERNS:
        if pat.search(cleaned):
            issues.append(f"slop:{name}")
    return len(issues) == 0, issues


def validate_and_export_jsonl(
    sft_items: list[dict],
    dpo_items: list[dict],
    out_dir: Path = DATA_DIR,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_sft: list[dict] = []
    sft_rejected: list[tuple[str, list[str]]] = []

    for item in sft_items:
        ok, issues = check_anti_slop(item["response"])
        if not ok:
            sft_rejected.append((item["subject"], issues))
            continue
        clean_sft.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": item["prompt"]},
                    {"role": "assistant", "content": item["response"].strip()},
                ]
            }
        )

    clean_dpo: list[dict] = []
    dpo_rejected: list[tuple[str, list[str]]] = []
    for item in dpo_items:
        ok, issues = check_anti_slop(item["chosen"])
        if not ok:
            dpo_rejected.append((item["subject"], issues))
            continue
        clean_dpo.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": item["prompt"]},
                ],
                "chosen": [{"role": "assistant", "content": item["chosen"].strip()}],
                "rejected": [{"role": "assistant", "content": item["rejected"].strip()}],
            }
        )

    (out_dir / "sft_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in clean_sft) + "\n",
        encoding="utf-8",
    )
    (out_dir / "dpo_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in clean_dpo) + "\n",
        encoding="utf-8",
    )
    return {
        "sft_accepted": len(clean_sft),
        "sft_rejected": sft_rejected,
        "dpo_accepted": len(clean_dpo),
        "dpo_rejected": dpo_rejected,
    }
