"""Teacher-Student Synthetic SFT Dataset Generator with Deterministic Verification.

ML Engineering Rule #1 for Fine-Tuning:
80% of fine-tuning quality comes from DATASET CURATION, not hyperparameters.
Never blindly train a student model on raw LLM-generated labels — always pass synthetic
examples through deterministic business-rule validators (rejection sampling) and keep
a strict held-out eval split that the model never sees during training.

Output format:
Standard ChatML / OpenAI / Hugging Face TRL JSONL (`train.jsonl` & `eval.jsonl`):
{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from ..config import DATA_DIR, RAGConfig
from ..providers import build_llm_provider

FINETUNE_DIR = DATA_DIR / "finetune"

TRIAGE_SYSTEM_PROMPT = (
    "You are Al Noor Property Management's Dubai Maintenance Triage Classifier. "
    "Given a tenant maintenance message (with season and vendor quote in AED), "
    "output ONLY valid JSON with keys: priority (P1|P2|P3), payer (TENANT|LANDLORD), "
    "approval_tier (NONE|PM_AUTO_APPROVE|LANDLORD_WRITTEN_2_QUOTES|WORK_ORDER_3_QUOTES), "
    "sla_dispatch_hours (2|12|48), and short_reason."
)

GENERATOR_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "tenant_message": {
                "type": "STRING",
                "description": "Realistic WhatsApp/email message from a Dubai tenant mentioning the issue, month/season, and quoted AED cost.",
            },
            "quoted_cost_aed": {"type": "INTEGER"},
            "is_summer": {
                "type": "BOOLEAN",
                "description": "True if issue occurs during Dubai summer (May-October), False for winter (Nov-Apr).",
            },
            "severity_bucket": {
                "type": "STRING",
                "enum": ["EMERGENCY", "URGENT", "ROUTINE"],
            },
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
        "required": [
            "tenant_message",
            "quoted_cost_aed",
            "is_summer",
            "severity_bucket",
            "priority",
            "payer",
            "approval_tier",
            "sla_dispatch_hours",
            "short_reason",
        ],
    },
}

GENERATOR_SYSTEM_PROMPT = """You are generating synthetic training data for a Dubai property management maintenance triage model (Al Noor Property Management LLC).

STRICT BUSINESS RULES TO FOLLOW ON EVERY EXAMPLE:
1. Priority & SLA Dispatch Hours:
   - P1 (2 hours): Life safety, active water pipe burst, electrical burning smell / total power loss, gas leak, main entrance lock failure, OR complete AC failure during Dubai summer (May-October).
   - P2 (12 hours): Weak AC / single bedroom AC down, water heater failure, blocked primary toilet, furnished kitchen appliance failure, OR complete AC failure during winter (Nov-Apr).
   - P3 (48 hours): Dripping faucet, loose cabinet hinge, grout touch-up, balcony door alignment, minor repainting, shower hose, light bulbs.
2. Cost Allocation (payer):
   - quoted_cost_aed <= 500 -> TENANT (minor maintenance threshold).
   - quoted_cost_aed > 500 -> LANDLORD (major maintenance).
3. Financial Approval Tier:
   - If payer == TENANT (<= 500 AED): approval_tier = NONE.
   - If 501 <= quoted_cost_aed <= 1500: approval_tier = PM_AUTO_APPROVE.
   - If 1501 <= quoted_cost_aed <= 5000: approval_tier = LANDLORD_WRITTEN_2_QUOTES.
   - If quoted_cost_aed > 5000: approval_tier = WORK_ORDER_3_QUOTES.

Make the `tenant_message` realistic and varied: Dubai Marina / Downtown / JVC / Palm Jumeirah apartments & villas, casual WhatsApp style, occasional typos, explicit mention of the month or season AND the vendor's AED quote. Cover ALL three priorities (P1, P2, P3) and ALL four approval tiers evenly.
"""


def deterministic_validate_example(ex: dict) -> tuple[bool, str]:
    """Rejection-sampling filter: verifies teacher labels against exact Al Noor policy math.

    This guarantees 0% label noise on deterministic rules before fine-tuning!
    """
    cost = int(ex.get("quoted_cost_aed", -1))
    payer = ex.get("payer")
    tier = ex.get("approval_tier")
    priority = ex.get("priority")
    dispatch = int(ex.get("sla_dispatch_hours", -1))
    msg = str(ex.get("tenant_message", "")).strip()

    if len(msg) < 20 or cost <= 0:
        return False, "invalid message or cost"

    expected_payer = "TENANT" if cost <= 500 else "LANDLORD"
    if payer != expected_payer:
        return False, f"payer mismatch: cost={cost} expected {expected_payer}, got {payer}"

    if cost <= 500:
        expected_tier = "NONE"
    elif cost <= 1500:
        expected_tier = "PM_AUTO_APPROVE"
    elif cost <= 5000:
        expected_tier = "LANDLORD_WRITTEN_2_QUOTES"
    else:
        expected_tier = "WORK_ORDER_3_QUOTES"
    if tier != expected_tier:
        return False, f"tier mismatch: cost={cost} expected {expected_tier}, got {tier}"

    expected_dispatch = {"P1": 2, "P2": 12, "P3": 48}.get(priority)
    if dispatch != expected_dispatch:
        return False, f"dispatch mismatch: {priority} expected {expected_dispatch}h, got {dispatch}h"

    return True, "ok"


def _extract_json_array(raw: str) -> list[dict]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start == -1 or end <= start:
        raise ValueError(f"Expected JSON array, got: {raw[:200]}")
    return json.loads(cleaned[start : end + 1])


def to_sft_record(ex: dict) -> dict:
    """Format a validated example into standard OpenAI / Hugging Face TRL ChatML JSONL."""
    assistant_payload = {
        "priority": ex["priority"],
        "payer": ex["payer"],
        "approval_tier": ex["approval_tier"],
        "sla_dispatch_hours": int(ex["sla_dispatch_hours"]),
        "short_reason": ex["short_reason"],
    }
    return {
        "messages": [
            {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
            {"role": "user", "content": ex["tenant_message"]},
            {"role": "assistant", "content": json.dumps(assistant_payload, ensure_ascii=False)},
        ],
        # Metadata kept in a separate helper file (strip before uploading to OpenAI FT)
        "_meta": {
            "quoted_cost_aed": int(ex["quoted_cost_aed"]),
            "is_summer": bool(ex["is_summer"]),
        },
    }


def generate_and_validate_dataset(
    target_count: int = 32,
    eval_ratio: float = 0.25,
    seed: int = 42,
    out_dir: Path = FINETUNE_DIR,
) -> dict[str, object]:
    """Generate synthetic UAE maintenance triage examples via Teacher LLM, validate, and split."""
    cfg = RAGConfig.from_env()
    llm = build_llm_provider(cfg)
    if llm.name == "mock":
        raise RuntimeError(
            "Dataset generation requires a live Teacher LLM (set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    accepted: list[dict] = []
    rejected_reasons: list[str] = []
    seen_msgs: set[str] = set()

    # Generate in clean batches of 16 so outputs never truncate and stay diverse
    batch_themes = [
        "Focus on AC failures (both summer May-Oct P1 and winter Nov-Apr P2), water pipe bursts, electrical burning smells, and main lockouts across varied AED quotes (250 to 8500 AED).",
        "Focus on water heaters, weak single-room AC, blocked toilets, furnished appliances, dripping taps, loose cabinet hinges, shower hoses, and balcony doors across varied AED quotes (150 to 7200 AED).",
        "Include tricky boundary cases near AED 500 (e.g., AED 480 vs AED 520), AED 1500 (AED 1450 vs AED 1600), AED 5000 (AED 4900 vs AED 5400), plus realistic typos and casual Dubai WhatsApp phrasing.",
        "Focus on Palm Jumeirah villas, Downtown Emaar towers, JVC apartments, and Business Bay studios — gas leaks, total power outages, weak bedroom cooling, cracked tiles, and broken dishwashers/ovens across all seasons.",
        "Focus on short frantic tenant messages (1-2 sentences) and polite landlord-copied emails covering all 3 priorities (P1, P2, P3) and all 4 approval tiers evenly.",
    ]

    max_batches = max(6, (target_count // 10) + 4)
    batch_idx = 0
    while len(accepted) < target_count and batch_idx < max_batches:
        if batch_idx > 0:
            import time
            time.sleep(2.0)
        need = min(15, (target_count - len(accepted)) + 3)
        theme = batch_themes[batch_idx % len(batch_themes)]
        prompt = (
            f"Generate {need} distinct, realistic Dubai tenant maintenance triage examples.\n"
            f"Batch guidance: {theme}\n"
            "Ensure every message explicitly mentions the AED quote amount and month/season when relevant."
        )
        try:
            res = llm.generate(
                GENERATOR_SYSTEM_PROMPT,
                prompt,
                temperature=0.7,
                json_mode=True,
                response_schema=GENERATOR_SCHEMA,
            )
            items = _extract_json_array(res.text)
        except RuntimeError as exc:
            rejected_reasons.append(f"batch_{batch_idx}_error: {str(exc)[:80]}")
            batch_idx += 1
            continue
        for ex in items:
            ok, reason = deterministic_validate_example(ex)
            msg_key = str(ex.get("tenant_message", "")).strip().lower()
            if not ok:
                rejected_reasons.append(reason)
                continue
            if msg_key in seen_msgs:
                rejected_reasons.append("duplicate")
                continue
            seen_msgs.add(msg_key)
            accepted.append(ex)
        batch_idx += 1

    if not accepted:
        raise RuntimeError(
            f"Teacher LLM returned 0 valid examples ({len(rejected_reasons)} errors/rejections: "
            f"{rejected_reasons[:2]}). Existing train.jsonl/eval.jsonl were NOT overwritten. "
            f"Try `--local-synthetic` for instant zero-quota realistic UAE dataset generation."
        )

    rng = random.Random(seed)
    rng.shuffle(accepted)
    n_eval = max(6, int(round(len(accepted) * eval_ratio)))
    eval_items = accepted[:n_eval]
    train_items = accepted[n_eval:]

    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"
    raw_path = out_dir / "curated_all.json"

    # Write clean standard SFT JSONL (messages-only — directly ready for OpenAI/Unsloth/TRL!)
    train_path.write_text(
        "\n".join(json.dumps({"messages": to_sft_record(x)["messages"]}, ensure_ascii=False) for x in train_items)
        + "\n",
        encoding="utf-8",
    )
    eval_path.write_text(
        "\n".join(json.dumps({"messages": to_sft_record(x)["messages"]}, ensure_ascii=False) for x in eval_items)
        + "\n",
        encoding="utf-8",
    )
    raw_path.write_text(
        json.dumps({"train": train_items, "eval": eval_items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Class balance telemetry (critical ML check!)
    priority_dist = {p: sum(1 for x in accepted if x["priority"] == p) for p in ("P1", "P2", "P3")}
    payer_dist = {p: sum(1 for x in accepted if x["payer"] == p) for p in ("TENANT", "LANDLORD")}

    return {
        "teacher_model": f"{llm.name}:{llm.model}",
        "total_accepted": len(accepted),
        "total_rejected_by_validator": len(rejected_reasons),
        "train_examples": len(train_items),
        "eval_examples": len(eval_items),
        "priority_distribution": priority_dist,
        "payer_distribution": payer_dist,
        "train_path": str(train_path),
        "eval_path": str(eval_path),
    }


def generate_local_curated_dataset(
    target_count: int = 160,
    eval_ratio: float = 0.20,
    seed: int = 42,
    out_dir: Path = FINETUNE_DIR,
) -> dict[str, object]:
    """Generate a rich, realistic, 100%-validated Dubai maintenance triage SFT dataset offline.

    Produces diverse WhatsApp/email messages across Dubai communities, seasons, typos,
    and AED boundary cases (<=500, 501-1500, 1501-5000, >5000) with zero label noise —
    ideal for running a clean QLoRA experiment on Google Colab without API rate limits.
    """
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    communities = [
        "Marina Gate in Dubai Marina", "Burj Vista in Downtown Dubai",
        "Shoreline Apartments on Palm Jumeirah", "JVC District 12",
        "Executive Towers in Business Bay", "Dubai Hills Park Heights",
        "JBR Sadaf 4", "Arabian Ranches 2 villa", "Creek Harbour Tower 2",
        "DIFC Index Tower", "Damac Hills villa", "Greens Al Thayyal",
    ]
    openers = [
        "Hi Al Noor team,", "Hello,", "Urgent help needed —", "Salam,",
        "Good morning,", "Hey property manager,", "Dear Al Noor maintenance,",
        "Quick issue in our unit:", "Hi, please assist ASAP:", "",
    ]
    quote_phrasings = [
        "The technician quoted AED {cost}.",
        "Vendor sent an estimate of {cost} AED.",
        "Contractor asked for AED {cost} to fix it.",
        "Repair quote came back at Dhs {cost}.",
        "MEP company quoted {cost} dirhams for parts and labor.",
        "Handyman quoted AED {cost} total.",
    ]
    summer_months = ["May", "June", "July", "August", "September", "October", "summer"]
    winter_months = ["November", "December", "January", "February", "March", "April", "winter"]

    # Scenarios: (priority, is_summer_required_or_none, descriptions, reason_template)
    scenarios: list[tuple[str, bool | None, list[str], str]] = [
        # P1 — Emergency (2h dispatch)
        ("P1", True, [
            "the AC completely stopped cooling in our apartment and it is boiling hot",
            "total AC breakdown across the whole flat, thermostat is dead and no cold air at all",
            "our central AC compressor died completely, the entire unit is 36C inside",
            "complete air conditioning failure in living room and bedrooms, unbearable heat",
        ], "Complete AC failure during Dubai summer (May-Oct) is P1 Emergency (2h dispatch)."),
        ("P1", None, [
            "a main water pipe under the kitchen sink burst and water is spraying everywhere",
            "active water pipe burst in the ceiling, flooding the hallway floor right now",
            "major plumbing leak with water pouring from the bathroom pipe onto the parquet",
        ], "Active water pipe burst causing property damage is P1 Emergency (2h dispatch)."),
        ("P1", None, [
            "there is a strong electrical burning smell coming from the main DB breaker panel",
            "total power outage inside the apartment and sparks came from the kitchen switch",
            "we smell burning plastic near the electrical distribution board and all lights went out",
        ], "Electrical burning smell / total power loss is life-safety P1 Emergency (2h dispatch)."),
        ("P1", None, [
            "we smell a strong gas leak near the kitchen stove line and shut the valve",
            "the main entrance door lock jammed completely and we cannot lock or secure the apartment",
            "front door smart lock snapped and the apartment cannot be locked at night",
        ], "Gas leak or main entrance lock failure is life-safety/security P1 Emergency (2h dispatch)."),

        # P2 — Urgent (12h dispatch)
        ("P2", False, [
            "our AC stopped cooling completely this {month}, though the weather is cool outside",
            "central AC unit is not turning on at all during {month}",
            "complete AC failure in the flat during {month}",
        ], "AC failure during Dubai winter (Nov-Apr) is P2 Urgent (12h dispatch)."),
        ("P2", None, [
            "only the guest bedroom AC is blowing weak warm air while living room AC works fine",
            "AC cooling is weak in the second bedroom only, main rooms are okay",
            "the water heater stopped working and there is no hot water in the bathroom",
            "electric water heater element failed — cold water only for showers",
            "the primary bathroom toilet is completely blocked and will not flush",
            "the built-in dishwasher in our furnished unit stopped draining water",
            "the built-in kitchen oven in our furnished apartment stopped heating up",
            "built-in fridge in our furnished flat stopped cooling properly",
        ], "Partial essential service or furnished appliance failure is P2 Urgent (12h dispatch)."),

        # P3 — Routine (48h dispatch)
        ("P3", None, [
            "the kitchen faucet has a slow drip every few seconds",
            "one of the kitchen cabinet hinges came loose and needs tightening",
            "bathroom shower grout has minor cracks and needs a touch-up",
            "the balcony sliding door is slightly misaligned and stiff to slide",
            "the handheld shower hose in the guest bathroom is leaking slightly and needs replacing",
            "two recessed spotlight bulbs in the corridor burned out",
            "minor scuff marks and small repainting touch-up requested on hallway wall",
            "a bedroom door handle is loose and wobbling",
        ], "Non-urgent cosmetic or minor functional issue is P3 Routine (48h dispatch)."),
    ]

    # Balanced cost buckets across all 4 Al Noor approval tiers (including tricky boundaries!)
    cost_buckets = [
        [150, 220, 280, 350, 420, 480, 495, 500],          # TENANT / NONE (<= 500)
        [520, 650, 850, 980, 1150, 1350, 1480, 1500],      # LANDLORD / PM_AUTO_APPROVE (501-1500)
        [1550, 1850, 2200, 2750, 3200, 3900, 4600, 5000],  # LANDLORD / LANDLORD_WRITTEN_2_QUOTES (1501-5000)
        [5200, 5800, 6400, 7200, 8500, 9400],              # LANDLORD / WORK_ORDER_3_QUOTES (> 5000)
    ]

    scenarios_by_prio: dict[str, list[tuple[str, bool | None, list[str], str]]] = {"P1": [], "P2": [], "P3": []}
    for sc in scenarios:
        scenarios_by_prio[sc[0]].append(sc)

    accepted: list[dict] = []
    seen: set[str] = set()
    attempts = 0
    while len(accepted) < target_count and attempts < target_count * 12:
        attempts += 1
        target_prio = ("P1", "P2", "P3")[len(accepted) % 3]
        priority, summer_req, descs, reason_base = rng.choice(scenarios_by_prio[target_prio])
        if summer_req is True:
            is_summer = True
            month = rng.choice(summer_months)
        elif summer_req is False:
            is_summer = False
            month = rng.choice(winter_months)
        else:
            is_summer = rng.choice([True, False])
            month = rng.choice(summer_months if is_summer else winter_months)

        # Realistic cost distribution while ensuring all 4 tiers are well represented
        if priority == "P3":
            bucket_idx = rng.choices([0, 1, 2], weights=[65, 25, 10])[0]
        elif priority == "P2":
            bucket_idx = rng.choices([0, 1, 2, 3], weights=[20, 35, 30, 15])[0]
        else:
            bucket_idx = rng.choices([0, 1, 2, 3], weights=[15, 25, 35, 25])[0]
        cost = rng.choice(cost_buckets[bucket_idx])

        desc = rng.choice(descs).format(month=month)
        opener = rng.choice(openers)
        comm = rng.choice(communities)
        q_str = rng.choice(quote_phrasings).format(cost=f"{cost:,}" if rng.random() < 0.4 else str(cost))
        month_phrase = "" if "{month}" in desc or month.lower() in desc.lower() else f" (reported in {month})"

        msg = f"{opener} In {comm}, {desc}{month_phrase}. {q_str}".strip()
        msg = re.sub(r"\s+", " ", msg)
        if msg.lower() in seen:
            continue
        seen.add(msg.lower())

        payer = "TENANT" if cost <= 500 else "LANDLORD"
        if cost <= 500:
            tier = "NONE"
            cost_note = f"Cost AED {cost} <= AED 500 -> Tenant responsibility."
        elif cost <= 1500:
            tier = "PM_AUTO_APPROVE"
            cost_note = f"Cost AED {cost} (501-1500) -> Landlord pays, PM auto-approves."
        elif cost <= 5000:
            tier = "LANDLORD_WRITTEN_2_QUOTES"
            cost_note = f"Cost AED {cost} (1501-5000) -> Landlord pays, written approval + 2 quotes."
        else:
            tier = "WORK_ORDER_3_QUOTES"
            cost_note = f"Cost AED {cost} (>5000) -> Landlord pays, 3 quotes + signed Work Order."

        dispatch = {"P1": 2, "P2": 12, "P3": 48}[priority]
        ex = {
            "tenant_message": msg,
            "quoted_cost_aed": cost,
            "is_summer": is_summer,
            "priority": priority,
            "payer": payer,
            "approval_tier": tier,
            "sla_dispatch_hours": dispatch,
            "short_reason": f"{reason_base} {cost_note}",
        }
        ok, err = deterministic_validate_example(ex)
        if not ok:
            raise AssertionError(f"Internal generator bug: {err}")
        accepted.append(ex)

    rng.shuffle(accepted)
    n_eval = max(20, int(round(len(accepted) * eval_ratio)))
    eval_items = accepted[:n_eval]
    train_items = accepted[n_eval:]

    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"
    raw_path = out_dir / "curated_all.json"

    train_path.write_text(
        "\n".join(json.dumps({"messages": to_sft_record(x)["messages"]}, ensure_ascii=False) for x in train_items)
        + "\n",
        encoding="utf-8",
    )
    eval_path.write_text(
        "\n".join(json.dumps({"messages": to_sft_record(x)["messages"]}, ensure_ascii=False) for x in eval_items)
        + "\n",
        encoding="utf-8",
    )
    raw_path.write_text(
        json.dumps({"train": train_items, "eval": eval_items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    priority_dist = {p: sum(1 for x in accepted if x["priority"] == p) for p in ("P1", "P2", "P3")}
    payer_dist = {p: sum(1 for x in accepted if x["payer"] == p) for p in ("TENANT", "LANDLORD")}
    tier_dist = {
        t: sum(1 for x in accepted if x["approval_tier"] == t)
        for t in ("NONE", "PM_AUTO_APPROVE", "LANDLORD_WRITTEN_2_QUOTES", "WORK_ORDER_3_QUOTES")
    }
    return {
        "source": "local_curated_deterministic_generator",
        "total_accepted": len(accepted),
        "train_examples": len(train_items),
        "eval_examples": len(eval_items),
        "priority_distribution": priority_dist,
        "payer_distribution": payer_dist,
        "tier_distribution": tier_dist,
        "train_path": str(train_path),
        "eval_path": str(eval_path),
    }
