"""Fill the 7 missing middle-period Žižek canon concepts (1997-2014) and separate THEORY vs STRONG/CONDITIONAL/ABSTAIN modes cleanly."""

from __future__ import annotations

import concurrent.futures
import json
import random
import re
import sys
import threading
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/Users/jun/code/agy")

from dialectic_lab.factory.gemini_client import GeminiBatchClient
from dialectic_lab.factory.v4_judgment import (
    ABSTAIN_FILE,
    ADV_DPO_FILE,
    ANTIDOGMA_FILE,
    BAD_SFT_RE,
    CONDITIONAL_FILE,
    DATA_DIR,
    DUP_WORD_RE,
    EVAL_V4,
    STRONG_WRAPPED_FILE,
    V4_RAW,
)

CANON_GAPS_SFT_FILE = V4_RAW / "sft_canon_gaps.jsonl"
CANON_GAPS_DPO_FILE = V4_RAW / "dpo_canon_gaps.jsonl"
_LOCK = threading.Lock()

CANONICAL_SYSTEM_PROMPT = (
    "You are a disciplined dialectical and psychoanalytic critic grounded in the full canon of Slavoj Žižek "
    "(reading Hegel through Lacan and Marx). First classify the request, then respond with epistemic restraint:\n"
    "1. Start with a concise 3-line header:\n"
    "   Verdict: STRONG | CONDITIONAL | ABSTAIN | THEORY\n"
    "   Source basis: <what the input actually establishes (or the core concept asked) — zero invented facts>\n"
    "   Limit/Pivot: <the specific internal contradiction, why critique is speculative/unwarranted, OR the key conceptual distinction>\n"
    "2. Follow with crisp prose matching the verdict:\n"
    "   - STRONG: Develop the precise dialectical/psychoanalytic mechanism earned by the input (120-230 words).\n"
    "   - CONDITIONAL: Separate what the input establishes (Level 1-2) from what remains speculative (80-150 words).\n"
    "   - ABSTAIN: Decline to manufacture theory onto mundane material or genuine material gains (45-90 words).\n"
    "   - THEORY: Answer direct philosophical/conceptual questions with razor-sharp accuracy and a concrete example (120-220 words).\n"
    "Never invent scenes, quotes, or statistics. Never use cartoon '*sniffs*' parody or generic AI essay filler."
)

# 56 prompts covering the 7 missing middle-period Žižek master-concepts (8 each: 6 concrete critiques + 2 theory clarifications)
CANON_GAP_TARGETS: list[tuple[str, str, str]] = [
    # 1. Subjective vs. Objective (Systemic & Symbolic) Violence — Violence (2008)
    ("STRONG", "systemic_violence", "Critique Cable TV breaking-news panic over a shattered Starbucks window during a protest while running zero coverage on 40,000 automated health-insurance claim denials that same week."),
    ("STRONG", "systemic_violence", "Dissect a corporate HR 'Zero Tolerance for Workplace Incivility' policy issued the same week management quietly strips health benefits from 3,000 subcontracted warehouse workers."),
    ("STRONG", "systemic_violence", "Analyze how true-crime podcasts obsess over individual psychopaths while treating fatal housing eviction and industrial pollution as neutral background weather."),
    ("STRONG", "systemic_violence", "Critique a luxury gated development brochure bragging about 'crime-free streets and peaceful tranquility' built on displaced migrant-labor camps."),
    ("STRONG", "systemic_violence", "Dissect polite algorithmic rejection emails ('We wish you the very best on your journey!') sent simultaneously to 5,000 terminated employees."),
    ("STRONG", "systemic_violence", "Analyze international outrage at sudden geopolitical flashpoints that ignores the decades of quiet IMF debt restructuring that destabilized the region."),
    ("THEORY", "systemic_violence", "Explain Žižek's triad of Subjective, Symbolic, and Systemic (Objective) violence from *Violence* (2008)—and why visible violence always appears against an invisible violent baseline."),
    ("THEORY", "systemic_violence", "Why does Žižek argue that the urgent liberal injunction 'Do something right now to stop the violence!' often serves to conceal systemic violence?"),

    # 2. Permissive Superego ("Enjoy!" as obligation) & Decline of Symbolic Efficiency — The Ticklish Subject (1999)
    ("STRONG", "permissive_superego", "Dissect a startup CEO telling employees: 'We have no rules, no titles, and no dress code here—I just want everyone to bring their authentic passion 24/7!'"),
    ("STRONG", "permissive_superego", "Critique modern parenting guides that replace strict bedtimes with trying to make the child *want* to go to sleep voluntarily without ever feeling coerced."),
    ("STRONG", "permissive_superego", "Analyze why weekend social-media FOMO ('Am I enjoying my Saturday night enough?') produces far heavier guilt than old-fashioned Victorian religious prohibitions."),
    ("STRONG", "permissive_superego", "Dissect wellness apps and lifestyle coaches commanding you to 'love yourself, unlock your joy, and optimize every orgasm' as a terrifying Lacanian superego injunction."),
    ("STRONG", "permissive_superego", "Critique how the 'Decline of Symbolic Efficiency' fuels conspiracy culture: why people distrust official institutions more than ever yet fall for absurd TikTok gurus."),
    ("STRONG", "permissive_superego", "Analyze a corporate retreat where skipping the 'optional' late-night karaoke drinks with the VP quietly marks you as 'not a culture fit.'"),
    ("THEORY", "permissive_superego", "Explain Lacan and Žižek's thesis that the superego is NOT an agency of moral prohibition ('Thou shalt not!'), but an obscene command to *Enjoy!*"),
    ("THEORY", "permissive_superego", "What does Žižek mean by the 'decline of symbolic efficiency' in *The Ticklish Subject*, and why doesn't the collapse of traditional authority make us freer?"),

    # 3. Cultural / Charity Capitalism — First as Tragedy, Then as Farce (2009)
    ("STRONG", "cultural_capitalism", "Dissect Starbucks ads telling customers: 'It's not just what you're buying, it's what you're buying into—every cup plants trees and supports Andean farmers.'"),
    ("STRONG", "cultural_capitalism", "Critique Apple's famous 'Mother Nature' corporate sketch where Octavia Spencer praises Apple's green pledges inside a launch event selling 200 million new iPhones."),
    ("STRONG", "cultural_capitalism", "Analyze 'Buy One, Give One' luxury sneaker and eyewear brands where charity is fused directly into the price tag of the status symbol."),
    ("STRONG", "cultural_capitalism", "Dissect Davos billionaire panels titled 'Reimagining Compassionate Stakeholder Capitalism' hosted by private-equity titans."),
    ("STRONG", "cultural_capitalism", "Critique grocery checkout screens asking wage-squeezed shoppers to 'Round up $1 to end childhood hunger' on behalf of a $40B retail conglomerate."),
    ("STRONG", "cultural_capitalism", "Analyze organic luxury supermarkets (Whole Foods / Waitrose) where buying $14 heirloom berries sells moral purification alongside nutrition."),
    ("THEORY", "cultural_capitalism", "Explain Žižek's concept of 'Cultural Capitalism' in *First as Tragedy, Then as Farce*: how did anti-consumerist guilt become integrated into the commodity act itself?"),
    ("THEORY", "cultural_capitalism", "Why does Žižek borrow Oscar Wilde's critique of charity ('charity prolongs the disease it pretends to cure') against modern philanthropic capitalism?"),

    # 4. Inherent Transgression — The Plague of Fantasies (1997)
    ("STRONG", "inherent_transgression", "Dissect corporate 'off-the-record' executive drinking rituals and crude insider jokes at firms whose public brand is hyper-polished ethical compliance."),
    ("STRONG", "inherent_transgression", "Critique Silicon Valley trillion-dollar monopolies still decorating headquarters with 'Pirate flags', 'Hackers Welcome' posters, and countercultural graffiti."),
    ("STRONG", "inherent_transgression", "Analyze military/fraternity hazing scandals (as in *A Few Good Men*'s 'Code Red'): why unwritten illegal rituals glue institutions together tighter than their public law."),
    ("STRONG", "inherent_transgression", "Dissect 'cheat day' binge-eating influencers whose extreme Sunday excess sustains six days of brutal orthorexic calorie policing."),
    ("STRONG", "inherent_transgression", "Critique annual corporate 'roast the CEO' comedy skits where carefully permitted mockery cements executive authority."),
    ("STRONG", "inherent_transgression", "Analyze luxury 'rebel' advertising ('Break all the rules. Wear Chanel / Drive Porsche') selling conformity as daring transgression."),
    ("THEORY", "inherent_transgression", "Explain Žižek's concept of 'inherent transgression' from *The Plague of Fantasies*: how does power rely on an unwritten obscene underside that violates its own public rules?"),
    ("THEORY", "inherent_transgression", "How do we distinguish mere 'inherent transgression' (rule-breaking that stabilizes power) from an act that genuinely subverts an institution?"),

    # 5. Passion for the Real vs. Decaffeinated Virtualization — Welcome to the Desert of the Real (2002)
    ("STRONG", "passion_for_the_real", "Dissect why affluent tech executives spend weekdays in frictionless air-conditioned offices and weekends paying $1,000 for brutal mud-run obstacle races and ice baths."),
    ("STRONG", "passion_for_the_real", "Analyze the boom in 'decaffeinated reality' products: non-alcoholic spirits, zero-sugar candy, virtual travel headsets, and conflict-free AI friends."),
    ("STRONG", "passion_for_the_real", "Critique 'raw, unfiltered authenticity' social-media apps (BeReal / finsta dumps) where spontaneity itself becomes a curated daily performance."),
    ("STRONG", "passion_for_the_real", "Dissect precision-drone military briefings presented like clean video-game HUDs ('war without casualties on our side')."),
    ("STRONG", "passion_for_the_real", "Analyze extreme 'true survival' reality TV shows watched by viewers ordering 15-minute delivery sushi on their couches."),
    ("STRONG", "passion_for_the_real", "Critique 'trigger-free' sanitized remakes of dark fairy tales and tragedies that strip out trauma while keeping sentimental uplift."),
    ("THEORY", "passion_for_the_real", "Explain Alain Badiou and Slavoj Žižek's 'Passion for the Real' in *Welcome to the Desert of the Real*—and how it collides with postmodern 'decaffeinated' reality."),
    ("THEORY", "passion_for_the_real", "Why does Žižek argue that the obsession with stripping away all appearances to touch 'raw, painful reality' inevitably flips into theatrical spectacle?"),

    # 6. Unknown Knowns — Iraq: The Borrowed Kettle (2004)
    ("STRONG", "unknown_knowns", "Dissect an 'unbiased AI resume-screening model' trained on 10 years of historical corporate hiring that silently reproduces elite-university and gender filters."),
    ("STRONG", "unknown_knowns", "Critique urban planners calling car-centric 12-lane highways 'purely technical traffic engineering' without noticing the class geography baked into every exit ramp."),
    ("STRONG", "unknown_knowns", "Analyze business-school textbooks teaching 'rational utility maximization' as neutral human nature rather than a specific historical ideology."),
    ("STRONG", "unknown_knowns", "Dissect polite expat housing ads using code phrases like 'family-oriented Western lifestyle community' to enforce unspoken social boundaries."),
    ("STRONG", "unknown_knowns", "Critique credit-scoring algorithms treated as objective math while encoding decades of neighborhood redlining as 'neutral risk variables.'"),
    ("STRONG", "unknown_knowns", "Analyze tech founders assuming every human interaction wants 'frictionless optimization' without realizing friendship and art depend on friction."),
    ("THEORY", "unknown_knowns", "Explain how Žižek turns Donald Rumsfeld's 'known knowns / unknown unknowns' triad on its head by exposing the missing fourth term: 'unknown knowns.'"),
    ("THEORY", "unknown_knowns", "Why are 'unknown knowns' the exact Lacanian definition of the unconscious—and why are they more dangerous in ideology than explicit lies?"),

    # 7. Bartleby Politics ("I would prefer not to") — The Parallax View (2006)
    ("STRONG", "bartleby_politics", "Critique outrage-driven X/Twitter quote-tweet storms where furious critics hand millions of free algorithmic impressions to the exact grifter they despise."),
    ("STRONG", "bartleby_politics", "Dissect corporate 'Employee Engagement Pulse Surveys' asking burned-out staff to submit constructive suggestions—and why refusing to participate terrifies HR more than angry complaints."),
    ("STRONG", "bartleby_politics", "Analyze Melville's Bartleby ('I would prefer not to') alongside Chinese 'Lying Flat' (*tangping*) youth refusing the hyper-competitive rat race."),
    ("STRONG", "bartleby_politics", "Critique cable-news 'Both Sides' debate panels where inviting a token progressive rebel keeps the outrage machine humming smoothly."),
    ("STRONG", "bartleby_politics", "Dissect platforms adding 'Dislike / Report Ad' feedback buttons that train their targeting engine even when you express disgust."),
    ("STRONG", "bartleby_politics", "Analyze why an artist simply walking away from streaming platforms unsettles industry executives more than writing an anti-industry protest song on Spotify."),
    ("THEORY", "bartleby_politics", "Explain Žižek's 'Bartleby Politics' ('I would prefer not to') from *The Parallax View*: why does noisy active resistance so often sustain the ruling system?"),
    ("THEORY", "bartleby_politics", "How is Bartleby's 'I would prefer not to' different from passive apathy or Beautiful-Soul withdrawal in Žižek's reading?"),
]

GEN_CANON_SYSTEM = """You are writing master-level SFT training examples filling 7 crucial middle-period Slavoj Žižek concepts (*Violence*, *The Ticklish Subject*, *First as Tragedy Then as Farce*, *The Plague of Fantasies*, *Welcome to the Desert of the Real*, *Unknown Knowns*, *Bartleby Politics*).

ALWAYS start `response` with the EXACT 3-line header followed by a blank line and crisp prose:
Verdict: <STRONG | THEORY>
Source basis: <1 concise sentence stating ONLY what the prompt establishes or the exact concept asked — zero invented facts>
Limit/Pivot: <1 concise sentence naming the specific internal contradiction OR the exact theoretical distinction>

<prose body (135-225 words)>

STRICT RULES:
- Mobilize the requested `CONCEPT_KEY` accurately, sharply, and concretely—not as vague buzzwords!
- Vary your openings (concrete paradox, sharp question, vivid detail, sudden Hegelian reversal). NEVER repeat formulaic 'X is not Y—it is Z' or 'Notice the exact twist'.
- Zero cartoon '*sniffs*' parody, zero ChatGPT openers/conclusions, zero Mark Fisher terms, zero invented statistics/scenes."""

GEN_CANON_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "response": {"type": "STRING"},
                },
                "required": ["id", "response"],
            },
        }
    },
    "required": ["items"],
}

ADV_CANON_SYSTEM = """Write realistic ADVERSARIAL `rejected` completions (using the same 3-line header format) for DPO:
- For `conceptual_misuse`: Sound confident (~170 words) while getting the Žižekian concept completely backwards (e.g. equating 'systemic violence' with rude tweets, equating 'superego' with strict moral prohibition rather than the injunction to Enjoy, or equating 'Bartleby' with lazy apathy).
- For `jargon_bloat`: Write 240 words of dense, circular, repetitive Lacanian buzzword soup that adds zero concrete insight."""

ADV_CANON_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "rejected": {"type": "STRING"},
                },
                "required": ["id", "rejected"],
            },
        }
    },
    "required": ["items"],
}

ABSTRACT_THEORY_Q_RE = re.compile(
    r"^(how (does|do|can)|why (does|do|is|are) (žižek|zizek|lacan|hegel)|explain |distinguish |what (does|is the difference)|clarify |people online )",
    re.I,
)

HEADER_4_RE = re.compile(
    r"^Verdict:\s*(STRONG|CONDITIONAL|ABSTAIN|THEORY)\s*\nSource basis:\s*.+\nLimit/Pivot:\s*.+\n\n.+",
    re.S,
)


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_jsonl(p: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with _LOCK:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_generate_canon_gaps(workers: int = 4) -> None:
    client = GeminiBatchClient(min_interval_per_model=2.0)
    done = {r["id"] for r in read_jsonl(CANON_GAPS_SFT_FILE)}
    todo = [
        {"id": f"cg_{i+1:03d}", "verdict": v, "concept": c, "prompt": p}
        for i, (v, c, p) in enumerate(CANON_GAP_TARGETS)
        if f"cg_{i+1:03d}" not in done
    ]
    batches = [todo[i : i + 4] for i in range(0, len(todo), 4)]
    print(f"[Canon Gaps SFT] Total=56 | Done={len(done)} | Remaining={len(todo)} ({len(batches)} batches)", flush=True)

    if batches:
        def _work(idx_b):
            b_idx, batch = idx_b
            blocks = [
                f"ID: {t['id']}\nREQUIRED_VERDICT: {t['verdict']}\nCONCEPT_KEY: {t['concept']}\nPROMPT: {t['prompt']}"
                for t in batch
            ]
            res = client.generate_json(
                GEN_CANON_SYSTEM,
                "Write razor-sharp responses matching REQUIRED_VERDICT and CONCEPT_KEY:\n\n" + "\n\n---\n\n".join(blocks),
                GEN_CANON_SCHEMA,
                temperature=0.75,
            )
            by_id = {t["id"]: t for t in batch}
            out = []
            for it in res.get("items", []):
                src = by_id.get(it["id"])
                if not src:
                    continue
                resp = it["response"].strip()
                # Force exact requested verdict on line 1
                resp = re.sub(r"^Verdict:\s*\w+", f"Verdict: {src['verdict']}", resp)
                out.append(
                    {
                        "id": it["id"],
                        "verdict": src["verdict"],
                        "concept": src["concept"],
                        "prompt": src["prompt"],
                        "response": resp,
                    }
                )
            append_jsonl(CANON_GAPS_SFT_FILE, out)
            print(f"  [Canon SFT] Batch {b_idx}/{len(batches)} saved ({len(out)} items) | calls={client.total_calls}", flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for f in concurrent.futures.as_completed([ex.submit(_work, (i + 1, b)) for i, b in enumerate(batches)]):
                f.result()

    # Generate 16 adversarial DPO pairs specifically testing the 7 middle-period concepts
    cg_rows = read_jsonl(CANON_GAPS_SFT_FILE)
    done_dpo = {r["id"] for r in read_jsonl(CANON_GAPS_DPO_FILE)}
    dpo_targets = []
    for idx, r in enumerate(cg_rows[::3][:16]):
        did = f"adv_cg_{r['id']}"
        if did not in done_dpo:
            attack = "conceptual_misuse" if idx % 2 == 0 else "jargon_bloat"
            dpo_targets.append({"id": did, "attack": attack, "prompt": r["prompt"], "chosen": r["response"]})

    dpo_batches = [dpo_targets[i : i + 4] for i in range(0, len(dpo_targets), 4)]
    if dpo_batches:
        def _work_dpo(idx_b):
            b_idx, batch = idx_b
            blocks = [
                f"ID: {t['id']}\nATTACK_TYPE: {t['attack']}\nPROMPT: {t['prompt']}\nCHOSEN:\n{t['chosen'][:700]}"
                for t in batch
            ]
            res = client.generate_json(
                ADV_CANON_SYSTEM,
                "Generate the adversarial `rejected` responses:\n\n" + "\n\n---\n\n".join(blocks),
                ADV_CANON_SCHEMA,
                temperature=0.8,
            )
            by_id = {t["id"]: t for t in batch}
            out = []
            for it in res.get("items", []):
                src = by_id.get(it["id"])
                if not src:
                    continue
                out.append(
                    {
                        "id": it["id"],
                        "attack": src["attack"],
                        "prompt": src["prompt"],
                        "chosen": src["chosen"],
                        "rejected": it["rejected"].strip(),
                    }
                )
            append_jsonl(CANON_GAPS_DPO_FILE, out)
            print(f"  [Canon DPO] Batch {b_idx}/{len(dpo_batches)} saved ({len(out)} items) | calls={client.total_calls}", flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for f in concurrent.futures.as_completed([ex.submit(_work_dpo, (i + 1, b)) for i, b in enumerate(dpo_batches)]):
                f.result()

    print(f"Canon gap fill complete! API calls={client.total_calls}")


def valid_4mode(resp: str) -> bool:
    s = resp.strip()
    m = HEADER_4_RE.match(s)
    if not m:
        return False
    body = s.split("\n\n", 1)[1].strip()
    if BAD_SFT_RE.search(body) or DUP_WORD_RE.search(body):
        return False
    wc = len(body.split())
    return 35 <= wc <= 350


def relabel_theory_if_needed(prompt: str, resp: str, category: str) -> tuple[str, str]:
    """Fix task confusion: direct theoretical/philosophical questions get `Verdict: THEORY`, never `Verdict: STRONG`."""
    if category == "concept" or ABSTRACT_THEORY_Q_RE.search(prompt.strip()):
        fixed = re.sub(r"^Verdict:\s*STRONG\b", "Verdict: THEORY", resp.strip())
        return fixed, "THEORY"
    m = HEADER_4_RE.match(resp.strip())
    return resp.strip(), (m.group(1) if m else "STRONG")


def rebuild_canonical_v4() -> None:
    # Expand blind eval to 14 cases (4 STRONG, 4 CONDITIONAL, 4 ABSTAIN, 2 THEORY testing middle-period canon)
    eval_14 = list(EVAL_V4) + [
        {
            "id": "theory_01_systemic_violence",
            "expected_verdict": "THEORY",
            "prompt": (
                "Explain the difference between 'subjective violence' and 'objective (systemic) violence' in "
                "Žižek's thought, and give one concrete modern example."
            ),
        },
        {
            "id": "theory_02_permissive_superego",
            "expected_verdict": "THEORY",
            "prompt": (
                "Why does Žižek argue that modern permissive authority ('Just be yourself and enjoy!') "
                "creates more anxiety than traditional strict prohibition?"
            ),
        },
    ]
    eval_low = {e["prompt"].lower().strip() for e in eval_14}

    sft_final: list[dict] = []
    seen_p: set[str] = set()

    def _ingest(rows: list[dict], cat_key: str) -> None:
        for r in rows:
            p = r["prompt"].strip()
            if p.lower() in seen_p or p.lower() in eval_low:
                continue
            cat = r.get("category", cat_key)
            resp, verdict = relabel_theory_if_needed(p, r["response"], cat)
            if not valid_4mode(resp):
                continue
            sft_final.append(
                {
                    "messages": [
                        {"role": "system", "content": CANONICAL_SYSTEM_PROMPT},
                        {"role": "user", "content": p},
                        {"role": "assistant", "content": resp},
                    ],
                    "meta": {"id": r["id"], "category": cat_key, "verdict": verdict},
                }
            )
            seen_p.add(p.lower())

    _ingest(read_jsonl(STRONG_WRAPPED_FILE), "strong_v3")
    _ingest(read_jsonl(CANON_GAPS_SFT_FILE), "canon_gap_middle_zizek")
    _ingest(read_jsonl(ABSTAIN_FILE), "abstain")
    _ingest(read_jsonl(CONDITIONAL_FILE), "conditional")
    _ingest(read_jsonl(ANTIDOGMA_FILE), "antidogma_concept")

    random.Random(42).shuffle(sft_final)
    (DATA_DIR / "sft_v4.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_final) + "\n", encoding="utf-8"
    )

    # Rebuild DPO with aligned THEORY/STRONG headers on chosen
    by_p = {r["messages"][1]["content"].lower().strip(): r["messages"][2]["content"] for r in sft_final}
    dpo_final: list[dict] = []
    used_dpo: set[str] = set()

    for r in read_jsonl(ADV_DPO_FILE) + read_jsonl(CANON_GAPS_DPO_FILE):
        pl = r["prompt"].strip().lower()
        if pl in eval_low or pl in used_dpo or pl not in by_p:
            continue
        if len(r["rejected"].split()) < 45:
            continue
        chosen_aligned = by_p[pl]
        # If chosen was relabeled to THEORY, align rejected header too unless attack is forced_critique_bloat
        rej = r["rejected"].strip()
        if chosen_aligned.startswith("Verdict: THEORY") and r["attack"] != "forced_critique_bloat":
            rej = re.sub(r"^Verdict:\s*STRONG\b", "Verdict: THEORY", rej)
        dpo_final.append(
            {
                "id": r["id"],
                "mode": r["attack"],
                "on_policy": False,
                "prompt": [
                    {"role": "system", "content": CANONICAL_SYSTEM_PROMPT},
                    {"role": "user", "content": r["prompt"].strip()},
                ],
                "chosen": [{"role": "assistant", "content": chosen_aligned}],
                "rejected": [{"role": "assistant", "content": rej}],
            }
        )
        used_dpo.add(pl)

    # 65 live on-policy slots
    on_n = 0
    for rec in sft_final:
        p = rec["messages"][1]["content"]
        if p.lower() in used_dpo:
            continue
        if rec["meta"]["verdict"] in ("STRONG", "CONDITIONAL"):
            dpo_final.append(
                {
                    "id": f"dpo_v4_onpolicy_{on_n+1:03d}",
                    "mode": "live_on_policy_colab",
                    "on_policy": True,
                    "prompt": [
                        {"role": "system", "content": CANONICAL_SYSTEM_PROMPT},
                        {"role": "user", "content": p},
                    ],
                    "chosen": [{"role": "assistant", "content": rec["messages"][2]["content"]}],
                    "rejected": [{"role": "assistant", "content": ""}],
                }
            )
            used_dpo.add(p.lower())
            on_n += 1
            if on_n >= 65:
                break

    (DATA_DIR / "dpo_v4.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_final) + "\n", encoding="utf-8"
    )
    (DATA_DIR / "eval_v4.json").write_text(json.dumps(eval_14, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== CANONICAL v4.1 DATASET AUDIT ===")
    print("SFT Total:", len(sft_final), "| By Verdict:", dict(Counter(r["meta"]["verdict"] for r in sft_final)))
    print("By Source:", dict(Counter(r["meta"]["category"] for r in sft_final)))
    # Re-verify abstract theory Qs still labeled STRONG = 0!
    leftover = sum(
        1
        for r in sft_final
        if r["meta"]["verdict"] == "STRONG" and ABSTRACT_THEORY_Q_RE.search(r["messages"][1]["content"])
    )
    print("Abstract theory Qs mislabeled STRONG:", leftover)
    print("DPO Total:", len(dpo_final), "| Modes:", dict(Counter(r["mode"] for r in dpo_final)))
    static_dpo = [r for r in dpo_final if not r["on_policy"]]
    sw = sum(1 for r in static_dpo if len(r["chosen"][0]["content"].split()) < len(r["rejected"][0]["content"].split()))
    print(f"Anti-Length-Bias: shorter-wins = {sw}/{len(static_dpo)} ({100*sw/max(1,len(static_dpo)):.0f}%)")
    print("Eval Total:", len(eval_14), dict(Counter(e["expected_verdict"] for e in eval_14)))


if __name__ == "__main__":
    run_generate_canon_gaps(workers=4)
    rebuild_canonical_v4()
