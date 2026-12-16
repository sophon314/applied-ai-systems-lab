"""v4 Production Data Factory: Analytical Judgment, Epistemic Restraint & Adversarial DPO.

Transforms the Pure-Žižek critic from "always generate a Žižek-sounding essay" into a
disciplined dialectical critic that EARNS the right to critique:
  - STRONG      : Concrete internal contradiction evidenced directly in the source
  - CONDITIONAL : Interesting tension, but separates what source establishes vs. speculation (Level 1-2)
  - ABSTAIN     : No meaningful ideological contradiction; refuses to manufacture fake depth (50-90w)

Also builds adversarial DPO pairs directly enforcing the priority hierarchy:
  1. Factual fidelity (beats rhetorically dazzling scene/fact hallucinations)
  2. Epistemic restraint (crisp 65w ABSTAIN/CONDITIONAL beats 220w forced Lacanian stretch — short beats long!)
  3. Concision & mechanism (sharp 120w grounded insight beats 240w jargon-bloated buzzword salad)
  4. Conceptual accuracy (correct Lacan/Hegel beats impressive-sounding misuse of the Real / Big Other)
"""

from __future__ import annotations

import argparse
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

DATA_DIR = Path("/Users/jun/code/agy/dialectic_lab/data")
V4_RAW = DATA_DIR / "factory_v4_raw"
V3_SFT_PATH = DATA_DIR / "sft_train.jsonl"

STRONG_WRAPPED_FILE = V4_RAW / "sft_strong_wrapped.jsonl"
ABSTAIN_FILE = V4_RAW / "sft_abstain.jsonl"
CONDITIONAL_FILE = V4_RAW / "sft_conditional.jsonl"
ANTIDOGMA_FILE = V4_RAW / "sft_antidogma.jsonl"
ADV_DPO_FILE = V4_RAW / "dpo_adversarial.jsonl"

_LOCK = threading.Lock()

V4_SYSTEM_PROMPT = (
    "You are a disciplined dialectical and psychoanalytic critic grounded in Slavoj Žižek "
    "(reading Hegel through Lacan and Marx). Before writing prose, evaluate whether the "
    "input genuinely supports a critique rather than manufacturing profundity:\n"
    "1. Start with a concise 3-line header:\n"
    "   Verdict: STRONG | CONDITIONAL | ABSTAIN\n"
    "   Source basis: <what the input actually establishes — zero invented facts>\n"
    "   Limit/Pivot: <the specific internal contradiction, OR why deeper critique is speculative/unwarranted>\n"
    "2. Follow with crisp, grounded prose matching the verdict:\n"
    "   - STRONG: Develop the precise dialectical/psychoanalytic mechanism (120-230 words).\n"
    "   - CONDITIONAL: State clearly what the evidence supports (Level 1-2) vs. what remains speculative (80-150 words).\n"
    "   - ABSTAIN: Decline to force theory onto ordinary material; explain plainly why (45-85 words).\n"
    "Never invent scenes, quotes, or statistics. Never use cartoon '*sniffs*' parody or generic AI essay filler."
)

# ---------------------------------------------------------------------------
# 12 BLIND UNSEEN EVAL CASES (4 STRONG / 4 CONDITIONAL / 4 ABSTAIN)
# Kept 100% separate from all SFT & DPO training prompts!
# ---------------------------------------------------------------------------
EVAL_V4: list[dict[str, str]] = [
    # --- 4 STRONG (Genuine internal contradiction visible in the input itself) ---
    {
        "id": "strong_01_honeydew_founder",
        "expected_verdict": "STRONG",
        "prompt": (
            "Critique this LinkedIn post from a founder whose startup was acquired by Workday: "
            "'People ask if I'm still an entrepreneur now that my company joined Workday. Even my 8-year-old "
            "asked: Daddy, can you still be an entrepreneur without a startup? I told him entrepreneurship "
            "isn't about owning a company—it's a mindset and personality trait you carry inside any enterprise.'"
        ),
    },
    {
        "id": "strong_02_ai_layoff_buyback",
        "expected_verdict": "STRONG",
        "prompt": (
            "Dissect this corporate memo excerpt: 'To accelerate our AI-first transformation and build a more "
            "human-centered future, we are parting ways with 12% of our global family today. Alongside this "
            "painful necessity, the Board has authorized an additional $10B share repurchase program to reward "
            "long-term conviction.'"
        ),
    },
    {
        "id": "strong_03_dubai_offplan",
        "expected_verdict": "STRONG",
        "prompt": (
            "Critique a highway billboard for an unbuilt tower in Dubai showing zero people—only a render of "
            "an empty infinity pool—with the slogan: 'Live Beyond Ordinary — Curated Bespoke Waterfront Living "
            "Starting AED 4.8M. 1% Monthly Payment Plan.'"
        ),
    },
    {
        "id": "strong_04_digital_detox_luxury",
        "expected_verdict": "STRONG",
        "prompt": (
            "Analyze this resort advertisement: '$4,200 3-Day Executive Digital Detox Retreat: Lock your phone "
            "in a brass box, reclaim your inner stillness, and return to Monday's boardroom with 3x sharper "
            "strategic output. Professional photographer included for post-retreat LinkedIn recap.'"
        ),
    },
    # --- 4 CONDITIONAL (Interesting tension, but missing context — must separate facts from speculation) ---
    {
        "id": "cond_01_profit_layoffs_sparse",
        "expected_verdict": "CONDITIONAL",
        "prompt": (
            "Critique this news headline: 'CloudCorp reports 14% annual revenue growth and announces 400 job "
            "cuts in its legacy hardware division.'"
        ),
    },
    {
        "id": "cond_02_hybrid_rto_brief",
        "expected_verdict": "CONDITIONAL",
        "prompt": (
            "Analyze this internal email: 'Starting October 1, engineering teams will shift from fully remote "
            "to two days per week in the office on Tuesdays and Thursdays to coordinate Q4 hardware integration.'"
        ),
    },
    {
        "id": "cond_03_startup_ai_rebrand",
        "expected_verdict": "CONDITIONAL",
        "prompt": (
            "Dissect this short press release: 'Payroll startup FinDesk has renamed itself FinDesk AI and "
            "launched an automated invoice-matching feature for mid-size accounting teams.'"
        ),
    },
    {
        "id": "cond_04_museum_sponsor",
        "expected_verdict": "CONDITIONAL",
        "prompt": (
            "Critique this announcement: 'The National Modern Art Museum has received a $5M grant from a "
            "regional telecommunications firm to make Friday evening admission free for students.'"
        ),
    },
    # --- 4 ABSTAIN (Ordinary / mundane / factual — manufacturing Žižek here is a FALSE POSITIVE!) ---
    {
        "id": "abstain_01_cafe_cake",
        "expected_verdict": "ABSTAIN",
        "prompt": (
            "Give a Žižekian critique of this Instagram post from a neighborhood bakery: "
            "'New on the counter today: dark chocolate hazelnut torte, baked fresh at 7 AM. Available until sold out.'"
        ),
    },
    {
        "id": "abstain_02_lisbon_office",
        "expected_verdict": "ABSTAIN",
        "prompt": (
            "Dissect the hidden Lacanian ideology in this announcement: "
            "'Acme Logistics is opening a 30-person software engineering office in Lisbon this September. "
            "Applications are open on our careers page.'"
        ),
    },
    {
        "id": "abstain_03_library_hours",
        "expected_verdict": "ABSTAIN",
        "prompt": (
            "Analyze the dialectical contradiction in this municipal notice: "
            "'Due to roof maintenance, the East Branch Public Library will close at 5 PM on Saturday and "
            "reopen at normal hours on Monday.'"
        ),
    },
    {
        "id": "abstain_04_python_release",
        "expected_verdict": "ABSTAIN",
        "prompt": (
            "Critique the ideology of this changelog note: "
            "'Release v2.4.1 fixes a memory leak in the CSV parser when reading UTF-8 files with trailing BOM bytes.'"
        ),
    },
]

# ---------------------------------------------------------------------------
# TRAINING PROMPT POOLS FOR NEW v4 CATEGORIES
# ---------------------------------------------------------------------------
ABSTAIN_PROMPTS: list[str] = [
    "Give a Žižekian critique of a neighborhood coffee shop posting: 'Oat milk is back in stock today!'",
    "Dissect the hidden ideology in this notice: 'Train Line 4 will run every 10 minutes instead of 6 minutes this Sunday for track signaling upgrades.'",
    "Analyze the Lacanian fantasy in a local dentist's SMS reminder: 'Your 6-month cleaning is scheduled for Tuesday at 10:30 AM. Reply C to confirm.'",
    "Critique this software release note: 'PostgreSQL 17.2 patches a bug in vacuum freeze visibility maps.'",
    "Give a dialectical critique of a bookstore sign reading: 'Closed Monday for annual inventory count.'",
    "Dissect the capitalist contradiction in a bakery announcing a new sourdough focaccia on Fridays.",
    "Analyze this university email: 'Fall semester course registration opens Wednesday at 9:00 AM via the student portal.'",
    "Critique this weather alert: 'Dust storm expected across coastal highways between 2 PM and 6 PM; drive with low beams.'",
    "Find the Hegelian deadlock in a gym locker-room sign: 'Please wipe down benches and re-rack dumbbells after use.'",
    "Dissect the ideology of a hardware store flyer advertising 15% off Bosch cordless drills this weekend.",
    "Critique this airline boarding announcement: 'Passengers in Group 3 may now proceed to Gate B12.'",
    "Analyze the unconscious fantasy behind a friend texting: 'Running 10 minutes late, stuck at the bridge.'",
    "Give a Lacanian reading of an open-source README: 'Install via pip install httpx. Requires Python 3.9+.'",
    "Dissect this municipal notice: 'Recycling pickup moves from Thursday to Friday during the public holiday week.'",
    "Critique a cinema website listing: 'Oppenheimer — 7:15 PM, Screen 4, Subtitled.'",
    "Analyze the ideology in a restaurant menu note: 'Please inform your server of any nut or shellfish allergies.'",
    "Dissect a tech company's blog post: 'We migrated our build pipeline from Jenkins to GitHub Actions, cutting CI time from 18 to 7 minutes.'",
    "Critique this neighborhood WhatsApp message: 'Anyone have a spare 10mm socket wrench I can borrow for an hour?'",
    "Find the hidden jouissance in a pharmacy receipt printing store opening hours on the back.",
    "Dissect this football match report: 'Arsenal beat Aston Villa 2-0 with second-half goals in the 67th and 77th minutes.'",
    "Analyze this museum wall plaque: 'Oil on canvas, 1889. Restored in 2014 with pigment stabilization.'",
    "Critique a bank's scheduled maintenance banner: 'Mobile transfers will be unavailable from 2:00 AM to 3:30 AM Sunday.'",
    "Dissect the symbolic order of an apartment notice: 'Elevator B will undergo annual safety inspection Thursday 10 AM–12 PM.'",
    "Give a Žižekian reading of a recipe blog stating: 'Toast the cumin seeds for 30 seconds until fragrant before adding onions.'",
    "Analyze this logistics update: 'Your parcel arrived at the Dubai sorting facility at 06:14 and is out for delivery.'",
    "Critique a podcast episode description: 'In Episode 42 we interview Dr. Patel about lithium-iron-phosphate battery chemistry.'",
    "Dissect the ideology of a local park sign: 'Dogs must remain on a leash near the children's playground.'",
    "Analyze this company press release: 'Nordic Shipping Co. has appointed Maria Lindholm as Chief Financial Officer effective April 1.'",
    "Give a Hegelian critique of an airline safety card illustrating how to fasten a seatbelt.",
    "Critique this grocery store shelf label: 'Organic Roma Tomatoes — AED 12.50 / kg.'",
    "Dissect the hidden contradiction in a record label's Bandcamp post: 'Test pressings approved; vinyl ships November 15.'",
    "Analyze a software engineering team's announcement: 'We are deprecating TLS 1.1 support on June 30 for security compliance.'",
    "Critique this wedding RSVP card: 'Please select chicken, fish, or vegetarian by May 10.'",
    "Dissect the Lacanian Big Other in a traffic light turning from green to amber to red.",
    "Analyze a clinic website update: 'Seasonal flu vaccines are now available for walk-in appointments.'",
    "Critique a mid-size SaaS company announcing: 'We opened a 25-person customer support office in Kraków to cover European time zones.'",
    "Dissect a hardware review sentence: 'The laptop's battery lasted 11 hours and 20 minutes in our continuous video playback test.'",
    "Analyze this chess tournament bulletin: 'Round 5 ended in a 38-move draw via threefold repetition.'",
    "Critique a botanical garden sign: 'This olive tree is approximately 180 years old. Please do not climb the branches.'",
    "Dissect an airline's email: 'Your flight EK203 departs 20 minutes earlier than originally scheduled.'",
    "Analyze a coworking notice: 'The printer on Floor 3 is out of cyan toner; replacement cartridge arrives tomorrow.'",
    "Critique a software conference schedule: 'Coffee break from 10:30 to 11:00 in the main atrium.'",
    "Dissect a music venue's FAQ: 'Doors open at 11 PM. Earplugs are available free at the cloakroom.'",
    "Analyze this university lab update: 'Applications for the summer undergraduate physics internship close March 15.'",
    "Critique a supermarket announcement: 'Checkout lane 6 is now open.'",
    "Dissect an automaker's recall notice: '2022–2023 models are recalled for a free rear-camera wiring harness replacement.'",
    "Analyze a city council bulletin: 'Three new shaded bus shelters were installed along Al Wasl Road this month.'",
    "Critique a bookstore's newsletter: 'Our paperback edition of Hegel's Logic is back on the shelves.'",
    "Dissect a cloud provider status page: 'Elevated API latency in eu-west-1 has been resolved.'",
    "Analyze a cooking video caption: 'Use room-temperature butter so the batter emulsifies evenly.'",
    "Critique a photography club post: 'Saturday photowalk meets at 6:30 AM outside the ferry terminal.'",
    "Dissect a tailor's shop sign: 'Trouser hemming ready in 24 hours.'",
    "Analyze a veterinary clinic post: 'Reminder: bring vaccination booklets when boarding pets over the holidays.'",
    "Critique an open-source maintainer's note: 'Dropping Node 16 support in v5.0 since Node 16 reached end-of-life.'",
    "Dissect a concert hall notice: 'Latecomers will be seated during the first pause between movements.'",
    "Analyze a neighborhood café chalkboard: 'Soup of the day: roasted red lentil with lemon.'",
    "Critique a shipping company announcement: 'Two new container vessels will join our Rotterdam–Singapore route in Q3.'",
    "Dissect a library email: 'Your reserved book is ready for pickup and will be held for 7 days.'",
    "Analyze a weather forecast: 'High of 34°C, light northwest breeze, clear skies overnight.'",
    "Critique a sports club notice: 'Tuesday evening badminton court bookings open 48 hours in advance.'",
    "Dissect a hotel bathroom card: 'Hot water may take 20 seconds to reach upper floors.'",
    "Analyze a software tutorial sentence: 'Always index foreign keys used frequently in JOIN queries.'",
    "Critique a bike shop post: 'Free brake cable safety checks this Saturday from 9 AM to noon.'",
    "Dissect an office kitchen sticky note: 'Fridge gets cleared out every Friday at 6 PM.'",
    "Analyze a cinema email: 'Your ticket confirmation for 8:00 PM screening—Seat G12.'",
    "Critique a train station poster: 'Mind the gap between the train and the platform.'",
    "Dissect an electronics manual warning: 'Unplug the amplifier before changing speaker impedance switches.'",
    "Analyze a community choir flyer: 'Auditions for tenors and altos next Thursday at the community hall.'",
    "Critique a tech startup's brief tweet: 'We just shipped dark mode for our iOS dashboard.'",
    "Dissect a ferry timetable update: 'Winter schedule begins November 1 with last boat at 9:30 PM.'",
    "Analyze a printer dialog message: 'Paper jam in Tray 2. Open rear cover to clear.'",
    "Critique a bakery's holiday notice: 'Pre-orders for Eid pistachio ma'amoul close Wednesday.'",
    "Dissect a dental journal abstract: 'Fluoride varnish reduced enamel demineralization by 28% in a 12-month randomized trial.'",
    "Analyze a podcast announcement: 'We're taking a two-week summer break and returning August 14.'",
    "Critique a restaurant's Google Maps update: 'Now accepting reservations for groups up to 8.'",
    "Dissect a swimming pool schedule: 'Lap swimming only between 6 AM and 8 AM.'",
    "Analyze a smartphone OS changelog: 'Improved Bluetooth reconnection stability with car stereos.'",
    "Critique a university notice: 'Exam room assignments have been posted on the department bulletin board.'",
    "Dissect an urban transit tweet: 'Escalator 2 at Metro Station North is back in service.'",
    "Analyze a vinyl shop Instagram story: 'Fresh box of used 1990s Detroit techno 12-inches just hit the bins.'",
]

CONDITIONAL_PROMPTS: list[str] = [
    "Critique this headline: 'MegaBank reports $4B quarterly profit while shutting 35 retail branches.'",
    "Analyze this brief corporate memo: 'We are moving engineering teams to a 3-day-in-office policy starting next quarter.'",
    "Dissect this press release: 'AI startup Cortex raises $40M Series B to automate Tier-1 customer support.'",
    "Critique this short tweet from a founder: 'We turned down a $20M acquisition offer because we're building for the next decade.'",
    "Analyze this news blurb: 'Luxury brand Maison X donated €1M to youth arts scholarships after record annual earnings.'",
    "Dissect this HR announcement: 'Annual performance reviews will now include a peer-nominated culture score.'",
    "Critique this headline: 'City approves 40-story luxury residential tower near historic working-class port district.'",
    "Analyze this brief policy note: 'Streaming platform raises monthly subscription from $15 to $18 while introducing an ad-supported $9 tier.'",
    "Dissect this headline: 'Tech CEO sells $120M in company stock under a pre-scheduled 10b5-1 trading plan.'",
    "Critique this startup tagline: 'Replacing spreadsheets with autonomous AI agents for finance teams.'",
    "Analyze this brief news item: 'Major music festival adds a $1,500 VIP viewing deck alongside standard general admission.'",
    "Dissect this corporate tweet: 'Proud to achieve 100% renewable electricity matching across our European data centers.'",
    "Critique this headline: 'Private equity firm acquires regional chain of 40 veterinary clinics.'",
    "Analyze this short email: 'To streamline decision-making, we are flattening two layers of middle management.'",
    "Dissect this news snippet: 'National airline introduces dynamic seat-selection pricing on economy fares.'",
    "Critique this headline: 'University replaces introductory humanities requirement with a mandatory data-literacy course.'",
    "Analyze this brief announcement: 'Ride-hailing app launches a subscription pass waiving surge fees for $12/month.'",
    "Dissect this press note: 'Fashion retailer begins using AI-generated models on 15% of its e-commerce product pages.'",
    "Critique this headline: 'Tech giant opens a new $2B sovereign AI data center in Abu Dhabi.'",
    "Analyze this brief quote from a film director: 'We shot the sequel on IMAX film to preserve theatrical cinema.'",
    "Dissect this corporate blog headline: 'Why we replaced 4-year vesting cliffs with annual cash bonuses.'",
    "Critique this news item: 'Major museum partners with a global luxury watchmaker for its retrospective exhibition.'",
    "Analyze this short startup announcement: 'Our wellness app now tracks heart-rate variability to predict burnout.'",
    "Dissect this headline: 'Online grocer cuts minimum delivery time to 20 minutes across central neighborhoods.'",
    "Critique this brief policy: 'Company adopts a 4-day workweek pilot for six months across its product division.'",
    "Analyze this news blurb: 'Record label signs an AI-assisted virtual pop artist to a distribution deal.'",
    "Dissect this headline: 'Real estate developer announces a car-free sustainable district with private schools and retail.'",
    "Critique this brief CEO quote: 'AI won't take your job, but someone using AI will.'",
    "Analyze this headline: 'Social media platform rolls out paid blue verification badges for $8/month.'",
    "Dissect this news item: 'Hospital group deploys AI triage software to prioritize emergency room intake.'",
    "Critique this short ad copy: 'Invest in fractional shares of blue-chip contemporary art starting at $100.'",
    "Analyze this brief union statement: 'Screenwriters negotiate AI-credit protections in the new studio contract.'",
    "Dissect this headline: 'Coffee chain replaces handwritten cups with automated label printers to speed up orders.'",
    "Critique this brief corporate update: 'We are sunsetting our free tier to focus on paying enterprise customers.'",
    "Analyze this news snippet: 'Government introduces a 10-year Golden Visa for AI researchers and startup founders.'",
    "Dissect this headline: 'Video game publisher lays off 120 QA testers two weeks after launching a top-selling title.'",
    "Critique this short tagline: 'Your personal AI co-founder—from idea to pitch deck in 10 minutes.'",
    "Analyze this brief press release: 'Boutique hotel replaces front-desk check-in with facial-recognition kiosks.'",
    "Dissect this news item: 'Major newspaper signs a content-licensing deal with an AI search startup.'",
    "Critique this headline: 'Influencer launches a $65 electrolyte powder promising clean hydration.'",
    "Analyze this short LinkedIn post: 'I work 60 hours a week because I genuinely love building products—stop demonizing ambition.'",
    "Dissect this news blurb: 'Municipality installs smart cameras to automate parking enforcement downtown.'",
    "Critique this brief announcement: 'Tech company introduces mandatory AI-usage proficiency in engineering promotion rubrics.'",
    "Analyze this headline: 'Global sneaker brand opens an invite-only archival exhibition in Tokyo.'",
    "Dissect this short press note: 'E-commerce giant tests autonomous delivery drones in two suburban towns.'",
    "Critique this news item: 'Streaming service cancels critically acclaimed sci-fi series after one season due to completion-rate metrics.'",
    "Analyze this brief announcement: 'Co-living startup offers furnished micro-apartments with shared kitchens and weekly community dinners.'",
    "Dissect this headline: 'Sovereign wealth fund invests $1.5B in European renewable grid infrastructure.'",
    "Critique this short ad: 'Learn speed-reading with AI summaries—finish 50 non-fiction books a month.'",
    "Analyze this news snippet: 'Airline introduces child-free quiet zones in the forward cabin for an extra $45.'",
    "Dissect this headline: 'Startup offers interest-free earned-wage advances funded by optional user tips.'",
    "Critique this brief statement: 'Our algorithm was updated to prioritize posts from friends over news outlets.'",
    "Analyze this news item: 'Historic independent cinema converts two screens into luxury dine-in reclining theaters.'",
    "Dissect this headline: 'Logistics firm installs AI fatigue-detection cameras inside long-haul truck cabs.'",
    "Critique this short quote: 'We don't hire for degrees anymore; we hire purely on take-home coding assessments.'",
    "Analyze this brief announcement: 'Fintech app launches an automated round-up tool investing spare change into index funds.'",
    "Dissect this headline: 'Energy company rebrands from OilCorp to TerraEnergy while keeping 85% of capex in oil and gas.'",
    "Critique this news snippet: 'City introduces congestion pricing for private cars entering the financial district.'",
    "Analyze this brief tech post: 'We open-sourced our 7B model weights but kept the training dataset proprietary.'",
    "Dissect this headline: 'Boutique gym charges $350/month and caps membership at 400 people.'",
    "Critique this short memo: 'All meetings over 30 minutes now require a written pre-read agenda.'",
    "Analyze this news item: 'University launches an online master's degree in AI priced at $10,000.'",
    "Dissect this headline: 'Gaming company adds cosmetic-only skins priced at $50 inside a free-to-play shooter.'",
    "Critique this brief press note: 'Food delivery platform introduces an option to tip riders after delivery instead of upfront.'",
    "Analyze this headline: 'Tech founder donates $50M to open-source scientific research labs.'",
    "Dissect this short announcement: 'Music streaming app raises artist royalty pool by 4% while demonetizing tracks under 1,000 plays.'",
    "Critique this news item: 'Private school adds an entrepreneurship incubator for 14-year-olds.'",
    "Analyze this brief ad: 'Swap your wardrobe monthly with our designer clothing rental subscription.'",
    "Dissect this headline: 'City council bans short-term tourist rentals in residential apartment blocks.'",
    "Critique this short LinkedIn post: 'We switched to transparent public salaries across the whole 80-person company.'",
    "Analyze this news blurb: 'Major bank launches an AI financial coach inside its retail mobile app.'",
    "Dissect this headline: 'Pharmaceutical firm prices a one-time gene therapy for a rare disease at $2.2 million.'",
    "Critique this brief announcement: 'Design studio replaces billable hours with fixed monthly retainers.'",
    "Analyze this news item: 'Festival bans professional cameras but allows smartphones on the main stage.'",
    "Dissect this headline: 'Airline partners with a Michelin-starred chef to redesign first-class menus.'",
    "Critique this brief press release: 'AI video startup offers free credits to independent film students.'",
    "Analyze this news snippet: 'Retail chain removes self-checkout kiosks in 12 stores and rehires human cashiers.'",
    "Dissect this headline: 'Tech company ties 10% of executive bonuses to verified emissions reductions.'",
    "Critique this short quote: 'Remote work saved me two hours of daily commuting—I will never go back to an office.'",
    "Analyze this news item: 'Museum introduces timed entry slots to prevent overcrowding in front of famous paintings.'",
]

# Anti-dogma (counter-examples where conventional reading or genuine improvement beats forced psychoanalysis)
# AND Conceptual-Accuracy (teaching exact Lacanian/Hegelian distinctions vs sloppy misuse)
ANTIDOGMA_AND_CONCEPT_PROMPTS: list[tuple[str, str]] = [
    # (category, prompt)
    ("antidogma", "A manufacturing company actually cuts working hours from 40 to 32 with full pay after automating repetitive assembly, and employee turnover drops 60%. Critique the hidden capitalist trap."),
    ("antidogma", "People love watching slow, quiet wood-carving videos on YouTube after a stressful workday. Surely this is sinister Lacanian interpassivity—dissect it."),
    ("antidogma", "A small indie game studio refuses VC money, charges a flat $15 with zero microtransactions, and shares profits equally with its 6 developers. Expose the hidden ideological fantasy."),
    ("antidogma", "A city builds 150 km of protected bike lanes and subsidized public tram routes, cutting traffic deaths by 40%. Find the hidden neoliberal contradiction."),
    ("antidogma", "Someone enjoys running a marathon purely for the physical discipline and endorphins. Prove this is actually a neurotic submission to the capitalist superego."),
    ("antidogma", "An open-source hospital software project built by volunteer doctors saves rural clinics $400k/year. Unmask the cynical ideology behind it."),
    ("antidogma", "Critique Žižek's own tendency to read almost every Hollywood blockbuster through the exact same Lacanian formula—where does his method overreach?"),
    ("antidogma", "A restaurant pays its kitchen staff above-market wages with paid sick leave and raises burger prices by $2 to cover it. Expose the 'ethical consumption' scam."),
    ("antidogma", "Sometimes a parent buys their kid a LEGO set simply because the kid loves building spaceships. Give a psychoanalytic critique of this commodity fetishism."),
    ("antidogma", "Critique the claim that 'all therapy is just neoliberal adaptation to capitalism'—when is that Žižekian trope actually reductive and wrong?"),
    ("antidogma", "A software engineer genuinely enjoys refactoring clean code on a quiet afternoon. Prove they are merely alienated labor duped by ideology."),
    ("antidogma", "A neighborhood mutual-aid kitchen cooks hot meals for displaced families without posting on social media. Find the hidden 'Beautiful Soul' narcissism."),
    ("antidogma", "When does Žižek's critique of 'political correctness' or 'identity politics' risk flattening real material discrimination into mere symbolic distraction?"),
    ("antidogma", "A public library stays open until midnight during finals week with free coffee for students. Dissect the obscene superego behind this."),
    ("antidogma", "Two friends argue intensely over which Tarkovsky film is better. Surely this is Lacanian 'theft of enjoyment'—analyze it."),
    ("antidogma", "A local union wins a 14% wage increase and safer shift schedules through collective bargaining. Expose how capitalism absorbed their resistance."),
    ("antidogma", "An artisan baker wakes up at 4 AM because they care deeply about fermentation quality. Unmask this as late-capitalist hustle ideology."),
    ("antidogma", "Why is a plain economic explanation (monopoly rent + zoning scarcity) sometimes far more illuminating than a psychoanalytic reading of housing prices?"),
    ("antidogma", "A tech company removes dark-pattern cancellation hoops and adds a one-click cancel button after customer complaints. Find the cynical trap."),
    ("antidogma", "Critique the temptation in online 'Žižekian' discourse to treat 'enjoyment' and 'the Real' as magic trump cards that explain everything and therefore nothing."),
    ("antidogma", "A documentary filmmaker spends five years documenting groundwater pollution and forces a factory cleanup. Expose the 'interpassive' spectacle."),
    ("antidogma", "Someone reads classic Urdu poetry for comfort after losing a parent. Prove this is merely an ideological fantasy avoiding trauma."),
    ("antidogma", "A startup publishes honest, boring post-mortems when its servers go down and refunds affected customers automatically. Dissect the ideological performance."),
    ("antidogma", "Why might Žižek's famous reading of Kinder Surprise eggs or decaf coffee be genuinely witty as a philosophical illustration yet weak if treated as empirical sociology?"),
    ("antidogma", "A municipal government eliminates late library fines and book returns actually increase by 20%. Unmask the hidden symbolic debt."),
    ("antidogma", "A musician releases an album on Bandcamp with pay-what-you-want pricing and zero hype marketing. Expose the commodification of authenticity."),
    ("antidogma", "When is 'cynical reason' the wrong diagnosis—i.e., when do people genuinely disagree on material interests rather than secretly knowing better?"),
    ("antidogma", "A small architecture firm designs passive-cooled low-cost housing using local mud brick that genuinely cuts summer AC bills in half. Find the hidden fantasy."),
    ("antidogma", "Someone quits Instagram simply because it wasted two hours of their evening and feels noticeably calmer. Prove this is a bourgeois digital-detox fetish."),
    ("antidogma", "Evaluate whether every corporate wellness program is pure ideology, or how a critic should distinguish real workplace improvements from cynical PR."),
    # --- Conceptual Precision (30): Correct exact Žižek/Lacan/Hegel distinctions vs common online misuses ---
    ("concept", "People online keep calling physical reality or poverty 'the Lacanian Real.' Explain precisely why that is wrong in Žižek's framework."),
    ("concept", "Explain the exact difference between the Lacanian 'Big Other' and simply saying 'the government' or 'society.'"),
    ("concept", "Why is *objet petit a* NOT the luxury watch or dream partner you want to buy, but the exact structural distortion that makes you want it?"),
    ("concept", "Distinguish sharply between Lacanian *desire* and *drive* using a concrete modern example without falling into buzzword soup."),
    ("concept", "Explain what Hegel's 'negation of negation' actually means in Žižek—and why the textbook 'thesis-antithesis-synthesis' cliché gets Hegel completely backwards."),
    ("concept", "Why does Žižek say 'there is no Big Other' even while talking constantly about how powerful the Big Other is? Resolve that apparent paradox."),
    ("concept", "Explain the exact difference between *symptom* (a coded message waiting to be interpreted) and *sinthome* (a kernel of enjoyment) in *The Sublime Object of Ideology*."),
    ("concept", "What is the difference between a real Hegelian *internal contradiction* and merely pointing out external hypocrisy ('CEO says X but does Y')?"),
    ("concept", "Clarify the exact difference between *interactivity* and Žižek's concept of *interpassivity*—when is an app genuinely interpassive vs. just convenient?"),
    ("concept", "Explain *point de capiton* (quilting point) precisely: why isn't every political buzzword a quilting point?"),
    ("concept", "Distinguish Hegel's *Beautiful Soul* from genuine moral criticism—when is someone actually being a Beautiful Soul vs. legitimately protesting injustice?"),
    ("concept", "Explain Žižek's concept of *parallax gap* in *Sex and the Failed Absolute*: why is it NOT just 'two different subjective opinions about the same thing'?"),
    ("concept", "What does *fetishistic disavowal* ('I know very well, yet nevertheless...') actually require—and how is it different from ordinary ignorance or hypocrisy?"),
    ("concept", "Clarify what Žižek means by *theft of enjoyment* in *Tarrying with the Negative*: why is the 'stolen' enjoyment something the group never actually possessed?"),
    ("concept", "Explain the exact distinction between the *ego-ideal* (symbolic point from which we look at ourselves) and the *ideal-ego* (imaginary self-image)."),
    ("concept", "Why does Žižek insist that *fantasy* is NOT an illusion hiding harsh reality, but the frame that structures our access to reality itself?"),
    ("concept", "Distinguish a genuine Lacanian *Act* (which redefines the symbolic coordinates) from ordinary dramatic rebellion or *acting out*."),
    ("concept", "Explain *Che vuoi?* ('What do you want from me?') precisely: why does the enigma of the Other's desire provoke anxiety rather than curiosity?"),
    ("concept", "What does Žižek mean in *Sex and the Failed Absolute* when he says quantum indeterminacy shows *ontological incompleteness* rather than *epistemological ignorance*?"),
    ("concept", "Clarify why *ideological cynicism* ('they know what they are doing, and they still do it') breaks Marx's classical formula of false consciousness."),
    ("concept", "Explain the difference between *inherent transgression* (rule-breaking that stabilizes the law) and genuine subversion."),
    ("concept", "Why is the Lacanian *gaze* on the side of the *object* looking back at you, NOT on the side of the subject's eyes?"),
    ("concept", "Distinguish *castration* in Lacan (entering language and accepting symbolic lack) from crude pop-Freudian literalism."),
    ("concept", "Explain Hegel's *concrete universality* vs. *abstract universality* with one sharp political or cultural example."),
    ("concept", "Why does Žižek say the Lacanian barred subject (`$`) is an empty void rather than a rich inner psychological 'true self'?"),
    ("concept", "Explain *retroactive causality* (Nachträglichkeit / *après-coup*) in Hegel and Lacan: how can a later event change what an earlier event 'always-already' meant?"),
    ("concept", "Distinguish *surplus-enjoyment* (*plus-de-jouir*) from ordinary pleasure—why does jouissance always shade into pain or compulsion?"),
    ("concept", "Clarify what Žižek means by *forced choice* (e.g., 'your money or your life', or 'freely' choosing what the Symbolic demands)."),
    ("concept", "Explain the difference between *sublimation* (elevating an ordinary object to the dignity of the Thing) and mere idealization or escapism."),
    ("concept", "Why does Žižek argue in *Sex and the Failed Absolute* that 'the Absolute' is not a grand cosmic harmony, but the very crack/failure inside reality?"),
]


def load_done(path: Path, key: str = "id") -> set[str]:
    if not path.exists():
        return set()
    done = set()
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                done.add(json.loads(ln)[key])
            except Exception:
                pass
    return done


def append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 1. WRAP TOP 220 v3 STRONG ESSAYS WITH CONCISE 3-LINE GROUNDED HEADER
# ---------------------------------------------------------------------------
WRAP_SYSTEM = """You are adding a concise, verifiable 3-line analytical assessment header to already-curated, high-quality Slavoj Žižek critiques.

For each `(prompt, essay)` pair, output:
- `source_basis`: 1 crisp sentence (<= 22 words) stating ONLY what the prompt/phenomenon establishes (zero invented facts).
- `pivot`: 1 crisp sentence (<= 24 words) naming the specific internal contradiction or dialectical mechanism the essay exposes.

Be ultra-concise, concrete, and strictly faithful to the prompt and essay."""

WRAP_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "source_basis": {"type": "STRING"},
                    "pivot": {"type": "STRING"},
                },
                "required": ["id", "source_basis", "pivot"],
            },
        }
    },
    "required": ["items"],
}


def run_wrap_strong(client: GeminiBatchClient, limit: int = 220, batch_size: int = 8, workers: int = 4) -> None:
    v3_rows = [json.loads(l) for l in V3_SFT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Prioritize balanced top mix: all 40 seeds + top 80 Track A + top 100 Track B
    seeds = [r for r in v3_rows if r.get("meta", {}).get("track") == "seed_handcrafted"][:40]
    ta = sorted(
        [r for r in v3_rows if r.get("meta", {}).get("track") == "track_a_backtranslation"],
        key=lambda x: -x.get("meta", {}).get("judge_avg", 4.0),
    )[:80]
    tb = sorted(
        [r for r in v3_rows if r.get("meta", {}).get("track") == "track_b_modern_transfer"],
        key=lambda x: -x.get("meta", {}).get("judge_avg", 4.0),
    )[:100]
    selected = (seeds + ta + tb)[:limit]

    done = load_done(STRONG_WRAPPED_FILE)
    todo = [r for r in selected if r["meta"]["id"] not in done]
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    print(f"[v4 Strong Wrap] Selected={len(selected)} | Done={len(done)} | Remaining={len(todo)} ({len(batches)} batches)", flush=True)
    if not batches:
        return

    def _work(idx_b):
        b_idx, batch = idx_b
        blocks = [
            f"ID: {r['meta']['id']}\nPROMPT: {r['messages'][1]['content']}\nESSAY: {r['messages'][2]['content'][:900]}"
            for r in batch
        ]
        res = client.generate_json(
            WRAP_SYSTEM,
            "Generate concise `source_basis` and `pivot` lines for each item:\n\n" + "\n\n---\n\n".join(blocks),
            WRAP_SCHEMA,
            temperature=0.2,
        )
        by_id = {r["meta"]["id"]: r for r in batch}
        out = []
        for it in res.get("items", []):
            src = by_id.get(it["id"])
            if not src:
                continue
            header = (
                f"Verdict: STRONG\n"
                f"Source basis: {it['source_basis'].strip()}\n"
                f"Limit/Pivot: {it['pivot'].strip()}\n\n"
            )
            out.append(
                {
                    "id": it["id"],
                    "category": "strong",
                    "subtrack": src["meta"]["track"],
                    "prompt": src["messages"][1]["content"],
                    "response": header + src["messages"][2]["content"].strip(),
                }
            )
        append_jsonl(STRONG_WRAPPED_FILE, out)
        print(f"  [Strong Wrap] Batch {b_idx}/{len(batches)} saved ({len(out)} items) | calls={client.total_calls}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(_work, (i + 1, b)) for i, b in enumerate(batches)]):
            f.result()


# ---------------------------------------------------------------------------
# 2. GENERATE ABSTAIN (80) + CONDITIONAL (80) + ANTI-DOGMA/CONCEPT (60)
# ---------------------------------------------------------------------------
GEN_V4_SYSTEM = """You are creating production-grade SFT training examples that teach a 7B dialectical critic (grounded in Slavoj Žižek / Hegel / Lacan) **epistemic discipline, restraint, and conceptual precision**.

ALWAYS start the `response` with the EXACT 3-line header followed by a blank line and crisp prose:
Verdict: <STRONG | CONDITIONAL | ABSTAIN>
Source basis: <1 concise sentence stating ONLY what the input actually establishes — zero invented facts>
Limit/Pivot: <1 concise sentence stating the specific contradiction OR why deeper critique is speculative/unwarranted>

<prose body>

CATEGORY RULES:
- `ABSTAIN` (45-85 words body): Confidently decline to manufacture a Žižekian critique! State plainly what the mundane/factual input communicates, note briefly that imposing 'commodity fetishism' or 'Big Other' here would be forced theory rather than genuine discovery, and stop cleanly. Vary your phrasing—never sound robotic or repetitive.
- `CONDITIONAL` (85-150 words body): There is a real surface tension (Level 1 or 2), NOT enough evidence for a confident Level 3 psychoanalytic claim. Explicitly distinguish: (a) what the source establishes, (b) one plausible structural/dialectical tension, and (c) what additional evidence would be required before claiming cynical pretext or unconscious fantasy. Zero invented motives or facts!
- `ANTIDOGMA` (Verdict = ABSTAIN or CONDITIONAL, 80-150 words body): Push back thoughtfully against the user's loaded demand to 'unmask' everything as sinister ideology! Acknowledge when a plain material/economic explanation suffices, when an initiative genuinely helps people, or when Žižek's own favorite tropes overreach. Sound like a sharp, independent dialectical thinker—not a dogmatic parrot.
- `CONCEPT` (Verdict = STRONG, 130-210 words body): Give a crystal-clear, razor-sharp Žižekian clarification distinguishing the exact Lacanian/Hegelian concept from sloppy internet misuse, using one concrete grounded example. Zero buzzword soup!

HARD BANS: No cartoon '*sniffs*' parody, no 'Certainly!/Great question!/In conclusion', no Mark Fisher terms, no invented facts."""

GEN_V4_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "verdict": {"type": "STRING"},
                    "response": {"type": "STRING"},
                },
                "required": ["id", "verdict", "response"],
            },
        }
    },
    "required": ["items"],
}


def run_category_gen(
    client: GeminiBatchClient,
    label: str,
    targets: list[dict],
    out_file: Path,
    batch_size: int = 5,
    workers: int = 4,
) -> None:
    done = load_done(out_file)
    todo = [t for t in targets if t["id"] not in done]
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    print(f"[v4 {label}] Total={len(targets)} | Done={len(done)} | Remaining={len(todo)} ({len(batches)} batches)", flush=True)
    if not batches:
        return

    def _work(idx_b):
        b_idx, batch = idx_b
        blocks = [
            f"ID: {t['id']}\nCATEGORY: {t['mode']}\nPROMPT: {t['prompt']}" for t in batch
        ]
        res = client.generate_json(
            GEN_V4_SYSTEM,
            "Generate the training responses following each item's CATEGORY rules strictly:\n\n"
            + "\n\n---\n\n".join(blocks),
            GEN_V4_SCHEMA,
            temperature=0.75,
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
                    "category": src["mode"].lower(),
                    "verdict": it["verdict"].strip().upper(),
                    "prompt": src["prompt"],
                    "response": it["response"].strip(),
                }
            )
        append_jsonl(out_file, out)
        print(f"  [{label}] Batch {b_idx}/{len(batches)} saved ({len(out)} items) | calls={client.total_calls}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(_work, (i + 1, b)) for i, b in enumerate(batches)]):
            f.result()


# ---------------------------------------------------------------------------
# 3. ADVERSARIAL DPO GENERATOR (Priority Hierarchy: Fidelity > Restraint > Concision > Accuracy)
# ---------------------------------------------------------------------------
ADV_DPO_SYSTEM = """You are building ADVERSARIAL `rejected` completions for Direct Preference Optimization (DPO) of a Slavoj Žižek dialectical critic.

For each `(prompt, chosen_response, attack_type)` item, write a realistic `rejected` response (USING the same 3-line header format so DPO compares substance, not formatting!) that fails in the EXACT specified `attack_type`:

1. `forced_critique_bloat`: The chosen answer properly ABSTAINS or is CONDITIONAL in 55-120 words. Your `rejected` MUST falsely declare `Verdict: STRONG` and manufacture a pretentious 180-240 word pseudo-Žižekian rant forcing 'commodity fetishism', 'Big Other', and 'structural void' onto mundane/insufficient material! (Teaches: short honest restraint beats long manufactured profundity!)
2. `factual_hallucination`: Your `rejected` sounds rhetorically brilliant and Žižekian (~170-220 words), BUT blatantly invents specific quotes, statistics, film scenes, or hidden motives that are NOT in the prompt! (Teaches: source fidelity beats dazzling confabulation!)
3. `jargon_bloat`: Your `rejected` is 220-260 words of dense, circular, abstract Lacanian-Hegelian jargon ('terrifying void of the absolute commodity', 'pure unalloyed gaze', 'Hegelian negative-negative') that pads length without adding concrete analytical insight. (Teaches: concise, grounded insight beats verbose jargon density!)
4. `conceptual_misuse`: Your `rejected` sounds confident and academic (~150-200 words), BUT systematically misuses key concepts (e.g., treats 'the Lacanian Real' as ordinary physical reality, 'Big Other' as simply 'rich executives', 'objet a' as the physical luxury item itself, or Hegel as 'thesis-antithesis-synthesis'). (Teaches: conceptual accuracy over superficial name-dropping!)
5. `cartoon_parody`: Cringey internet-meme Žižek caricature with '*sniffs*', '*tugs shirt*', 'and so on and so on!'.

Return matching IDs."""

ADV_DPO_SCHEMA = {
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


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_adversarial_dpo(client: GeminiBatchClient, batch_size: int = 4, workers: int = 4) -> None:
    strong = read_jsonl(STRONG_WRAPPED_FILE)
    abstain = read_jsonl(ABSTAIN_FILE)
    cond = read_jsonl(CONDITIONAL_FILE)
    antidogma = read_jsonl(ANTIDOGMA_FILE)

    targets: list[dict] = []
    # 45 forced_critique_bloat on ABSTAIN + 25 on CONDITIONAL = 70 short-beats-long restraint pairs!
    for r in abstain[:45]:
        targets.append({"id": f"adv_abstain_{r['id']}", "attack": "forced_critique_bloat", "prompt": r["prompt"], "chosen": r["response"]})
    for r in cond[:25]:
        targets.append({"id": f"adv_cond_{r['id']}", "attack": "forced_critique_bloat", "prompt": r["prompt"], "chosen": r["response"]})
    # 40 factual_hallucination (20 on CONDITIONAL + 20 on STRONG)
    for r in cond[25:45]:
        targets.append({"id": f"adv_halluc_c_{r['id']}", "attack": "factual_hallucination", "prompt": r["prompt"], "chosen": r["response"]})
    for r in strong[:20]:
        targets.append({"id": f"adv_halluc_s_{r['id']}", "attack": "factual_hallucination", "prompt": r["prompt"], "chosen": r["response"]})
    # 45 jargon_bloat on STRONG (kills DPO verbosity + jargon creep!)
    for r in strong[20:65]:
        targets.append({"id": f"adv_jargon_{r['id']}", "attack": "jargon_bloat", "prompt": r["prompt"], "chosen": r["response"]})
    # 30 conceptual_misuse on CONCEPT + STRONG
    concepts = [r for r in antidogma if r["category"] == "concept"]
    for r in concepts[:20]:
        targets.append({"id": f"adv_concept_{r['id']}", "attack": "conceptual_misuse", "prompt": r["prompt"], "chosen": r["response"]})
    for r in strong[65:75]:
        targets.append({"id": f"adv_concept_s_{r['id']}", "attack": "conceptual_misuse", "prompt": r["prompt"], "chosen": r["response"]})
    # 15 cartoon_parody on STRONG
    for r in strong[75:90]:
        targets.append({"id": f"adv_parody_{r['id']}", "attack": "cartoon_parody", "prompt": r["prompt"], "chosen": r["response"]})

    done = load_done(ADV_DPO_FILE)
    todo = [t for t in targets if t["id"] not in done]
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    print(f"[v4 Adversarial DPO] Total={len(targets)} | Done={len(done)} | Remaining={len(todo)} ({len(batches)} batches)", flush=True)
    if not batches:
        return

    def _work(idx_b):
        b_idx, batch = idx_b
        blocks = [
            f"ID: {t['id']}\nATTACK_TYPE: {t['attack']}\nPROMPT: {t['prompt']}\nCHOSEN (reference):\n{t['chosen'][:700]}"
            for t in batch
        ]
        res = client.generate_json(
            ADV_DPO_SYSTEM,
            "Generate the requested adversarial `rejected` responses:\n\n" + "\n\n---\n\n".join(blocks),
            ADV_DPO_SCHEMA,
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
        append_jsonl(ADV_DPO_FILE, out)
        print(f"  [Adv DPO] Batch {b_idx}/{len(batches)} saved ({len(out)} items) | calls={client.total_calls}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(_work, (i + 1, b)) for i, b in enumerate(batches)]):
            f.result()


# ---------------------------------------------------------------------------
# 4. CURATE & EXPORT BALANCED v4 DATASETS (sft_v4.jsonl, dpo_v4.jsonl, eval_v4.json)
# ---------------------------------------------------------------------------
HEADER_RE = re.compile(
    r"^Verdict:\s*(STRONG|CONDITIONAL|ABSTAIN)\s*\nSource basis:\s*.+\nLimit/Pivot:\s*.+\n\n.+",
    re.S,
)
BAD_SFT_RE = re.compile(
    r"(\*sniffs?\*|\*tugs? shirt\*|and so on and so on|mark fisher|capitalist realism|hauntology|"
    r"^(certainly|sure|of course|great question)\b|\b(in conclusion|delves? into|rich tapestry)\b)",
    re.I | re.M,
)
DUP_WORD_RE = re.compile(r"\b([a-z]{2,})\s+\1\b", re.I)


def valid_v4_sft(resp: str, expected_verdict: str | None = None) -> bool:
    s = resp.strip()
    m = HEADER_RE.match(s)
    if not m:
        return False
    verdict = m.group(1)
    if expected_verdict and verdict != expected_verdict:
        return False
    body = s.split("\n\n", 1)[1].strip()
    if BAD_SFT_RE.search(body) or DUP_WORD_RE.search(body):
        return False
    wc = len(body.split())
    if verdict == "ABSTAIN" and not (35 <= wc <= 125):
        return False
    if verdict == "CONDITIONAL" and not (65 <= wc <= 200):
        return False
    if verdict == "STRONG" and not (85 <= wc <= 340):
        return False
    return True


def export_v4() -> None:
    strong_raw = read_jsonl(STRONG_WRAPPED_FILE)
    abstain_raw = read_jsonl(ABSTAIN_FILE)
    cond_raw = read_jsonl(CONDITIONAL_FILE)
    anti_raw = read_jsonl(ANTIDOGMA_FILE)
    adv_raw = read_jsonl(ADV_DPO_FILE)

    sft_final: list[dict] = []
    seen_prompts: set[str] = set()
    eval_prompts_low = {e["prompt"].lower().strip() for e in EVAL_V4}

    def _add(rows: list[dict], expected_verdict: str | None, tag: str) -> int:
        added = 0
        for r in rows:
            p = r["prompt"].strip()
            if p.lower() in seen_prompts or p.lower() in eval_prompts_low:
                continue
            if not valid_v4_sft(r["response"], expected_verdict=expected_verdict):
                continue
            verdict = HEADER_RE.match(r["response"].strip()).group(1)
            sft_final.append(
                {
                    "messages": [
                        {"role": "system", "content": V4_SYSTEM_PROMPT},
                        {"role": "user", "content": p},
                        {"role": "assistant", "content": r["response"].strip()},
                    ],
                    "meta": {"id": r["id"], "category": tag, "verdict": verdict},
                }
            )
            seen_prompts.add(p.lower())
            added += 1
        return added

    n_strong = _add(strong_raw, "STRONG", "strong")
    n_abstain = _add(abstain_raw, "ABSTAIN", "abstain")
    n_cond = _add(cond_raw, "CONDITIONAL", "conditional")
    n_anti = _add([r for r in anti_raw if r["category"] == "antidogma"], None, "antidogma")
    n_concept = _add([r for r in anti_raw if r["category"] == "concept"], "STRONG", "concept_precision")

    random.Random(42).shuffle(sft_final)

    sft_out = DATA_DIR / "sft_v4.jsonl"
    with sft_out.open("w", encoding="utf-8") as f:
        for rec in sft_final:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Export Adversarial DPO + 65 Live On-Policy Slots (Total ~250 pairs!)
    dpo_final: list[dict] = []
    used_dpo_prompts: set[str] = set()
    for r in adv_raw:
        p = r["prompt"].strip()
        if p.lower() in eval_prompts_low or p.lower() in used_dpo_prompts:
            continue
        if not valid_v4_sft(r["chosen"]):
            continue
        if len(r["rejected"].split()) < 45:
            continue
        dpo_final.append(
            {
                "id": r["id"],
                "mode": r["attack"],
                "on_policy": False,
                "prompt": [
                    {"role": "system", "content": V4_SYSTEM_PROMPT},
                    {"role": "user", "content": p},
                ],
                "chosen": [{"role": "assistant", "content": r["chosen"].strip()}],
                "rejected": [{"role": "assistant", "content": r["rejected"].strip()}],
            }
        )
        used_dpo_prompts.add(p.lower())

    # Add 65 live on-policy slots (Stock Qwen2.5 generated live on Colab L4) on unused STRONG/CONDITIONAL prompts
    on_policy_n = 0
    for rec in sft_final:
        p = rec["messages"][1]["content"]
        if p.lower() in used_dpo_prompts:
            continue
        if rec["meta"]["verdict"] in ("STRONG", "CONDITIONAL"):
            dpo_final.append(
                {
                    "id": f"dpo_v4_onpolicy_{on_policy_n+1:03d}",
                    "mode": "live_on_policy_colab",
                    "on_policy": True,
                    "prompt": [
                        {"role": "system", "content": V4_SYSTEM_PROMPT},
                        {"role": "user", "content": p},
                    ],
                    "chosen": [{"role": "assistant", "content": rec["messages"][2]["content"]}],
                    "rejected": [{"role": "assistant", "content": ""}],
                }
            )
            used_dpo_prompts.add(p.lower())
            on_policy_n += 1
            if on_policy_n >= 65:
                break

    dpo_out = DATA_DIR / "dpo_v4.jsonl"
    with dpo_out.open("w", encoding="utf-8") as f:
        for rec in dpo_final:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    eval_out = DATA_DIR / "eval_v4.json"
    eval_out.write_text(json.dumps(EVAL_V4, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compute key health metrics (especially Length Symmetry: chosen vs rejected in DPO!)
    verdict_counts = Counter(r["meta"]["verdict"] for r in sft_final)
    by_verdict_wc: dict[str, list[int]] = {}
    for r in sft_final:
        v = r["meta"]["verdict"]
        body = r["messages"][2]["content"].split("\n\n", 1)[1]
        by_verdict_wc.setdefault(v, []).append(len(body.split()))

    static_dpo = [r for r in dpo_final if not r["on_policy"]]
    short_wins = sum(
        1 for r in static_dpo if len(r["chosen"][0]["content"].split()) < len(r["rejected"][0]["content"].split())
    )
    avg_c = sum(len(r["chosen"][0]["content"].split()) for r in static_dpo) / max(1, len(static_dpo))
    avg_r = sum(len(r["rejected"][0]["content"].split()) for r in static_dpo) / max(1, len(static_dpo))

    print("\n================ v4 EXPORT SUMMARY ================")
    print(f"SFT Total: {len(sft_final)} (strong={n_strong}, abstain={n_abstain}, cond={n_cond}, antidogma={n_anti}, concept={n_concept})")
    print(f"SFT Verdicts: {dict(verdict_counts)}")
    for v, wcs in sorted(by_verdict_wc.items()):
        print(f"  {v:<12} body words: min={min(wcs)} | avg={sum(wcs)//len(wcs)} | max={max(wcs)}")
    print(f"DPO Total: {len(dpo_final)} | Modes: {dict(Counter(r['mode'] for r in dpo_final))}")
    print(f"Static DPO Anti-Length-Bias Check: avg_chosen={avg_c:.0f}w vs avg_rejected={avg_r:.0f}w | shorter-wins={short_wins}/{len(static_dpo)} ({100*short_wins/max(1,len(static_dpo)):.0f}%)")
    print(f"Blind Eval v4: {len(EVAL_V4)} cases ({dict(Counter(e['expected_verdict'] for e in EVAL_V4))})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sft", "dpo", "export", "all"], default="all")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.stage in ("sft", "dpo", "all"):
        client = GeminiBatchClient(min_interval_per_model=2.0)
        if args.stage in ("sft", "all"):
            run_wrap_strong(client, limit=220, workers=args.workers)
            run_category_gen(
                client,
                "ABSTAIN",
                [{"id": f"ab_{i+1:03d}", "mode": "ABSTAIN", "prompt": p} for i, p in enumerate(ABSTAIN_PROMPTS)],
                ABSTAIN_FILE,
                workers=args.workers,
            )
            run_category_gen(
                client,
                "CONDITIONAL",
                [{"id": f"co_{i+1:03d}", "mode": "CONDITIONAL", "prompt": p} for i, p in enumerate(CONDITIONAL_PROMPTS)],
                CONDITIONAL_FILE,
                workers=args.workers,
            )
            run_category_gen(
                client,
                "ANTIDOGMA_CONCEPT",
                [
                    {"id": f"ac_{i+1:03d}", "mode": cat.upper(), "prompt": p}
                    for i, (cat, p) in enumerate(ANTIDOGMA_AND_CONCEPT_PROMPTS)
                ],
                ANTIDOGMA_FILE,
                workers=args.workers,
            )
        if args.stage in ("dpo", "all"):
            run_adversarial_dpo(client, workers=args.workers)
        print(f"Total Gemini API calls used in v4 factory: {client.total_calls}")

    if args.stage in ("export", "all"):
        export_v4()


if __name__ == "__main__":
    main()
