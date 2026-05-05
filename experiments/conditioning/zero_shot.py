#!/usr/bin/env python3
"""Manual conditioning experiment — static and specification-driven prompting.

Compares two manual diversity-injection strategies:
  1. static                 – class-conditional prompting + nucleus sampling
                              (standard ZeroGen/ProGen-style baseline)
  2. specification_driven   – parametric template with independently sampled
                              attribute dimensions (AttrPrompt-style)

Note on cross-experiment comparisons: manual methods inject no few-shot
demonstrations, while example-based methods (few_shot) condition on
k-shot context.  All methods share the same system/user prompt convention:
system = fixed role, user = schema + conditioning + instruction.

Usage:
  python experiments/conditioning/zero_shot.py --size 1000
  python experiments/conditioning/zero_shot.py --size 1000 --model gpt41mini
"""

import argparse
import asyncio
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmark_runner.data.shuffle import load_real_training

from generate import (
    BENCHMARKS,
    BENCHMARK_LIST,
    NO_RECIPE_DIR,
    GEN_DIR,
    GenConfig,
    build_user_prompt,
    generate_dataset,
    load_labels,
    resolve_model,
)
from prompting import (
    build_attribute_constraints,
    sample_slots,
)

OUT_DIR = NO_RECIPE_DIR / "artifacts" / "conditioning_manual"
MAX_PARALLEL = 5

STATIC_CONFIG = GenConfig(temperature=1.0, top_p=0.9)
TEMPLATE_CONFIG = GenConfig(temperature=1.0)
STATIC_TAG = "static"

# ── Persona pool for PersonaHub-style generation ─────────────────────────

_PERSONAS: list[str] = [
    "a retired nurse from rural Tennessee",
    "a 22-year-old software engineer in Berlin",
    "a high school history teacher in suburban Ohio",
    "a freelance journalist covering Southeast Asia",
    "a 67-year-old grandmother learning to use a smartphone",
    "a first-generation college student from rural Mississippi",
    "a Marine Corps veteran now working in logistics",
    "a Nigerian entrepreneur running an e-commerce business",
    "a French pastry chef who moved to New York City",
    "a transgender activist and community organizer in Portland",
    "a 14-year-old competitive chess player in Moscow",
    "a Kenyan wildlife conservationist",
    "a bilingual Spanish-English teacher in a Los Angeles public school",
    "a hedge fund analyst in Singapore",
    "a blind software developer specializing in accessibility tools",
    "a Palestinian journalist working for an international news agency",
    "a sushi chef who trained in Tokyo for 10 years",
    "a climate scientist based in Antarctica for six months",
    "a Brazilian indigenous rights lawyer",
    "a 35-year-old stay-at-home parent with three children",
    "a Korean pop music producer in Seoul",
    "an Amish carpenter who rarely uses the internet",
    "a refugee from Syria now living in Stockholm",
    "a retired NASA astronaut turned university professor",
    "a 19-year-old college dropout starting a food truck business",
    "a Tibetan monk studying Western philosophy",
    "an Argentine tango dancer and instructor",
    "a rural Canadian farmer dealing with climate variability",
    "a Filipina domestic worker in Hong Kong",
    "a neurodivergent software tester advocating for inclusive design",
    "a 45-year-old corporate lawyer switching careers to social work",
    "a young Ugandan entrepreneur building solar energy solutions",
    "an Iranian mathematician living in exile in France",
    "a Vietnam War veteran dealing with PTSD",
    "a 28-year-old influencer focused on sustainable fashion",
    "a Māori cultural educator in New Zealand",
    "an elderly Chinese calligraphy master",
    "a Mexican street food vendor in Mexico City",
    "a Scottish whisky distiller",
    "a mid-career nurse practitioner in rural Appalachia",
    "a young queer activist in conservative rural America",
    "a documentary filmmaker covering conflict zones",
    "a Palestinian-American community college professor",
    "a professional video game streamer based in South Korea",
    "a 55-year-old insurance actuary returning to graduate school",
    "an Ethiopian long-distance runner training for the Olympics",
    "a deaf sign-language interpreter working in courts",
    "a Japanese robotics researcher at MIT",
    "a single mother of twins running a daycare center",
    "a Scandinavian urban planner focused on walkable cities",
    "a retired judge who now teaches constitutional law",
    "a Somali-American community health worker in Minneapolis",
    "a West African griot (oral historian) adapting traditions for YouTube",
    "a Hungarian data scientist working for a healthcare startup",
    "a 30-year-old former gang member now a youth counselor",
    "a Cuban jazz musician who emigrated to Miami",
    "a Native American environmental attorney",
    "a Bangladeshi garment worker advocating for labor rights",
    "a 16-year-old coding prodigy from India",
    "a Swiss watch repair artisan",
    "a 60-year-old marathon runner who took up running after retirement",
    "a forensic accountant working on financial crime cases",
    "a certified midwife in a low-income urban neighborhood",
    "a Ghanaian economist advising on infrastructure policy",
    "a Taiwanese food blogger living in Paris",
    "a blind professional tennis player who coaches wheelchair athletes",
    "a 40-year-old nurse retraining as a data analyst",
    "a former child soldier turned peace advocate in Uganda",
    "a Polish video game developer with a focus on historical accuracy",
    "a Peruvian shaman integrating traditional medicine with modern healthcare",
    "a Colombian journalist investigating environmental crimes",
    "a Yemeni refugee rebuilding her life in Germany as a nurse",
    "a Norwegian marine biologist studying Arctic ice loss",
    "a Mongolian herder adapting to extreme climate change",
    "a Brooklyn hip-hop producer and community arts organizer",
    "a 52-year-old librarian learning machine learning online",
    "a Lebanese chef running a restaurant in Beirut after the 2020 explosion",
    "an Israeli-Arab translator working in conflict mediation",
    "a software architect in her early 50s fighting ageism in tech",
    "a Venezuelan doctor practicing in Colombia after fleeing Caracas",
    "a young Scottish independence activist and blogger",
    "a hearing-impaired theater director adapting shows for deaf audiences",
    "a retired professional cyclist now coaching youth in Belgium",
    "a Haitian entrepreneur building supply chains after the 2021 earthquake",
    "an Inuit hunter sharing traditional knowledge of ice conditions",
    "a Pakistani academic researching urban slums in Karachi",
    "a former Wall Street trader turned Buddhist monk",
    "a Rwandan genocide survivor turned reconciliation advocate",
    "a 24-year-old gig economy worker juggling three delivery apps",
    "a marine veteran turned social entrepreneur in Detroit",
    "a Lithuanian cybersecurity researcher working for the EU",
    "a Sri Lankan Tamil diaspora writer in London",
    "an early childhood educator in a Navajo Nation reservation school",
    "a data journalist exposing misinformation in Eastern Europe",
    "a Chinese-American second-generation restaurant owner in San Francisco",
    "a Jordanian female engineer leading water scarcity projects",
    "a Zimbabwean farmer using smartphone apps to combat crop disease",
    "a first responder dealing with the mental health costs of emergency work",
    "a Canadian Indigenous artist blending digital media with traditional motifs",
    "an Afghan interpreter who worked with NATO forces now seeking asylum",
    "a 70-year-old retiree who writes a popular tech newsletter",
    "a Portuguese tile artist preserving azulejo traditions for modern architecture",
]

# ── Benchmark domain taxonomies for GLAN-style generation ────────────────

_TAXONOMIES: dict[str, list[str]] = {
    "conll2003": [
        "Journalism > Wire Services > Sports Results",
        "Journalism > Wire Services > Political Summits",
        "Journalism > Newspaper > Business Acquisitions",
        "Journalism > Newspaper > Court Rulings",
        "Journalism > Feature Writing > Technology Companies",
        "Journalism > Feature Writing > Environmental Disasters",
        "Journalism > Investigative > Financial Scandals",
        "Journalism > Investigative > Geopolitical Conflicts",
        "Media > Entertainment > Film Industry",
        "Media > Entertainment > Music Awards",
        "Media > Sports > International Tournaments",
        "Media > Sports > Athlete Profiles",
        "Science Communication > Research > Space Exploration",
        "Science Communication > Research > Medical Breakthroughs",
        "Business Journalism > Finance > Market Reports",
        "Business Journalism > Finance > IPO Announcements",
        "Politics > Elections > Campaign Coverage",
        "Politics > Elections > Voting Results",
        "Politics > International > Diplomatic Meetings",
        "Politics > International > Sanctions and Treaties",
    ],
    "clinc150": [
        "Travel > Booking > Flight Reservation",
        "Travel > Booking > Hotel Inquiry",
        "Travel > Information > Visa Requirements",
        "Finance > Banking > Account Balance",
        "Finance > Banking > Money Transfer",
        "Finance > Investment > Stock Queries",
        "Smart Home > Control > Lighting",
        "Smart Home > Control > Thermostat",
        "Smart Home > Security > Door Locks",
        "Calendar > Scheduling > Set Reminder",
        "Calendar > Scheduling > Cancel Event",
        "Calendar > Queries > Check Availability",
        "Entertainment > Music > Playback Control",
        "Entertainment > Movies > Streaming Search",
        "Entertainment > News > Headline Fetch",
        "Shopping > Orders > Track Package",
        "Shopping > Orders > Return Item",
        "Shopping > Search > Product Recommendation",
        "Communication > Messaging > Send Text",
        "Communication > Calls > Call Contact",
    ],
    "banking77": [
        "Accounts > Management > Account Opening",
        "Accounts > Management > Account Closure",
        "Accounts > Management > Balance Inquiry",
        "Payments > Transfers > Domestic Transfer",
        "Payments > Transfers > International Wire",
        "Payments > Cards > Lost or Stolen Card",
        "Payments > Cards > Card Activation",
        "Payments > Cards > Contactless Payments",
        "Loans > Mortgage > Application",
        "Loans > Mortgage > Repayment",
        "Loans > Personal > Overdraft",
        "Loans > Personal > Credit Limit",
        "Disputes > Fraud > Unauthorized Transaction",
        "Disputes > Fraud > Chargeback Request",
        "Disputes > Billing > Incorrect Charge",
        "Savings > Accounts > Interest Rate",
        "Savings > Accounts > Fixed Deposit",
        "Digital Banking > Mobile App > Login Issues",
        "Digital Banking > Mobile App > Two-Factor Authentication",
        "Digital Banking > Online > Statement Download",
    ],
    "mnli": [
        "Logic > Entailment > Factual Implication",
        "Logic > Entailment > Causal Reasoning",
        "Logic > Contradiction > Negation",
        "Logic > Contradiction > Temporal Conflict",
        "Logic > Neutral > Unrelated Information",
        "Logic > Neutral > Indirect Relationship",
        "Language > Semantics > Lexical Paraphrase",
        "Language > Semantics > Quantifier Scope",
        "Language > Pragmatics > Implicature",
        "Language > Pragmatics > Presupposition",
        "Domain > Science > Biological Facts",
        "Domain > Science > Physical Laws",
        "Domain > Society > Cultural Practices",
        "Domain > Society > Historical Events",
        "Domain > Law > Legal Definitions",
        "Domain > Law > Court Decisions",
        "Domain > Sports > Game Rules",
        "Domain > Sports > Athletic Records",
        "Domain > Arts > Literary Works",
        "Domain > Arts > Musical Compositions",
    ],
    "squad_v2": [
        "History > Ancient > Civilizations",
        "History > Modern > World Wars",
        "History > Modern > Cold War",
        "Science > Biology > Ecology",
        "Science > Biology > Genetics",
        "Science > Physics > Thermodynamics",
        "Science > Physics > Quantum Mechanics",
        "Technology > Computing > Internet History",
        "Technology > Computing > Artificial Intelligence",
        "Geography > Physical > Mountains and Rivers",
        "Geography > Political > Nations and Capitals",
        "Literature > Fiction > Novels",
        "Literature > Non-Fiction > Biographies",
        "Philosophy > Ethics > Moral Dilemmas",
        "Philosophy > Epistemology > Knowledge Theory",
        "Economics > Macroeconomics > Inflation",
        "Economics > Microeconomics > Markets",
        "Arts > Music > Composers",
        "Arts > Visual Arts > Movements",
        "Mathematics > Number Theory > Primes",
    ],
    "cuad": [
        "Contract Law > Agreements > Service Agreements",
        "Contract Law > Agreements > License Agreements",
        "Contract Law > Obligations > Payment Terms",
        "Contract Law > Obligations > Deliverable Schedules",
        "Contract Law > Termination > For Cause",
        "Contract Law > Termination > For Convenience",
        "Intellectual Property > Licensing > Patent Rights",
        "Intellectual Property > Licensing > Copyright",
        "Intellectual Property > Confidentiality > NDA Clauses",
        "Intellectual Property > Confidentiality > Trade Secrets",
        "Liability > Indemnification > Third-Party Claims",
        "Liability > Indemnification > Consequential Damages",
        "Liability > Limitations > Caps on Liability",
        "Liability > Limitations > Exclusions",
        "Dispute Resolution > Arbitration > Mandatory Arbitration",
        "Dispute Resolution > Litigation > Governing Law",
        "Employment > Non-Compete > Geographic Scope",
        "Employment > Non-Compete > Duration",
        "Regulatory > Compliance > GDPR",
        "Regulatory > Compliance > Export Controls",
    ],
    "gsm8k": [
        "Arithmetic > Basic Operations > Addition and Subtraction",
        "Arithmetic > Basic Operations > Multiplication and Division",
        "Arithmetic > Fractions > Mixed Numbers",
        "Arithmetic > Fractions > Ratio and Proportion",
        "Word Problems > Money > Shopping and Discounts",
        "Word Problems > Money > Savings and Interest",
        "Word Problems > Time > Rate Problems",
        "Word Problems > Time > Scheduling and Duration",
        "Word Problems > Distance > Speed and Travel",
        "Word Problems > Distance > Area and Perimeter",
        "Multi-Step > Sequences > Pattern Recognition",
        "Multi-Step > Sequences > Running Totals",
        "Multi-Step > Allocation > Sharing and Division",
        "Multi-Step > Allocation > Comparison Problems",
        "Applied Math > Cooking > Ingredient Scaling",
        "Applied Math > Cooking > Unit Conversion",
        "Applied Math > Sports > Scoring and Statistics",
        "Applied Math > Construction > Measurement",
        "Applied Math > Nature > Growth and Decay",
        "Applied Math > Economics > Profit and Loss",
    ],
    "spider": [
        "Databases > E-Commerce > Products",
        "Databases > E-Commerce > Orders",
        "Databases > E-Commerce > Customers",
        "Databases > Healthcare > Patients",
        "Databases > Healthcare > Appointments",
        "Databases > Healthcare > Prescriptions",
        "Databases > Academia > Courses",
        "Databases > Academia > Students",
        "Databases > Academia > Professors",
        "Databases > Finance > Transactions",
        "Databases > Finance > Accounts",
        "Databases > Travel > Flights",
        "Databases > Travel > Hotels",
        "Databases > Media > Movies",
        "Databases > Media > Music",
        "SQL > Aggregations > COUNT and GROUP BY",
        "SQL > Aggregations > AVG and SUM",
        "SQL > Joins > Inner Join",
        "SQL > Joins > Left Join",
        "SQL > Subqueries > Correlated Subquery",
    ],
    "samsum": [
        "Conversations > Planning > Event Coordination",
        "Conversations > Planning > Travel Arrangements",
        "Conversations > Personal > Relationship Advice",
        "Conversations > Personal > Family Discussion",
        "Conversations > Work > Project Deadlines",
        "Conversations > Work > Colleague Disagreements",
        "Conversations > Leisure > Restaurant Choices",
        "Conversations > Leisure > Weekend Plans",
        "Conversations > Technology > Troubleshooting",
        "Conversations > Technology > App Recommendations",
        "Conversations > News > Current Events",
        "Conversations > News > Local Issues",
        "Conversations > Humor > Jokes and Banter",
        "Conversations > Humor > Sarcasm",
        "Conversations > Health > Medical Appointments",
        "Conversations > Health > Fitness and Diet",
        "Conversations > Shopping > Purchase Decisions",
        "Conversations > Shopping > Online Orders",
        "Conversations > Finance > Splitting Bills",
        "Conversations > Finance > Budget Planning",
    ],
    "bfcl": [
        "APIs > Weather > Current Conditions",
        "APIs > Weather > Forecast",
        "APIs > Calendar > Event Creation",
        "APIs > Calendar > Availability Check",
        "APIs > Files > Read and Write",
        "APIs > Files > Search and Filter",
        "APIs > Database > CRUD Operations",
        "APIs > Database > Aggregation Queries",
        "APIs > Email > Send Message",
        "APIs > Email > Inbox Search",
        "APIs > Maps > Location Lookup",
        "APIs > Maps > Route Calculation",
        "APIs > Payments > Charge Customer",
        "APIs > Payments > Refund Processing",
        "APIs > Notifications > Push Alert",
        "APIs > Notifications > Email Trigger",
        "APIs > Analytics > Event Tracking",
        "APIs > Analytics > Report Generation",
        "APIs > Authentication > Login",
        "APIs > Authentication > Token Refresh",
    ],
    "hellaswag": [
        "Daily Life > Cooking > Meal Preparation",
        "Daily Life > Cooking > Kitchen Cleanup",
        "Daily Life > Grooming > Personal Hygiene",
        "Daily Life > Grooming > Hair and Makeup",
        "Daily Life > Household > Cleaning Routines",
        "Daily Life > Household > Laundry",
        "Sports > Team Sports > Soccer Drills",
        "Sports > Team Sports > Basketball Plays",
        "Sports > Individual > Gymnastics Routines",
        "Sports > Individual > Weightlifting Form",
        "DIY > Home Repair > Plumbing Fixes",
        "DIY > Home Repair > Electrical Work",
        "DIY > Crafts > Woodworking Projects",
        "DIY > Crafts > Sewing and Knitting",
        "Outdoors > Gardening > Planting",
        "Outdoors > Gardening > Pruning",
        "Outdoors > Recreation > Camping Setup",
        "Outdoors > Recreation > Fishing Techniques",
        "Social > Celebrations > Party Planning",
        "Social > Celebrations > Gift Wrapping",
    ],
    "xsum": [
        "News > Politics > Elections and Voting",
        "News > Politics > Government Policy",
        "News > Politics > International Relations",
        "News > Business > Corporate Finance",
        "News > Business > Startups and Tech",
        "News > Science > Medical Research",
        "News > Science > Space Exploration",
        "News > Science > Climate and Environment",
        "News > Sports > Football Results",
        "News > Sports > Olympics and Athletics",
        "News > Crime > Court Cases",
        "News > Crime > Policing and Investigations",
        "News > Education > School Policy",
        "News > Education > University Research",
        "News > Health > Public Health",
        "News > Health > NHS and Healthcare Systems",
        "News > Technology > Social Media",
        "News > Technology > Cybersecurity",
        "News > Culture > Arts and Entertainment",
        "News > Culture > Heritage and History",
    ],
}

_TAXONOMIES["gsm8k_cot_llama"] = _TAXONOMIES["gsm8k"]


# ── Generation ───────────────────────────────────────────────────────────


async def generate_static(model_short: str, size: int):
    """Method 1: fixed prompt + stochastic decoding (baseline).

    System prompt is the fixed role sentence.  User prompt contains the
    output schema and generation instruction (identical across calls
    except for the class-conditional label).

    Diversity comes from nucleus sampling (top_p=0.9).
    """
    mc = resolve_model(model_short)
    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        labels = load_labels(bench) if spec["type"] == "classification" else None

        def prompt_fn(
            _idx,
            _bench=bench,
            _spec=spec,
            _labels=labels,
        ):
            target = random.choice(_labels) if _labels else None
            return _spec["role"], build_user_prompt(_bench, _spec, target_label=target)

        await generate_dataset(
            bench=bench,
            method_tag=STATIC_TAG,
            mc=mc,
            size=size,
            config=STATIC_CONFIG,
            prompt_fn=prompt_fn,
        )


async def generate_specification_driven(model_short: str, size: int):
    """Method 2: attributed prompt templates + stochastic decoding.

    System prompt is the same fixed role sentence as the static method.
    User prompt contains the output schema plus independently sampled
    attribute constraints (style, topic, length, complexity) that change
    every call.

    Diversity comes from prompt variation; decoding uses default
    temperature=1.0 without nucleus sampling.
    """
    mc = resolve_model(model_short)
    tag = "specification_driven"
    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        labels = load_labels(bench) if spec["type"] == "classification" else None

        def prompt_fn(
            _idx,
            _bench=bench,
            _spec=spec,
            _labels=labels,
        ):
            slots = sample_slots(_bench)
            attr_block = build_attribute_constraints(_bench, slots)
            target = random.choice(_labels) if _labels else None
            usr_p = build_user_prompt(
                _bench, _spec, target_label=target, attributes_block=attr_block,
            )
            return _spec["role"], usr_p

        await generate_dataset(
            bench=bench,
            method_tag=tag,
            mc=mc,
            size=size,
            config=TEMPLATE_CONFIG,
            prompt_fn=prompt_fn,
        )


async def generate_persona_based(model_short: str, size: int):
    """Method 3: PersonaHub-style persona-injected prompting.

    System prompt injects a randomly sampled diverse persona on every call,
    following Ge et al. (2024) "Scaling Synthetic Data Creation with 1 Billion
    Personas".  The user prompt stays identical to the static method; diversity
    comes from the persona shifting the model's implicit perspective.

    Persona is written into the system prompt as:
      "You are writing as [persona]. [role]."
    """
    mc = resolve_model(model_short)
    tag = "persona_based"
    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        labels = load_labels(bench) if spec["type"] == "classification" else None

        def prompt_fn(
            _idx,
            _bench=bench,
            _spec=spec,
            _labels=labels,
        ):
            persona = random.choice(_PERSONAS)
            sys_p = f"You are writing as {persona}. {_spec['role']}"
            target = random.choice(_labels) if _labels else None
            usr_p = build_user_prompt(_bench, _spec, target_label=target)
            return sys_p, usr_p

        await generate_dataset(
            bench=bench,
            method_tag=tag,
            mc=mc,
            size=size,
            config=STATIC_CONFIG,
            prompt_fn=prompt_fn,
        )


async def generate_taxonomy_driven(model_short: str, size: int):
    """Method 4: GLAN-style taxonomy-driven concept sampling.

    Implements the key idea from Liang et al. (2024) "GLAN: Generalized
    Instruction Tuning".  Each benchmark's knowledge domain is decomposed into
    a 3-level taxonomy (discipline → subject → topic).  A random leaf concept
    is sampled each call and injected into the user prompt as:
      "Generate an example related to: [concept]"

    Diversity comes from the structured coverage of the domain taxonomy.
    """
    mc = resolve_model(model_short)
    tag = "taxonomy_driven"
    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        labels = load_labels(bench) if spec["type"] == "classification" else None
        taxonomy = _TAXONOMIES.get(bench, [
            "General Knowledge > Core Concepts > Typical Examples",
            "General Knowledge > Core Concepts > Edge Cases",
            "General Knowledge > Advanced Topics > Specialized Examples",
        ])

        def prompt_fn(
            _idx,
            _bench=bench,
            _spec=spec,
            _labels=labels,
            _taxonomy=taxonomy,
        ):
            concept = random.choice(_taxonomy)
            target = random.choice(_labels) if _labels else None
            base_usr = build_user_prompt(_bench, _spec, target_label=target)
            usr_p = f"{base_usr}\n\nGenerate an example related to: {concept}"
            return _spec["role"], usr_p

        await generate_dataset(
            bench=bench,
            method_tag=tag,
            mc=mc,
            size=size,
            config=TEMPLATE_CONFIG,
            prompt_fn=prompt_fn,
        )


# ── Benchmark evaluation ────────────────────────────────────────────────

ALL_METHOD_TAGS = [
    STATIC_TAG,
    "specification_driven",
    "persona_based",
    "taxonomy_driven",
]


def _run_one_benchmark(
    bench: str, model: str, size: int, out: Path,
    backend: str = "local",
) -> tuple[str, bool]:
    real_train = load_real_training(bench, size)
    train_args = ["--train", f"real_n{size}={real_train}"]

    any_found = False
    for tag in ALL_METHOD_TAGS:
        gen_file = GEN_DIR / f"{bench}_{tag}_{model}_n{size}.jsonl"
        if gen_file.exists():
            train_args += ["--train", f"{tag}_{model}_n{size}={gen_file}"]
            any_found = True
        else:
            print(f"  {bench}: WARN — {gen_file.name} not found, skipping {tag}")

    if not any_found:
        print(f"  SKIP — no generated data found for {bench}")
        return bench, False

    cmd = [
        "benchmark-runner", "run",
        "--benchmark", bench,
        *train_args,
        "--out", str(out / bench),
            "--backend", backend,
    ]

    result = subprocess.run(cmd, cwd=str(NO_RECIPE_DIR))
    ok = result.returncode == 0
    print(f"  {bench} {'OK' if ok else f'FAILED (exit code {result.returncode})'}")
    return bench, ok


def run_benchmarks(model: str, size: int, backend: str = "local"):
    out = OUT_DIR / f"{model}_n{size}"
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n  Running {len(BENCHMARK_LIST)} benchmarks (max_workers={MAX_PARALLEL})...")
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        futures = {
            pool.submit(_run_one_benchmark, bench, model, size, out, backend): bench
            for bench in BENCHMARK_LIST
        }
        for future in as_completed(futures):
            bench, ok = future.result()
            if not ok:
                print(f"  {bench} — did not complete successfully")


# ── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Manual conditioning experiment",
    )
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--model", type=str, default="llama70b")
    parser.add_argument(
        "--benchmarks", nargs="+", default=None, metavar="BENCH",
        help="Run only these benchmarks (default: all)",
    )
    parser.add_argument(
        "--backend", type=str, default="local",
        choices=["local", "tinker", "private_http"],
        help="Training backend",
    )
    args = parser.parse_args()

    if args.benchmarks:
        from generate import BENCHMARK_LIST as _all
        unknown = set(args.benchmarks) - set(_all)
        if unknown:
            parser.error(f"Unknown benchmarks: {unknown}. Choose from: {_all}")
        BENCHMARK_LIST[:] = args.benchmarks

    print(f"\n{'='*60}")
    print(f"  Manual Conditioning Experiment")
    print(f"  Size: {args.size} | Model: {args.model}")
    print(f"  Benchmarks: {', '.join(BENCHMARK_LIST)}")
    print(f"  Methods: {', '.join(ALL_METHOD_TAGS)}")
    print(f"{'='*60}")

    print(f"\n--- Method 1: Static prompting ---")
    asyncio.run(generate_static(args.model, args.size))

    print(f"\n--- Method 2: Specification-driven prompting ---")
    asyncio.run(generate_specification_driven(args.model, args.size))

    print(f"\n--- Method 3: Persona-based prompting ---")
    asyncio.run(generate_persona_based(args.model, args.size))

    print(f"\n--- Method 4: Taxonomy-driven prompting ---")
    asyncio.run(generate_taxonomy_driven(args.model, args.size))

    print(f"\n--- Evaluating all methods ---")
    run_benchmarks(args.model, args.size, backend=args.backend)

    print(f"\n{'='*60}")
    print(f"  Manual conditioning complete. Results in: {OUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
