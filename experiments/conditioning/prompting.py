"""Template-based prompt construction for conditioning experiments.

Parametric templates with independently sampled attribute dimensions
(style, topic, length, complexity), presented as numbered constraints
following the AttrPrompt methodology (Yu et al., NeurIPS 2023).
"""

import random


# ── Attribute dimensions ─────────────────────────────────────────────────
# Each dimension is curated per-benchmark to reflect realistic diversity
# within that task's domain. Generic fallbacks cover unseen benchmarks.

STYLE_POOLS: dict[str, list[str]] = {
    "conll2003": [
        "wire service dispatch", "newspaper article", "editorial column",
        "sports score line", "financial brief", "feature story",
        "press release", "wire byline or dateline", "investigative report", "race or match result",
    ],
    "clinc150": [
        "terse command", "polite request", "casual shorthand",
        "verbose explanation", "follow-up question", "frustrated complaint",
        "formal inquiry", "conversational aside", "confirmation check", "dictated note",
    ],
    "banking77": [
        "formal complaint", "casual inquiry", "urgent request",
        "polite question", "frustrated message", "brief notification",
        "detailed explanation", "confused rambling", "follow-up reply", "first-contact message",
    ],
    "mnli": [
        "academic prose", "news reporting", "conversational",
        "narrative fiction", "instructional", "legal or regulatory",
        "encyclopedic", "opinion or editorial", "transcribed speech", "technical writing",
    ],
    "squad_v2": [
        "encyclopedic", "textbook passage", "journalistic",
        "narrative history", "technical documentation", "biographical",
        "analytical essay", "popular science", "travel or cultural guide", "historical account",
    ],
    "cuad": [
        "boilerplate standard", "heavily negotiated", "aggressive or one-sided",
        "conservative or protective", "plain-language modern", "archaic or formal",
        "startup-style brief", "regulatory compliance", "cross-border international", "amendment or addendum",
    ],
    "gsm8k": [
        "textbook exercise", "real-world shopping scenario", "story problem with characters",
        "puzzle or riddle format", "multi-character narrative", "classroom or school setting",
        "cooking or recipe scenario", "travel and distance scenario", "sports or games setup", "sharing or division scenario",
    ],
    "spider": [
        "natural question", "formal analytical query", "keyword-style",
        "conversational phrasing", "compound question with AND", "superlative question (most/least)",
        "counting question", "comparison question", "lookup by specific value", "aggregation question (average/total)",
    ],
    "samsum": [
        "casual texting with emoji", "work or office discussion", "planning and logistics",
        "argument or disagreement", "catching up or gossip", "group coordination (3+ people)",
        "advice-seeking conversation", "technical troubleshooting", "relationship or personal talk", "quick information exchange",
    ],
    "bfcl": [
        "direct imperative command", "natural conversational request", "formal specification",
        "vague or underspecified ask", "compound multi-step request", "question requiring lookup",
        "request with explicit parameter values", "exploratory or open-ended question", "follow-up to previous action", "domain-specific professional query",
    ],
}

_DEFAULT_STYLES = [
    "formal", "casual", "conversational", "narrative",
    "technical", "journalistic", "instructional", "analytical",
    "professional", "informal",
]

# Lengths grounded in actual benchmark data distributions (p5–p95)
LENGTH_POOLS: dict[str, list[str]] = {
    # conll2003: p5=2w, median=10w, p95=37w
    "conll2003": [
        "headline or fragment (2-4 words)", "short byline or score (4-6 words)",
        "brief sentence (6-10 words)", "typical news sentence (10-15 words)",
        "one to two sentences (15-22 words)", "two full sentences (22-30 words)",
        "short paragraph (30-40 words)", "medium paragraph (40-55 words)",
        "longer passage (55-75 words)", "extended multi-sentence passage (75-110 words)",
    ],
    # clinc150: p5=4w, median=8w, p95=14w
    "clinc150": [
        "terse fragment (2-4 words)", "brief command (4-5 words)",
        "short utterance (5-7 words)", "typical utterance (7-8 words)",
        "slightly longer utterance (8-10 words)", "medium utterance (10-11 words)",
        "detailed request (11-14 words)", "elaborated utterance (14-18 words)",
        "multi-clause utterance (18-22 words)", "verbose multi-part request (22-28 words)",
    ],
    # banking77: p5=5w, median=10w, p95=29w
    "banking77": [
        "terse question (4-6 words)", "brief query (6-8 words)",
        "short message (8-10 words)", "typical customer message (10-13 words)",
        "slightly detailed query (13-17 words)", "medium message (17-22 words)",
        "detailed message with specifics (22-29 words)", "extended explanation (29-40 words)",
        "multi-sentence complaint (40-55 words)", "lengthy message with context (55-80 words)",
    ],
    # mnli: p5=12w, median=29w, p95=59w (premise+hypothesis combined)
    "mnli": [
        "very brief pair (8-14 words total)", "short pair (14-20 words total)",
        "concise pair (20-25 words total)", "typical pair (25-30 words total)",
        "moderate pair (30-37 words total)", "medium pair (37-45 words total)",
        "detailed pair (45-55 words total)", "extended pair (55-65 words total)",
        "long pair with context (65-80 words total)", "elaborate pair (80-100 words total)",
    ],
    # squad_v2: p5=53w, median=110w, p95=212w (context paragraph)
    "squad_v2": [
        "brief factual blurb (40-65 words)", "short paragraph (65-85 words)",
        "concise passage (85-100 words)", "typical paragraph (100-120 words)",
        "standard passage (120-140 words)", "medium-long passage (140-165 words)",
        "detailed passage (165-200 words)", "extended paragraph (200-240 words)",
        "long multi-sentence passage (240-300 words)", "full article section (300-400 words)",
    ],
    # cuad: generating excerpts, not full contracts; realistic clause = 50-500w
    "cuad": [
        "single sentence clause (15-35 words)", "brief definition (35-60 words)",
        "short provision (60-100 words)", "standard clause (100-150 words)",
        "medium section (150-220 words)", "detailed provision (220-300 words)",
        "multi-clause paragraph (300-400 words)", "extended section with sub-parts (400-550 words)",
        "full article with recitals (550-750 words)", "comprehensive multi-article excerpt (750-1000 words)",
    ],
    # gsm8k: p5=23w, median=42w, p95=79w
    "gsm8k": [
        "brief one-step problem (10-20 words)", "concise setup (20-28 words)",
        "short problem (28-34 words)", "typical problem (34-42 words)",
        "moderate problem (42-50 words)", "detailed problem (50-60 words)",
        "longer multi-step problem (60-72 words)", "elaborate scenario (72-85 words)",
        "extended narrative problem (85-110 words)", "complex context-rich problem (110-150 words)",
    ],
    # spider: p5=6w, median=12w, p95=20w (question only)
    "spider": [
        "minimal query (3-6 words)", "brief question (6-9 words)",
        "short question (9-11 words)", "typical question (11-13 words)",
        "standard question (13-15 words)", "slightly detailed question (15-17 words)",
        "detailed question (17-20 words)", "question with constraints (20-24 words)",
        "compound question (24-30 words)", "verbose multi-part question (30-40 words)",
    ],
    # samsum: p5=18w, median=73w, p95=237w; turns p5=3, median=10, p95=24
    "samsum": [
        "brief exchange (2-3 turns, 15-30 words)", "short back-and-forth (3-5 turns, 30-50 words)",
        "quick conversation (5-7 turns, 50-75 words)", "typical dialogue (7-10 turns, 75-110 words)",
        "moderate conversation (10-12 turns, 110-140 words)", "extended discussion (12-15 turns, 140-180 words)",
        "long conversation (15-18 turns, 180-230 words)", "lengthy dialogue (18-22 turns, 230-290 words)",
        "very long exchange (22-26 turns, 290-370 words)", "marathon conversation (26-32 turns, 370-500 words)",
    ],
    # bfcl: p5=9w, median=19w, p95=106w (question only)
    "bfcl": [
        "terse command (3-8 words)", "brief request (8-12 words)",
        "short question (12-16 words)", "typical request (16-22 words)",
        "slightly detailed request (22-30 words)", "detailed request with context (30-45 words)",
        "multi-part request (45-65 words)", "verbose request with specifics (65-85 words)",
        "elaborate scenario with constraints (85-110 words)", "extended multi-step request (110-150 words)",
    ],
}

_DEFAULT_LENGTHS = [
    "very short (under 15 words)", "short (15-30 words)",
    "medium-short (30-50 words)", "medium (50-80 words)",
    "medium-long (80-120 words)", "long (120-170 words)",
    "very long (170-250 words)", "extra long (250-350 words)",
    "single sentence", "multi-paragraph",
]

COMPLEXITY_POOLS: dict[str, list[str]] = {
    "conll2003": [
        "straightforward with common entity types", "no entities present",
        "rare or emerging named entities", "entities with ambiguous boundaries",
        "many entities in a dense passage", "entities requiring world knowledge to classify",
        "abbreviated or acronym-heavy entities", "entities in quoted or reported speech",
        "mix of PER, ORG, LOC in one sentence", "entity at start or end boundary of text",
    ],
    "clinc150": [
        "clear single-intent utterance", "ambiguous between two similar intents",
        "implicit intent requiring inference", "multi-intent compound request",
        "intent expressed indirectly", "misspelled or grammatically broken",
        "overly polite or circumlocutory", "context-dependent meaning",
        "intent with unusual slot values", "negated or conditional intent",
    ],
    "banking77": [
        "clear single issue", "multiple issues in one message",
        "vague or underspecified complaint", "includes specific transaction details",
        "emotionally charged or frustrated tone", "polite but with hidden urgency",
        "referencing prior interactions", "containing incorrect assumptions about policy",
        "mixing banking jargon and casual language", "edge-case scenario unlikely but valid",
    ],
    "mnli": [
        "straightforward lexical overlap", "subtle contradiction via negation",
        "pragmatic inference required", "world knowledge needed",
        "superficially similar but neutral", "quantifier or scope ambiguity",
        "temporal or causal reasoning required", "figurative or idiomatic language",
        "long-distance dependency between premise and hypothesis", "multiple plausible interpretations",
    ],
    "squad_v2": [
        "answer is directly stated in one span", "answer requires paraphrasing to match",
        "question is unanswerable from the passage", "answer spans multiple sentences",
        "misleading distractor information present", "requires numerical or date reasoning",
        "answer involves a rare or technical term", "question uses different wording than passage",
        "multiple candidate answer spans in passage", "requires coreference resolution",
    ],
    "cuad": [
        "standard boilerplate language", "heavily qualified with exceptions",
        "ambiguous scope or applicability", "cross-referencing other sections",
        "conditional on external events", "containing defined terms",
        "archaic or overly formal drafting", "plain-language modern style",
        "nested sub-clauses with complex structure", "conflicting or overlapping provisions",
    ],
    "gsm8k": [
        "single-step arithmetic", "multi-step with intermediate results",
        "requires unit conversion", "contains irrelevant distractor information",
        "involves fractions or percentages", "requires working backwards from the answer",
        "multiple characters with different quantities", "time-based or rate problem",
        "comparison or optimization question", "sequential events with running totals",
    ],
    "spider": [
        "simple single-table lookup", "multi-table join required",
        "aggregation with GROUP BY", "nested subquery needed",
        "requires HAVING or filtering on aggregates", "ORDER BY with LIMIT",
        "involves NULL handling or edge cases", "set operations (UNION, INTERSECT, EXCEPT)",
        "correlated subquery", "complex multi-condition WHERE clause",
    ],
    "samsum": [
        "clear topic and resolution", "topic shifts mid-conversation",
        "implicit agreement never explicitly stated", "sarcasm or humor affecting meaning",
        "multiple action items discussed", "disagreement with no resolution",
        "shared context assumed between speakers", "mix of important and trivial exchanges",
        "key information spread across many short turns", "speaker references external context not in dialogue",
    ],
    "bfcl": [
        "single function with obvious parameters", "requires choosing among similar functions",
        "parameters need type conversion or inference", "missing required parameters to be inferred",
        "compound request mapping to multiple calls", "ambiguous function match",
        "parameters with enum or constrained values", "nested or structured parameter objects",
        "request with optional parameters worth including", "follow-up modifying a previous function call",
    ],
}

_DEFAULT_COMPLEXITIES = [
    "straightforward and typical", "complex with domain-specific jargon",
    "ambiguous or edge-case", "involving multiple entities or concepts",
    "written as if by a non-native speaker", "requiring careful interpretation",
    "deceptively simple but nuanced", "highly technical and specialized",
    "colloquial with slang or idioms", "containing rare or unusual examples",
]

TOPIC_POOLS: dict[str, list[str]] = {
    "conll2003": [
        "international politics", "sports events", "business acquisitions",
        "technology companies", "scientific discoveries", "entertainment news",
        "natural disasters", "elections", "court rulings", "space exploration",
    ],
    "clinc150": [
        "travel booking", "smart home control", "calendar management",
        "music playback", "food ordering", "financial inquiries",
        "weather updates", "navigation", "shopping", "communication",
    ],
    "banking77": [
        "credit cards", "international transfers", "loan applications",
        "fraud reports", "account closures", "direct debits",
        "savings accounts", "contactless payments", "overdrafts", "mortgages",
    ],
    "mnli": [
        "science and technology", "politics and governance", "daily life",
        "health and medicine", "education", "law and justice",
        "environment", "economics", "culture and arts", "sports",
    ],
    "squad_v2": [
        "history", "geography", "biology", "technology", "music",
        "literature", "philosophy", "mathematics", "astronomy", "economics",
    ],
    "cuad": [
        "indemnification clauses", "liability limitations", "termination rights",
        "intellectual property", "non-compete agreements", "confidentiality",
        "payment terms", "warranties", "force majeure", "dispute resolution",
    ],
    "gsm8k": [
        "shopping and money", "travel and distance", "cooking and recipes",
        "classroom and school", "sports and games", "gardening",
        "construction", "sharing and division", "time and scheduling", "collections",
    ],
    "spider": [
        "e-commerce databases", "university records", "hospital systems",
        "library catalogs", "airline reservations", "social media",
        "inventory management", "employee directories", "music databases", "IoT sensors",
    ],
    "samsum": [
        "planning a party", "work deadlines", "weekend plans",
        "relationship advice", "group projects", "restaurant choices",
        "travel coordination", "tech support between friends", "gossip", "moving apartments",
    ],
    "bfcl": [
        "weather APIs", "calendar management", "file system operations",
        "database queries", "email sending", "payment processing",
        "user authentication", "search engines", "notification services", "analytics",
    ],
}

_DEFAULT_TOPICS = [
    "everyday scenarios", "professional contexts", "technical domains",
    "creative situations", "edge cases", "cross-domain topics",
]


def _get_styles(bench: str) -> list[str]:
    return STYLE_POOLS.get(bench, _DEFAULT_STYLES)


def _get_topics(bench: str) -> list[str]:
    return TOPIC_POOLS.get(bench, _DEFAULT_TOPICS)


def _get_lengths(bench: str) -> list[str]:
    return LENGTH_POOLS.get(bench, _DEFAULT_LENGTHS)


def _get_complexities(bench: str) -> list[str]:
    return COMPLEXITY_POOLS.get(bench, _DEFAULT_COMPLEXITIES)


# ── Template-based stochastic prompting ──────────────────────────────────

def sample_slots(bench: str) -> dict[str, str]:
    """Independently sample one value per attribute dimension."""
    return {
        "style": random.choice(_get_styles(bench)),
        "topic": random.choice(_get_topics(bench)),
        "length": random.choice(_get_lengths(bench)),
        "complexity": random.choice(_get_complexities(bench)),
    }


def build_attribute_constraints(
    bench: str,
    slots: dict[str, str] | None = None,
) -> str:
    """Build numbered attribute constraints for the user prompt.

    Each attribute dimension is listed as a separate numbered requirement,
    following the AttrPrompt methodology.

    If slots is None, a fresh random sample is drawn.
    """
    if slots is None:
        slots = sample_slots(bench)

    return (
        "\n\nGenerate the example following these requirements:"
        f"\n1. Writing style: {slots['style']}"
        f"\n2. Topic area: {slots['topic']}"
        f"\n3. Length: {slots['length']}"
        f"\n4. Complexity: {slots['complexity']}"
    )
