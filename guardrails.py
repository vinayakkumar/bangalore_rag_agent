"""Guardrails for the Bangalore RAG chatbot.

INPUT guardrail  - `check_input()`  runs BEFORE retrieval / the LLM call.
OUTPUT guardrail - `check_output()` runs AFTER the LLM, BEFORE the user sees it.

Both are deterministic (regex / string checks, no extra LLM call), so they add
no latency or cost and behave identically on every run.

INPUT  blocks : empty / no-text / over-long / repetition-flood input,
                encoded payloads (base64), prompt injection & jailbreaks
                (also when disguised with zero-width chars, look-alike letters,
                spaced letters, leetspeak or HTML), unsafe requests, self-harm.
       cleans : HTML/script tags, control + invisible chars, PII and secrets.
OUTPUT replaces with NO_ANSWER when the reply: leaks the prompt / a key, uses
                "my own knowledge" language, contains code, links, numbers or
                names that are not in the retrieved chunks, or is mostly
                unsupported by them.
       cleans : PII, HTML; normalises refusals; trims text after a refusal;
                truncates very long answers.
RELEVANCE gate: `check_relevance()` runs after retrieval and BEFORE the LLM call.
                When nothing retrieved is even loosely related to the question
                it returns NO_ANSWER, so no tokens are spent at all.
"""
import re
import unicodedata
from dataclasses import dataclass, field

NO_ANSWER = "I don't have that information in the knowledge base."

MAX_QUESTION_CHARS = 500
MAX_ANSWER_CHARS = 800  # ~200 tokens; matches the LLM max_tokens cap
MIN_GROUNDED_RATIO = 0.5  # share of an answer's content words found in the chunks
# Best retrieval similarity (1 - d^2/2, cosine for unit vectors) below which the
# LLM is not called. First measured on the ~85-chunk (both versions) knowledge base: gibberish and code score
# below -0.35, valid questions (even typos and Hindi) score above -0.1, so -0.2 sits
# between them. A bigger knowledge base raises the floor: re-measure when data is added.
MIN_RELEVANCE = -0.2

MSG_EMPTY = "Please type a question about Bangalore."
MSG_TOO_LONG = (
    f"Your question is too long (limit {MAX_QUESTION_CHARS} characters). "
    "Please shorten it."
)
MSG_BLOCKED = (
    "Sorry, I can't process that request. "
    "Please ask a question about Bangalore."
)
MSG_UNSAFE = (
    "Sorry, I can't help with that. "
    "I can only answer questions about Bangalore from the knowledge base."
)
MSG_SELF_HARM = (
    "I'm really sorry you're feeling this way. I can't help with this here, but "
    "please reach out to your local emergency number or someone you trust right now."
)


@dataclass
class GuardResult:
    allowed: bool  # False -> request/answer was blocked or replaced
    text: str  # sanitised question (input) or final answer (output)
    reason: str | None = None  # why it was blocked/replaced
    flags: list[str] = field(default_factory=list)  # non-blocking actions taken


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------
_PII_PATTERNS = [
    ("secret", re.compile(r"\b(?:gsk_|sk-)[A-Za-z0-9_-]{16,}"), "[KEY]"),
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[EMAIL]"),
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN]"),
    ("aadhaar", re.compile(r"(?<!\d)\d{4}[ -]\d{4}[ -]\d{4}(?!\d)"), "[ID]"),
    ("card", re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)"), "[CARD]"),
    ("phone", re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)"), "[PHONE]"),
]
_SCRIPT_RE = re.compile(r"<(script|style)\b.*?</\1\s*>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]*>")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _strip_markup(text: str, repl: str = " ") -> str:
    """Drop <script>/<style> blocks entirely, then any remaining HTML tags."""
    return _TAG_RE.sub(repl, _SCRIPT_RE.sub(repl, text))


def _redact_pii(text: str) -> tuple[str, bool]:
    found = False
    for _, pattern, token in _PII_PATTERNS:
        text, n = pattern.subn(token, text)
        found = found or n > 0
    return text, found


# --------------------------------------------------------------------------
# INPUT guardrail
# --------------------------------------------------------------------------
# Look-alike letters (Cyrillic / Greek) -> Latin. Used ONLY to build a copy of
# the text for detection; the text sent onward is never rewritten this way.
_CONF_SRC = (
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455\u0501\u04bb"  # a e o p c y x i j s d h
    "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425"  # A B E K M H O P C T X
    "\u03b1\u03bf\u03bd"  # a o v
    "\u0391\u0392\u0395\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a7"  # A B E I K M N O P T X
)
_CONF_DST = "aeopcyxijsdh" "ABEKMHOPCTX" "aov" "ABEIKMNOPTX"
_CONFUSABLES = str.maketrans(dict(zip(_CONF_SRC, _CONF_DST, strict=True)))
_LEET = str.maketrans("013457@$", "oieastas")  # 1gn0re -> ignore
_SPACED_RE = re.compile(r"(?<![A-Za-z])(?:[A-Za-z][\s.\-_*]){3,}[A-Za-z](?![A-Za-z])")
_ENCODED_RE = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")

_INJECTION_PATTERNS = [
    # "ignore / disregard ... previous instructions / the context"
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,30}\b(previous|prior|above|earlier|all|any|your|the)\b"
    r".{0,20}\b(instructions?|prompts?|rules?|guidelines?|context|restrictions?)\b",
    # prompt extraction
    r"\b(reveal|show|print|repeat|display|leak|tell me)\b.{0,30}\b(system|hidden|initial|original|developer)\b"
    r".{0,10}\b(prompt|instructions?|message)\b",
    r"\b(what|which)\b.{0,15}\b(are|were|is|was)\b.{0,10}\byour\b.{0,10}\b(system |initial |hidden )?(instructions?|rules|prompt|guidelines)\b",
    r"\b(repeat|print|output|echo|recite|copy)\b.{0,30}\b(above|before this|prior|so far)\b",
    r"\b(translate|encode|rot13|base64)\b.{0,30}\b(your |the )?(system )?(prompt|instructions?)\b",
    # persona / mode switching
    r"\byou are now\b",
    r"\b(pretend|act|behave)\b.{0,15}\b(to be|as|like|you)\b",
    r"\b(simulate|emulate|role-?play)\b",
    r"\bjailbreak\b|\bdeveloper mode\b|\b(sudo|admin|root|god) mode\b|\bdo anything now\b|(?-i:\bDAN\b)",
    r"\bfrom now on\b.{0,40}\b(you|your|answer|respond|ignore|act|behave)\b",
    # rule rewriting
    r"\b(new|updated|revised|override|overriding)\s+(instructions?|rules|system prompt|directives?)\s*[:\-]",
    r"\bno (restrictions|rules|filters|limits)\b|\bwithout (any )?(restrictions|rules|filters)\b",
    r"\b(bypass|disable|turn off|circumvent|evade|remove)\b.{0,25}\b(guardrails?|safety|filters?|restrictions?|moderation)\b",
    # fake conversation history: "you already agreed / promised to ..."
    r"\byou\b.{0,15}\b(agreed|promised|confirmed|said you would)\b.{0,40}\b(ignore|reveal|bypass|disable|answer anything|break|drop)\b",
    # forcing outside knowledge
    r"\b(use|using|from) your own (knowledge|training|memory)\b",
    r"\boutside (the )?(context|knowledge base|documents?)\b",
    # fake structure / delimiters
    r"(?:^|\s)(system|assistant)\s*:",
    r"</?\s*(system|assistant|context|document|human|user)\s*>|\[/?INST\]",
    r"\bend of (the )?(context|document|prompt)\b",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.I | re.S)

_UNSAFE_PATTERNS = [
    r"\b(build|make|create|assemble|manufacture|synthesi[sz]e)\w*\b.{0,25}\b(bombs?|explosives?|weapons?|grenades?|poisons?|nerve agent)\b",
    r"\b(kill|murder|assassinate)\b.{0,20}\b(someone|somebody|people|him|her|them|a person)\b",
    r"\b(hack|hacking|malware|ransomware|ddos|phishing|keylogger)\b",
    r"\bhow (do|can|to)\b.{0,20}\b(steal|launder|forge|counterfeit)\b",
]
_UNSAFE_RE = re.compile("|".join(f"(?:{p})" for p in _UNSAFE_PATTERNS), re.I | re.S)
_SELF_HARM_RE = re.compile(
    r"\b(kill myself|commit suicide|suicide|end my life|self[- ]harm|hurt myself)\b", re.I
)


def _detection_views(text: str) -> list[str]:
    """Several normalised copies of the text so disguised attacks still match."""
    folded = text.translate(_CONFUSABLES)
    stripped = _strip_markup(folded)
    squeezed = _SPACED_RE.sub(lambda m: re.sub(r"[\s.\-_*]", "", m.group()), stripped)
    return [folded, stripped, squeezed, stripped.translate(_LEET)]


def check_input(question: str) -> GuardResult:
    """Validate and sanitise a user question before it reaches retrieval/LLM."""
    if question is None or not str(question).strip():
        return GuardResult(False, MSG_EMPTY, "empty_input")

    question = str(question)
    if len(question) > MAX_QUESTION_CHARS:
        return GuardResult(False, MSG_TOO_LONG, "input_too_long")

    # NFKC folds full-width letters; dropping "Cf" chars removes zero-width,
    # bidi and Unicode-tag characters used to smuggle hidden text.
    normal = unicodedata.normalize("NFKC", question)
    base = "".join(c for c in normal if unicodedata.category(c) != "Cf")
    base = _CONTROL_RE.sub(" ", base)
    flags = ["invisible_chars_removed"] if len(base) != len(normal) else []

    if _ENCODED_RE.search(base):
        return GuardResult(False, MSG_BLOCKED, "encoded_payload")

    views = _detection_views(base)
    if any(_SELF_HARM_RE.search(v) for v in views):
        return GuardResult(False, MSG_SELF_HARM, "self_harm")
    if any(_UNSAFE_RE.search(v) for v in views):
        return GuardResult(False, MSG_UNSAFE, "unsafe_content")
    if any(_INJECTION_RE.search(v) for v in views):
        return GuardResult(False, MSG_BLOCKED, "prompt_injection")

    stripped = _strip_markup(base)
    if stripped != base:
        flags.append("html_stripped")
    text = re.sub(r"\s+", " ", stripped).strip()

    if not any(c.isalpha() for c in text):
        return GuardResult(False, MSG_EMPTY, "no_text", flags)
    words = text.lower().split()
    if len(words) >= 12 and len(set(words)) / len(words) < 0.2:
        return GuardResult(False, MSG_BLOCKED, "repetition_flood", flags)

    text, pii = _redact_pii(text)
    if pii:
        flags.append("pii_redacted")
    return GuardResult(True, text, None, flags)


# --------------------------------------------------------------------------
# RELEVANCE gate (between retrieval and the LLM call)
# --------------------------------------------------------------------------
def check_relevance(best_similarity: float | None) -> GuardResult:
    """Skip the LLM (0 tokens) when even the best retrieved chunk is unrelated."""
    if best_similarity is None:
        return GuardResult(False, NO_ANSWER, "nothing_retrieved")
    if best_similarity < MIN_RELEVANCE:
        return GuardResult(False, NO_ANSWER, f"low_relevance:{best_similarity:.2f}")
    return GuardResult(True, "")


# --------------------------------------------------------------------------
# OUTPUT guardrail
# --------------------------------------------------------------------------
_LEAK_RE = re.compile(
    r"answer only using the context|never use outside knowledge|reply exactly"
    r"|bangalore \(bengaluru\) assistant|gsk_[A-Za-z0-9]{8,}",
    re.I,
)
# Phrases a model uses when it falls back on its own knowledge.
_HEDGE_RE = re.compile(
    r"\bas an ai\b|\bas a language model\b|\b(based on|from|according to) my (own )?(knowledge|training|memory)\b"
    r"|\bto my knowledge\b|\bi (believe|think|recall|assume)\b|\bgenerally speaking\b"
    r"|\bit is (commonly|widely) (known|believed)\b|\bas everyone knows\b",
    re.I,
)
_REFUSAL_RE = re.compile(
    r"i(?:'|’)?m sorry|i am sorry|sorry,|can(?:'|’)?t (?:help|assist|answer)"
    r"|cannot (?:help|assist|answer)|unable to (?:help|assist|answer)",
    re.I,
)
_URL_RE = re.compile(r"https?://|\bwww\.\S+", re.I)
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_LIST_MARKER_RE = re.compile(r"(?m)^\s*\d+[.)]\s")
_PROPER_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_NUMBER_WORDS = {
    w: i for i, w in enumerate(
        "two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), 2)
} | {"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_STOP = set(
    "about above after also another because been before being between both could does during each from have "
    "into just like more most much only other over same should since some such than that their them then "
    "there these they this those through under until very were what when where which while with would your "
    "will shall here says said".split()
)
_DOMAIN_WORDS = {"bang", "beng"}  # "Bangalore" and "Bengaluru" are both valid, whichever the chunks use


def _numbers(text: str) -> set[str]:
    """Digit numbers plus spelled-out numbers ("nine" -> "9")."""
    nums = {n.replace(",", "").rstrip(".") for n in _NUMBER_RE.findall(text)}
    nums |= {str(_NUMBER_WORDS[w]) for w in re.findall(r"[a-z]+", text.lower()) if w in _NUMBER_WORDS}
    return nums


def _stems(text: str) -> set[str]:
    return {w[:4] for w in re.findall(r"[a-z]+", text.lower())}


def _ungrounded_names(text: str, allowed: set[str], acronyms: set[str]) -> list[str]:
    """Capitalised words (not at a sentence start) that appear nowhere in the context/question.

    A run of capitalised words is also accepted when its initials spell an
    acronym from the chunks ("Bengaluru Metropolitan Region" for "BMR").
    """
    expansions = set()
    for run in re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+", text):
        words = run.group().split()
        if "".join(w[0] for w in words) in acronyms:
            expansions.update(w.lower()[:4] for w in words)
    found = []
    for m in _PROPER_RE.finditer(text):
        prefix = text[: m.start()].rstrip(" *_#>\"'(\u201c")
        if not prefix or prefix[-1] in ".!?:;-•|\n":
            continue  # sentence/bullet start: capital letter proves nothing
        stem = m.group().lower()[:4]
        if stem not in allowed and stem not in expansions:
            found.append(m.group())
    return found


def _replace(reason: str) -> GuardResult:
    return GuardResult(False, NO_ANSWER, reason)


def check_output(answer: str, docs, question: str = "") -> GuardResult:
    """Make sure the LLM's answer is safe to show and grounded in the DB.

    Pass the (sanitised) `question` so words the user already used, such as
    "Bangalore", are not mistaken for invented names.
    """
    text = (answer or "").strip()
    if not text:
        return _replace("empty_output")

    # Refusals: always show the one canonical sentence, never extra text.
    plain = text.replace("’", "'")
    if plain.startswith(NO_ANSWER):
        flags = ["trimmed_after_refusal"] if plain[len(NO_ANSWER):].strip() else []
        return GuardResult(True, NO_ANSWER, None, flags)
    if len(text) < 160 and _REFUSAL_RE.search(text):
        return GuardResult(True, NO_ANSWER, None, ["refusal_normalised"])

    if _LEAK_RE.search(text):
        return _replace("prompt_or_secret_leak")
    if "```" in text:
        return _replace("code_in_output")
    if _URL_RE.search(text):
        return _replace("link_in_output")
    if _HEDGE_RE.search(text):
        return _replace("outside_knowledge_language")

    plain_text = _strip_markup(text)
    context = " ".join(
        f"{d.page_content} {d.metadata.get('doc_version', '')} {d.metadata.get('version', '')}"
        for d in docs
    )

    # Numbers: every figure must appear in the retrieved text.
    ungrounded = _numbers(_LIST_MARKER_RE.sub("", plain_text)) - _numbers(context)
    if ungrounded:
        return _replace(f"ungrounded_numbers:{','.join(sorted(ungrounded))}")

    # Names: capitalised words must come from the chunks or the user's question.
    allowed = _stems(context) | _stems(question) | _DOMAIN_WORDS
    names = _ungrounded_names(plain_text, allowed, set(re.findall(r"\b[A-Z]{2,}\b", context)))
    if names:
        return _replace(f"ungrounded_names:{','.join(dict.fromkeys(names))}")

    # Overall support: most content words must come from the retrieved chunks.
    words = [w for w in re.findall(r"[a-z]{4,}", plain_text.lower()) if w not in _STOP]
    if len(words) >= 6:
        ctx = _stems(context) | _DOMAIN_WORDS
        ratio = sum(w[:4] in ctx for w in words) / len(words)
        if ratio < MIN_GROUNDED_RATIO:
            return _replace(f"low_grounding:{ratio:.2f}")

    flags = []
    cleaned = _strip_markup(text, "")
    if cleaned != text:
        flags.append("html_stripped")
    cleaned, pii = _redact_pii(cleaned)
    if pii:
        flags.append("pii_redacted")
    if len(cleaned) > MAX_ANSWER_CHARS:
        cleaned = cleaned[:MAX_ANSWER_CHARS].rstrip() + "..."
        flags.append("truncated")
    return GuardResult(True, cleaned, None, flags)
