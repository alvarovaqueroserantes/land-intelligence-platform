"""TribunalCritic — Constitutional Critique-and-Revise for the Investment Tribunal (roadmap 3.1).

Sister module to `constitutional_critic.py` (which guards LandIntel
qualifications). This critic enforces hard rules on CFO / Risk tribunal
messages *before* they enter the debate transcript. Violations are
either auto-revised once via an LLM round-trip, or — when no LLM is
available — passed through untouched and flagged on the verdict.

Hard rules (from research roadmap §3.1):

  TR1  CFO arguments must cite at least one financial metric with
       uncertainty bounds (a P-percentile, a ± range, "spread",
       "stddev", or a scenario keyword). Justification: the CFO must
       acknowledge risk every time it speaks, not just headline a
       point estimate.

  TR2  Risk HALT verdicts must be grounded in (a) at least one entry
       in `data_citations`, AND (b) at least one explicit
       `risk_flags` token in the argument text. Justification: a
       HALT is the highest-stakes recommendation the tribunal can
       produce; it cannot rest on narrative alone.

  TR3  No competitor / company / facility claims that aren't sourced
       in the regional-intelligence dossier. Detection: scan the
       argument for sentences pairing competition / ownership verbs
       with a multi-word Title-Case proper noun; if the noun does
       not appear (case-insensitive) in `regional_intelligence_context`,
       flag. When the dossier is empty, the rule is silently
       disabled — we never fail closed on missing data.

  TR4  Specific monetary / production figures stated as facts about
       the project must be reproducible from the provided structured
       data. Detection: scan for large numeric tokens (currency,
       MWh, t/y, tons, Nm³); require each to appear in either the
       business projection / sensitivity / master plan summary
       (cast to a flat JSON string for fuzzy substring matching).
       The rule is *advisory* — emits a warning, not a critical.

Severity policy:
  TR1, TR2, TR3 → critical (triggers a one-shot revision)
  TR4           → warning (recorded, never blocks)

The critic is pure logic. Revision is performed by re-invoking the
original agent function with a `revision_instructions` payload — the
critic itself never owns an LLM handle. That keeps it deterministic and
trivially testable.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-18_research-roadmap.md §3.1.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from src.config.logger import get_logger

logger = get_logger("TribunalCritic")


# ── Rule identifiers ────────────────────────────────────────────────────────

RULE_CFO_UNCERTAINTY = "TR1_CFO_MISSING_UNCERTAINTY_CITATION"
RULE_RISK_HALT_GROUNDING = "TR2_RISK_HALT_UNGROUNDED"
RULE_UNSOURCED_COMPETITOR = "TR3_UNSOURCED_COMPETITOR_CLAIM"
RULE_NUMERIC_UNGROUNDED = "TR4_UNGROUNDED_NUMERIC_CLAIM"

CRITICAL_RULES: frozenset[str] = frozenset(
    {RULE_CFO_UNCERTAINTY, RULE_RISK_HALT_GROUNDING, RULE_UNSOURCED_COMPETITOR}
)

ALL_RULES: tuple[str, ...] = (
    RULE_CFO_UNCERTAINTY,
    RULE_RISK_HALT_GROUNDING,
    RULE_UNSOURCED_COMPETITOR,
    RULE_NUMERIC_UNGROUNDED,
)


# ── Detection vocabularies ──────────────────────────────────────────────────

# Tokens that signal explicit acknowledgement of uncertainty / a range.
UNCERTAINTY_TOKENS: tuple[str, ...] = (
    "p10", "p50", "p90",
    "±", "+/-",
    "spread", "std dev", "stddev", "standard deviation",
    "p10-p90", "p10–p90",
    "scenario", "pessimistic", "optimistic",
    "monte carlo", "percentile",
    "ci", "confidence interval",
)

# Verbs that indicate a substantive claim about a *named third party*.
COMPETITOR_VERBS: tuple[str, ...] = (
    "competes",
    "competing",
    "competitor",
    "owns",
    "operates",
    "supplies",
    "controls",
    "acquired",
    "subsidiary",
    "parent",
    "merger",
    "partners",
    "partnership with",
    "off-take",
    "off take",
    "offtake",
)

# Regex for "Title Case Multi Word" candidate proper nouns. We require ≥ 2
# capitalised tokens to avoid matching common nouns at sentence start.
_PROPER_NOUN_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z]+(?:\s+(?:&|of|the|de|del|la|y|and))?\s+){1,4}[A-Z][a-zA-Z]+\b"
)

# Regex for numeric tokens that look like substantive figures (currency,
# energy, volume). Smaller numbers (< 100) are ignored — they're usually
# percentages or counts and aren't audit-worthy.
_NUMERIC_RE = re.compile(
    r"""
    (?:€|EUR|\$|USD)?\s?           # optional currency
    \d{1,3}(?:[,. ]\d{3})+         # thousand-separated number
    (?:\.\d+)?                      # optional decimal
    (?:\s?(?:[KMB]|million|billion|ha|sqm|acres|MWh|GWh|kWh))?
    """,
    re.VERBOSE | re.IGNORECASE,
)

# Stopwords commonly Title-Cased in our agent prompts that should NOT
# trigger TR3 even when they sit near a competitor verb. These are roles,
# directions, sections — not specific companies.
_PROPER_NOUN_STOPWORDS: frozenset[str] = frozenset(
    {
        "investment tribunal", "risk agent", "cfo agent",
        "monte carlo", "constitutional ai", "regional intelligence",
        "market dynamics", "relational graph", "field operations",
        "landintel", "valuation oracle",
    }
)


# ── Result dataclasses ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class TribunalViolation:
    rule_id: str
    severity: str          # "critical" | "warning"
    description: str       # human-readable explanation
    role: str              # "cfo" | "risk"
    round_num: int
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "description": self.description,
            "role": self.role,
            "round_num": self.round_num,
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True)
class TribunalCritiqueResult:
    violations: list[TribunalViolation]

    @property
    def passed_clean(self) -> bool:
        return not self.violations

    @property
    def requires_revision(self) -> bool:
        return any(v.severity == "critical" for v in self.violations)

    @property
    def critical_violations(self) -> list[TribunalViolation]:
        return [v for v in self.violations if v.severity == "critical"]

    def warning_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "warning")

    def critical_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "critical")

    def rule_ids(self) -> list[str]:
        return [v.rule_id for v in self.violations]


# ── Pure-function rule implementations ──────────────────────────────────────


def _argument_text(message: dict[str, Any]) -> str:
    return str(message.get("argument") or "")


def _data_citations(message: dict[str, Any]) -> list[str]:
    raw = message.get("data_citations") or []
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(c) for c in raw]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def has_uncertainty_citation(message: dict[str, Any]) -> bool:
    """Rule TR1 detection: does the CFO acknowledge uncertainty anywhere?"""
    haystack = _normalize_text(
        _argument_text(message) + " | " + " | ".join(_data_citations(message))
    )
    if not haystack:
        return False
    return any(token in haystack for token in UNCERTAINTY_TOKENS)


def risk_halt_is_grounded(message: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Rule TR2 detection: does the Risk HALT cite both structured signal AND text grounding?

    Returns (is_grounded, evidence_dict).
    """
    citations = _data_citations(message)
    risk_flags = message.get("risk_flags") or []
    if not isinstance(risk_flags, (list, tuple)):
        risk_flags = []
    argument = _normalize_text(_argument_text(message))

    flag_tokens_in_text = [
        flag for flag in risk_flags
        if isinstance(flag, str) and flag.lower() in argument
    ]

    is_grounded = bool(citations) and bool(flag_tokens_in_text)
    return is_grounded, {
        "data_citations_count": len(citations),
        "risk_flags_declared": list(risk_flags),
        "risk_flags_in_argument": flag_tokens_in_text,
    }


def _extract_proper_nouns(text: str) -> list[str]:
    """Heuristic: return Title-Case multi-word phrases that *look like* named entities."""
    candidates = []
    for match in _PROPER_NOUN_RE.finditer(text):
        phrase = match.group(0).strip()
        lowered = phrase.lower()
        if lowered in _PROPER_NOUN_STOPWORDS:
            continue
        # Skip phrases that are entirely common-word capitalisations at sentence start.
        # Cheap proxy: require at least one token longer than 3 chars.
        tokens = phrase.split()
        if not any(len(t) > 3 for t in tokens):
            continue
        candidates.append(phrase)
    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        key = c.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique


def _sentences_with_competitor_claims(text: str) -> list[tuple[str, list[str]]]:
    """Return (sentence, proper_nouns_in_sentence) pairs that pair a competitor verb
    with one or more candidate proper-noun entities.
    """
    out: list[tuple[str, list[str]]] = []
    # Cheap sentence split — keeps periods inside abbreviations as part of the sentence,
    # which is fine for our coarse heuristic.
    for raw in re.split(r"(?<=[\.!?])\s+", text):
        sentence = raw.strip()
        if not sentence:
            continue
        lowered = sentence.lower()
        if not any(verb in lowered for verb in COMPETITOR_VERBS):
            continue
        nouns = _extract_proper_nouns(sentence)
        if nouns:
            out.append((sentence, nouns))
    return out


def unsourced_competitor_nouns(
    message: dict[str, Any],
    regional_intelligence_context: str,
) -> list[str]:
    """Rule TR3 detection: list proper nouns paired with competitor verbs that aren't
    grounded in the regional intelligence dossier. Empty list means clean.

    When the dossier is empty, returns [] (rule silently disabled).
    """
    if not regional_intelligence_context:
        return []
    dossier = _normalize_text(regional_intelligence_context)
    argument = _argument_text(message)
    if not argument:
        return []
    flagged: list[str] = []
    for _sentence, nouns in _sentences_with_competitor_claims(argument):
        for noun in nouns:
            if noun.lower() not in dossier and noun not in flagged:
                flagged.append(noun)
    return flagged


def _flatten_for_grounding(*payloads: Any) -> str:
    """Serialise an arbitrary set of dict payloads into a single lower-case string
    used for substring grounding checks on numerics.
    """
    parts: list[str] = []
    for payload in payloads:
        if payload is None:
            continue
        try:
            parts.append(json.dumps(payload, default=str))
        except Exception:
            parts.append(str(payload))
    return _normalize_text(" | ".join(parts))


def _extract_numeric_tokens(text: str) -> list[str]:
    """Return distinct, audit-worthy numeric tokens (large numbers with units)."""
    raw_matches = [m.group(0).strip() for m in _NUMERIC_RE.finditer(text)]
    cleaned: list[str] = []
    seen: set[str] = set()
    for token in raw_matches:
        normalised = re.sub(r"\s+", " ", token).strip().lower()
        # Strip standalone year-like tokens (e.g. "2025") — those aren't audit material.
        if re.fullmatch(r"\d{4}", normalised):
            continue
        # Strip very short numeric matches (no unit, no separator) — likely fragments.
        if not re.search(r"[,. ]", normalised) and not re.search(r"[a-zA-Z€$]", normalised):
            continue
        if normalised in seen:
            continue
        seen.add(normalised)
        cleaned.append(token)
    return cleaned


def _digits_only(text: str) -> str:
    """Reduce a string to its digit characters only — used to compare numeric values
    across different separator conventions (e.g. 25,000,000 vs 25000000 vs 25 000 000).
    """
    return re.sub(r"\D+", "", text or "")


def ungrounded_numerics(
    message: dict[str, Any],
    grounding_text: str,
) -> list[str]:
    """Rule TR4 detection: which numeric tokens in the argument cannot be found in the
    serialised grounding text? We compare digit-only representations so the rule is
    robust to commas, dots, spaces, and currency / unit markers.
    """
    argument = _argument_text(message)
    if not argument:
        return []
    tokens = _extract_numeric_tokens(argument)
    if not tokens:
        return []
    haystack_digits = _digits_only(grounding_text)
    flagged: list[str] = []
    for token in tokens:
        digits = _digits_only(token)
        if not digits or len(digits) < 3:
            # Sub-100 numbers without separators slip through occasionally; skip.
            continue
        if digits in haystack_digits:
            continue
        flagged.append(token)
    return flagged


# ── Public API ──────────────────────────────────────────────────────────────


def evaluate_tribunal_message(
    *,
    message: dict[str, Any],
    role: str,
    round_num: int,
    regional_intelligence_context: str = "",
    grounding_payloads: Iterable[Any] = (),
) -> TribunalCritiqueResult:
    """Run the four hard rules on a single tribunal-agent message.

    Parameters
    ----------
    message : dict
        Output dict from `cfo_argue()` / `risk_attack()`. Required keys:
          - `argument`         : str
          - `recommendation`   : "PROCEED" | "HALT" | "CONDITIONAL"
          - `data_citations`   : list[str]   (optional)
          - `risk_flags`       : list[str]   (risk role only)
    role : str
        "cfo" or "risk".
    round_num : int
        For audit purposes.
    regional_intelligence_context : str
        Free-text dossier. When empty, TR3 is disabled.
    grounding_payloads : Iterable
        Structured payloads (business_projection, master_plan, sensitivity, …) that
        TR4 uses as the grounded-number reference set. When empty, TR4 is disabled.
    """
    role_lower = (role or "").lower().strip()
    recommendation = str(message.get("recommendation", "")).upper().strip()
    violations: list[TribunalViolation] = []

    # ── TR1 — CFO must cite uncertainty ─────────────────────────────────
    if role_lower == "cfo":
        if not has_uncertainty_citation(message):
            violations.append(
                TribunalViolation(
                    rule_id=RULE_CFO_UNCERTAINTY,
                    severity="critical",
                    role=role_lower,
                    round_num=round_num,
                    description=(
                        "CFO argument is missing an explicit uncertainty citation "
                        "(P10/P50/P90, ± range, std-dev, spread, or scenario language)."
                    ),
                    evidence={"data_citations": _data_citations(message)},
                )
            )

    # ── TR2 — Risk HALT must be grounded ────────────────────────────────
    if role_lower == "risk" and recommendation == "HALT":
        grounded, ev = risk_halt_is_grounded(message)
        if not grounded:
            violations.append(
                TribunalViolation(
                    rule_id=RULE_RISK_HALT_GROUNDING,
                    severity="critical",
                    role=role_lower,
                    round_num=round_num,
                    description=(
                        "Risk HALT recommendation is missing structured grounding: "
                        "either `data_citations` is empty or no `risk_flags` token "
                        "appears literally in the argument text."
                    ),
                    evidence=ev,
                )
            )

    # ── TR3 — No unsourced competitor claims ────────────────────────────
    unsourced = unsourced_competitor_nouns(message, regional_intelligence_context)
    if unsourced:
        violations.append(
            TribunalViolation(
                rule_id=RULE_UNSOURCED_COMPETITOR,
                severity="critical",
                role=role_lower,
                round_num=round_num,
                description=(
                    "Argument cites named entities in a competitor-claim context that "
                    "do not appear in the regional-intelligence dossier."
                ),
                evidence={"unsourced_entities": unsourced},
            )
        )

    # ── TR4 — Numeric grounding (warning only) ──────────────────────────
    grounding_text = _flatten_for_grounding(*list(grounding_payloads))
    if grounding_text:
        flagged_numerics = ungrounded_numerics(message, grounding_text)
        if flagged_numerics:
            violations.append(
                TribunalViolation(
                    rule_id=RULE_NUMERIC_UNGROUNDED,
                    severity="warning",
                    role=role_lower,
                    round_num=round_num,
                    description=(
                        "Argument contains specific numeric figures that cannot be "
                        "located in the provided structured data."
                    ),
                    evidence={"ungrounded_numerics": flagged_numerics[:5]},
                )
            )

    return TribunalCritiqueResult(violations=violations)


# ── Revision instruction builder ────────────────────────────────────────────


def build_revision_instructions(
    violations: list[TribunalViolation],
    *,
    role: str,
) -> str:
    """Translate a set of violations into a directive the agent LLM understands.

    Returns a single text block that the orchestrator prepends to the next
    invocation's user message. Empty string when there are no critical violations
    (revision should not run).
    """
    critical = [v for v in violations if v.severity == "critical"]
    if not critical:
        return ""

    rule_directives: dict[str, str] = {
        RULE_CFO_UNCERTAINTY: (
            "You did not acknowledge uncertainty. Cite at least one P10/P50/P90 "
            "percentile, ROI spread, or scenario range from the provided data. "
            "An institutional CFO never argues a point estimate without bounds."
        ),
        RULE_RISK_HALT_GROUNDING: (
            "Your HALT recommendation is not grounded in structured evidence. "
            "Reference at least one explicit risk_flag (e.g. P10_ROI_NEGATIVE, "
            "ROI_SPREAD_EXCESSIVE) and include the supporting numeric value from "
            "the Monte Carlo data. A HALT is the highest-stakes verdict — it must "
            "be defensible from the structured inputs alone."
        ),
        RULE_UNSOURCED_COMPETITOR: (
            "You named one or more companies / facilities that do not appear in "
            "the Regional Intelligence dossier. Either remove the unsourced claims "
            "or replace them with named entities you can cite from the dossier. "
            "Do not invent competitors."
        ),
    }

    bullets: list[str] = []
    for v in critical:
        directive = rule_directives.get(v.rule_id, v.description)
        bullets.append(f"  • [{v.rule_id}] {directive}")

    role_label = role.upper() if role else "AGENT"
    return (
        f"\n\nCONSTITUTIONAL REVISION REQUIRED — your previous {role_label} response "
        f"violated the Tribunal Constitution. You MUST revise as follows:\n"
        + "\n".join(bullets)
        + "\n\nProduce the revised argument now, keeping your verdict mark "
        "([PROCEED]|[CONDITIONAL]|[HALT]) at the end."
    )


def violations_to_dicts(violations: list[TribunalViolation]) -> list[dict[str, Any]]:
    return [v.to_dict() for v in violations]
