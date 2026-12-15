"""Multi-turn conversational question rewriter for TransitIQ follow-up queries (F-011)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.memory.conversation_store import ConversationTurn

BOROUGHS: tuple[str, ...] = ("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island")
POPULAR_ZONES: tuple[str, ...] = (
    "JFK Airport",
    "LaGuardia Airport",
    "Newark Airport",
    "Midtown Center",
    "Upper East Side South",
    "Upper East Side North",
    "Midtown East",
    "Penn Station/Madison Sq West",
    "Times Sq/Theatre District",
)
SERVICE_TYPES: tuple[str, ...] = ("yellow", "green")
PEAK_WINDOWS: tuple[str, ...] = (
    "morning peak",
    "evening peak",
    "nighttime",
    "night",
)
DAY_FILTERS: tuple[str, ...] = (
    "weekdays",
    "weekends",
    "US federal holidays",
    "federal holidays",
    "holidays",
    "rainy days",
    "dry days",
    "snowy days",
)
METRICS: tuple[str, ...] = (
    "average trip distance",
    "average trip duration",
    "average base fare",
    "average total amount",
    "average credit card tip",
    "average tip rate",
    "average tip",
    "total revenue",
    "pickup demand",
    "trip count",
    "revenue",
)

FOLLOW_UP_PREFIX_RE = re.compile(
    r"^(?:what\s+about|how\s+about|and\s+(?:for|in|by|on|during|what\s+about)|"
    r"now\s+(?:for|in|by|on|sort\s+by|rank\s+by|only|show|filter)|"
    r"only\s+(?:for|in|on|during)|filter\s+(?:to|by|for)|"
    r"same\s+(?:for|in|but)|break\s+(?:that|it)\s+down\s+by|"
    r"group\s+(?:that|it)\s+by|sort\s+(?:that|it)?\s*by|"
    r"rank\s+(?:that|it|them)?\s*by|during|on\s+(?:weekdays|weekends|rainy|dry|snowy|"
    r"us\s+federal|federal|holidays)|for\s+(?:yellow|green)|"
    r"instead\s+of|limit\s+to\s+top|top\s+\d+)\b",
    re.IGNORECASE,
)

STANDALONE_START_RE = re.compile(
    r"^(?:how\s+many|what\s+is|what\s+was|what\s+are|which\s+(?:top\s+\d+\s+)?\w+|"
    r"list\s+the\s+top|rank\s+all|compare\s+\w+|show\s+the\s+\w+|find\s+the\s+top)\b",
    re.IGNORECASE,
)

TOP_N_RE = re.compile(r"\btop\s+(\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class RewriteResult:
    """Result of resolving a user question against prior conversation turns."""

    original_question: str
    rewritten_question: str
    is_follow_up: bool
    strategy: str = "standalone"


def _find_entity(text: str, candidates: tuple[str, ...]) -> str | None:
    lower = text.lower()
    for cand in sorted(candidates, key=len, reverse=True):
        if re.search(rf"\b{re.escape(cand.lower())}\b", lower):
            return cand
    return None


def _replace_case_insensitive(text: str, old: str, new: str) -> str:
    return re.sub(rf"\b{re.escape(old)}\b", new, text, count=1, flags=re.IGNORECASE)


def _strip_trailing_punct(text: str) -> str:
    return text.strip().rstrip("?.!")


def _append_modifier(base_question: str, modifier: str) -> str:
    punct = "?" if base_question.strip().endswith("?") else "."
    clean_base = _strip_trailing_punct(base_question)
    clean_mod = _strip_trailing_punct(modifier)
    return f"{clean_base} {clean_mod}{punct}"


def is_likely_follow_up(question: str, history: list[ConversationTurn]) -> bool:
    """Heuristically determine whether `question` depends on prior conversation context."""
    if not history:
        return False
    q = question.strip()
    if FOLLOW_UP_PREFIX_RE.search(q):
        return True
    # Very short questions (<= 6 words) that do not begin like a full standalone query
    word_count = len(q.split())
    if word_count <= 6 and not STANDALONE_START_RE.search(q):
        return True
    if re.search(r"\b(?:instead|that|those|them|same)\b", q, re.IGNORECASE):
        return True
    return False


class QuestionRewriter:
    """Rewrites multi-turn follow-up questions into explicit standalone questions (F-011)."""

    def rewrite(
        self,
        question: str,
        history: list[ConversationTurn],
    ) -> RewriteResult:
        """Resolve `question` using prior `history` turns."""
        cleaned = question.strip()
        if not history or not is_likely_follow_up(cleaned, history):
            return RewriteResult(
                original_question=cleaned,
                rewritten_question=cleaned,
                is_follow_up=False,
                strategy="standalone",
            )

        # Use the most recent successful (or latest) rewritten question as the anchor
        anchor_turn = history[-1]
        for turn in reversed(history):
            if turn.status == "ok":
                anchor_turn = turn
                break

        base_q = anchor_turn.rewritten_question or anchor_turn.original_question
        rewritten = self._apply_deterministic_rewrite(base_q, cleaned)

        return RewriteResult(
            original_question=cleaned,
            rewritten_question=rewritten,
            is_follow_up=True,
            strategy="deterministic_context_rewrite",
        )

    def _apply_deterministic_rewrite(self, base_q: str, follow_up: str) -> str:
        """Apply structured entity/filter/metric/breakdown substitution onto `base_q`."""
        updated = base_q.strip()
        modified = False

        # 1. Borough substitution (e.g., "What about Brooklyn?" / "And Queens?")
        new_borough = _find_entity(follow_up, BOROUGHS)
        if new_borough is not None:
            old_borough = _find_entity(updated, BOROUGHS)
            if old_borough is not None:
                updated = _replace_case_insensitive(updated, old_borough, new_borough)
            else:
                updated = _append_modifier(updated, f"in {new_borough}")
            modified = True

        # 2. Popular zone substitution (e.g., "What about LaGuardia Airport?")
        new_zone = _find_entity(follow_up, POPULAR_ZONES)
        if new_zone is not None:
            old_zone = _find_entity(updated, POPULAR_ZONES)
            if old_zone is not None:
                updated = _replace_case_insensitive(updated, old_zone, new_zone)
            else:
                updated = _append_modifier(updated, f"for {new_zone}")
            modified = True

        # 3. Taxi service type narrowing or swap ("Only for green taxis" / "Now yellow taxis")
        new_service = _find_entity(follow_up, SERVICE_TYPES)
        if new_service is not None:
            old_service = _find_entity(updated, SERVICE_TYPES)
            if old_service is not None:
                updated = _replace_case_insensitive(updated, old_service, new_service)
            else:
                updated = _append_modifier(updated, f"for {new_service} taxis")
            modified = True

        # 4. Peak / time-of-day window swap or narrowing ("During evening peak")
        new_peak = _find_entity(follow_up, PEAK_WINDOWS)
        if new_peak is not None:
            old_peak = _find_entity(updated, PEAK_WINDOWS)
            if old_peak is not None:
                updated = _replace_case_insensitive(updated, old_peak, new_peak)
            else:
                updated = _append_modifier(updated, f"during {new_peak}")
            modified = True

        # 5. Day / weather / holiday filter swap or narrowing ("Only on rainy days")
        new_day_filter = _find_entity(follow_up, DAY_FILTERS)
        if new_day_filter is not None:
            old_day_filter = _find_entity(updated, DAY_FILTERS)
            if old_day_filter is not None:
                updated = _replace_case_insensitive(updated, old_day_filter, new_day_filter)
            else:
                updated = _append_modifier(updated, f"on {new_day_filter}")
            modified = True

        # 6. Metric swap ("Sort by average base fare instead" / "And by total revenue")
        new_metric = _find_entity(follow_up, METRICS)
        if new_metric is not None:
            old_metric = _find_entity(updated, METRICS)
            if old_metric is not None and old_metric.lower() != new_metric.lower():
                updated = _replace_case_insensitive(updated, old_metric, new_metric)
                modified = True
            elif old_metric is None:
                updated = _append_modifier(updated, f"measured by {new_metric}")
                modified = True

        # 7. Top-N limit update ("Limit to top 10" / "What about top 3?")
        new_top_match = TOP_N_RE.search(follow_up)
        if new_top_match:
            new_n = new_top_match.group(1)
            if TOP_N_RE.search(updated):
                updated = TOP_N_RE.sub(f"top {new_n}", updated, count=1)
            else:
                updated = _append_modifier(updated, f"showing top {new_n}")
            modified = True

        # 8. Breakdown / grouping ("Break that down by hour" / "Group by service type")
        breakdown_match = re.search(
            r"\b(?:break\s+(?:that|it)\s+down\s+by|group\s+(?:that|it)?\s*by)\s+([a-z0-9_\s]+)",
            follow_up,
            re.IGNORECASE,
        )
        if breakdown_match:
            dim = _strip_trailing_punct(breakdown_match.group(1))
            updated = _append_modifier(updated, f"broken down by {dim}")
            modified = True

        if not modified:
            # Generic contextual append preserving the anchor query
            updated = _append_modifier(updated, f"({follow_up})")

        return updated
