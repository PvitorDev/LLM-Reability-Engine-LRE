import math
from collections.abc import Callable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from lre.core.models import Message, MessageRole
from lre.retrieval.dependencies import groups
from lre.retrieval.expansion import choose
from lre.retrieval.quality import ContextQuality, evaluate
from lre.retrieval.relevance import Scorer, rank, terms
from lre.retrieval.sufficiency import InsufficientContextError, assess


class ContextPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    initial_tokens: int | None = Field(default=None, gt=0)
    allow_expansion: bool = True
    min_matches: int = Field(default=1, ge=0)
    top_k: int = Field(default=8, gt=0)
    min_coverage: float = Field(default=0.5, ge=0, le=1)
    min_query_coverage: float | None = Field(default=None, ge=0, le=1)
    infer_links: bool = True
    links: tuple[tuple[str, str], ...] = ()
    required_ids: tuple[str, ...] = ()
    required_topics: tuple[str, ...] = ()
    scorer: Scorer | None = Field(default=None, exclude=True)


class RetrievalReport(BaseModel):
    model_config = ConfigDict(frozen=True)
    initial_tokens: int
    budget: int
    expanded: bool
    relevant: int
    query_coverage: float | None
    quality: ContextQuality


def retrieve(
    messages: tuple[Message, ...],
    ids: Sequence[str],
    priorities: Sequence[int],
    required: set[int],
    history_size: int,
    policy: ContextPolicy,
    maximum: int,
    count: Callable[[tuple[Message, ...]], int],
    additive: bool,
) -> tuple[tuple[int, ...], int, RetrievalReport]:
    query = next(
        (m.content for m in reversed(messages[history_size:]) if m.role == MessageRole.USER), ""
    )
    if not query.strip():
        raise InsufficientContextError("A user question is required for retrieval")
    texts = [m.content for m in messages]
    ranking = rank(texts[:history_size], query, priorities=priorities, scorer=policy.scorer)
    components = groups(
        texts[:history_size], ids[:history_size], links=policy.links, infer=policy.infer_links
    ) + tuple((i,) for i in range(history_size, len(texts)))
    relevant = ranking[: policy.top_k]
    minimum = max(policy.min_matches, math.ceil(policy.min_coverage * len(relevant)))
    required.update(
        assess(
            texts,
            ids,
            components,
            ranking,
            history_size,
            required_ids=policy.required_ids,
            phrases=policy.required_topics,
            min_matches=minimum,
        )
    )
    query_terms = terms(query)
    threshold = policy.min_query_coverage
    if threshold is None:
        threshold = 0.3 if policy.scorer is None and policy.min_matches else 0
    if threshold:
        needed = math.ceil(threshold * len(query_terms))
        if not needed:
            raise InsufficientContextError("No searchable question terms")
        covered: set[str] = set()
        visited: set[int] = set()
        for i in [*sorted(required), *ranking]:
            if i >= history_size or i in visited:
                continue
            group = components[i]
            visited.update(group)
            overlap = {term for j in group for term in terms(texts[j]) if term in query_terms}
            if overlap - covered:
                required.update(group)
                covered.update(overlap)
            if len(covered) >= needed:
                break
        if len(covered) < needed:
            raise InsufficientContextError("Insufficient question terms in retained history")
    order = sorted(range(history_size), key=lambda i: (priorities[i], i), reverse=True)
    initial = min(maximum, policy.initial_tokens or max(1, maximum // 4))
    selection = choose(
        components,
        required,
        (*ranking, *order),
        lambda indices: count(tuple(messages[i] for i in indices)),
        initial=initial,
        maximum=maximum if policy.allow_expansion else initial,
        additive=additive,
    )
    quality = evaluate(set(selection.indices), required, relevant, components)
    if not quality.valid or (
        quality.relevance_coverage is not None and quality.relevance_coverage < policy.min_coverage
    ):
        raise InsufficientContextError("Selected context does not meet coverage requirements")
    retained_terms = {
        term for i in selection.indices if i < history_size for term in terms(texts[i])
    }
    coverage = len(query_terms & retained_terms) / len(query_terms) if query_terms else None
    report = RetrievalReport(
        query_coverage=coverage,
        initial_tokens=initial,
        budget=selection.budget,
        expanded=selection.expanded,
        relevant=len(relevant),
        quality=quality,
    )
    return selection.indices, selection.used, report
