from collections.abc import Sequence

from lre.core.exceptions import ContextError
from lre.retrieval.dependencies import Groups
from lre.retrieval.relevance import terms


class InsufficientContextError(ContextError):
    pass


def assess(
    texts: Sequence[str],
    ids: Sequence[str],
    components: Groups,
    ranking: Sequence[int],
    history_size: int,
    *,
    required_ids: tuple[str, ...] = (),
    phrases: tuple[str, ...] = (),
    min_matches: int = 1,
) -> frozenset[int]:
    index = {key: i for i, key in enumerate(ids[:history_size])}
    if any(key not in index for key in required_ids):
        raise InsufficientContextError("Required records are absent from retained history")
    hits = [i for i in ranking if i < history_size]
    if len(hits) < min_matches:
        raise InsufficientContextError("Too few relevant history records")
    required = {index[key] for key in required_ids} | set(hits[:min_matches])
    if phrases:
        documents = [terms(text) for text in texts[:history_size]]
        for phrase in phrases:
            wanted = terms(phrase)
            if not wanted:
                raise ValueError("Evidence requirements need searchable terms")
            source = next(
                (i for i in reversed(range(history_size)) if wanted <= documents[i]), None
            )
            if source is None:
                raise InsufficientContextError("Missing evidence for a required topic")
            required.add(source)
    return frozenset(i for source in required for i in components[source])
