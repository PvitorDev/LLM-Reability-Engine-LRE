import re
from collections import defaultdict
from collections.abc import Sequence

from lre.core.exceptions import ContextError

_ID = re.compile(r"(?<!\w)[A-Za-z]{1,12}[-_]?\d{1,16}(?!\w)")
type Groups = tuple[tuple[int, ...], ...]


def groups(
    texts: Sequence[str],
    ids: Sequence[str],
    *,
    links: tuple[tuple[str, str], ...] = (),
    infer: bool = True,
) -> Groups:
    index = {key: i for i, key in enumerate(ids)}
    if len(index) != len(ids) or len(ids) != len(texts):
        raise ValueError("Expected a unique id per message")
    parent = list(range(len(ids)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in links:
        if a not in index or b not in index:
            raise ContextError("A linked record is unavailable in the retained session")
        parent[root(index[a])] = root(index[b])
    if infer:
        seen: dict[str, int] = {}
        for i, text in enumerate(texts):
            for match in _ID.finditer(text):
                first = seen.setdefault(match[0].casefold(), i)
                parent[root(i)] = root(first)
    members: dict[int, list[int]] = defaultdict(list)
    for i in range(len(parent)):
        members[root(i)].append(i)
    frozen = {key: tuple(values) for key, values in members.items()}
    return tuple(frozen[root(i)] for i in range(len(parent)))
