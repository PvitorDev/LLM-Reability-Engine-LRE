import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence

type Scorer = Callable[[str, str], float]

_STOP = frozenset(
    (
        "a as ao aos o os de do da dos das e em na no nas nos uma um por para com que "
        "qual quais quando onde como foi ser pelo pela se the to a an of on is are was it what how "
        "which who and or for in at from when please me"
    ).split()
)


def terms(text: str) -> frozenset[str]:
    plain = "".join(
        c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c)
    )
    return frozenset(re.findall(r"[^\W_]+(?:[-_][^\W_]+)*", plain)) - _STOP


def rank(
    texts: Sequence[str],
    query: str,
    *,
    scorer: Scorer | None = None,
    priorities: Sequence[int] | None = None,
) -> tuple[int, ...]:
    scores = {}
    if scorer is not None:
        for i, text in enumerate(texts):
            value = scorer(query, text)
            if not math.isfinite(value) or value < 0:
                raise ValueError("Relevance scores must be finite and non-negative")
            scores[i] = value
    else:
        wanted = terms(query)
        matches = [terms(text) & wanted for text in texts]
        df = Counter(term for match in matches for term in match)
        weights = {
            term: math.log1p((len(texts) - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }
        for i, match in enumerate(matches):
            scores[i] = math.fsum(weights[word] for word in sorted(match))
    return tuple(
        sorted(
            (i for i in scores if scores[i] > 0),
            key=lambda i: (scores[i], priorities[i] if priorities is not None else 0, i),
            reverse=True,
        )
    )
