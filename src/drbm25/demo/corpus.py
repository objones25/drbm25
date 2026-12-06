"""Passage text for the demo page: lookup in the collection TSV and mojibake repair."""

from collections.abc import Collection, Sequence
from pathlib import Path

# MS MARCO passages are UTF-8 that was decoded once as Latin-1 or cp1252 and re-encoded.
_WRONG_CODECS = ("latin-1", "cp1252")


def fix_mojibake(text: str) -> str:
    """Undo one wrong decode of UTF-8 text; text that is already clean is returned unchanged."""
    for codec in _WRONG_CODECS:
        try:
            return text.encode(codec).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def load_passages(collection_tsv: Path, doc_ids: Collection[str]) -> dict[str, str]:
    """Repaired text of each requested doc id, read from ``id<TAB>contents`` lines."""
    wanted = set(doc_ids)
    found: dict[str, str] = {}
    with collection_tsv.open(encoding="utf-8") as f:
        for line in f:
            if len(found) == len(wanted):
                break
            doc_id, _, contents = line.rstrip("\n").partition("\t")
            if doc_id in wanted:
                found[doc_id] = fix_mojibake(contents)
    missing = sorted(wanted - found.keys())
    if missing:
        raise KeyError(f"{collection_tsv}: doc ids not found: {missing[:5]}")
    return found


def first_relevant_rank(ranked_ids: Sequence[str], relevant_ids: frozenset[str]) -> int | None:
    """1-based rank of the first relevant doc in ``ranked_ids``; None when none is there."""
    return next((rank for rank, doc_id in enumerate(ranked_ids, start=1) if doc_id in relevant_ids), None)
