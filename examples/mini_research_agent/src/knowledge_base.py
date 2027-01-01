"""A local collection of documents with a deterministic TF-IDF search."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.config import DATA

DOCUMENTS = DATA / "research_documents.json"
_WORD = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset(
    "a about an and are as at be by did do does for from had has have how i in is it its me of on "
    "or tell that the their them they this to was were what when where which who why will with you"
    "".split()
)


class Source(BaseModel):
    """Where to read more about the subject of a document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    url: str


class Document(BaseModel):
    """One document. Its ``id`` is stable and is what answers refer to."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    title: str
    topic: str
    source: Source
    paragraphs: tuple[str, ...] = Field(min_length=1)


class _Collection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: tuple[Document, ...]


@dataclass(frozen=True, slots=True)
class Passage:
    """The paragraph of a document that matches a query best."""

    document: Document
    text: str
    score: float


class KnowledgeBase:
    """Finds documents by ID, and passages by the words they share with a query.

    Each paragraph is indexed together with the title and the topic of its
    document. The score is the cosine similarity of TF-IDF vectors, so the same
    query always gives the same result.
    """

    def __init__(self, documents: Iterable[Document]) -> None:
        self._documents: dict[str, Document] = {}
        for document in documents:
            if document.id in self._documents:
                raise ValueError(f"duplicate document ID {document.id!r}")
            self._documents[document.id] = document
        counted = [
            (document, text, Counter(_words(f"{document.title} {document.topic} {text}")))
            for document in self._documents.values()
            for text in document.paragraphs
        ]
        frequency = Counter(word for _, _, counts in counted for word in counts)
        self._weights = {
            word: math.log((1 + len(counted)) / (1 + count)) + 1
            for word, count in frequency.items()
        }
        self._index = [(document, text, self._vector(words)) for document, text, words in counted]

    @classmethod
    def from_file(cls, path: Path = DOCUMENTS) -> KnowledgeBase:
        return cls(_Collection.model_validate_json(path.read_text(encoding="utf-8")).documents)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self._documents)

    def get(self, document_id: str) -> Document | None:
        return self._documents.get(document_id.strip().lower())

    def search(self, query: str, limit: int = 3) -> list[Passage]:
        """Return the best passage of up to ``limit`` documents, or nothing without a match."""
        wanted = self._vector(Counter(_words(query)))
        best: dict[str, Passage] = {}
        for document, text, vector in self._index:
            score = sum(weight * vector.get(word, 0.0) for word, weight in wanted.items())
            if score > 0 and (document.id not in best or score > best[document.id].score):
                best[document.id] = Passage(document, text, round(score, 4))
        return sorted(best.values(), key=lambda passage: (-passage.score, passage.document.id))[
            :limit
        ]

    def _vector(self, counts: Counter[str]) -> dict[str, float]:
        """Return normalized weights. Words that no document has are ignored."""
        vector = {
            word: count * self._weights[word]
            for word, count in counts.items()
            if word in self._weights
        }
        length = math.sqrt(sum(weight**2 for weight in vector.values()))
        return {word: weight / length for word, weight in vector.items()}


def _words(text: str) -> list[str]:
    """Return lower-case words without very common ones and without a plural "s"."""
    words = (word for word in _WORD.findall(text.lower()) if word not in _STOP_WORDS)
    return [
        word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
        for word in words
    ]
