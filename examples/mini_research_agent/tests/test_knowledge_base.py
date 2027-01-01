import pytest
from src.knowledge_base import Document, KnowledgeBase, Source

KNOWLEDGE = KnowledgeBase.from_file()
TOPICS = {"space exploration", "astronomy", "renewable energy", "artificial intelligence"}


def test_documents_have_stable_ids_and_sources() -> None:
    documents = [KNOWLEDGE.get(document_id) for document_id in KNOWLEDGE.ids]
    assert {document.topic for document in documents} == TOPICS
    for document in documents:
        assert document.source.name and document.source.url.startswith("https://")


@pytest.mark.parametrize(
    ("query", "document_id", "fact"),
    [
        ("When did Voyager 1 cross the heliopause?", "space-001", "25 August 2012"),
        ("weight of the lunar samples of Apollo 11", "space-002", "21.5 kilograms"),
        ("mirror segments of the Webb telescope", "astro-001", "18 hexagonal segments"),
        ("who discovered the first PULSARS", "astro-002", "Jocelyn Bell Burnell"),
        ("maximum efficiency of a single junction solar cell", "energy-001", "33.7 percent"),
        ("Betz limit for wind turbines", "energy-002", "59.3 percent"),
        ("attention heads in the Transformer", "ai-001", "8 attention heads"),
        ("what does RAG combine?", "ai-002", "combines a language model"),
    ],
)
def test_search_finds_the_passage(query, document_id, fact) -> None:
    passages = KNOWLEDGE.search(query)
    assert passages[0].document.id == document_id
    assert fact in passages[0].text
    assert passages == KNOWLEDGE.search(query)
    assert [passage.score for passage in passages] == sorted(
        (passage.score for passage in passages), reverse=True
    )


def test_search_is_limited_and_can_find_nothing() -> None:
    assert len(KNOWLEDGE.search("energy of the Sun and the stars", limit=2)) == 2
    for query in ("", "the of and", "recipe for sourdough bread"):
        assert KNOWLEDGE.search(query) == []


def test_lookup() -> None:
    assert KNOWLEDGE.get(" ASTRO-001 ").title == "The James Webb Space Telescope"
    assert KNOWLEDGE.get("astro-999") is None


def test_duplicate_ids_are_refused() -> None:
    document = Document(
        id="a", title="A", topic="t", source=Source(name="n", url="u"), paragraphs=("text",)
    )
    with pytest.raises(ValueError, match="duplicate document ID 'a'"):
        KnowledgeBase([document, document])
