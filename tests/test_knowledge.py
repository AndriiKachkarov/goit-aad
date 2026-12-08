import json

import chromadb
import pytest

from knowledge import KNOWLEDGE_DOCUMENTS, init_knowledge_base, search_knowledge


def test_knowledge_base_has_minimum_documents():
    assert len(KNOWLEDGE_DOCUMENTS) >= 10
    assert len(set(KNOWLEDGE_DOCUMENTS)) == len(KNOWLEDGE_DOCUMENTS)
    for doc in KNOWLEDGE_DOCUMENTS:
        assert isinstance(doc, str)
        assert len(doc.split()) >= 20


@pytest.mark.parametrize(
    ("query", "expected_marker"),
    [
        (
            "Яке правило 50/30/20 розподіляє чистий дохід між потребами, "
            "бажаннями та заощадженнями?",
            "50/30/20",
        ),
        (
            "Скільки місяців обов'язкових витрат має покривати фінансова "
            "подушка безпеки?",
            "3 до 6",
        ),
        (
            "Які податки та ставки застосовуються до кешбеку в Україні?",
            "ПДФО 18%",
        ),
    ],
)
def test_search_knowledge_returns_relevant_document_in_top_three(
    tmp_path, query, expected_marker
):
    collection = init_knowledge_base(
        client=chromadb.PersistentClient(path=str(tmp_path))
    )

    result = json.loads(search_knowledge.invoke({"query": query}))
    documents = result["data"]["documents"]

    assert collection.count() == len(KNOWLEDGE_DOCUMENTS)
    assert result["status"] == "success"
    assert len(documents) == 3
    assert any(expected_marker in document for document in documents)
