import json

import pytest
from fastapi.testclient import TestClient

from src.backend import api

SEEN = {"description": "Hibaüzenet", "visible_text": "Error 401",
        "search_query": "401 api kulcs"}


class FakeChatCollection:
    """A MongoDB-gyűjtemény általunk használt része, memóriában."""

    def __init__(self):
        self.docs = []

    async def insert_many(self, docs):
        self.docs.extend(docs)

    def find(self, query):
        self._found = [d for d in self.docs if d["session_id"] == query["session_id"]]
        return self

    def sort(self, key, direction):
        self._found.sort(key=lambda d: d[key], reverse=direction < 0)
        return self

    async def to_list(self, length):
        return self._found[:length]


class FakeNeo4j:
    def __init__(self):
        self.queries = []

    def session(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def run(self, query, **params):
        self.queries.append((" ".join(query.split()), params))

    async def close(self):
        pass


@pytest.fixture
def server(groq_stub, collection, embed, monkeypatch):
    monkeypatch.setattr(api, "collection", collection)
    monkeypatch.setattr(api, "embed_texts", embed)
    with TestClient(api.app) as client:
        api.app.state.groq_client = groq_stub.client
        api.app.state.chat_collection = FakeChatCollection()
        api.app.state.neo4j_driver = FakeNeo4j()
        yield client


def upload(server, content, prompt="Mi a baj?"):
    return server.post("/chat_with_image", data={"session_id": "s1", "prompt": prompt},
                       files={"file": ("kep.png", content, "image/png")})


def test_server_starts_without_api_key_and_explains_what_is_missing(server):
    api.app.state.groq_client = None

    response = server.post("/chat", json={"session_id": "s1", "prompt": "Szia"})

    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]
    assert server.get("/list_documents").status_code == 200


def test_document_can_be_added_and_listed(server):
    added = server.post("/add_document", json={"text": "Az api kulcs titkos."})

    assert added.status_code == 200
    assert added.json()["chunks"] == 1
    listed = server.get("/list_documents").json()
    assert listed["total_documents"] == 1
    assert listed["documents"] == [
        {"id": added.json()["doc_id"], "text": "Az api kulcs titkos."}]


def test_split_document_is_listed_once_in_original_order(server):
    text = " ".join(f"A leves {i}. adagja kész van!" for i in range(160))
    added = server.post("/add_document", json={"text": text}).json()

    listed = server.get("/list_documents").json()

    assert added["chunks"] > 10
    assert listed["total_documents"] == 1
    assert listed["documents"][0]["text"] == text


def test_empty_document_is_rejected(server):
    assert server.post("/add_document", json={"text": "  "}).status_code == 400


def test_rag_answers_from_the_matching_document(server, groq_stub):
    server.post("/add_document", json={"text": "Az api kulcs titkos."})
    groq_stub.will_reply("Titkos.")

    data = server.post("/ask_rag", json={"prompt": "Milyen az api kulcs?"}).json()

    assert data["llm_response"] == "Titkos."
    assert data["retrieved_context"] == "Az api kulcs titkos."
    assert "Az api kulcs titkos." in json.dumps(
        groq_stub.requests[0], ensure_ascii=False)


def test_rag_without_matching_document_does_not_call_the_model(server, groq_stub):
    data = server.post("/ask_rag", json={"prompt": "Mi az a mongodb?"}).json()

    assert "Nincs elegendő információ" in data["llm_response"]
    assert groq_stub.requests == []


def test_chat_remembers_previous_messages(server, groq_stub):
    groq_stub.will_reply("Szia Kata!", "Kata vagy.")

    server.post("/chat", json={"session_id": "s1", "prompt": "Kata vagyok."})
    second = server.post("/chat", json={"session_id": "s1", "prompt": "Ki vagyok?"})

    assert second.json()["response"] == "Kata vagy."
    assert groq_stub.requests[1]["messages"] == [
        {"role": "user", "content": "Kata vagyok."},
        {"role": "assistant", "content": "Szia Kata!"},
        {"role": "user", "content": "Ki vagyok?"},
    ]


def test_image_answer_shows_its_sources_and_enters_the_chat_history(
        server, groq_stub, png_bytes):
    doc_id = server.post(
        "/add_document", json={"text": "A 401 hiba: rossz az api kulcs."}).json()["doc_id"]
    groq_stub.will_reply(SEEN, {"answer": "Rossz a kulcs [1].", "used_sources": [1]},
                         "A kulcsról.")

    data = upload(server, png_bytes).json()
    server.post("/chat", json={"session_id": "s1", "prompt": "Miről volt szó?"})

    assert data["response"] == "Rossz a kulcs [1]."
    assert data["image_description"] == "Hibaüzenet"
    assert data["search_query"] == "401 api kulcs"
    source = data["sources"][0]
    assert (source["doc_id"], source["text"], source["used"]) == (
        doc_id, "A 401 hiba: rossz az api kulcs.", True)
    history = [m["content"] for m in groq_stub.requests[2]["messages"]]
    assert history == ["[Kép feltöltve: kep.png] - Mi a baj?", "Rossz a kulcs [1].",
                       "Miről volt szó?"]


def test_broken_image_is_a_client_error(server, groq_stub):
    response = upload(server, b"nem kep")

    assert response.status_code == 400
    assert groq_stub.requests == []


def test_too_large_image_is_refused(server, groq_stub, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)

    assert upload(server, b"x" * 11).status_code == 413
    assert groq_stub.requests == []


@pytest.mark.parametrize("groq_status, expected", [(429, 429), (503, 503), (401, 502)])
def test_groq_errors_get_a_meaningful_status(server, groq_stub, png_bytes, groq_status, expected):
    groq_stub.will_reply(groq_status)

    assert upload(server, png_bytes).status_code == expected


def test_malformed_model_output_is_not_saved(server, groq_stub, png_bytes):
    groq_stub.will_reply("nem json")

    assert upload(server, png_bytes).status_code == 502
    assert api.app.state.chat_collection.docs == []


def test_graph_relations_are_saved(server, groq_stub):
    relation = {"source": "Kata", "source_label": "Person", "target": "Python",
                "target_label": "Technology", "relationship": "HASZNÁLJA"}
    groq_stub.will_reply({"relations": [relation]})

    data = server.post("/extract_graph", json={"text": "Kata Pythont használ."}).json()

    assert data["extracted_data"] == [relation]
    query, params = api.app.state.neo4j_driver.queries[0]
    assert "(a:`Person`" in query and "[r:`HASZNÁLJA`]" in query
    assert params == {"source_name": "Kata", "target_name": "Python"}
