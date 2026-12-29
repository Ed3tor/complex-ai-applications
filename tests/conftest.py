import io
import json
import os
import re
import tempfile
import uuid

# Az api modul importáláskor nyitja meg a ChromaDB-t, ezért ezt még előtte kell beállítani.
os.environ["CHROMA_PATH"] = tempfile.mkdtemp(prefix="chroma_test_")
os.environ["GROQ_API_KEY"] = ""

import chromadb
import httpx
import pytest
from groq import AsyncGroq
from PIL import Image


class GroqStub:
    """A valódi Groq SDK-t futtatja, csak a hálózatot helyettesíti."""

    def __init__(self):
        self.replies = []
        self.requests = []
        self.client = AsyncGroq(
            api_key="teszt",
            max_retries=0,
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(self._handle)),
        )

    def will_reply(self, *replies):
        self.replies.extend(replies)

    def _handle(self, request):
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": {"message": "teszt hiba"}})
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
        })


@pytest.fixture
def groq_stub():
    return GroqStub()


@pytest.fixture
def collection():
    return chromadb.EphemeralClient().create_collection(
        f"teszt_{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"})


VOCABULARY = ["api", "kulcs", "401", "leves", "paprika", "mongodb"]


@pytest.fixture
def embed():
    """Átlátható embedding: minden dimenzió egy kulcsszó előfordulásait számolja."""
    async def _embed(texts):
        vectors = []
        for text in texts:
            words = re.findall(r"\w+", text.lower())
            vector = [float(words.count(term)) for term in VOCABULARY]
            vectors.append(vector + [0.0 if any(vector) else 1.0])
        return vectors
    return _embed


@pytest.fixture
def png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (60, 40), "red").save(buffer, "PNG")
    return buffer.getvalue()
