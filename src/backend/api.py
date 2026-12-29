
from contextlib import asynccontextmanager
from dataclasses import asdict
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict
from dotenv import load_dotenv
import chromadb
import os
from motor.motor_asyncio import AsyncIOMotorClient
import datetime
import groq
from tenacity import retry, stop_after_attempt, wait_exponential
from tenacity import wait_exponential
from neo4j import GraphDatabase, AsyncGraphDatabase
from prometheus_fastapi_instrumentator import Instrumentator

load_dotenv()

# Ezek már importáláskor olvasnak környezeti változókat, ezért jönnek a load_dotenv() után.
from src.backend import knowledge  # noqa: E402
from src.backend.llm import (  # noqa: E402
    TEXT_MODEL, InvalidModelOutput, ask_json, ask_text, create_groq_client, embed_texts)
from src.backend.vision_rag import InvalidImage, analyze_image  # noqa: E402

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def to_http_error(error: Exception) -> HTTPException:
    """A hiba okához illő HTTP státuszt ad, hogy a felület érthetően jelezhesse."""
    if isinstance(error, HTTPException):
        return error
    if isinstance(error, InvalidImage):
        return HTTPException(status_code=400, detail=str(error))
    if isinstance(error, InvalidModelOutput):
        return HTTPException(status_code=502, detail="A modell hibás szerkezetű választ adott. Próbáld újra!")
    if isinstance(error, groq.RateLimitError):
        return HTTPException(status_code=429, detail="Elérted a Groq kéréskorlátját. Várj egy kicsit, és próbáld újra!")
    if isinstance(error, (groq.InternalServerError, groq.APIConnectionError)):
        return HTTPException(status_code=503, detail="A Groq most nem érhető el. Próbáld újra később!")
    if isinstance(error, groq.APIStatusError):
        return HTTPException(status_code=502, detail=f"A Groq elutasította a kérést: {error.message}")
    return HTTPException(status_code=500, detail=str(error))


def get_groq_client(request: Request) -> groq.AsyncGroq:
    client = request.app.state.groq_client
    if client is None:
        raise HTTPException(
            status_code=503, detail="Hiányzik a GROQ_API_KEY a .env fájlból.")
    return client


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.groq_client = create_groq_client()

    mongo_client = AsyncIOMotorClient(
        os.getenv("MONGO_URI", "mongodb://mongo:27017"))
    app.state.mongo_client = mongo_client
    app.state.chat_collection = mongo_client["mi_kurzus"]["chat_history"]

    neo4j_driver = AsyncGraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://neo4j:7687"), auth=("neo4j", "password123"))
    app.state.neo4j_driver = neo4j_driver

    yield

    mongo_client.close()
    await neo4j_driver.close()


class ChatInput(BaseModel):
    session_id: str
    prompt: str


app = FastAPI(lifespan=lifespan, title="RAG, FastAPI és ChromaDB példa", version="1.0.0",
              description="Ez egy egyszerű példa a Retrieval-Augmented Generation (RAG) megvalósítására FastAPI és ChromaDB segítségével.")
Instrumentator().instrument(app).expose(app)
chroma_client = chromadb.PersistentClient(
    path=os.getenv("CHROMA_PATH", "./chroma_db"))
# Új név: a korábbi, Geminivel készült vektorok mérete eltér, nem keverhetők.
collection = chroma_client.get_or_create_collection(
    name="kurzus_tudasbazis_multilingual", metadata={"hnsw:space": "cosine"})


class DocumentInput(BaseModel):
    text: str


class QueryInput(BaseModel):
    prompt: str


@app.post("/add_document")
async def add_document(doc: DocumentInput):
    """1. Lépés: Dokumentumok darabolása és vektorizálása (Automatikus ID-val)"""
    if not doc.text.strip():
        raise HTTPException(status_code=400, detail="A dokumentum üres.")

    try:
        doc_id, chunks = await knowledge.add_document(
            collection, embed_texts, doc.text)

        return {
            "status": "ok",
            "doc_id": doc_id,
            "chunks": chunks,
            "message": f"Dokumentum sikeresen vektorizálva és elmentve ({chunks} részletben)."
        }
    except Exception as e:
        raise to_http_error(e)


@app.post("/ask_rag")
async def ask_rag(query: QueryInput, request: Request):
    """2. Lépés: A tényleges RAG megvalósítása"""
    client = get_groq_client(request)

    try:
        hits = await knowledge.search(collection, embed_texts, [query.prompt])
        context = "\n".join(hit.text for hit in hits)

        if not context:
            return {
                "retrieved_context": "",
                "llm_response": "Nincs elegendő információ az adatbázisban a válaszhoz."
            }

        augmented_prompt = f"""
        Válaszold meg a felhasználó kérdését a megadott kontextus alapján. 
        Ha a kontextus nem tartalmazza a választ, mondd meg, hogy nem tudod.
        
        Kontextus: {context}
        
        Kérdés: {query.prompt}
        """

        answer = await ask_text(
            client, [{"role": "user", "content": augmented_prompt}])

        return {
            "retrieved_context": context,
            "llm_response": answer
        }
    except Exception as e:
        raise to_http_error(e)


@app.get("/list_documents")
def list_documents():
    """Segédvégpont: A ChromaDB-ben tárolt dokumentumok kilistázása"""
    try:
        results = collection.get()

        chunks: dict[str, list[tuple[int, str]]] = {}
        for metadata, text in zip(results["metadatas"], results["documents"]):
            chunks.setdefault(metadata["doc_id"], []).append(
                (metadata["chunk"], text))

        docs = [
            {"id": doc_id, "text": " ".join(text for _, text in sorted(parts))}
            for doc_id, parts in chunks.items()
        ]

        return {
            "total_documents": len(docs),
            "documents": docs
        }
    except Exception as e:
        raise to_http_error(e)


@app.get("/", include_in_schema=False)
def redirect_to_docs():
    return RedirectResponse(url="/docs")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=10))
@app.post("/chat")
async def chat_with_memory(chat_input: ChatInput, request: Request):
    """3. Lépés: Állapottartó beszélgetés memóriával"""
    groq_client = get_groq_client(request)
    collection = request.app.state.chat_collection

    try:
        cursor = collection.find(
            {"session_id": chat_input.session_id}).sort("timestamp", 1)
        history_docs = await cursor.to_list(length=100)

        messages = [
            {
                "role": "user" if doc["role"] == "user" else "assistant",
                "content": doc["content"]
            }
            for doc in history_docs
        ]
        messages.append({"role": "user", "content": chat_input.prompt})

        answer = await ask_text(groq_client, messages)

        now = datetime.datetime.utcnow()
        await collection.insert_many([
            {
                "session_id": chat_input.session_id,
                "role": "user",
                "content": chat_input.prompt,
                "timestamp": now
            },
            {
                "session_id": chat_input.session_id,
                "role": "model",
                "content": answer,
                "timestamp": now + datetime.timedelta(milliseconds=1)
            }
        ])

        return {
            "session_id": chat_input.session_id,
            "response": answer
        }
    except Exception as e:
        raise to_http_error(e)


@app.post("/chat_with_image")
async def chat_with_image(
    request: Request,
    session_id: str = Form(...),
    prompt: str = Form(...),
    file: UploadFile = File(...)
):
    """4. Lépés: Képelemzés a tudásbázis releváns részleteivel kiegészítve"""
    groq_client = get_groq_client(request)
    chat_collection = request.app.state.chat_collection

    if file.size and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail="A kép legfeljebb 20 MB lehet.")

    try:
        analysis = await analyze_image(
            groq_client, collection, embed_texts, await file.read(), prompt)

        now = datetime.datetime.utcnow()
        await chat_collection.insert_many([
            {
                "session_id": session_id,
                "role": "user",
                "content": f"[Kép feltöltve: {file.filename}] - {prompt}",
                "timestamp": now
            },
            {
                "session_id": session_id,
                "role": "model",
                "content": analysis.answer,
                "timestamp": now + datetime.timedelta(milliseconds=1)
            }
        ])

        return {
            "session_id": session_id,
            "response": analysis.answer,
            "filename": file.filename,
            "image_description": analysis.description,
            "search_query": analysis.search_query,
            "sources": [asdict(source) for source in analysis.sources]
        }
    except Exception as e:
        raise to_http_error(e)


class GraphDocumentInput(BaseModel):
    text: str


class Relation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    source_label: str
    target: str
    target_label: str
    relationship: str


class RelationList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relations: list[Relation]


@app.post("/extract_graph")
async def extract_graph(doc: GraphDocumentInput, request: Request):
    """5. Lépés: Gráf alapú Tudáskinyerés (GraphRAG)"""
    groq_client = get_groq_client(request)
    neo4j_driver = request.app.state.neo4j_driver

    extraction_prompt = f"""
    Az alábbi szövegből nyerj ki entitásokat (személyek, helyszínek, technológiák, fogalmak) és a köztük lévő logikai vagy cselekvési kapcsolatokat. 
    A "relations" lista minden eleme egy objektum legyen ezzel a struktúrával:
    {{
        "source": "Entitás 1 neve",
        "source_label": "Entitás 1 típusa (pl. Person, Technology, Concept)",
        "target": "Entitás 2 neve",
        "target_label": "Entitás 2 típusa",
        "relationship": "KAPCSOLAT_TÍPUSA (Csupa nagybetűvel, pl. HASZNÁLJA, FELESÉGE, RÉSZE)"
    }}
    A kapcsolat a source felől a target felé mutat: a source a cselekvő. Például "A regényt Jókai írta": Jókai -> ÍRTA -> regény.

    Szöveg:
    {doc.text}
    """

    try:
        extracted = await ask_json(
            groq_client, TEXT_MODEL,
            [{"role": "user", "content": extraction_prompt}], RelationList)
        relations = [relation.model_dump() for relation in extracted.relations]

        async with neo4j_driver.session() as session:
            for rel in relations:
                query = f"""
                MERGE (a:`{rel['source_label']}` {{name: $source_name}})
                MERGE (b:`{rel['target_label']}` {{name: $target_name}})
                MERGE (a)-[r:`{rel['relationship']}`]->(b)
                """
                await session.run(
                    query,
                    source_name=rel["source"],
                    target_name=rel["target"]
                )

        return {
            "status": "ok",
            "message": f"{len(relations)} reláció sikeresen kinyerve és elmentve a gráfba.",
            "extracted_data": relations
        }

    except Exception as e:
        raise to_http_error(e)
