"""A diagnosztikai ügynök eszközei. Mindegyik csak olvas, semmit nem módosít."""
import asyncio
import math
import os
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.backend import config
from src.backend.knowledge import Embedder, search
from src.backend.llm import EMBEDDING_MODEL, TEXT_MODEL, VISION_MODEL

PROBE_TIMEOUT = 5
MAX_ERROR_CHARS = 180  # A modell percenkénti kerete szűk, a hiba lényege az elején van.


class ErrorLog:
    """A backend utolsó hibái, memóriában."""

    def __init__(self):
        self._entries = deque(maxlen=5)

    def add(self, endpoint: str, status: int, message: str):
        """Az egymás utáni azonos hibák egy bejegyzésbe kerülnek."""
        key = (endpoint, status, message[:MAX_ERROR_CHARS])
        count = self._entries.popleft()[2] if self._entries and self._entries[0][1] == key else 0
        self._entries.appendleft((time.time(), key, count + 1))

    def recent(self) -> list[dict]:
        return [
            {"seconds_ago": round(time.time() - at), "count": count,
             "endpoint": endpoint, "status": status, "message": message}
            for at, (endpoint, status, message), count in self._entries
        ]


class NoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MetricsArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minutes: int = Field(ge=1, le=1440, description="Hány percre visszamenőleg")


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="Hibaüzenet vagy rövid keresőkifejezés")


# Név: (paraméterek, leírás a modellnek). A név egyben a Toolbox metódusa.
TOOLS: dict[str, tuple[type[BaseModel], str]] = {
    "check_services": (
        NoArguments, "A MOSTANI állapot: elérhető-e a MongoDB, a Neo4j, a ChromaDB, a Prometheus és a Grafana."),
    "read_errors": (
        NoArguments, "A backend KORÁBBI hibái: hány másodperce, végpont, HTTP státusz, üzenet. Lehet, hogy azóta megoldódtak."),
    "read_metrics": (
        MetricsArguments, "Kérések száma státuszonként és átlagos válaszidő végpontonként, a Prometheusból."),
    "read_config": (
        NoArguments, "Beállítások: van-e Groq kulcs, modellek, adatbáziscímek, konténerben fut-e a backend."),
    "read_endpoints": (
        NoArguments, "A backend valódi végpontjai, kötelező és elhagyható mezőikkel."),
    "search_knowledge": (
        SearchArguments, "Keresés a projekt hibaelhárító leírásaiban."),
}


def tool_definition(name: str, arguments: type[BaseModel], description: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": arguments.model_json_schema()}}


def describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"[:MAX_ERROR_CHARS]


async def probe(check: Awaitable) -> dict:
    try:
        await asyncio.wait_for(check, PROBE_TIMEOUT)
        return {"ok": True}
    except asyncio.TimeoutError:
        return {"ok": False, "error": f"{PROBE_TIMEOUT} másodpercen belül nem válaszolt"}
    except Exception as error:
        return {"ok": False, "error": describe(error)}


@dataclass
class Toolbox:
    mongo_client: Any
    neo4j_driver: Any
    collection: Any
    embed: Embedder
    errors: ErrorLog
    openapi: Callable[[], dict]
    http: httpx.AsyncClient

    definitions = [tool_definition(name, *tool) for name, tool in TOOLS.items()]

    async def run(self, name: str, arguments: str) -> dict:
        """Az eszköz hibája is eredmény: a modell abból is következtethet."""
        if name not in TOOLS:
            return {"error": f"Nincs ilyen eszköz: {name}"}
        try:
            parsed = TOOLS[name][0].model_validate_json(arguments or "{}")
            return await getattr(self, name)(**parsed.model_dump())
        except ValidationError as error:
            return {"error": f"Hibás paraméter: {error.errors()[0]['msg']}"}
        except Exception as error:
            return {"error": describe(error)}

    async def _get(self, url: str, **params) -> httpx.Response:
        response = await self.http.get(url, params=params, timeout=PROBE_TIMEOUT)
        return response.raise_for_status()

    async def check_services(self) -> dict:
        mongodb, neo4j, prometheus, grafana = await asyncio.gather(
            probe(self.mongo_client.admin.command("ping")),
            probe(self.neo4j_driver.verify_connectivity()),
            probe(self._get(f"{config.PROMETHEUS_URL}/-/healthy")),
            probe(self._get(f"{config.GRAFANA_URL}/api/health")),
        )
        return {
            "mongodb": mongodb,
            "neo4j": neo4j,
            "chromadb": {"ok": True, "documents": self.collection.count()},
            "prometheus": prometheus,
            "grafana": grafana,
        }

    async def read_errors(self) -> dict:
        return {"errors": self.errors.recent()}

    async def _query(self, promql: str) -> list[tuple[dict, float]]:
        response = await self._get(f"{config.PROMETHEUS_URL}/api/v1/query", query=promql)
        return [(series["metric"], float(series["value"][1]))
                for series in response.json()["data"]["result"]]

    async def read_metrics(self, minutes: int) -> dict:
        window = f"[{minutes}m]"
        up, counts, durations = await asyncio.gather(
            self._query('up{job="fastapi-backend"}'),
            self._query("sum by (handler, status) "
                        f"(increase(http_requests_total{window}))"),
            self._query("sum by (handler) "
                        f"(increase(http_request_duration_seconds_sum{window})) / sum by (handler) "
                        f"(increase(http_request_duration_seconds_count{window}))"),
        )
        endpoints: dict[str, dict] = {}
        for labels, value in counts:
            if round(value) and labels["handler"] != "/metrics":
                endpoints.setdefault(labels["handler"], {})[labels["status"]] = round(value)
        for labels, value in durations:
            if labels["handler"] in endpoints and not math.isnan(value):
                endpoints[labels["handler"]]["average_seconds"] = round(value, 2)
        return {"backend_scraped": any(value == 1 for _, value in up), "endpoints": endpoints}

    async def read_config(self) -> dict:
        """A kulcsnak csak a megléte, a címeknek csak a host része kerül a modellhez."""
        return {
            "groq_api_key": "beállítva" if os.getenv("GROQ_API_KEY") else "hiányzik",
            "text_model": TEXT_MODEL,
            "vision_model": VISION_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "mongodb": urlsplit(config.MONGO_URI).netloc.split("@")[-1],
            "neo4j": urlsplit(config.NEO4J_URI).netloc.split("@")[-1],
            "backend_in_container": os.path.exists("/.dockerenv"),
        }

    async def read_endpoints(self) -> dict:
        spec = self.openapi()
        endpoints = {}
        for path, methods in spec["paths"].items():
            for method, operation in methods.items():
                fields = {}
                for media in operation.get("requestBody", {}).get("content", {}).values():
                    name = media["schema"]["$ref"].rsplit("/", 1)[-1]
                    schema = spec["components"]["schemas"][name]
                    required = schema.get("required", [])
                    optional = [f for f in schema["properties"] if f not in required]
                    fields = {"required": required} | ({"optional": optional} if optional else {})
                endpoints[f"{method.upper()} {path}"] = fields
        return endpoints

    async def search_knowledge(self, query: str) -> dict:
        hits = await search(self.collection, self.embed, [query])
        return {"guides": [{"title": hit.title, "text": hit.text} for hit in hits]}
