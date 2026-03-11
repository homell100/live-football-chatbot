# Sports News RAG — Sistema de Consulta de Fútbol en Tiempo Real

Sistema de Recuperación Aumentada por Generación (RAG) orientado a noticias deportivas de fútbol. Ingesta partidos completados y en vivo desde la API de API-Football, almacena embeddings semánticos en Qdrant y responde preguntas en lenguaje natural usando OpenAI GPT-4o-mini.

## Arquitectura

```mermaid
graph LR
    APIFootball["API-Football\n(Data Source)"]
    subgraph ingestion-worker
        Fetch["fixtures_fetcher"]
        Summarize["match_summarizer"]
        Chunk["chunker\n(SemanticChunker)"]
        NER["entity_extractor\n(spaCy NER)"]
        Embed1["embedder\n(bge-small-en-v1.5)"]
        Index["indexer\n(upsert + retention)"]
        Fetch --> Summarize --> Chunk --> NER --> Embed1 --> Index
    end
    Qdrant[("Qdrant\n(Vector DB)\n384-dim HNSW")]
    subgraph rag-api
        Query["query_engine"]
        Embed2["embedder\n(bge-small-en-v1.5)"]
        Rerank["reranker\n(BGE-Reranker, opcional)"]
        Prompt["prompt_templates"]
        LLMClient["llm_client"]
        Query --> Embed2 --> Rerank --> Prompt --> LLMClient
    end
    OpenAI["OpenAI\n(gpt-4o-mini)"]
    UI["Streamlit UI"]
    APIFootball -- "GET /fixtures + /events" --> Fetch
    Index -- "upsert + retención" --> Qdrant
    UI -- "POST /query" --> Query
    Embed2 -- "búsqueda vectorial" --> Qdrant
    Qdrant -- "top_k resultados" --> Rerank
    LLMClient -- "POST /chat/completions" --> OpenAI
    OpenAI -- "respuesta" --> LLMClient
```

El sistema consta de 6 servicios Docker:

| Servicio | Descripción | Puerto |
|----------|-------------|--------|
| `mock-api` | API de fútbol simulada con partidos en vivo en bucle | 8080 |
| `watch-init` | Inicializa el archivo de seguimiento de partidos en vivo | — |
| `vector-db` | Qdrant v1.12.1 — almacén de vectores | 6333 |
| `ingestion-worker` | Pipeline por lotes (cada hora) + monitor en vivo (cada 60 s) | — |
| `rag-api` | API FastAPI RAG con endpoint de streaming | 8000 |
| `ui` | Interfaz de chat Streamlit | 8501 |

## Prerrequisitos

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) ≥ 4.x con Docker Compose v2
- Clave de API de [OpenAI](https://platform.openai.com/api-keys) (modelo `gpt-4o-mini`)
- Clave de API de [API-Football](https://www.api-football.com/) (plan gratuito suficiente para datos históricos)
- Al menos 4 GB de RAM disponibles para Docker

## Inicio rápido

```bash
# 1. Clonar el repositorio
git clone https://github.com/<tu-usuario>/sports-news-rag.git
cd sports-news-rag

# 2. Copiar la plantilla de variables de entorno
cp .env.example .env

# 3. Rellenar las claves en .env
#    OPENAI_API_KEY=sk-...
#    API_FOOTBALL_KEY=...

# 4. Levantar todos los servicios
docker compose up --build

# 5. Abrir la interfaz en el navegador
#    http://localhost:8501
```

En el primer arranque, el `ingestion-worker` ejecuta de inmediato el pipeline de ingestión. Los resultados aparecen disponibles en la UI en aproximadamente 1–2 minutos.

## URLs de los servicios

| Servicio | URL |
|----------|-----|
| Streamlit UI | http://localhost:8501 |
| RAG API (FastAPI) | http://localhost:8000 |
| Qdrant Dashboard | http://localhost:6333/dashboard |
| Mock Sports API | http://localhost:8080 |
| Mock API Status | http://localhost:8080/_mock/status |

## API — Endpoints disponibles

### `GET /health`
Comprueba que el servicio esté activo.

```json
{ "status": "healthy" }
```

### `GET /status`
Devuelve el estado del último ciclo de ingestión.

### `POST /query`
Realiza una consulta RAG y devuelve la respuesta generada junto con las fuentes recuperadas.

**Cuerpo de la petición:**
```json
{
  "query": "¿Cuáles son los resultados del Arsenal?",
  "top_k": 5,
  "team_filter": "Arsenal"
}
```

**Respuesta:**
```json
{
  "answer": "...",
  "sources": [...],
  "search_latency_ms": 12,
  "total_latency_ms": 2340,
  "context_utilization": 0.63
}
```

### `POST /query/stream`
Versión en streaming del endpoint `/query`. Devuelve NDJSON con tres tipos de líneas:

```
{"type": "sources", "sources": [...], "search_latency_ms": 12}
{"type": "token", "text": "Arsenal"}
{"type": "done", "context_utilization": 0.63, "total_latency_ms": 2340}
```

### `GET /documents`
Devuelve los primeros 100 documentos almacenados en Qdrant.

### `POST /ingest`
Dispara manualmente un ciclo de ingestión.

### `POST /watch-fixture`
Registra un partido para seguimiento en vivo (polling cada 60 s).

```json
{ "fixture_id": 12345 }
```

## Variables de entorno

Copia `.env.example` a `.env` y rellena los valores requeridos.

| Variable | Descripción | Valor por defecto |
|----------|-------------|-------------------|
| `OPENAI_API_KEY` | **Requerida.** Clave de API de OpenAI | — |
| `OPENAI_MODEL` | Modelo de OpenAI a utilizar | `gpt-4o-mini` |
| `API_FOOTBALL_KEY` | **Requerida.** Clave de API-Football | — |
| `API_FOOTBALL_LEAGUE_ID` | ID de liga a consultar (39 = Premier League) | `39` |
| `API_FOOTBALL_SEASON` | Temporada a consultar | `2024` |
| `QDRANT_HOST` | Hostname del servicio Qdrant | `vector-db` |
| `QDRANT_PORT` | Puerto de Qdrant | `6333` |
| `COLLECTION_NAME` | Nombre de la colección en Qdrant | `sports_news` |
| `RERANKER_ENABLED` | Activar el reranker BGE (requiere ~500 MB extra de RAM) | `false` |

## Ejecución de pruebas

### Pruebas unitarias y de integración

No requieren Docker en ejecución. Se recomienda un entorno virtual:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r ingestion-worker/requirements.txt
pip install -r rag-api/requirements.txt
pip install pytest pytest-asyncio

# Todas las pruebas unitarias e integración (excluye e2e)
pytest -m "not e2e"
```

### Pruebas E2E (requieren el stack Docker en ejecución)

```bash
# Levantar el stack completo
docker compose up --build -d

# Ejecutar el conjunto E2E completo
pytest tests/e2e/ -m e2e -v
```

Las pruebas E2E verifican:
- Health check de todos los servicios
- Consultas de demostración contra el stack en vivo ("¿Hay partidos en curso?", puntuaciones)
- KPIs de rendimiento: búsqueda vectorial < 500 ms, latencia total < 30 s, utilización de contexto > 40 %

### Desglose de pruebas

| Directorio | Pruebas | Qué cubre |
|------------|---------|-----------|
| `shared/tests/` | 55 | Config, modelos Pydantic, embeddings, Qdrant factory |
| `ingestion-worker/tests/` | 84 | Fetcher, summarizer, chunker, entity extractor, embedder, indexer, pipeline, scheduler |
| `rag-api/tests/` | 59 | Rutas, query engine, LLM client, reranker, prompt templates |
| `tests/integration/` | 9 | Health checks, pipeline extremo a extremo, KPIs |
| `tests/e2e/` | 21 | Stack Docker completo: salud, streaming, consultas de demostración |
| **Total** | **228+** | |

## Estructura del proyecto

```
sports-news-rag/
├── docker-compose.yml          # Orquestación de los 6 servicios
├── mock_sports_api.py          # API de fútbol simulada (partidos en vivo en bucle)
├── conftest.py                 # Configuración raíz de pytest
├── pytest.ini                  # Configuración de pytest
├── .env.example                # Plantilla de variables de entorno
├── shared/                     # Paquete Python compartido
│   ├── config.py               # Variables de entorno y constantes
│   ├── models.py               # Modelos Pydantic: MatchEvent, FixtureMeta, ChunkPayload…
│   ├── embeddings.py           # Wrapper bge-small-en-v1.5 (carga lazy)
│   └── qdrant_client_factory.py
├── ingestion-worker/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── src/
│       ├── main.py             # Scheduler horario + arranque del LiveMatchMonitor
│       ├── fixtures_fetcher.py # Cliente API-Football
│       ├── match_summarizer.py # Generación de texto a partir de FixtureMeta
│       ├── live_monitor.py     # Polling de partidos en vivo cada 60 s
│       ├── chunker.py          # Chunking semántico (SemanticChunker, percentile=85)
│       ├── entity_extractor.py # NER con spaCy + diccionario de 40 clubes
│       ├── embedder.py         # Embebido por lotes
│       ├── indexer.py          # Upsert en Qdrant + retención por entidad (~25 chunks/entidad)
│       └── pipeline.py         # Orquestación del pipeline completo
├── rag-api/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── src/
│       ├── main.py             # App FastAPI con middleware CORS
│       ├── routes.py           # Endpoints: /query, /query/stream, /health, /status…
│       ├── query_engine.py     # embed → search → rerank → prompt → LLM → métricas
│       ├── llm_client.py       # Cliente async OpenAI (httpx)
│       ├── reranker.py         # BGE-Reranker-Base (desactivado por defecto)
│       ├── fixtures_tool.py    # Consulta fixtures por fecha al mock-api
│       └── prompt_templates.py # System prompt + build_prompt con [Source N]
├── ui/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app.py                  # Chat Streamlit con sidebar, fuentes y métricas
└── tests/
    ├── integration/            # Pruebas de integración
    └── e2e/                    # Pruebas E2E contra el stack Docker completo
```

## Decisiones de diseño clave

### 1. Retención basada en entidades (no en tiempo)
En lugar de eliminar documentos por antigüedad, el sistema mantiene como máximo ~25 fragmentos por entidad (equipo, jugador, competición). Cuando se supera el límite, se eliminan los más antiguos por `published_at`. Esto garantiza que siempre haya contexto relevante independientemente del ritmo de ingestión.

### 2. IDs de puntos deterministas (MD5)
El ID de cada punto en Qdrant es el MD5 de `fixture_id + chunk_index`. Esto hace que los upserts sean idempotentes: reiniciar el worker o re-ingerir los mismos datos no genera duplicados.

### 3. Monitor de partidos en vivo
Un hilo daemon (`LiveMatchMonitor`) lee un archivo JSON compartido (`/data/live_watch.json`) y hace polling a la API cada 60 segundos por cada partido registrado. Solo escribe en Qdrant cuando el número de eventos del partido crece. Los partidos finalizados continúan en el archivo para soportar el reinicio del contenedor.

### 4. Reranker opcional (BGE-Reranker-Base)
El reranker mejora la relevancia de los resultados recuperados, pero consume ~500 MB de RAM adicionales. Está desactivado por defecto (`RERANKER_ENABLED=false`). Cuando está activo, se recuperan `top_k × 2` resultados de Qdrant y se reordenan antes de pasarlos al LLM.

### 5. Chunking semántico con guarda de texto corto
Se usa `SemanticChunker` de LangChain con breakpoint al percentil 85. Los textos con menos de 3 oraciones no se trocean (se usan íntegros).

### 6. Mock API para desarrollo y testing
El servicio `mock-api` simula la API de API-Football con dos partidos en vivo que se reinician en bucle (Arsenal vs Chelsea, 5 min; Liverpool vs Man City, 2 min) y cuatro partidos históricos terminados. Permite ejecutar pruebas E2E sin consumir cuota de la API real.

## Tecnologías utilizadas

| Componente | Tecnología |
|------------|-----------|
| LLM | OpenAI GPT-4o-mini |
| Base de datos vectorial | Qdrant v1.12.1 |
| Modelo de embeddings | BAAI/bge-small-en-v1.5 (384 dim) |
| Reranker | BGE-Reranker-Base (CrossEncoder) |
| Chunking semántico | LangChain `SemanticChunker` |
| Extracción de entidades | spaCy `en_core_web_sm` + diccionario |
| API web | FastAPI + uvicorn |
| Interfaz de usuario | Streamlit |
| Contenedores | Docker Compose |
| Lenguaje | Python 3.11 |

## Licencia

MIT
