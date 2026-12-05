# AI Diagnostic Orchestrator

A multimodal, multi-domain diagnostic backend built with FastAPI, LangGraph, Gemini, Roboflow, and Qdrant. It combines text, YOLO-style component detections, optional Gemini image review, session memory, and hybrid dense/sparse knowledge retrieval to produce structured troubleshooting guidance.

## Live Applications

- **Frontend:** [https://diag-frontend.vercel.app/](https://diag-frontend.vercel.app/)
- **Backend API:** Deployed on Render
- **Health check:** `GET /api/health`
- **Deep health check:** `GET /api/health?deep=true`

> The frontend is the recommended way to try the system. Use the live chat interface to submit text and optional hardware images.

## Supported Diagnostic Domains

The backend normalizes user-selected domains before workflow execution.

- **Home reverse-osmosis systems** — RO components, pressure, flow, taste, odor, contamination, and maintenance
- **PC parts** — component identification and hardware troubleshooting

## Features

- Multi-turn diagnostic sessions with thread-based LangGraph memory
- Uploaded-image handling with temporary server-side storage
- Roboflow computer-vision component detection
- Optional Gemini VLM image analysis for visual questions
- Query confidence scoring and conditional workflow routing
- Structured query rewriting for technical retrieval
- Qdrant hybrid search using Gemini dense embeddings and BM25 sparse vectors
- Server-Sent Events (SSE) token streaming
- Domain-filtered knowledge lookup
- Structured JSON logging
- Simple and deep health checks

## System Architecture

```text
Vercel Frontend
      |
      | multipart POST /api/query
      v
FastAPI on Render
      |
      v
LangGraph Workflow
      |
      +--> setup: save domain, inspect uploaded image
      |
      +--> gatekeeper: score relevance and request visual analysis when needed
      |       |
      |       +--> resolved --> END
      |       |
      |       +--> ambiguous --> clarifier --> summarizer --> END
      |       |
      |       +--> needs image review --> Gemini VLM
      |
      +--> rewrite: create sparse/dense retrieval signals
      |
      +--> Qdrant: hybrid RRF retrieval
      |
      +--> diagnoser: synthesize vision, history, and knowledge
      |
      +--> summarizer: maintain compact session context
      |
      v
SSE token stream -> Frontend
```

## Workflow

1. **Setup** — canonicalizes the domain and runs Roboflow detection when an image is uploaded.
2. **Gatekeeper** — evaluates relevance, detects resolution, extracts a hardware model, and decides whether extra image reasoning is necessary.
3. **Optional VLM review** — analyzes a relevant uploaded image with Gemini when the gatekeeper requests it.
4. **Clarification** — asks a focused follow-up question for ambiguous or out-of-domain input.
5. **Query rewriting** — produces technical keywords, target components, and a dense semantic query.
6. **Knowledge retrieval** — searches a domain-filtered Qdrant collection with dense and sparse vectors and reciprocal-rank fusion.
7. **Diagnosis** — combines the latest query, session summary, detection telemetry, optional VLM observations, and retrieved guidance.
8. **Summarization** — compresses the interaction into a high-density session summary.

## API

The live backend base URL is the Render deployment URL configured for this repository.

### Health

```http
GET /api/health
GET /health
GET /api/health?deep=true
```

The deep check verifies the Qdrant connection and collection availability.

Example response:

```json
{
  "status": "ok",
  "timestamp": "2026-12-05T15:31:06+00:00",
  "collection": "home_ro_knowledge",
  "checks": {
    "workflow": "ok",
    "gemini_configured": true,
    "qdrant_configured": true
  }
}
```

### Diagnostic Query

```http
POST /api/query
Content-Type: multipart/form-data
```

Form fields:

| Field | Required | Description |
|---|---:|---|
| `query` | Yes | Natural-language question or troubleshooting symptom |
| `domain` | Yes | Diagnostic domain, such as `home_ro` or `pc_parts` |
| `uuid` | Yes | Stable session/thread identifier used for conversation continuity |
| `image` | No | Optional hardware image |

Example:

```bash
curl -N -X POST "$RENDER_BACKEND_URL/api/query" \
  -F "query=Water flow is low and the tank pressure feels weak" \
  -F "domain=home_ro" \
  -F "uuid=demo-session-123" \
  -F "image=@filter-photo.jpg"
```

The response is streamed as Server-Sent Events:

```text
data: {"type":"token","node":"diagnoser","content":"**Check the inlet valve**"}

data: {"type":"token","node":"diagnoser","content":" and confirm it is fully open."}

data: {"type":"done"}
```

Clarification responses are streamed from the `clarifier` node.

## Frontend Integration

The deployed frontend is available at [https://diag-frontend.vercel.app/](https://diag-frontend.vercel.app/).

A frontend integration should:

1. Submit `query`, `domain`, `uuid`, and optional `image` as multipart form data.
2. Keep the same `uuid` for each turn in a conversation.
3. Consume `text/event-stream` responses and append token `content` values to the active message.
4. Stop when an event with `"type":"done"` is received.
5. Use `/api/health?deep=true` for a readiness-style status check.

The backend allows cross-origin browser requests.

## Local Development

### Prerequisites

- Python 3.10 or later
- A Gemini API key
- A Qdrant Cloud or local Qdrant endpoint
- A Roboflow API key and domain model/workflow (required for image detection)

### Setup

```bash
git clone https://github.com/valerian060/AI-Diagnostic-Orchestrator.git
cd AI-Diagnostic-Orchestrator

python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation.

### Environment Variables

See [`.env.example`](.env.example) for the complete template.

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Main LLM and dense embedding API key |
| `GOOGLE_API_KEY` | Alternate Gemini API-key name |
| `GEMINI_LLM_MODEL` | Gemini model used for workflow reasoning |
| `GEMINI_VLM_API_KEY` | Optional Gemini API key for image review |
| `GEMINI_VLM_MODEL` | Optional image-analysis model |
| `GEMINI_EMBEDDING_MODEL` | Gemini embedding model |
| `EMBEDDING_DIM` | Dense embedding dimension |
| `QDRANT_URL` | Qdrant Cloud or local endpoint |
| `QDRANT_CLUSTER_ENDPOINT` | Alternate Qdrant endpoint name |
| `QDRANT_API_KEY` | Qdrant authentication key |
| `QDRANT_COLLECTION` | Knowledge collection name |
| `ROBOFLOW_API_KEY` | Roboflow inference API key |
| `ROBOFLOW_API_URL` | Roboflow inference endpoint |
| `ROBOFLOW_RO_WORKSPACE` | Workspace for the RO workflow |
| `ROBOFLOW_RO_WORKFLOW_ID` | RO workflow identifier |
| `ROBOFLOW_PC_MODEL_ID` | PC-parts model identifier |
| `SPARSE_MODEL` | FastEmbed sparse model, defaulting to `Qdrant/bm25` |

## Render Deployment Notes

The FastAPI backend can be deployed directly with Uvicorn:

```bash
uvicorn app:app --host 0.0.0.0 --port $PORT
```

Configure the environment variables on Render rather than committing secrets. Set the build command to:

```bash
pip install -r requirements.txt
```

Recommended operational checks:

- `/api/health` — basic process/configuration status
- `/api/health?deep=true` — Qdrant connectivity and collection readiness
- Keep required Gemini, Qdrant, and Roboflow credentials configured
- Use a persistent or externally provisioned Qdrant service for knowledge data

## Repository Layout

| File | Responsibility |
|---|---|
| `app.py` | FastAPI routes, CORS, upload handling, and SSE streaming |
| `agent.py` | LangGraph state, nodes, routing, and LLM orchestration |
| `settings.py` | Environment-backed singleton configuration |
| `vision_service.py` | Roboflow workflow/model component detection |
| `vlm_service.py` | Gemini optional image usability and evidence analysis |
| `qdrant_service.py` | Gemini embeddings and Qdrant hybrid retrieval |
| `db_setup.py` | Qdrant collection setup and dataset seeding |
| `tools.py` | Tool adapters shared with the agent |
| `logging_config.py` | Structured application logging |
| `docs/` | Additional implementation documentation |

## Knowledge Base

Qdrant retrieval is domain-filtered and uses:

- Gemini dense embeddings
- BM25 sparse vectors from FastEmbed
- Reciprocal Rank Fusion
- Payload filtering by canonical domain
- Retrieved titles, components, and Markdown troubleshooting records

The collection and domain payload index are checked during setup/query paths. Missing keyword indexes can be created automatically when filtering reports an index requirement.

## Logging

Structured JSON events are written through `logging_config.py`. Logged event families include workflow node entry, vision detections, VLM completion, Qdrant hybrid searches, context usage, and errors.

## Known Limitations

- LangGraph session state currently uses `InMemorySaver`; conversation state is not shared across restarts or multiple backend replicas.
- Uploaded images are stored temporarily while each request is processed.
- The resolved-diagnostics staging node is still a placeholder.
- A deployed frontend and backend must both be reachable with the correct frontend/backend configuration.

## Contributing

Contributions are welcome for:

- Persistent LangGraph checkpoints
- Additional diagnostic domains
- Persistent resolved-session storage
- Frontend SSE and error-state improvements
- Vision model and knowledge-base quality
- Deployment automation and observability

## License

MIT

---

**Repository:** [valerian060/AI-Diagnostic-Orchestrator](https://github.com/valerian060/AI-Diagnostic-Orchestrator)
