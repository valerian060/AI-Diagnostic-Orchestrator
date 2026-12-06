import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
from fastapi import FastAPI,HTTPException,Form,UploadFile,File,Query
from fastapi.responses import JSONResponse,StreamingResponse
from pydantic import BaseModel,Field
from agent import workflow,AgentState
from langchain_core.messages import AIMessageChunk,HumanMessage
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
from settings import settings
from qdrant_service import get_qdrant_client
from logging_config import log_event



'''
class UserRequest(BaseModel):
    query : str = Field(description="User Message")
    domain : str = Field(description="Selected Domain")
    uuid : str = Field(description= "Unique conversation identifier")
    image_path: Optional[str] = Field(None, description="Local or cloud storage path for the uploaded telemetry image.")
'''
app = FastAPI()

NODE_STATUS_LABELS = {
    "setup": "Running vision detection...",
    "gatekeeper": "Evaluating query & domain...",
    "image_analysis": "Escalating to VLM image analysis...",
    "clarifier": "Clarifying...",
    "rewrite_query": "Searching knowledge base...",
    "diagnoser": "Diagnosing...",
    "task_generator": "Generating tasks...",
    "db_staging": "Wrapping up...",
    "summariser": "Finalizing...",
}

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_credentials = False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"]
)


@app.get("/api/health")
@app.get("/health")
async def health_check(
    deep: bool = Query(False, description="When true, verifies live connectivity to Qdrant.")
):
    checks = {
        "workflow": "ok" if workflow is not None else "unavailable",
        "gemini_configured": bool(settings.gemini_api_key),
        "qdrant_configured": bool(settings.qdrant_url and settings.qdrant_api_key),
    }
    status_value = "ok"
    http_status = 200

    if deep:
        try:
            def _probe_qdrant() -> dict[str, bool]:
                client, _ = get_qdrant_client()
                return {
                    col: bool(client.collection_exists(col))
                    for col in settings.qdrant_collections
                }

            collection_states = await asyncio.to_thread(_probe_qdrant)
            checks["qdrant_connected"] = True
            checks["qdrant_collections"] = collection_states
            checks["qdrant_collection_exists"] = all(collection_states.values()) if collection_states else False
            if not checks["qdrant_collection_exists"]:
                status_value = "degraded"
                http_status = 503
        except Exception as exc:
            checks["qdrant_connected"] = False
            checks["qdrant_error"] = str(exc)
            status_value = "degraded"
            http_status = 503

    payload = {
        "status": status_value,
        "timestamp": datetime.now().astimezone().isoformat(),
        "collection": settings.qdrant_collection,
        "collections": settings.qdrant_collections,
        "checks": checks,
    }
    return JSONResponse(content=payload, status_code=http_status)
@app.post(path='/api/query')
async def run_workflow(
    query: Optional[str] = Form(None),
    domain: str = Form(...),
    uuid: str = Form(...),
    image: Optional[UploadFile] = File(None)
):
    image_path: Optional[str] = None
    if image and image.filename:
        contents = await image.read()
        if contents:
            suffix = Path(image.filename).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(contents)
                image_path = tmp_file.name

    query_text = (query or "").strip()
    if not query_text and not image_path:
        raise HTTPException(status_code=400, detail="Either 'query' or 'image' must be provided.")

    effective_query = query_text or "No explicit text reported. Please inspect the uploaded image."

    init_state = {
        'conversation' : [HumanMessage(content=effective_query)],
        'domain' : domain,
        'image_present': image_path is not None,
        'metadata': {
            'uploaded_img_path': image_path,
            'uploaded_img_mime_type': image.content_type if image_path and image else None,
        }
    }
    config = {"configurable": {"thread_id":uuid}}

    async def event_generator():
        try:
            streamed_nodes: set[str] = set()
            stream_preludes: dict[str, str] = {}
            tasks: list = []

            async for mode, chunk in workflow.astream(
                init_state, # type: ignore
                config,  # type: ignore
                stream_mode=["messages", "tasks", "custom"],
            ):
                if mode == "custom" and isinstance(chunk, dict):
                    node_name = chunk.get("node")
                    text = chunk.get("content")
                    if (
                        chunk.get("type") == "token"
                        and node_name in {"diagnoser", "clarifier"}
                        and isinstance(text, str)
                        and text
                    ):
                        if chunk.get("prelude"):
                            stream_preludes[node_name] = text
                        else:
                            streamed_nodes.add(node_name)
                        yield (
                            f"data: {json.dumps({
                                'type': 'token',
                                'node': node_name,
                                'content': text,
                            })}\n\n"
                        )
                    continue

                if mode == "tasks" and isinstance(chunk, dict):
                    node_name = chunk.get("name")
                    if "input" in chunk and node_name in NODE_STATUS_LABELS:
                        yield (
                            f"data: {json.dumps({
                                'type': 'status',
                                'node': node_name,
                                'label': NODE_STATUS_LABELS[node_name],
                            })}\n\n"
                        )
                    elif "result" in chunk and node_name == "task_generator":
                        result = chunk.get("result") or {}
                        if isinstance(result, dict):
                            tasks = result.get("tasks") or []
                    continue

                if mode == "messages" and isinstance(chunk, tuple) and len(chunk) == 2:
                    msg, meta = chunk
                    node_name = (meta or {}).get("langgraph_node")
                    if node_name not in {"diagnoser", "clarifier", "db_staging"}:
                        continue

                    if isinstance(msg, AIMessageChunk):
                        text = msg.text if hasattr(msg, "text") else str(msg.content or "")
                        if text:
                            streamed_nodes.add(node_name)
                            yield (
                                f"data: {json.dumps({
                                    'type': 'token',
                                    'node': node_name,
                                    'content': text,
                                })}\n\n"
                            )
                    elif node_name not in streamed_nodes:
                        text = msg.text if hasattr(msg, "text") else str(msg.content or "")
                        prelude = stream_preludes.get(node_name, "")
                        if prelude and text.startswith(prelude):
                            text = text[len(prelude):]
                        if text:
                            yield (
                                f"data: {json.dumps({
                                    'type': 'token',
                                    'node': node_name,
                                    'content': text,
                                })}\n\n"
                            )

            if tasks:
                yield (
                    f"data: {json.dumps({
                        'type': 'tasks',
                        'node': 'diagnoser',
                        'tasks': tasks
                    })}\n\n"
                )

            yield "data: {\"type\":\"done\"}\n\n"
        except Exception as exc:
            log_event(
                "error",
                source="sse_stream",
                error_type=type(exc).__name__,
            )
            yield (
                f"data: {json.dumps({
                    'type': 'error',
                    'message': 'The response stream was interrupted. Please try again.',
                })}\n\n"
            )
            yield "data: {\"type\":\"done\"}\n\n"
        finally:
            if image_path and os.path.exists(image_path):
                os.remove(image_path)


    return StreamingResponse(event_generator(),media_type="text/event-stream") 