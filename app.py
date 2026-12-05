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
from langchain_core.messages import HumanMessage
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
from settings import settings
from qdrant_service import get_qdrant_client



'''
class UserRequest(BaseModel):
    query : str = Field(description="User Message")
    domain : str = Field(description="Selected Domain")
    uuid : str = Field(description= "Unique conversation identifier")
    image_path: Optional[str] = Field(None, description="Local or cloud storage path for the uploaded telemetry image.")
'''
app = FastAPI()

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
            def _probe_qdrant() -> bool:
                client, collection = get_qdrant_client()
                return bool(client.collection_exists(collection))

            collection_ready = await asyncio.to_thread(_probe_qdrant)
            checks["qdrant_connected"] = True
            checks["qdrant_collection_exists"] = collection_ready
            if not collection_ready:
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

    try:
        stream = await workflow.astream_events(init_state,config,version="v3" )  # type: ignore
    except Exception as e:
        if image_path and os.path.exists(image_path):
            os.remove(image_path)
        raise HTTPException(status_code=500, detail=f"Graph initialization failed: {str(e)}")
    
    async def event_generator():
        try:
            async for message in stream.messages:
                if message._node not in {"diagnoser", "clarifier"}:
                    continue
                if message._text_acc: #bruh ts was hell (sending whole message after sending tokens)
                    continue
            
                async for token in message.text:
                    yield (
                        f"data: {json.dumps({
                            'type': 'token',
                            'node': message._node,
                            'content': token
                        })}\n\n"
                    )

            yield "data: {\"type\":\"done\"}\n\n"
        finally:
            if image_path and os.path.exists(image_path):
                os.remove(image_path)


    return StreamingResponse(event_generator(),media_type="text/event-stream") 