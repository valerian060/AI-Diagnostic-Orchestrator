import json
from fastapi import FastAPI,HTTPException,Form,UploadFile,File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel,Field
from agent import workflow,AgentState
from langchain_core.messages import HumanMessage
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware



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
    allow_credentials = True,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"]
)
@app.post(path='/api/query')
async def run_workflow(
    query: str = Form(...),
    domain: str = Form(...),
    uuid: str = Form(...),
    image: Optional[UploadFile] = File(None)
):
    image_path = None
    if image:
        image_path = 'hi'

    init_state = {
        'conversation' : [HumanMessage(content=query)],
        'domain' : domain,
        'metadata': {'uploaded_img_path' : image_path}
    }
    config = {"configurable": {"thread_id":uuid}}

    try:
        stream = await workflow.astream_events(init_state,config,version="v3" )  # type: ignore
    except Exception as e: 
       raise HTTPException(status_code=500, detail=f"Graph initialization failed: {str(e)}")
    
    async def event_generator():
        async for message in stream.messages:
            if message._node not in {"diagnoser", "clarifier"}:
                continue
            if message._text_acc: #bruh ts was hell
                continue
        
            async for token in message.text:
                print(token, end="|", flush=True)
                yield (
                    f"data: {json.dumps({
                        'type': 'token',
                        'node': message._node,
                        'content': token
                    })}\n\n"
                )

        yield "data: {\"type\":\"done\"}\n\n"


    return StreamingResponse(event_generator(),media_type="text/event-stream") 