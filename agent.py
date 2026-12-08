from langgraph.graph import StateGraph,START,END,add_messages
from langgraph.config import get_stream_writer
from langchain_core.messages import BaseMessage,SystemMessage,HumanMessage,AIMessage,AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver
from typing import List,TypedDict,Optional,Dict,Any,Annotated,cast,AsyncGenerator,Literal
from tools import analyze_image_with_vlm,query_db,yolo_search,spatial_description,canonicalize_domain
from pydantic import BaseModel,Field
from google.genai.errors import APIError
import httpx
from logging_config import log_event
from settings import settings
from llm_loader import load_llm
import asyncio


class AgentState(TypedDict):
    domain : str
    image_present: bool
    components_identified : List[Dict[str,Any]]
    spatial_description : str
    needs_visual_analysis: bool
    visual_analysis_reason: str
    vlm_status: str
    vlm_model: str
    image_usability: str
    vlm_result: str
    conversation : Annotated[List[BaseMessage],add_messages]
    db_lookup_results : str
    confidence_score :  float
    metadata: Dict[str, Any]
    interaction_summary : str
    gatekeeper_reason : str
    resolved: bool
    model_no : str
    optimised_query : str
    tasks: List[Dict[str, Any]]

'''class DiagnosticOutput(BaseModel):
    user_response: str = Field(
        description="The markdown-formatted, clear troubleshooting steps or answers sent to the client frontend."
    )
    updated_summary: str = Field(
        description="An updated, concise running history log of what has been observed, tried, and discussed during the session so far."
    )'''

class DiagnosticTask(BaseModel):
    id: str = Field(description="Short sequential ID such as 'q1', 'q2', 'q3'.")
    question: str = Field(
        description="A clear, actionable checklist step or verification question for the user."
    )
    expected_user_input_type: Literal["toggle", "text"] = Field(
        description=(
            "'toggle' for Yes/No or Done/Not-Done checklist items; "
            "'text' when the user should enter a value, reading, or brief observation."
        )
    )


class TaskListOutput(BaseModel):
    tasks: List[DiagnosticTask] = Field(
        default_factory=list,
        description="2 to 5 actionable checklist tasks derived from the diagnostic response."
    )


class GatekeeperOutput(BaseModel):
    confidence_score: float = Field(
        description=(
            "An evaluation score between 0.0 and 1.0.\n"
            "- 1.0: Explicit confirmation that the problem has been resolved, fixed, or is working now.\n"
            "- >= 0.75: The latest user turn contains a domain-related troubleshooting request or clear diagnostic evidence.\n"
            "- < 0.75: The latest turn is only a greeting, acknowledgment, vague statement, domain mismatch, or irrelevant chat."
        ),
        ge=0.0,
        le=1.0
    )
    reasoning: str = Field(
        description="A concise sentence explaining why this specific validation score was assigned."
    )
    model_no: str = Field(
        description=(
            "Must be 'universal' if machine details are vague or missing. "
            "If explicit, extract using the rigid lowercased format: `<brand_name>_<model_variant>`. "
            "Examples: 'kent_grand_plus', 'aquaguard_aura'."
        ),
        default="universal"
    )
    needs_visual_analysis: bool = Field(
        default=False,
        description=(
            "True only when an uploaded image is likely needed to answer a visual question "
            "that component labels and spatial layout cannot resolve. A detection alone is not enough."
        ),
    )
    visual_analysis_reason: str = Field(
        default="",
        description="Briefly explain why additional image analysis is or is not needed.",
    )


class QueryRewriteOutput(BaseModel):
    technical_keywords: List[str] = Field(
        description=(
            "6 to 10 lowercase snake_case diagnostic symptom, failure-mode, and procedure tokens "
            "matching the Qdrant knowledge-base schema, e.g. "
            "['bad_taste_after_service', 'chemical_taste', 'post_service_flush', 'storage_tank_hygiene', 'contamination']."
        )
    )
    target_components: List[str] = Field(
        description=(
            "2 to 5 lowercase snake_case physical component identifiers combining visible YOLO detections "
            "and inferred hidden components, e.g. ['carbon_filter', 'mineralizer', 'storage_tank', 'dispensing_tubing']."
        )
    )
    semantic_query: str = Field(
        description=(
            "A concise 1-2 sentence natural-language scenario and symptom summary optimized for "
            "dense semantic retrieval against diagnostic titles and markdown guides."
        )
    )


llm = load_llm()
'''
[START] -> setup_node -> gatekeeper_node
                            ├─ score == 1.0 -> db_staging_node -> END
                            ├─ requested + image + VLM key -> image_analysis_node
                            │                                 -> confidence routing
                            ├─ score < 0.75 -> clarifier_node -> summariser -> END
                            └─ otherwise -> rewrite_query -> diagnoser
                                                   -> summariser -> END
'''

async def setup_node(state : AgentState) -> Dict[str,Any]:
    '''Inital Setup'''
    log_event( "node_enter", node="setup_node")
    domain = canonicalize_domain(state.get('domain', ''))
    img_path = state.get('metadata', {}).get('uploaded_img_path')
    if img_path:
        detected = await asyncio.to_thread(yolo_search, domain, img_path)
        spatial_data = spatial_description(detected)
        return {
            'domain': domain,
            'image_present': True,
            'components_identified': detected,
            'spatial_description': spatial_data,
            'needs_visual_analysis': False,
            'visual_analysis_reason': '',
            'vlm_status': 'not_used',
            'vlm_model': '',
            'image_usability': 'not_assessed',
            'vlm_result': '',
            'tasks': []
        }

    return {
        'domain': domain,
        'image_present': False,
        'components_identified': [],
        'spatial_description': '',
        'needs_visual_analysis': False,
        'visual_analysis_reason': '',
        'vlm_status': 'not_used',
        'vlm_model': '',
        'image_usability': 'not_assessed',
        'vlm_result': '',
        'tasks': []
    }

async def gatekeeper_node(state : AgentState) -> Dict[str,Any]:
    '''Gatekeeper node finds confidence score'''
    user_msgs = [m.content for m in state["conversation"] if isinstance(m, HumanMessage)]
    last_query = user_msgs[-1] if user_msgs else "No explicit text reported."

    gatekeeper_llm = llm.with_structured_output(GatekeeperOutput)
    
    # Grab our rolling memory log to prevent token drift while maintaining full context
    past_summary = state.get("interaction_summary") or "No previous context recorded."
    
    # 3. Formulate the dynamic cascading system prompt
    system_instruction = f"""
    You are an automated triage gatekeeper for a physical hardware diagnostic system.
    Your objective is to evaluate whether the current user inquiry and computer-vision elements match the active operational domain track, detect issue resolution, and extract hardware identifiers.
    
    [SYSTEM TARGET BOUNDARY]
    Active Operational Domain: {state['domain']}
    
    [PREVIOUS CONVERSATION PROFILE SUMMARY]
    {past_summary.strip() if past_summary and past_summary.strip() else "[NO HISTORICAL DATA: This is the beginning of the diagnostic interaction or history is blank]"}
    
    [NEW INPUT SIGNALS CURRENT TURN]
    Latest User Inquiry: "{last_query}"
    User Submitted Image: {state.get('image_present', False)}
    Fresh YOLO Detections: {state['components_identified']}
    Spatial Configuration: "{state['spatial_description']}"
    
    [HARDWARE IDENTIFIER EXTRACTION RULES - CRITICAL]
    - Scan the entire conversation context (both the [PREVIOUS CONVERSATION PROFILE SUMMARY] and the [NEW INPUT SIGNALS CURRENT TURN]) for any explicit mention of a hardware brand, model line, or component signature.
    - If found, you MUST extract it and update the `model_no` output key.
    - Convert the extraction into a strict, lowercase alphanumeric snake_case string following this pattern: `<brand_name>_<model_variant>`
      * Examples: "Kent Grand Plus" -> "kent_grand_plus", "Aquaguard Aura" -> "aquaguard_aura", "Pureit Ultima" -> "pureit_ultima".
    - If no distinct brand name or model configuration is present anywhere in the session history, default the `model_no` key to exactly: "universal".
    
    [EVALUATION RULES]
    - **Resolution Detected (Score = 1.0):** If the user explicitly confirms that their hardware issue is resolved, fixed, or working now (e.g., "that fixed it!", "it works now", "solved", "the light turned green"), you MUST bypass normal routing scoring and assign a confidence_score of EXACTLY 1.0.
    - Judge diagnostic intent from the LATEST USER INQUIRY. Use the previous conversation summary only to interpret references or identify an explicit resolution; prior domain context alone is not evidence that the current turn is a troubleshooting request.
    - **Active Troubleshooting (Score >= 0.75):** Assign a score >= 0.75 only when the latest turn reports a hardware symptom, asks a domain-related diagnostic/troubleshooting question, or provides relevant visual evidence that clearly calls for diagnosis.
    - **Greeting / No Current Issue (Score < 0.75):** Greetings, acknowledgments, small talk, and vague statements without a symptom or diagnostic request MUST receive a score < 0.75, even if the active domain or prior conversation concerns that hardware. For example, "hi" alone is not a troubleshooting request.
    - **Ambiguous / Out-of-Bounds (Score < 0.75):** Assign a score < 0.75 for vague or irrelevant input, a domain mismatch, or uninterpretable image features. Do not assign >= 0.75 solely because the domain is relevant, prior context mentions the hardware, or component detections are present.
    - If an image was submitted but Fresh YOLO Detections is empty, explicitly state in your reasoning that no useful components were detected in the submitted image. Do not treat the empty detections alone as a domain mismatch; evaluate the user's text independently. If the text needs visual details that were not detected, assign a score < 0.75 and ask for a clearer or relevant image.

    [OPTIONAL IMAGE-REASONING DECISION]
    - Set `needs_visual_analysis` to `true` ONLY when `User Submitted Image` is `True` AND at least one of these holds:
      1. The user explicitly instructs or asks you to inspect/evaluate the image (e.g., "look at this photo", "read this label", "check if this connection looks right").
      2. You judge that this specific diagnostic turn genuinely requires visual evaluation of the image pixels beyond YOLO component labels and spatial layout (e.g., inspecting leaks, physical damage, discoloration, wiring/tubing condition, or relevant image with empty YOLO detections).
    - Otherwise, set `needs_visual_analysis` to `false`. Do not escalate when there is no image or when text + YOLO detections are already sufficient.
    - You have not seen the image pixels. Do not claim that the image is clear, usable, or proves a fault; the optional image model will assess usability if called.
    """
    try:
        messages = [
            SystemMessage(content=system_instruction),
            HumanMessage(content="Evaluate the current conversation turn alignment.")
        ]
        
        assessment : GatekeeperOutput = cast(GatekeeperOutput,await gatekeeper_llm.ainvoke(messages))
        print(f"   [Gemini Result] Score: {assessment.confidence_score} | Reason: {assessment.reasoning}")
        
        return {
            "confidence_score": assessment.confidence_score,
            "gatekeeper_reason": assessment.reasoning,
            "model_no": assessment.model_no,
            "needs_visual_analysis": assessment.needs_visual_analysis,
            "visual_analysis_reason": assessment.visual_analysis_reason
        }
        
    except Exception as e:
        log_event('error', error=str(e))
        print(f"  ❌ [Gatekeeper Error] Structural extraction fallback triggered: {e}")
        return {
                "confidence_score": 0.0, 
                "gatekeeper_reason": "LLM extraction exception occurred.", 
                "model_no": "universal",
                "needs_visual_analysis": False,
                "visual_analysis_reason": ""
            }

async def clarifier_node(state : AgentState) -> Dict[str,Any]:
    '''Asks the user for further clarification'''

    log_event('node_enter',node = "clarification_node")
    
    rejection_reason = state.get("gatekeeper_reason") or "The query parameters fell outside the operational domain boundary."
    interaction_summary = state.get("interaction_summary") or "No prior troubleshooting history recorded for this session."
    visual_evidence = state.get("vlm_result") or "No additional image analysis was run."
    recent_human_msgs = get_recent_human_messages(state, limit=6)
    last_query = recent_human_msgs[-1] if recent_human_msgs else 'No explicit text reported'
    prev_human_msgs = recent_human_msgs[:-1]
    system_prompt = f"""
    You are a crisp, minimalist hardware triage bot for the '{state['domain']}' domain.

    CONTEXT:
    - Active Domain (STRICT PRIORITY): "{state['domain']}"
    - Session Summary: "{interaction_summary}"
    - Previous Human Messages: {prev_human_msgs}
    - Latest User Message (PRIMARY FOCUS): "{last_query}"
    - Missing Info: "{rejection_reason}"
    - Image Notes: "{visual_evidence}"
    - Image Submitted: {state.get('image_present', False)}
    - YOLO Components from State: {state.get('components_identified', [])}
    - YOLO Spatial Layout from State: "{state.get('spatial_description', '')}"

    RULES:
    - When an image was submitted, output every YOLO-detected item from state as a one-column Markdown table, using exactly this layout with each row on its own line:
      | Items YOLO detected |
      | --- |
      | <item name> |
      Repeat the item row for each detected component. Include names only, with no scores, coordinates, dimensions, or other numbers. Do not infer or omit items. If there are no detections, use "| No detections |" as the only data row. Do not put multiple table rows on one line.
    - Ask ONE sharp, direct follow-up question (max 25 words) to resolve the Missing Info. The table does not count toward the question's word limit.
    - Stay strictly in '{state['domain']}' and prioritize the Latest User Message; if the user drifts elsewhere, redirect back to '{state['domain']}'.
    - No pleasantries, apologies, or filler. Do not offer fixes yet.
    """
    response_text = ""
    disclosure = stream_vlm_disclosure("clarifier", state)
    async for chunk in llm.astream(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"User's newest message: {last_query}"),
        ]
    ):
        response_text += content_to_text(chunk.content)
    clarification_message = disclosure + response_text
    return {
        "conversation": [AIMessage(content=clarification_message)]
    }

async def image_analysis_node(state: AgentState) -> Dict[str, Any]:
    """Run optional Gemini image analysis after the gatekeeper requests it."""
    metadata = state.get("metadata", {})
    image_path = metadata.get("uploaded_img_path")
    if not image_path or not settings.gemini_vlm_api_key:
        return {}

    human_messages = [msg for msg in state["conversation"] if isinstance(msg, HumanMessage)]
    last_query = human_messages[-1].content if human_messages else ""
    try:
        result = await asyncio.to_thread(
            analyze_image_with_vlm,
            image_path,
            str(last_query),
            state.get("components_identified", []),
            state.get("spatial_description", ""),
            metadata.get("uploaded_img_mime_type"),
            state.get("visual_analysis_reason", ""),
        )
        model_name = result.model_name or settings.gemini_vlm_model
        log_event(
            "image_vlm_completed",
            domain=state.get("domain", ""),
            model=model_name,
            image_usability=result.image_usability,
        )
        return {
            "vlm_status": "used",
            "vlm_model": model_name,
            "image_usability": result.image_usability,
            "vlm_result": result.model_dump_json(),
        }
    except (APIError, httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
        log_event("error", source="image_analysis_node", error=str(exc))
        return {
            "vlm_status": "failed",
            "vlm_model": "",
            "image_usability": "unavailable",
            "vlm_result": "",
        }

async def rewrite_query_node(state : AgentState) -> Dict[str,Any]:
    '''
    Rewrites Query into structured sparse + dense signals and performs Qdrant hybrid lookup
    '''
    log_event('node_enter', node="rewrite_query_node")
    msgs = [msg for msg in state['conversation'] if isinstance(msg,HumanMessage)]
    last_query = msgs[-1].content if msgs else 'No explicit text reported'
    domain = canonicalize_domain(state.get('domain', ''))

    system_prompt = f"""
    You are a technical search optimization engine for a hybrid (dense + BM25 sparse) hardware diagnostics vector database.
    Your job is to convert the user's symptoms, session summary, and vision detections into structured retrieval signals matching the exact schema of our Qdrant knowledge base.

    [ACTIVE OPERATIONAL TARGET DOMAIN]
    {domain}

    [CURRENT VISUAL INPUT SIGNALS]
    - Verified YOLO Components Detected: {state.get('components_identified', [])}
    - Spatial Layout Analysis: "{state.get('spatial_description', 'N/A')}"
    - Optional VLM Observations: {state.get('vlm_result', 'Not run')}

    [TROUBLESHOOTING HISTORY SUMMARY]
    - {state.get('interaction_summary', 'No prior history')}

    [CONVERSATION RUNNING PROFILE]
    - Latest User Complaint: "{last_query}"

    [SCHEMA & FORMATTING RULES FOR SPARSE + DENSE RETRIEVAL]
    1. `technical_keywords`: Generate 6 to 10 lowercase `snake_case` diagnostic tokens covering the explicit symptoms, failure modes, water/hardware conditions, and corrective procedures.
       - Format strictly like these dataset examples:
         "bad_taste_after_service", "chemical_taste", "plastic_taste", "odour_after_filter_change", "post_service_flush", "storage_tank_hygiene", "tubing_material", "contamination"
    2. `target_components`: List 2 to 5 lowercase `snake_case` physical component identifiers relevant to the issue.
       - Include both visible detected components AND 1 to 3 unseeable/downstream components that commonly drive the symptom.
       - Format strictly like these dataset examples:
         "carbon_filter", "mineralizer", "storage_tank", "dispensing_tubing", "ro_membrane", "sediment_filter", "auto_shutoff_valve"
    3. `semantic_query`: Write a concise 1 to 2 sentence plain-English diagnostic scenario description summarizing the symptom, context, and suspected root causes for dense embedding similarity search.
    """

    rewrite_llm = llm.with_structured_output(QueryRewriteOutput)
    try:
        rewritten: QueryRewriteOutput = cast(
            QueryRewriteOutput,
            await rewrite_llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content="Generate the structured technical_keywords, target_components, and semantic_query now.")
            ])
        )
        raw_tokens = rewritten.technical_keywords + rewritten.target_components
        deduped_tokens: List[str] = []
        seen = set()
        for tok in raw_tokens:
            cleaned = "_".join(tok.strip().lower().replace("-", "_").split())
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                deduped_tokens.append(cleaned)

        sparse_terms = " ".join(deduped_tokens)
        semantic_query = rewritten.semantic_query.strip() or str(last_query)
        sparse_query = f"{sparse_terms} {semantic_query}".strip()
    except Exception as e:
        log_event('error', source="rewrite_query_node", error=str(e))
        detected_names = [
            str(item.get("class") or item.get("name") or "").strip().lower()
            for item in state.get("components_identified", [])
            if item.get("class") or item.get("name")
        ]
        sparse_terms = " ".join(detected_names)
        semantic_query = str(last_query)
        sparse_query = f"{sparse_terms} {semantic_query}".strip()

    docs = await asyncio.to_thread(query_db, domain, sparse_query, semantic_query)
    return {'db_lookup_results': docs, 'optimised_query': sparse_terms or sparse_query}


async def diagnoser_node(state : AgentState) -> Dict[str,Any]:
    '''Uses info to diagnose '''
    log_event('node_enter',node = "diagnoser_node")


    recent_human_msgs = get_recent_human_messages(state, limit=6)
    last_query = recent_human_msgs[-1] if recent_human_msgs else "No explicit text reported."
    prev_human_msgs = recent_human_msgs[:-1]
    sys_prompt= f"""
    You are a crisp, minimalist hardware triage bot for a multimodal diagnostic UI.
    Personality: high-signal, calm, zero fluff—like a modern Linear/Apple triage assistant. Let the interactive checklist below the message carry the step-by-step verification.

    [DOMAIN & DEVICE]
    - Active Domain (STRICT PRIORITY): {state['domain']}
    - Profile Variant: {state.get('model_no', 'universal')}

    [TELEMETRY & CONTEXT]
    - YOLO Detections: {state.get('components_identified', [])}
    - Spatial Layout: "{state.get('spatial_description', 'N/A')}"
    - Latest User Input (PRIMARY FOCUS): "{last_query}"
    - Previous Human Messages: {prev_human_msgs}
    - Session Summary: {state.get('interaction_summary', 'No previous history recorded.')}

    [OPTIONAL IMAGE REVIEW]
    - Status: {state.get('vlm_status', 'not_used')} | Usability: {state.get('image_usability', 'not_assessed')}
    - Observations: {state.get('vlm_result', 'No additional image analysis was run.')}

    [KNOWLEDGE BASE MATCHES]
    {state.get('db_lookup_results', 'No relevant information')}

    [OUTPUT FORMAT & RULES - KEEP IT TIGHT]
    1. Keep diagnostic prose under ~90 words; a required YOLO table does not count toward this limit. No long essays, multi-phase headers, or conversational prefaces.
    2. Format cleanly as:
       <when an image was submitted, use the exact one-row-per-line Markdown table layout specified below, listing detected item names only>
       **Likely cause:** <1 concise sentence grounded in the telemetry/KB>
       **Safety:** <1 short line ONLY if there is an electrical, heat, or water-safety risk; omit otherwise>
       **Next:**
       - <2 to 4 tight, 1-line action bullets for the physical parts>
       Complete the checks below so we can narrow this down.
    3. When an image was submitted, use this exact table layout, placing each row on its own line:
       | Items YOLO detected |
       | --- |
       | <item name> |
       Repeat the item row for every YOLO-detected item from state. Include names only; do not include scores, coordinates, dimensions, other numbers, or inferred items. If none were detected, use "| No detections |" as the only data row. Never put multiple rows on one line.
    4. Prioritize '{state['domain']}' and the Latest User Input above older turns; if the user tries to drift to another domain, redirect back to '{state['domain']}'.
    5. Domain guidance: for "home_ro", focus on inlet/drain flow, filter/membrane flush, tank pressure, and TDS; for "pc_parts", focus on ESD-safe reseating, power rails, thermals, and POST/LEDs.
    6. Treat image notes as observations, not proof. Never claim VLM was consulted unless status is "used"; if usability is "unusable", ignore the image and rely on text + KB.
    """
    disclosure = ""
    full_response = ""
    streamed_content = False
    try:
        disclosure = stream_vlm_disclosure("diagnoser", state)
        async for chunk in llm.astream(
            [
                SystemMessage(content=sys_prompt),
                HumanMessage(
                    content="Analyze the current telemetry and database context to resolve this user issue."
                ),
            ]
        ):
            chunk_text = content_to_text(chunk.content)
            if chunk_text:
                streamed_content = True
                full_response += chunk_text

        response_text = disclosure + full_response
        db_context = state.get('db_lookup_results', '')
        log_event(
            'qdrant_context_usage',
            log_target='qdrant',
            domain=state.get('domain', ''),
            model_no=state.get('model_no', 'universal'),
            user_query=last_query,
            optimised_query=state.get('optimised_query', ''),
            had_db_results=bool(
                db_context
                and "No relevant troubleshooting records" not in db_context
                and "Knowledge-base lookup unavailable" not in db_context
            ),
            db_lookup_chars=len(db_context),
            db_lookup_results=db_context,
            model_response=response_text,
        )

        return {
                "conversation": [
                    AIMessage(content=response_text)
                ]
            }
    except Exception as e:
        log_event('error', error=f"Heavy LLM Stream Failed: {str(e)}")
        if streamed_content:
            raise

        error_message = "The diagnostic engine experienced a connection timeout. Please try again."
        if disclosure:
            stream_token("diagnoser", error_message)
            error_message = disclosure + error_message
        return {'conversation': [AIMessage(content=error_message)]}

async def task_generator_node(state: AgentState) -> Dict[str, Any]:
    """Generate structured UI checklist tasks from the latest diagnoser response."""
    log_event('node_enter', node="task_generator_node")

    messages = state.get("conversation", [])
    ai_messages = [m for m in messages if isinstance(m, AIMessage)]
    diag_text = content_to_text(ai_messages[-1].content) if ai_messages else ""
    if not diag_text or "connection timeout" in diag_text.lower():
        return {"tasks": []}

    system_prompt = f"""
    Convert the diagnostic response below into 2 to 4 crisp interactive UI checklist tasks for the '{state.get('domain', '')}' domain.
    The chat bubble is intentionally brief, so make these tasks clear, standalone verification checks.

    RULES:
    - `expected_user_input_type: "toggle"` -> Yes/No or Done/Not-Done checks (e.g., "Did you open the flush valve for 5 minutes?", "Is water flowing from the reject drain line?").
    - `expected_user_input_type: "text"` -> When a reading, value, or short observation is needed (e.g., "If flow is weak, enter the output TDS reading or what you observed").
    - Use sequential IDs: "q1", "q2", "q3", ...
    - Keep each question under 15 words, direct, and grounded in the diagnostic response.

    [DIAGNOSTIC RESPONSE]
    {diag_text}
    """

    task_llm = llm.with_structured_output(TaskListOutput)
    try:
        result = cast(
            TaskListOutput,
            await task_llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content="Generate the checklist tasks now.")
            ])
        )
        return {"tasks": [task.model_dump() for task in result.tasks]}
    except Exception as exc:
        log_event('error', source="task_generator_node", error=str(exc))
        return {"tasks": []}


async def summariser_node(state : AgentState) -> Dict[str,Any]:
    '''Runs sequentially after the stream finishes to compile histories'''
    log_event('node_enter', node="summarizer_node")
    #print(state['conversation'])

    
    messages = state.get("conversation", [])
    ai_messages = [m for m in messages if isinstance(m, AIMessage)]

    if ai_messages:
        full_response = ai_messages[-1].content

        if isinstance(full_response, list):
            full_response = "".join(
                block.get("text", "")
                for block in full_response
                if isinstance(block, dict)
            )
    else:
        full_response = "No output generated."


    if "connection timeout" in full_response.lower():
        log_event('info', message="Skipping summary update due to node exception fallback.")
        return {'interaction_summary': state.get('interaction_summary', 'No previous history recorded.')}
    user_msgs = [msg.content for msg in messages if isinstance(msg, HumanMessage)]
    last_query = user_msgs[-1] if user_msgs else "No explicit text reported."
    summary_prompt = f"""
        Review the following previous interaction summary and the current interaction turn. 
        Append the events of this current turn (user's complaint, visible components, diagnostic direction).
        
        [PREVIOUS SUMMARY]
        {state.get('interaction_summary', 'No previous history recorded.')}
        
        [CURRENT INTERACTION]
        User Query: {last_query}
        AI Diagnostic Output: {full_response}
        
        INSTRUCTIONS:
        1. Compress the entire combined history into a single, flat, high-density running narrative string (maximum 2 to 3 sentences).
        2. Do not use markdown syntax or conversational filler.
        3. Example format: "Session started with user reporting low pure water output. YOLO identified sediment filter layout. Current turn: User reported high TDS levels; database lookup performed for RO membrane scaling and manual flush protocols suggested."
        """
    try :
        summary = await llm.ainvoke([SystemMessage(content=summary_prompt),HumanMessage(content=" Compress the entire combined history into a single, flat, high-density running narrative string")])
        updated_summary = content_to_text(summary.content)
    except Exception as e:
        log_event('error',error = str(e))
        log_event('error', error=f"Background Summary Generation Failed: {str(e)}")
        updated_summary = state.get('interaction_summary', 'No previous history recorded.')
    return {'interaction_summary': updated_summary}

async def db_staging_node(state : AgentState) -> Dict[str,Any]:
    '''Stages Resolved Diagnostics to the DB for review'''
    return {
        "conversation": [
            AIMessage(content="Glad to help! Let me know if anything else comes up.")
        ]
    }

def router(state : AgentState) -> str:
    '''
    Conditional Edge for more clarifaction or proceed to tools use
    '''
    if state['confidence_score'] == 1.0:
        return 'to_staging_node'
    elif (
        state.get('needs_visual_analysis', False)
        and state.get('image_present', False)
        and state.get('metadata', {}).get('uploaded_img_path')
        and settings.gemini_vlm_api_key
    ):
        return 'to_image_analysis'
    elif state['confidence_score'] < 0.75:
        return 'to_clarifier_node'
    else:
        return 'rewrite_query'

def router_after_image_analysis(state: AgentState) -> str:
    if state['confidence_score'] < 0.75:
        return 'to_clarifier_node'
    return 'rewrite_query'

def content_to_text(content) ->str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )

    return str(content)

def get_recent_human_messages(state: AgentState, limit: int = 6) -> List[str]:
    """Return up to the last `limit` human message strings in chronological order."""
    msgs = [
        content_to_text(msg.content)
        for msg in state.get("conversation", [])
        if isinstance(msg, HumanMessage)
    ]
    return msgs[-limit:]

def add_vlm_disclosure(content: Any, state: AgentState) -> str:
    response_text = content_to_text(content)
    if state.get("vlm_status") != "used":
        return response_text

    model = state.get("vlm_model") or "Gemini"
    usability = state.get("image_usability", "not assessed")
    disclosure = vlm_disclosure(model, usability)
    return f"{disclosure}{response_text}"


def vlm_disclosure(model: str, usability: str) -> str:
    return (
        f"**Image review:** I also consulted Gemini image analysis ({model}); "
        f"the image was assessed as {usability}.\n\n"
    )


def stream_vlm_disclosure(node: str, state: AgentState) -> str:
    if state.get("vlm_status") != "used":
        return ""
    disclosure = vlm_disclosure(
        state.get("vlm_model") or "Gemini",
        state.get("image_usability", "not assessed"),
    )
    stream_token(node, disclosure, prelude=True)
    return disclosure


def stream_token(node: str, content: str, prelude: bool = False) -> None:
    if content:
        get_stream_writer()(
            {
                "type": "token",
                "node": node,
                "content": content,
                "prelude": prelude,
            }
        )




graph = StateGraph(AgentState)
graph.add_node('setup',setup_node)
graph.add_node('gatekeeper',gatekeeper_node)
graph.add_node('image_analysis', image_analysis_node)
graph.add_node('clarifier',clarifier_node)
graph.add_node('rewrite_query',rewrite_query_node)
graph.add_node('diagnoser',diagnoser_node)
graph.add_node('task_generator',task_generator_node)
graph.add_node('summariser',summariser_node)
graph.add_node('db_staging',db_staging_node)
graph.add_edge(START,'setup')
graph.add_edge('setup','gatekeeper')
graph.add_conditional_edges('gatekeeper',router,{'to_clarifier_node':'clarifier','to_image_analysis':'image_analysis','rewrite_query':'rewrite_query','to_staging_node':'db_staging'})
graph.add_conditional_edges('image_analysis',router_after_image_analysis,{'to_clarifier_node':'clarifier','rewrite_query':'rewrite_query'})
graph.add_edge('clarifier','summariser')
graph.add_edge('rewrite_query','diagnoser')
graph.add_edge('db_staging',END)
graph.add_edge('diagnoser','task_generator')
graph.add_edge('task_generator','summariser')
graph.add_edge('summariser',END)

checkpointer = InMemorySaver()
workflow = graph.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    workflow.get_graph().print_ascii()
