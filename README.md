# 🔧 AI Diagnostic Orchestrator

A sophisticated **LangGraph-based multi-agent diagnostic system** that combines computer vision, LLM reasoning, and vector database knowledge retrieval to provide intelligent hardware troubleshooting for RO filtration systems and other physical hardware domains.

---

## 📋 Table of Contents

1. [System Overview](#system-overview)
2. [Architecture & Agent Graph Flow](#architecture--agent-graph-flow)
3. [State Management](#state-management)
4. [Core Components](#core-components)
5. [Node Descriptions](#node-descriptions)
6. [Conditional Routing Logic](#conditional-routing-logic)
7. [Design Rationale & Philosophy](#design-rationale--philosophy)
8. [Setup & Installation](#setup--installation)
9. [API Usage](#api-usage)
10. [Future Enhancements](#future-enhancements)

---

## 🎯 System Overview

**AI Diagnostic Orchestrator** is an end-to-end diagnostic platform that:

- **Accepts multimodal input**: Text queries + uploaded images of physical hardware
- **Performs computer vision analysis**: Uses YOLO object detection to identify components
- **Validates relevance**: Routes ambiguous queries for clarification via confidence scoring
- **Retrieves domain knowledge**: Queries a vector database with optimized search terms
- **Generates structured diagnostics**: Produces step-by-step troubleshooting instructions
- **Maintains session memory**: Tracks conversation history and interaction summaries for continuity

**Primary Use Case**: RO (Reverse Osmosis) water filtration system diagnostics, with extensible support for other hardware domains.

---

## 🏗️ Architecture & Agent Graph Flow

### Workflow Graph Diagram

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                        AI DIAGNOSTIC ORCHESTRATOR                            │
│                          LangGraph Workflow                                  │
└──────────────────────────────────────────────────────────────────────────────┘

                                   [ START ]
                                      │
                                      ▼
                            ┌──────────────────┐
                            │   setup_node     │
                            │ (YOLO CV + Image)│
                            └────────┬─────────┘
                                     │
                                     ▼
                        ┌─────────────────────────┐
                        │  gatekeeper_node        │
                        │ (Confidence Scoring)    │
                        └────────┬────────────────┘
                                 │
                    ┌────────────┼────────────────┐
                    │     CONDITIONAL ROUTING    │
                    │                            │
           ┌────────▼────────┐          ┌───────▼──────────┐
           │ Score < 0.75    │          │ Score >= 0.75    │
           │  & ≠ 1.0        │          │ & < 1.0          │
           └────────┬────────┘          └───────┬──────────┘
                    │                          │
                    ▼                          ▼
        ┌──────────────────────┐   ┌──────────────────────┐
        │  clarifier_node      │   │ rewrite_query_node   │
        │ (Ask for clarity)    │   │ (Optimize DB search) │
        └─────────┬────────────┘   └─────────┬────────────┘
                  │                          │
                  │                          ▼
                  │                ┌──────────────────────┐
                  │                │  diagnoser_node      │
                  │                │ (Generate solutions) │
                  │                └─────────┬────────────┘
                  │                          │
                  │                          ▼
                  │                ┌──────────────────────┐
                  │                │ summariser_node      │
                  │                │ (Update memory log)  │
                  │                └─────────┬────────────┘
                  │                          │
        ┌─────────▼──────────┐              │
        │     [ END ]        │◄─────────────┘
        └────────────────────┘

    ┌────────────────────────────────────────────────────────────┐
    │  Alternative Path: Score == 1.0 (Issue Resolved)          │
    │  gatekeeper → db_staging_node → [ END ]                   │
    └────────────────────────────────────────────────────────────┘
```

### Flow Execution Sequence

| Step | Node | Purpose | Outputs |
|------|------|---------|---------|
| 1 | **setup_node** | Extract visual telemetry from uploaded image using YOLO | `components_identified`, `spatial_description` |
| 2 | **gatekeeper_node** | Score input relevance, extract hardware model, detect resolution | `confidence_score`, `gatekeeper_reason`, `model_no` |
| 3 | **Router Decision** | Route based on confidence score | 3 paths: clarify, proceed, or stage |
| 4a | **clarifier_node** *(if score < 0.75)* | Ask focused follow-up questions | Append clarification to conversation |
| 4b | **rewrite_query_node** *(if 0.75 ≤ score < 1.0)* | Optimize query for vector DB lookup | `optimised_query`, `db_lookup_results` |
| 5 | **diagnoser_node** | Synthesize all signals into structured troubleshooting steps | Append diagnostic response to conversation |
| 6 | **summariser_node** | Compress session state into high-density narrative | Update `interaction_summary` |
| 4c | **db_staging_node** *(if score == 1.0)* | Stage resolved diagnostics for archival | Empty node (stub for future DB persistence) |

---

## 🧠 State Management

### AgentState TypedDict

```python
class AgentState(TypedDict):
    domain: str                           # Operational domain (e.g., "home_ro_triage")
    components_identified: List[Dict]     # YOLO detection results with confidence
    spatial_description: str              # Spatial layout sequence of detected parts
    conversation: Annotated[List, ...]    # Threaded message history (HumanMessage, AIMessage)
    db_lookup_results: str                # Vector DB retrieval results (markdown chunks)
    confidence_score: float               # Triage validation score [0.0, 1.0]
    metadata: Dict[str, Any]              # Session metadata (e.g., uploaded_img_path)
    interaction_summary: str              # High-density running history (updated each turn)
    gatekeeper_reason: str                # Rationale for confidence score assignment
    resolved: bool                        # Flag for issue resolution (deprecated)
    model_no: str                         # Extracted hardware model (e.g., "lenovo_loq_15")
    optimised_query: str                  # Rewritten DB search tokens
```

### State Lifecycle

| Phase | State Keys Modified | Rationale |
|-------|-------------------|-----------|
| **Initialization** | `domain`, `conversation`, `metadata` | User input + session setup |
| **Setup** | `components_identified`, `spatial_description` | CV processing output |
| **Gatekeeper** | `confidence_score`, `gatekeeper_reason`, `model_no` | Triage scoring |
| **Clarification** | `conversation` | Append clarifier response |
| **Query Rewriting** | `optimised_query`, `db_lookup_results` | DB context enrichment |
| **Diagnosis** | `conversation` | Append diagnostic output |
| **Summarization** | `interaction_summary` | Compress entire session |

### Why This State Design?

1. **Annotated Message Lists**: Uses LangGraph's `add_messages` reducer to automatically merge conversation updates without overwriting history
2. **Separate Summaries**: `interaction_summary` acts as a rolling memory to prevent token drift in long conversations
3. **Granular Metadata**: `metadata` isolates session-specific data (image paths, UUIDs) from core diagnostic state
4. **Hardware Extraction**: `model_no` enables domain-aware routing and personalized troubleshooting
5. **Vector DB Context**: `db_lookup_results` bridges LLM reasoning with knowledge retrieval

---

## 🔧 Core Components

### 1. **setup_node()**
**Purpose**: Initialize session with computer vision preprocessing

```python
async def setup_node(state: AgentState) -> Dict[str, Any]:
    img_path = state['metadata']['uploaded_img_path']
    if img_path:
        detected = yolo_search(state['domain'], img_path)      # YOLO detection
        spatial_data = spatial_description(detected)            # Layout analysis
        return {'components_identified': detected, 'spatial_description': spatial_data}
    return {'components_identified': [], 'spatial_description': ''}
```

**Why Separate?**
- Isolates computer vision logic from LLM reasoning
- Allows image preprocessing to fail gracefully
- Spatial description provides context for domain-specific reasoning

---

### 2. **gatekeeper_node()**
**Purpose**: Validate input relevance, score confidence, extract hardware identifiers

```python
async def gatekeeper_node(state: AgentState) -> Dict[str, Any]:
    # Structured output with Pydantic
    gatekeeper_llm = llm.with_structured_output(GatekeeperOutput)
    
    # Score based on:
    # 1.0  → Issue explicitly resolved
    # 0.75 → Active troubleshooting in domain
    # <0.75 → Ambiguous, out-of-bounds, or blurry image
```

**Scoring Rules**:
| Score | Interpretation | Action |
|-------|----------------|--------|
| **1.0** | User confirmed fix ("it works now") | → db_staging_node |
| **0.75–0.99** | Active troubleshooting aligned with domain | → rewrite_query_node |
| **< 0.75** | Unclear intent, domain mismatch, or poor image quality | → clarifier_node |

**Why Confidence Scoring?**
- Prevents wasted LLM compute on out-of-scope queries
- Gracefully handles ambiguous user input
- Enables decision tree routing without if-else chains

---

### 3. **clarifier_node()**
**Purpose**: Ask focused follow-up questions when input is ambiguous

```python
async def clarifier_node(state: AgentState) -> Dict[str, Any]:
    # Uses gatekeeper's rejection reason to formulate targeted question
    system_prompt = f"""
    You are an expert triage assistant...
    Information Gap: "{rejection_reason}"
    Do not repeat questions from {interaction_summary}
    """
    response = await llm.ainvoke([SystemMessage(...), HumanMessage(...)])
    return {"conversation": [AIMessage(content=response.content)]}
```

**Why Separate from Diagnoser?**
- Prevents premature diagnosis on incomplete information
- Maintains conversational quality (no jumbled mixed outputs)
- Reduces LLM token waste on unqualified queries

---

### 4. **rewrite_query_node()**
**Purpose**: Optimize user input into dense vector database search terms

```python
async def rewrite_query_node(state: AgentState) -> Dict[str, Any]:
    system_prompt = f"""
    Combine:
    1. Visible YOLO components: {state['components_identified']}
    2. User symptoms: "{last_query}"
    3. Hidden systemic issues (deduce 2-3 underlying causes)
    
    Output: Raw search tokens (NO SENTENCES) separated by spaces
    Example: "desktop_pc ram_slot motherboard blank_screen post_failure"
    """
    db_query = await llm.ainvoke([...])
    docs = query_db(state['domain'], db_query)  # Vector DB lookup
    return {'db_lookup_results': docs, 'optimised_query': db_query}
```

**Why Rewrite?**
- User language is conversational ("my water filter is slow"); DB expects technical terms
- LLM adds 2-3 *hidden* component failures that typically cause the symptom
  - *Example*: User says "filter slow" → Rewriter adds "pressure_regulator_failure", "bypass_valve_stuck"
- Significantly improves vector DB retrieval quality

---

### 5. **diagnoser_node()**
**Purpose**: Synthesize all signals (vision, text, DB context) into structured diagnostics

```python
async def diagnoser_node(state: AgentState) -> Dict[str, Any]:
    system_prompt = f"""
    Ingest:
    - Real-time telemetry: {state['components_identified']} + spatial layout
    - Historical context: {state['interaction_summary']}
    - Vector DB chunks: {state['db_lookup_results']}
    
    Output Markdown with:
    - Scannable bullet points
    - Short bold headings
    - Distinct numbered steps
    - Direct, objective tone (NO conversational prefaces)
    """
    response = await llm.ainvoke([...])
    return {"conversation": [AIMessage(content=response.content)]}
```

**Why Heavy LLM Reasoning Here?**
- **Vision grounding**: References specific YOLO-detected components
- **Memory alignment**: Ensures advice doesn't contradict prior attempts
- **DB enrichment**: Grounds advice in domain knowledge
- **Formatting discipline**: Markdown output ready for UI rendering

---

### 6. **summariser_node()**
**Purpose**: Compress entire session into a high-density running narrative

```python
async def summariser_node(state: AgentState) -> Dict[str, Any]:
    summary_prompt = f"""
    Previous: {state['interaction_summary']}
    New: User said "{last_query}", AI responded with "{full_response}"
    
    Output: 2-3 sentence flat narrative (NO markdown, NO filler)
    Example: "Session began with low RO output complaint. 
             YOLO identified sediment/carbon filters. 
             Turn 2: TDS spike detected; DB lookup suggested membrane fouling."
    """
    updated_summary = await llm.ainvoke([...])
    return {'interaction_summary': updated_summary}
```

**Why Compression?**
- Prevents token drift in long multi-turn conversations
- Maintains full context in O(1) space
- Allows faster re-contextualization on agent resumption

---

### 7. **db_staging_node()**
**Purpose**: Archive resolved diagnostics to database (stub for future persistence)

```python
async def db_staging_node(state: AgentState) -> Dict[str, Any]:
    # Placeholder for future DB archival
    # When implemented: Store diagnostic outputs, YOLO telemetry, model numbers
    return {}
```

---

## 🚦 Conditional Routing Logic

### Router Function

```python
def router(state: AgentState) -> str:
    if state['confidence_score'] < 0.75:
        return 'to_clarifier_node'
    elif state['confidence_score'] == 1.0:
        return 'to_staging_node'
    else:
        return 'rewrite_query'
```

### Decision Tree

```
                    gatekeeper_node outputs confidence_score
                              │
                    ┌─────────┼─────────┐
                    │         │         │
              < 0.75        0.75-0.99   == 1.0
                    │         │         │
                    ▼         ▼         ▼
              clarifier   rewrite_    db_staging
              (ambiguous)  query      (resolved)
                    │      (proceed)   │
                    │         │        │
                    └─────┬───┴─┬──────┘
                          │    │
                    (both route to END separately)
```

### Why This Design?

1. **Three-Way Split**: Avoids merging clarification requests with diagnoses
2. **Resolution Detection**: Explicit 1.0 score enables workflow termination without unnecessary DB ops
3. **Graceful Degradation**: If confidence < 0.75, ask for clarity rather than guessing

---

## 🤔 Design Rationale & Philosophy

### 1. **Separation of Concerns**
Each node has a single responsibility:
- **setup**: CV only
- **gatekeeper**: Scoring + validation only
- **clarifier**: Clarification only
- **rewrite_query**: Search optimization only
- **diagnoser**: Reasoning + synthesis only
- **summariser**: Compression only

**Benefit**: Easy to unit test, debug, and replace components.

---

### 2. **Multimodal Fusion**
The system intentionally combines three signal sources:
1. **Computer Vision** (YOLO detections)
2. **Text Reasoning** (LLM with structured output)
3. **Knowledge Retrieval** (Vector DB context)

**Why?**
- Vision validates physical components (no hallucinated parts)
- Text captures user intent and symptom language
- DB provides empirical troubleshooting procedures

**Example Flow**:
```
User Input:    "Filter looks clogged and pressure dropped"
YOLO Output:   Detected sediment_filter + carbon_filter
Gatekeeper:    Score 0.89 (clearly RO-aligned)
Rewrite:       "sediment_filter clogged high_diff_pressure_drop bypass_valve_failure"
DB Result:     "Symptoms: pressure drop → Root Cause: sediment buildup → Fix: depressurize & replace"
Diagnosis:     Step 1: Turn off pump. Step 2: Open ball valve. Step 3: Replace cartridge.
```

---

### 3. **Structured Outputs (Pydantic)**
Both `GatekeeperOutput` and potential future outputs use Pydantic `BaseModel`:

```python
class GatekeeperOutput(BaseModel):
    confidence_score: float      # 0.0–1.0, validated
    reasoning: str               # Why this score?
    model_no: str                # Hardware identifier
```

**Why?**
- LLM output validation at parse time (no downstream errors)
- Type-safe routing decisions
- Easy serialization for logging/auditing

---

### 4. **Session Memory Pattern**
`interaction_summary` is updated after *every* turn:
- **Before**: Full conversation history grows unbounded → token costs explode
- **After**: Compact summary + current turn → O(1) token overhead per turn

**Mathematical Benefit**:
```
Token Cost without Summarization = (Turn_Tokens + Entire_History) × NumTurns
Token Cost with Summarization    = (Turn_Tokens + Summary) × NumTurns
                                 ≈ O(N) vs O(N²) growth
```

---

### 5. **Asyncio Throughout**
All nodes are `async def` for:
- **Concurrency**: Multiple user sessions in parallel
- **Non-blocking**: FastAPI can handle streaming responses
- **Future-ready**: Compatible with astream_events and real-time token streaming

---

### 6. **Hardware Model Extraction**
The gatekeeper extracts `model_no` (e.g., `"lenovo_loq_15"`) because:
- **Personalization**: Different hardware lines have different failure modes
- **Context enrichment**: Diagnoser can reference model-specific procedures
- **Analytics**: Track which device types have recurring issues
- **Graceful fallback**: Defaults to `"universal"` if no model detected

---

### 7. **Confidence Scoring vs Binary Routing**
Rather than simple pass/fail:

| Approach | Pros | Cons |
|----------|------|------|
| **Binary** | Simple | Fails on edge cases |
| **Confidence Score** | Handles ambiguity, enables debugging, extensible | Requires threshold tuning |

This system uses **confidence scoring** because RO diagnostics are inherently uncertain:
- Image might be blurry
- User description might be incomplete
- Multiple root causes might apply

---

## 📦 Setup & Installation

### Prerequisites
- Python 3.10+
- Virtual environment (recommended)

### Installation Steps

```bash
# Clone repository
git clone https://github.com/valerian060/AI-Diagnostic-Orchestrator.git
cd AI-Diagnostic-Orchestrator

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up Google Gemini API key
export LANGCHAIN_API_KEY="your-api-key-here"  # Or set in agent.py line 56
```

### Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| **langgraph** | 1.2.1 | Workflow orchestration |
| **langchain-core** | 1.4.0 | LLM abstractions |
| **langchain-google-genai** | 4.2.3 | Gemini API integration |
| **fastapi** | 0.136.3 | HTTP API server |
| **pydantic** | 2.13.4 | Data validation |

### Configuration

**In `agent.py` (line 56)**:
```python
API_KEY = 'your-google-generative-ai-api-key'
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.0, api_key=API_KEY)
```

---

## 🌐 API Usage

### Endpoint

```
POST /api/query
```

### Request Format (Form Data)

| Field | Type | Description |
|-------|------|-------------|
| **query** | `str` | User's natural language diagnostic question |
| **domain** | `str` | Operational domain (e.g., `"home_ro_triage"`) |
| **uuid** | `str` | Unique session identifier (for thread continuity) |
| **image** | `File` (optional) | Uploaded image of hardware |

### Example Request

```bash
curl -X POST http://localhost:8000/api/query \
  -F "query=My RO filter is running slow and pressure is low" \
  -F "domain=home_ro_triage" \
  -F "uuid=session-12345" \
  -F "image=@filter_photo.jpg"
```

### Response Format (Server-Sent Events)

```
data: {"type": "token", "node": "diagnoser", "content": "**Step"}

data: {"type": "token", "node": "diagnoser", "content": " 1:**"}

data: {"type": "token", "node": "diagnoser", "content": " Turn off pump"}

...

data: {"type": "done"}
```

### Example Response Rendering

```
**Step 1: Turn off pump**
- Isolate main power switch
- Wait 30 seconds for pressure release

**Step 2: Depressurize filter housing**
- Open ball valve counterclockwise
- Listen for pressure relief hiss

**Step 3: Replace sediment cartridge**
- Unscrew filter canister (left-hand threaded)
- Insert new 5-micron blue cartridge
```

### Session Continuity

The `uuid` parameter enables multi-turn conversations:
1. Send query with `uuid=abc-123`
2. System creates thread with checkpoint
3. Send follow-up query with same `uuid`
4. Workflow resumes with full conversation history via `interaction_summary`

---

## 🔮 Future Enhancements

### 1. **Persistent Vector Database**
- Replace mock `query_db()` with Qdrant/Weaviate/Pinecone
- Populate with RO troubleshooting procedures
- Support multi-domain knowledge (HVAC, electrical, plumbing)

### 2. **Real YOLO Model Integration**
- Replace mock detections with actual YOLOv8/v9 inference
- Fine-tune on RO component images
- Add bounding box confidence thresholds

### 3. **Database Staging Implementation**
- Implement `db_staging_node()` to archive:
  - Session transcripts
  - YOLO telemetry
  - Hardware model numbers
  - Diagnostic outcomes
- Enable analytics on failure patterns

### 4. **Streaming Responses**
- Uncomment lines 248–249 in `agent.py` to enable token-by-token streaming
- Update frontend to render token stream in real-time
- Improve perceived latency

### 5. **Multi-Domain Support**
- Add HVAC diagnostics domain
- Add electrical/lighting domain
- Abstract domain-specific prompts into config files

### 6. **Hardware Model Library**
- Build reference database of:
  - Brand + model → known failure modes
  - Brand + model → specific maintenance schedules
  - Brand + model → parts compatibility matrix

### 7. **Confidence Threshold Tuning**
- A/B test threshold values (currently 0.75)
- Track clarification success rates
- Optimize for minimal user friction

### 8. **Observability**
- Integrate with LangSmith for tracing
- Collect per-node latencies
- Monitor LLM token usage and costs

---

## 📝 Logging

Structured JSON logging to `logs/app.log` (rotating, 5MB max):

```json
{"event": "node_enter", "node": "setup_node"}
{"event": "node_enter", "node": "gatekeeper_node"}
{"event": "error", "error": "YOLO detection timeout"}
```

---

## 🤝 Contributing

Contributions welcome! Focus areas:
1. Vector DB integration
2. YOLO model fine-tuning
3. Additional diagnostic domains
4. Frontend streaming UI

---

## 📄 License

MIT

---

## 🙋 Questions?

- Review `agent.py` for node implementation details
- Check `tools.py` for CV/DB interface stubs
- See `app.py` for FastAPI routing

---

**Created**: June 2026  
**Repository**: [valerian060/AI-Diagnostic-Orchestrator](https://github.com/valerian060/AI-Diagnostic-Orchestrator)
