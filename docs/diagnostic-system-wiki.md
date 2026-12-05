# Diagnostic System Wiki

## Core idea

Build a guided diagnostic system that is predictable in how it gathers evidence,
chooses the next step, and uses reference material. Let models interpret
ambiguous language and produce useful explanations, but keep their work inside a
small, domain-scoped workflow.

The goal is not to claim that an LLM produces a perfectly deterministic
diagnosis. The graph, thresholds, domain boundaries, retrieval rules, and
structured outputs make the process controlled and repeatable; the model's
interpretation and final wording remain probabilistic.

## How a diagnostic turn works

```text
User query + optional image
            |
            v
Setup: normalize domain; detect image components; describe layout
            |
            v
Gatekeeper: check domain fit, information sufficiency, and resolution
      /             |                    \
 low confidence   active issue          confirmed resolved
      |             |                    |
 Clarify      Optional image review    Stage resolution*
                    | (if requested, image + key available)
                    v
             Rewrite search query
                    |
                    v
          Domain-filtered hybrid search
                    |
                    v
             Explain next steps
                    |
                    v
       Compress session summary
```

`*` The resolution-staging node is currently a no-op. It is a workflow
placeholder, not a persisted review record.

The API accepts a query, domain, conversation ID, and optional image. The
backend streams clarification or diagnostic text to the frontend over
server-sent events.

## Evidence before explanation

The assistant should reason from four bounded inputs:

1. **User observations** — symptoms, recent changes, and what has already been
   tried.
2. **Domain and conversation state** — a canonical domain and a short rolling
   summary, so the system can stay on-topic without replaying the full history
   into every prompt.
3. **Visual evidence** — component labels and approximate positions when an
   image is available, with optional VLM observations when specifically
   requested by the gatekeeper.
4. **Retrieved references** — relevant, domain-filtered troubleshooting
   guidance from the knowledge base.

The language model turns these signals into clear next steps; it should not
invent visual facts or treat a weak match as proof.

## Vision: identify parts, not their condition

The current CNN/Roboflow vision path is a lightweight component detector. Its
job is to report *what parts appear to be present* and their bounding-box
coordinates. The backend orders detections top-to-bottom and left-to-right to
produce a compact spatial description for the language model.

This detector does **not** determine whether a part is worn, damaged, leaking,
or otherwise faulty. A component label or position is context for diagnosis,
not a condition assessment. If detection returns nothing, the system should
still consider the user's text rather than treating the image result alone as
proof that the request is invalid.

## Retrieval grounds the troubleshooting

For an in-domain issue, the query-rewrite step produces structured technical
keywords, likely target components, and a concise semantic query. Qdrant then
combines:

- Dense semantic retrieval using Gemini embeddings.
- Sparse BM25 retrieval for exact technical terms.
- Reciprocal Rank Fusion to combine the result lists.
- A strict domain filter and a small result limit.

The diagnoser receives those references along with the current symptoms,
detected components, spatial layout, optional VLM observations, and short
session summary. This keeps responses tied to the selected system and available
guidance instead of relying only on model recall.

## Reliability and cost principles

- **Use explicit routing.** The LLM gatekeeper assigns a confidence score; fixed
  thresholds then choose whether to ask a focused clarifying question, proceed
  to retrieval, or take the resolution path.
- **Ask before guessing.** Low-confidence or incomplete input should lead to a
  targeted question instead of unsupported repair instructions.
- **Keep domains isolated.** Canonical domain identifiers scope both model
  selection and knowledge-base retrieval.
- **Use compact state.** A short rolling summary limits repeated conversation
  context and helps control prompt size.
- **Retrieve a few useful references.** Hybrid search improves exact-term and
  semantic matches without passing a large knowledge dump to the model.
- **Use a small detector for simple visual work.** Component labels and
  coordinates are cheaper context than asking a general-purpose model to
  repeatedly interpret an entire image.
- **Keep the workflow inspectable.** Graph nodes, structured outputs, and
  event logs make it easier to understand which evidence and branch produced a
  response.

These are architectural cost controls, not a guarantee of zero hallucinations,
fixed model behavior, or a particular operating cost.

## Optional VLM image review

A Gemini vision-language model (VLM) complements the Roboflow detector for
image-specific questions that labels and spatial layout cannot answer:

1. Run the existing detector to identify likely parts and positions.
2. The gatekeeper may request a VLM review when the image is relevant and the
   user asks about visual details not represented by detections.
3. The graph invokes the review only when an image path and the separate
   `GEMINI_VLM_API_KEY` are available. An empty key disables this branch; it
   does not fall back to `GEMINI_API_KEY`. The resolved route
   (`confidence_score == 1.0`) takes priority and ends without a VLM call.
4. The VLM returns structured image usability, visible observations, and
   uncertainties. These are passed to clarification or diagnosis, and a
   response discloses the consultation only after a successful call.
5. API/validation failures are logged and the baseline graph continues without
   claiming the VLM was used.

The VLM is instructed to report visible evidence, not diagnose faults. Its
output is still model-generated and should be treated as fallible. The
gatekeeper does not inspect image pixels; the VLM produces the usability
assessment only when invoked.
Review Gemini API data-handling terms and obtain appropriate consent before
sending sensitive images to the external service.

Reusing a capable pretrained VLM may reduce the need to collect and label a
large condition-specific dataset or train a separate visual reasoner. This is a
cost hypothesis to validate, not a guaranteed saving: VLM inference has its own
cost and latency, and specialized components or failure modes may still need
domain data. Keep the CNN/VLM handoff selective and measure it against actual
quality, latency, token usage, and inference cost.

## Current scope and known limitations

- The backend currently has Roboflow vision configuration for `home_ro` and
  `pc_parts`; the initial Qdrant knowledge collection is `home_ro_knowledge`.
  A domain needs both suitable vision configuration and indexed reference
  material to provide full domain-specific behavior.
- Conversation checkpoints use `InMemorySaver`, so session state is not
  durable across backend restarts.
- The resolved-diagnostic staging node does not yet save anything.
- Optional image review is implemented but has not yet been validated against
  real images, latency, or diagnostic-quality baselines.

## Implementation map

- `app.py` — FastAPI health/query endpoints, temporary image handling, and SSE.
- `agent.py` — LangGraph state, gatekeeper, clarification, query rewriting,
  optional image-review routing, diagnosis, and conversation summarization.
- `vlm_service.py` — Separate-key Gemini image calls and structured visual
  observations.
- `vision_service.py` — Roboflow model selection and component detections.
- `tools.py` — Domain normalization and the agent-facing vision/retrieval tools.
- `qdrant_service.py` — Dense/sparse embeddings and hybrid retrieval.
