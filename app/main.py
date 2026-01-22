from __future__ import annotations

import uuid
from typing import Any
import json

from fastapi import FastAPI, HTTPException
from openai import OpenAI

from app.config import OPENAI_API_KEY, MODEL_NAME
from app.schemas import ChatRequest, ChatResponse, IngestResponse
from app.rag import build_index, search

app = FastAPI(title="Medical Policy RAG Chatbot")

_sessions: dict[str, dict[str, Any]] = {}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest() -> IngestResponse:
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set")
    client = OpenAI(api_key=OPENAI_API_KEY)
    chunks = build_index(client)
    return IngestResponse(documents=len({c.source for c in chunks}), chunks=len(chunks))


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set")
    client = OpenAI(api_key=OPENAI_API_KEY)

    session_id = payload.session_id or str(uuid.uuid4())
    state = _sessions.get(session_id)
    message = payload.message.strip()

    if state and state.get("pending_followup"):
        if message.lower() in {"yes", "y", "ok", "sure", "please"}:
            _sessions.pop(session_id, None)
            return ChatResponse(
                session_id=session_id,
                answer=state["next_answer"],
                citations=state["citations"],
            )
        if message.lower() in {"no", "n", "stop", "later"}:
            _sessions.pop(session_id, None)
            return ChatResponse(
                session_id=session_id,
                answer="Okay. Let me know if you want more details later.",
                citations=state["citations"],
            )

    results = search(client, message, top_k=payload.top_k or 4)
    if not results:
        return ChatResponse(
            session_id=session_id,
            answer="I could not find that in the available policy documents.",
            citations=[],
        )

    context_blocks = []
    for idx, result in enumerate(results, start=1):
        context_blocks.append(f"[{idx}] Source: {result.source}\n{result.text}")
    context = "\n\n".join(context_blocks)

    system_prompt = (
        "You are a medical policy assistant. Use only the provided context. "
        "If the context does not contain the answer, respond with the exact string "
        "'INSUFFICIENT_CONTEXT'. Return a JSON object with keys: answer, "
        "should_followup, followup_question, next_answer. Keep answers concise."
    )

    user_prompt = (
        f"Question: {message}\n\nContext:\n{context}\n\n"
        "If the answer can be delivered in 2 parts, set should_followup to true, "
        "provide the first part in answer and the continuation in next_answer, "
        "and add a polite followup_question asking to continue. Otherwise set "
        "should_followup to false."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    data = response.choices[0].message.content or "{}"
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError:
        parsed = {"answer": "INSUFFICIENT_CONTEXT"}
    answer = parsed.get("answer", "")
    if answer == "INSUFFICIENT_CONTEXT" or not answer:
        return ChatResponse(
            session_id=session_id,
            answer="I could not find that in the available policy documents.",
            citations=[],
        )

    citations = sorted({r.source for r in results})
    followup_question = None
    if parsed.get("should_followup") and parsed.get("next_answer"):
        followup_question = parsed.get("followup_question") or "Would you like the next part?"
        _sessions[session_id] = {
            "pending_followup": True,
            "next_answer": parsed["next_answer"],
            "citations": citations,
        }

    return ChatResponse(
        session_id=session_id,
        answer=answer,
        citations=citations,
        followup_question=followup_question,
    )
