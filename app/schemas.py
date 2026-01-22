from typing import Optional, List
from pydantic import BaseModel

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    top_k: Optional[int] = 4

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: List[str]
    followup_question: Optional[str] = None

class IngestResponse(BaseModel):
    documents: int
    chunks: int
