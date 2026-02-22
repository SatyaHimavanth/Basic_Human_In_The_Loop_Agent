from __future__ import annotations

import os
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field

from agent.agent import get_agent_service
from api.routers_auth import router as auth_router
from api.routers_history import router as history_router
from db.database import engine, get_db
from db import models
from core import auth

# Create database tables
models.Base.metadata.create_all(bind=engine)

class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    history_id: int | None = None

class ReviewRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    decision: str = Field(min_length=1)
    edited_args: dict | None = None
    reject_message: str | None = None

app = FastAPI(title="File Management Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(history_router)

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

@app.post("/chat")
def chat(
    req: ChatRequest, 
    db: Session = Depends(get_db), 
    current_user: models.User = Depends(auth.get_current_user)
) -> dict:
    try:
        # User message
        # We need the service to answer
        service = get_agent_service()
        response = service.chat(thread_id=req.thread_id, message=req.message)
        
        # Save chat message if history_id provided
        if req.history_id:
            db_history = db.query(models.ChatHistory).filter(
                models.ChatHistory.id == req.history_id, 
                models.ChatHistory.user_id == current_user.id
            ).first()
            if db_history:
                # Save User message
                user_msg = models.ChatMessage(history_id=db_history.id, role="user", text=req.message)
                db.add(user_msg)
                
                # Save Assistant response if applicable
                if response.get("type") == "assistant" and response.get("message"):
                    ai_msg = models.ChatMessage(history_id=db_history.id, role="assistant", text=response["message"])
                    db.add(ai_msg)
                
                db.commit()
                
        return response
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

@app.post("/review")
def review(
    req: ReviewRequest,
    current_user: models.User = Depends(auth.get_current_user)
) -> dict:
    try:
        service = get_agent_service()
        return service.review(
            thread_id=req.thread_id,
            decision=req.decision,
            edited_args=req.edited_args,
            reject_message=req.reject_message,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, port=8000)