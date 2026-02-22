from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.llms import get_chat_model
from agent.prompts import SYSTEM_PROMPT
from agent.tools import TOOLS


@dataclass
class PendingReview:
    action_name: str
    action_args: dict[str, Any]
    allowed_decisions: list[str]
    description: str


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else {}
    if hasattr(value, "dict"):
        dumped = value.dict()
        return dumped if isinstance(dumped, dict) else {}
    if hasattr(value, "__dict__"):
        raw = vars(value)
        return raw if isinstance(raw, dict) else {}
    return {}


def _extract_text(result: dict[str, Any]) -> str:
    messages = result.get("messages", [])
    if not messages:
        return ""

    for message in reversed(messages):
        msg_type = getattr(message, "type", "")
        if msg_type != "ai":
            continue

        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
            return "\n".join(part for part in parts if part).strip()

    return ""


class FileAgentService:
    def __init__(self) -> None:
        middleware = HumanInTheLoopMiddleware(
            interrupt_on={
                "create_doc": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "description": "The agent wants to create a file in /docs.",
                },
                "edit_doc": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "description": "The agent wants to edit a file in /docs.",
                },
                "delete_doc": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": "The agent wants to delete a file from /docs.",
                },
            },
            description_prefix="Pending approval",
        )

        self._agent = create_agent(
            model=get_chat_model(),
            tools=TOOLS,
            middleware=[middleware],
            checkpointer=InMemorySaver(),
            system_prompt=SYSTEM_PROMPT,
        )
        self._pending_by_thread: dict[str, PendingReview] = {}

    def chat(self, thread_id: str, message: str) -> dict[str, Any]:
        result = self._agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        return self._format_result(thread_id, result)

    def review(
        self,
        thread_id: str,
        decision: str,
        edited_args: dict[str, Any] | None = None,
        reject_message: str | None = None,
    ) -> dict[str, Any]:
        pending = self._pending_by_thread.get(thread_id)
        if pending is None:
            raise ValueError("No pending review found for this thread")

        decision = decision.strip().lower()
        if decision not in pending.allowed_decisions:
            allowed = ", ".join(pending.allowed_decisions)
            raise ValueError(f"Decision '{decision}' not allowed. Allowed: {allowed}")

        decision_payload: dict[str, Any]
        if decision == "approve":
            decision_payload = {"type": "approve"}
        elif decision == "reject":
            decision_payload = {"type": "reject"}
            if reject_message:
                decision_payload["message"] = reject_message
        else:
            if not isinstance(edited_args, dict):
                raise ValueError("edited_args must be an object when decision is 'edit'")
            decision_payload = {
                "type": "edit",
                "edited_action": {
                    "name": pending.action_name,
                    "args": edited_args,
                },
            }

        del self._pending_by_thread[thread_id]
        result = self._agent.invoke(
            Command(resume={"decisions": [decision_payload]}),
            config={"configurable": {"thread_id": thread_id}},
        )
        return self._format_result(thread_id, result)

    def _format_result(self, thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
        interrupts = result.get("__interrupt__", [])
        if interrupts:
            review = self._parse_interrupt(interrupts[0])
            self._pending_by_thread[thread_id] = review
            return {
                "type": "review_required",
                "thread_id": thread_id,
                "review": {
                    "tool_name": review.action_name,
                    "args": review.action_args,
                    "allowed_decisions": review.allowed_decisions,
                    "description": review.description,
                },
            }

        return {
            "type": "assistant",
            "thread_id": thread_id,
            "message": _extract_text(result),
        }

    def _parse_interrupt(self, interrupt_obj: Any) -> PendingReview:
        value = getattr(interrupt_obj, "value", interrupt_obj)
        payload = _as_dict(value)

        action_requests = payload.get("action_requests", [])
        review_configs = payload.get("review_configs", [])
        if not action_requests or not review_configs:
            raise ValueError("Interrupt payload missing action request or review config")

        action = _as_dict(action_requests[0])
        config = _as_dict(review_configs[0])
        raw_args = action.get("arguments")
        if not isinstance(raw_args, dict):
            raw_args = action.get("args")
        action_args = raw_args if isinstance(raw_args, dict) else {}

        return PendingReview(
            action_name=str(action.get("name", "unknown_tool")),
            action_args=action_args,
            allowed_decisions=[str(item) for item in config.get("allowed_decisions", [])],
            description=str(
                config.get("description")
                or action.get("description")
                or "Approval required."
            ),
        )


_agent_service: FileAgentService | None = None


def get_agent_service() -> FileAgentService:
    global _agent_service
    if _agent_service is None:
        _agent_service = FileAgentService()
    return _agent_service
