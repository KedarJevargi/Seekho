"""API request and response schemas (student-visible contracts only)."""

from typing import Literal
from pydantic import BaseModel, Field

from backend.models.session_models import (
    ConversationTurn,
    TopicType,
    TutoringState,
)


class HealthResponse(BaseModel):
    """Response schema for the health check endpoint."""

    status: Literal["ok"] = "ok"
    app_name: str
    environment: str
    supported_topics: list[str] = Field(
        default_factory=lambda: [
            "Pair of Linear Equations in Two Variables",
            "Quadratic Equations",
            "Arithmetic Progressions",
        ]
    )


class StudentVisibleStep(BaseModel):
    """Student-visible representation of an original or verified step."""

    step_number: int
    expression: str


class AnalyzeResponse(BaseModel):
    """Response returned by POST /api/analyze."""

    session_id: str
    current_state: TutoringState
    topic: TopicType
    problem_type: str
    original_question: str
    original_student_steps: list[StudentVisibleStep]
    verified_steps: list[StudentVisibleStep]
    current_mathematical_expression: str
    current_learning_objective: str
    feedback: str
    clarification_required: bool = False
    is_completed: bool = False


class TurnRequest(BaseModel):
    """Request body for POST /api/sessions/{session_id}/turn."""

    student_response: str = Field(..., min_length=1, max_length=500)
    response_type: str | None = None


class TurnResponse(BaseModel):
    """Response returned by POST /api/sessions/{session_id}/turn."""

    session_id: str
    current_state: TutoringState
    feedback: str
    is_mathematically_correct: bool
    clarification_required: bool = False
    next_action: str
    verified_steps: list[StudentVisibleStep]
    current_mathematical_expression: str
    current_learning_objective: str
    hint_level: int
    is_completed: bool


class SessionStateResponse(BaseModel):
    """Student-visible session state returned by GET /api/sessions/{session_id}."""

    session_id: str
    current_state: TutoringState
    topic: TopicType
    original_question: str
    original_student_steps: list[StudentVisibleStep]
    verified_steps: list[StudentVisibleStep]
    current_mathematical_expression: str
    current_learning_objective: str
    hint_level: int
    attempt_count: int
    conversation_history: list[ConversationTurn]
    is_completed: bool


class ErrorResponse(BaseModel):
    """Friendly error response schema."""

    detail: str
