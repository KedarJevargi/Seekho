"""Domain models and explicit state definitions for the AI Maths Tutor."""

from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class TopicType(str, Enum):
    """Supported CBSE Class 10 mathematics topics."""

    LINEAR_EQUATIONS = "linear_equations"
    QUADRATIC_EQUATIONS = "quadratic_equations"
    ARITHMETIC_PROGRESSIONS = "arithmetic_progressions"
    UNSUPPORTED = "unsupported"


class ProblemType(str, Enum):
    """Supported problem sub-types within the three CBSE Class 10 topics."""

    SUBSTITUTION = "substitution"
    ELIMINATION = "elimination"
    FACTORIZATION = "factorization"
    QUADRATIC_FORMULA = "quadratic_formula"
    NATURE_OF_ROOTS = "nature_of_roots"
    AP_PARAMETERS = "ap_parameters"
    AP_NTH_TERM = "ap_nth_term"
    AP_SUM = "ap_sum"
    UNSUPPORTED = "unsupported"


class StepValidationStatus(str, Enum):
    """Validation status of an individual student step."""

    PENDING = "pending"
    VALID = "valid"
    INVALID = "invalid"
    UNCERTAIN = "uncertain"


class ErrorCategory(str, Enum):
    """Classification of mathematical errors."""

    ARITHMETIC = "arithmetic"
    ALGEBRAIC_SIGN = "algebraic_sign"
    DISTRIBUTION = "distribution"
    TRANSPOSITION = "transposition"
    FORMULA_APPLICATION = "formula_application"
    CONCEPTUAL = "conceptual"
    OTHER = "other"


class TutoringState(str, Enum):
    """Explicit state machine states for a tutoring session."""

    ANALYZING = "ANALYZING"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    ERROR_IDENTIFIED = "ERROR_IDENTIFIED"
    EXPLAINING_ERROR = "EXPLAINING_ERROR"
    WAITING_FOR_CORRECTION = "WAITING_FOR_CORRECTION"
    VALIDATING_STEP = "VALIDATING_STEP"
    WAITING_FOR_NEXT_STEP = "WAITING_FOR_NEXT_STEP"
    VERIFYING_FINAL_ANSWER = "VERIFYING_FINAL_ANSWER"
    COMPLETED = "COMPLETED"
    UNSUPPORTED = "UNSUPPORTED"


class ExtractedQuestion(BaseModel):
    """Immutable representation of the extracted original problem."""

    model_config = ConfigDict(frozen=True)

    original_question: str = Field(..., min_length=1)
    detected_topic: TopicType = TopicType.UNSUPPORTED
    detected_problem_type: ProblemType | str = ProblemType.UNSUPPORTED
    extraction_confidence: float = Field(..., ge=0.0, le=1.0)
    uncertain_expressions: tuple[str, ...] = Field(default_factory=tuple)


class StudentStep(BaseModel):
    """Immutable representation of a single extracted student attempt step."""

    model_config = ConfigDict(frozen=True)

    step_number: int = Field(..., ge=1)
    original_expression: str = Field(..., min_length=1)
    extraction_confidence: float = Field(..., ge=0.0, le=1.0)
    validation_status: StepValidationStatus = StepValidationStatus.PENDING


class VerifiedStep(BaseModel):
    """A mathematically verified step accepted during tutoring."""

    model_config = ConfigDict(frozen=True)

    step_number: int = Field(..., ge=1)
    expression: str = Field(..., min_length=1)


class ErrorDiagnosis(BaseModel):
    """Diagnosis of the first incorrect mathematical transition."""

    first_incorrect_step: int = Field(..., ge=1)
    error_category: ErrorCategory | str
    mathematical_explanation: str = Field(..., min_length=1)
    related_concept: str = Field(..., min_length=1)
    initial_teaching_question: str = Field(..., min_length=1)


class ConversationTurn(BaseModel):
    """Single message in the tutoring conversation history."""

    role: Literal["tutor", "student"]
    content: str = Field(..., min_length=1)
    state: TutoringState


class TutoringSession(BaseModel):
    """Complete state of a student's tutoring session.

    Original question and original student steps are stored immutably.
    """

    session_id: str = Field(..., min_length=1)
    original_question: ExtractedQuestion
    original_student_steps: tuple[StudentStep, ...] = Field(default_factory=tuple)
    verified_steps: list[VerifiedStep] = Field(default_factory=list)
    current_mathematical_expression: str = ""
    current_learning_objective: str = ""
    hint_level: int = Field(default=0, ge=0)
    attempt_count: int = Field(default=0, ge=0)
    conversation_history: list[ConversationTurn] = Field(default_factory=list)
    current_state: TutoringState = TutoringState.ANALYZING
    is_completed: bool = False
    error_diagnosis: ErrorDiagnosis | None = None


class TutorResponse(BaseModel):
    """Structured response returned by the tutoring engine."""

    feedback: str = Field(..., min_length=1)
    is_mathematically_correct: bool
    clarification_required: bool = False
    next_action: str = Field(..., min_length=1)
    current_state: TutoringState
