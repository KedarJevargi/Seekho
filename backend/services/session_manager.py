"""Tutoring state machine and in-memory session management."""

from uuid import uuid4

from backend.models.session_models import (
    ConversationTurn,
    ErrorDiagnosis,
    ExtractedQuestion,
    StudentStep,
    TutoringSession,
    TutoringState,
    TutorResponse,
    VerifiedStep,
)


class InvalidStateTransitionError(ValueError):
    """Raised when an illegal tutoring state transition is attempted."""


class SessionNotFoundError(KeyError):
    """Raised when a requested tutoring session does not exist."""


ALLOWED_TRANSITIONS: dict[TutoringState, frozenset[TutoringState]] = {
    TutoringState.ANALYZING: frozenset(
        {
            TutoringState.NEEDS_CLARIFICATION,
            TutoringState.ERROR_IDENTIFIED,
            TutoringState.VERIFYING_FINAL_ANSWER,
            TutoringState.COMPLETED,
            TutoringState.UNSUPPORTED,
        }
    ),
    TutoringState.NEEDS_CLARIFICATION: frozenset(
        {
            TutoringState.ANALYZING,
            TutoringState.ERROR_IDENTIFIED,
            TutoringState.UNSUPPORTED,
        }
    ),
    TutoringState.ERROR_IDENTIFIED: frozenset(
        {
            TutoringState.EXPLAINING_ERROR,
            TutoringState.WAITING_FOR_CORRECTION,
        }
    ),
    TutoringState.EXPLAINING_ERROR: frozenset(
        {
            TutoringState.WAITING_FOR_CORRECTION,
        }
    ),
    TutoringState.WAITING_FOR_CORRECTION: frozenset(
        {
            TutoringState.VALIDATING_STEP,
            TutoringState.NEEDS_CLARIFICATION,
        }
    ),
    TutoringState.VALIDATING_STEP: frozenset(
        {
            TutoringState.WAITING_FOR_CORRECTION,
            TutoringState.WAITING_FOR_NEXT_STEP,
            TutoringState.VERIFYING_FINAL_ANSWER,
            TutoringState.COMPLETED,
        }
    ),
    TutoringState.WAITING_FOR_NEXT_STEP: frozenset(
        {
            TutoringState.VALIDATING_STEP,
            TutoringState.VERIFYING_FINAL_ANSWER,
            TutoringState.NEEDS_CLARIFICATION,
        }
    ),
    TutoringState.VERIFYING_FINAL_ANSWER: frozenset(
        {
            TutoringState.COMPLETED,
            TutoringState.WAITING_FOR_CORRECTION,
            TutoringState.WAITING_FOR_NEXT_STEP,
        }
    ),
    TutoringState.COMPLETED: frozenset(),
    TutoringState.UNSUPPORTED: frozenset(),
}


class SessionManager:
    """Manages tutoring sessions and enforces state machine transitions."""

    def __init__(self) -> None:
        self._sessions: dict[str, TutoringSession] = {}

    def create_session(
        self,
        original_question: ExtractedQuestion,
        original_student_steps: list[StudentStep] | tuple[StudentStep, ...] = (),
        session_id: str | None = None,
    ) -> TutoringSession:
        """Create and store a new tutoring session with immutable original work."""
        sid = session_id or str(uuid4())
        session = TutoringSession(
            session_id=sid,
            original_question=original_question,
            original_student_steps=tuple(original_student_steps),
            current_mathematical_expression=original_question.original_question,
            current_state=TutoringState.ANALYZING,
        )
        self._sessions[sid] = session
        return session

    def get(self, session_id: str) -> TutoringSession:
        """Retrieve a session by ID or raise SessionNotFoundError."""
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found.")
        return session

    def save(self, session: TutoringSession) -> None:
        """Persist an updated session record in memory."""
        self._sessions[session.session_id] = session

    def transition_to(self, session_id: str, target_state: TutoringState) -> TutoringSession:
        """Transition a session to target_state if allowed by ALLOWED_TRANSITIONS."""
        session = self.get(session_id)
        allowed = ALLOWED_TRANSITIONS.get(session.current_state, frozenset())
        if target_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition from {session.current_state.value} to {target_state.value}."
            )
        session.current_state = target_state
        if target_state == TutoringState.COMPLETED:
            session.is_completed = True
        return session

    def record_error_diagnosis(
        self,
        session_id: str,
        diagnosis: ErrorDiagnosis,
        verified_prefix_steps: list[VerifiedStep] | None = None,
        learning_objective: str = "",
    ) -> TutoringSession:
        """Store diagnosed error, preserve verified prefix steps, and move to WAITING_FOR_CORRECTION."""
        session = self.get(session_id)
        self.transition_to(session_id, TutoringState.ERROR_IDENTIFIED)
        session.error_diagnosis = diagnosis
        if verified_prefix_steps:
            session.verified_steps = list(verified_prefix_steps)
            session.current_mathematical_expression = verified_prefix_steps[-1].expression
        session.current_learning_objective = learning_objective or diagnosis.related_concept
        self.transition_to(session_id, TutoringState.EXPLAINING_ERROR)
        self.transition_to(session_id, TutoringState.WAITING_FOR_CORRECTION)
        session.conversation_history.append(
            ConversationTurn(
                role="tutor",
                content=diagnosis.initial_teaching_question,
                state=session.current_state,
            )
        )
        return session

    def process_student_response(
        self,
        session_id: str,
        student_message: str,
        mathematically_valid: bool,
        *,
        conceptual_understanding_only: bool = False,
        corrected_expression: str | None = None,
        next_objective: str | None = None,
        is_final_answer: bool = False,
        clarification_needed: bool = False,
        feedback_override: str | None = None,
    ) -> TutorResponse:
        """Process a student's response under strict validation and state rules.

        Conceptual understanding alone never advances the session or adds a verified step;
        the student must provide a mathematically validated expression.
        """
        session = self.get(session_id)
        session.conversation_history.append(
            ConversationTurn(
                role="student",
                content=student_message,
                state=session.current_state,
            )
        )

        if clarification_needed:
            self.transition_to(session_id, TutoringState.NEEDS_CLARIFICATION)
            feedback = (
                feedback_override
                or "Could you clarify what you meant in that step so I can check it accurately?"
            )
            response = TutorResponse(
                feedback=feedback,
                is_mathematically_correct=False,
                clarification_required=True,
                next_action="clarify_step",
                current_state=session.current_state,
            )
            session.conversation_history.append(
                ConversationTurn(role="tutor", content=feedback, state=session.current_state)
            )
            return response

        # Enter VALIDATING_STEP from WAITING_FOR_CORRECTION or WAITING_FOR_NEXT_STEP
        self.transition_to(session_id, TutoringState.VALIDATING_STEP)
        session.attempt_count += 1

        if conceptual_understanding_only or not mathematically_valid or not corrected_expression:
            self.transition_to(session_id, TutoringState.WAITING_FOR_CORRECTION)
            if conceptual_understanding_only:
                feedback = (
                    feedback_override
                    or "You have the right idea! Now please write out the corrected mathematical equation."
                )
                next_action = "write_corrected_expression"
            else:
                session.hint_level += 1
                feedback = (
                    feedback_override
                    or f"Not quite yet. Let's stay on this step (Hint level {session.hint_level})."
                )
                next_action = "retry_current_step"

            response = TutorResponse(
                feedback=feedback,
                is_mathematically_correct=False,
                clarification_required=False,
                next_action=next_action,
                current_state=session.current_state,
            )
            session.conversation_history.append(
                ConversationTurn(role="tutor", content=feedback, state=session.current_state)
            )
            return response

        # Mathematically valid step provided: store verified step and reset hint_level
        next_step_number = len(session.verified_steps) + 1
        session.verified_steps.append(
            VerifiedStep(step_number=next_step_number, expression=corrected_expression)
        )
        session.current_mathematical_expression = corrected_expression
        session.hint_level = 0

        if is_final_answer:
            self.transition_to(session_id, TutoringState.VERIFYING_FINAL_ANSWER)
            self.transition_to(session_id, TutoringState.COMPLETED)
            feedback = (
                feedback_override
                or "Great job! Your final answer is verified against the original question."
            )
            next_action = "session_completed"
        else:
            self.transition_to(session_id, TutoringState.WAITING_FOR_NEXT_STEP)
            if next_objective:
                session.current_learning_objective = next_objective
            feedback = (
                feedback_override
                or f"Correct! Now let's work on the next step: {session.current_learning_objective}"
            )
            next_action = "provide_next_step"

        response = TutorResponse(
            feedback=feedback,
            is_mathematically_correct=True,
            clarification_required=False,
            next_action=next_action,
            current_state=session.current_state,
        )
        session.conversation_history.append(
            ConversationTurn(role="tutor", content=feedback, state=session.current_state)
        )
        return response
