"""Interactive AI tutoring engine combining SessionManager, SymPy validation, and AIProvider."""

from enum import Enum
import re
import sympy as sp

from backend.math_engine.arithmetic_prog import ArithmeticProgressionValidator
from backend.math_engine.linear_equations import LinearEquationsValidator
from backend.math_engine.parser import (
    MathParseError,
    UnsafeExpressionError,
    ValidationResult,
    ValidationStatus,
    parse_equation,
    parse_expression,
)
from backend.math_engine.quadratic import QuadraticValidator
from backend.models.session_models import (
    ConversationTurn,
    ErrorDiagnosis,
    TopicType,
    TutoringSession,
    TutoringState,
    TutorResponse,
    VerifiedStep,
)
from backend.services.ai_provider import AIProvider, UnconfiguredAIProvider
from backend.services.error_detection import _split_linear_system
from backend.services.session_manager import SessionManager


class StudentResponseType(str, Enum):
    """Classification of a student's chat input."""

    MATHEMATICAL_EXPRESSION = "mathematical_expression"
    NATURAL_LANGUAGE = "natural_language"
    HINT_REQUEST = "hint_request"
    CLARIFICATION_REQUEST = "clarification_request"


_HINT_KEYWORDS = ("hint", "stuck", "help me", "clue", "don't know how")
_CLARIFY_KEYWORDS = (
    "clarify",
    "what does",
    "what do you mean",
    "why",
    "don't understand",
    "do not understand",
    "explain again",
)


def classify_student_response(message: str) -> StudentResponseType:
    """Classify a student's input into math, natural language, hint, or clarification."""
    text = message.strip()
    lowered = text.lower()

    if any(kw in lowered for kw in _HINT_KEYWORDS):
        return StudentResponseType.HINT_REQUEST

    if any(kw in lowered for kw in _CLARIFY_KEYWORDS):
        return StudentResponseType.CLARIFICATION_REQUEST

    if "=" in text:
        return StudentResponseType.MATHEMATICAL_EXPRESSION

    # Check if it parses cleanly as a math expression without plain English words
    if not re.search(r"\b[a-zA-Z]{3,}\b", text.replace("sqrt", "")):
        try:
            parse_expression(text)
            return StudentResponseType.MATHEMATICAL_EXPRESSION
        except (MathParseError, UnsafeExpressionError):
            pass

    return StudentResponseType.NATURAL_LANGUAGE


def build_progressive_hint(hint_level: int, objective: str, related_concept: str) -> str:
    """Generate a progressive hint for levels 0-3 without revealing the full solution."""
    level = min(max(hint_level, 0), 3)
    if level == 0:
        return f"Think about {related_concept}: what mathematical step helps achieve '{objective}'?"
    if level == 1:
        return f"Direct hint ({related_concept}): focus on applying the operation needed to '{objective}' on both sides."
    if level == 2:
        return (
            f"Simpler example for {related_concept}: if 2(y + 1) = 10, dividing both sides by 2 gives y + 1 = 5. "
            f"Now try applying that idea to your current step."
        )
    return (
        f"Scaffolded step ({related_concept}): start from your last verified expression, "
        f"apply the operation for '{objective}' carefully, and write the resulting equation."
    )


class TutoringService:
    """Controls interactive step-by-step tutoring with SymPy-backed validation."""

    def __init__(
        self,
        session_manager: SessionManager,
        provider: AIProvider | None = None,
    ) -> None:
        self.sessions = session_manager
        self.provider = provider or UnconfiguredAIProvider()
        self._linear = LinearEquationsValidator()
        self._quadratic = QuadraticValidator()
        self._ap = ArithmeticProgressionValidator()

    def start_from_diagnosis(
        self,
        session_id: str,
        diagnosis: ErrorDiagnosis,
        verified_prefix: list[VerifiedStep] | None = None,
        learning_objective: str = "",
    ) -> TutorResponse:
        """Step 1: Explain the first mistake and ask one targeted conceptual question."""
        session = self.sessions.record_error_diagnosis(
            session_id=session_id,
            diagnosis=diagnosis,
            verified_prefix_steps=verified_prefix,
            learning_objective=learning_objective or diagnosis.related_concept,
        )
        feedback = (
            f"Let's look at step {diagnosis.first_incorrect_step}. "
            f"{diagnosis.mathematical_explanation} "
            f"{diagnosis.initial_teaching_question}"
        )
        return TutorResponse(
            feedback=feedback,
            is_mathematically_correct=False,
            clarification_required=False,
            next_action="answer_conceptual_question_or_correct_step",
            current_state=session.current_state,
        )

    def _validate_math_and_check_final(
        self,
        session: TutoringSession,
        student_expr: str,
    ) -> tuple[ValidationResult, bool]:
        """Validate student_expr with Stage 4 SymPy and determine if it is a verified final answer."""
        topic = session.original_question.detected_topic
        orig_q = session.original_question.original_question
        curr_expr = session.current_mathematical_expression

        if topic == TopicType.LINEAR_EQUATIONS:
            system_eqs = _split_linear_system(orig_q)
            if system_eqs and "," in student_expr and "=" in student_expr:
                pairs: dict[str, str] = {}
                for part in student_expr.split(","):
                    if "=" in part:
                        k, v = part.split("=", 1)
                        pairs[k.strip()] = v.strip()
                if len(pairs) == 2:
                    final_res = self._linear.validate_final_answer(system_eqs, pairs)
                    return final_res, final_res.is_valid

            step_res = self._linear.validate_step(curr_expr, student_expr, context_equations=system_eqs)
            if step_res.is_valid and system_eqs is None:
                # Single-variable linear equation: check if student isolated variable = constant
                try:
                    lhs, rhs = parse_equation(student_expr)
                    orig_lhs, orig_rhs = parse_equation(orig_q)
                    orig_vars = (orig_lhs - orig_rhs).free_symbols
                    if len(orig_vars) == 1 and (
                        (lhs.is_Symbol and rhs.is_number) or (rhs.is_Symbol and lhs.is_number)
                    ):
                        var = next(iter(orig_vars))
                        val = rhs if lhs == var else lhs
                        if sp.simplify((orig_lhs - orig_rhs).subs(var, val)) == 0:
                            return step_res, True
                except (MathParseError, UnsafeExpressionError):
                    pass
            return step_res, False

        if topic == TopicType.QUADRATIC_EQUATIONS:
            # Check if student provided the complete root set
            if "," in student_expr or " or " in student_expr.lower():
                roots = [r.strip() for r in re.split(r",|\bor\b", student_expr, flags=re.IGNORECASE) if r.strip()]
                final_res = self._quadratic.validate_final_answer(orig_q, roots)
                return final_res, final_res.is_valid

            # Single repeated root check (e.g. x = 2 for (x - 2)^2 = 0)
            if "=" in student_expr:
                final_single = self._quadratic.validate_final_answer(orig_q, [student_expr])
                if final_single.is_valid:
                    return final_single, True

            step_res = self._quadratic.validate_step(curr_expr, student_expr, original_equation=orig_q)
            return step_res, False

        if topic == TopicType.ARITHMETIC_PROGRESSIONS:
            step_res = self._ap.validate_step(curr_expr, student_expr)
            if step_res.is_valid:
                raw_target = student_expr.split("=", 1)[1].strip() if "=" in student_expr else student_expr.strip()
                is_simplified_literal = bool(re.fullmatch(r"[-+]?\d+(?:/\d+)?(?:\.\d+)?", raw_target))
                return step_res, is_simplified_literal
            return step_res, False

        return (
            ValidationResult(
                status=ValidationStatus.UNSUPPORTED,
                is_valid=False,
                reason="Unsupported topic.",
            ),
            False,
        )

    async def handle_student_turn(
        self,
        session_id: str,
        student_message: str,
    ) -> TutorResponse:
        """Process a single student turn while keeping state & math validation backend-controlled."""
        session = self.sessions.get(session_id)
        response_type = classify_student_response(student_message)
        related_concept = (
            session.error_diagnosis.related_concept
            if session.error_diagnosis
            else "the current mathematical step"
        )

        # 1. Explicit hint request (increment hint_level up to 3, do not advance state)
        if response_type == StudentResponseType.HINT_REQUEST:
            session.conversation_history.append(
                ConversationTurn(role="student", content=student_message, state=session.current_state)
            )
            session.hint_level = min(session.hint_level + 1, 3)
            hint_text = build_progressive_hint(
                session.hint_level,
                session.current_learning_objective,
                related_concept,
            )
            session.conversation_history.append(
                ConversationTurn(role="tutor", content=hint_text, state=session.current_state)
            )
            return TutorResponse(
                feedback=hint_text,
                is_mathematically_correct=False,
                clarification_required=False,
                next_action="apply_hint_and_write_step",
                current_state=session.current_state,
            )

        # 2. Clarification request (stay on current objective, explain clearly)
        if response_type == StudentResponseType.CLARIFICATION_REQUEST:
            session.conversation_history.append(
                ConversationTurn(role="student", content=student_message, state=session.current_state)
            )
            clarification = (
                f"To clarify ({related_concept}): we are working on '{session.current_learning_objective}' "
                f"from '{session.current_mathematical_expression}'. "
                "Try writing the next mathematical equation or expression."
            )
            session.conversation_history.append(
                ConversationTurn(role="tutor", content=clarification, state=session.current_state)
            )
            return TutorResponse(
                feedback=clarification,
                is_mathematically_correct=False,
                clarification_required=True,
                next_action="retry_current_step",
                current_state=session.current_state,
            )

        # 3. Natural language response: check conceptual understanding via AIProvider,
        #    but NEVER mark mathematically correct or advance without a math step.
        if response_type == StudentResponseType.NATURAL_LANGUAGE:
            llm_guidance = await self.provider.generate_tutoring_guidance(
                {
                    "original_question": session.original_question.original_question,
                    "current_expression": session.current_mathematical_expression,
                    "current_objective": session.current_learning_objective,
                    "student_message": student_message,
                    "hint_level": session.hint_level,
                }
            )
            if llm_guidance.understood_concept:
                feedback = (
                    f"{llm_guidance.feedback} "
                    "Now please write out the corrected mathematical equation or expression."
                )
                return self.sessions.process_student_response(
                    session_id=session_id,
                    student_message=student_message,
                    mathematically_valid=False,
                    conceptual_understanding_only=True,
                    feedback_override=feedback,
                )

            hint_msg = build_progressive_hint(
                min(session.hint_level + 1, 3),
                session.current_learning_objective,
                related_concept,
            )
            resp = self.sessions.process_student_response(
                session_id=session_id,
                student_message=student_message,
                mathematically_valid=False,
                conceptual_understanding_only=False,
                feedback_override=f"{llm_guidance.feedback} {hint_msg}",
            )
            session.hint_level = min(session.hint_level, 3)
            return resp

        # 4. Mathematical expression: deterministic Stage 4 SymPy validation
        val_result, is_final = self._validate_math_and_check_final(session, student_message)
        if not val_result.is_valid:
            next_hint_lvl = min(session.hint_level + 1, 3)
            hint_msg = build_progressive_hint(
                next_hint_lvl,
                session.current_learning_objective,
                related_concept,
            )
            feedback = f"{val_result.reason} {val_result.error_hint or ''} {hint_msg}".strip()
            resp = self.sessions.process_student_response(
                session_id=session_id,
                student_message=student_message,
                mathematically_valid=False,
                feedback_override=feedback,
            )
            session.hint_level = min(session.hint_level, 3)
            return resp

        # Valid mathematical step!
        if is_final:
            mistake_recap = (
                f" You successfully corrected the earlier mistake ({session.error_diagnosis.related_concept})."
                if session.error_diagnosis
                else ""
            )
            feedback = (
                f"Excellent! '{student_message}' is verified against the original problem."
                f"{mistake_recap}"
            )
            return self.sessions.process_student_response(
                session_id=session_id,
                student_message=student_message,
                mathematically_valid=True,
                corrected_expression=student_message,
                is_final_answer=True,
                feedback_override=feedback,
            )

        # Intermediate valid step -> ask AI for next pedagogical objective/question (state controlled by backend)
        llm_next = await self.provider.generate_tutoring_guidance(
            {
                "original_question": session.original_question.original_question,
                "accepted_step": student_message,
                "current_objective": session.current_learning_objective,
                "hint_level": 0,
            }
        )
        next_obj = llm_next.next_objective or "Continue solving for the unknown"
        feedback = f"That step is mathematically correct! {llm_next.next_question}"
        return self.sessions.process_student_response(
            session_id=session_id,
            student_message=student_message,
            mathematically_valid=True,
            corrected_expression=student_message,
            next_objective=next_obj,
            is_final_answer=False,
            feedback_override=feedback,
        )
