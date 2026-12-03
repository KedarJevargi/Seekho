"""Unit tests for Stage 6: Interactive AI Tutoring Engine."""

import asyncio

from backend.models.session_models import (
    ErrorCategory,
    ErrorDiagnosis,
    ExtractedQuestion,
    ProblemType,
    StudentStep,
    TopicType,
    TutoringState,
    VerifiedStep,
)
from backend.services.ai_provider import MockAIProvider, TutoringLLMOutput
from backend.services.session_manager import SessionManager
from backend.services.tutoring import TutoringService


def _setup_linear_session(provider: MockAIProvider | None = None):
    manager = SessionManager()
    question = ExtractedQuestion(
        original_question="2(x + 3) = 14",
        detected_topic=TopicType.LINEAR_EQUATIONS,
        detected_problem_type=ProblemType.SUBSTITUTION,
        extraction_confidence=0.96,
    )
    steps = (
        StudentStep(step_number=1, original_expression="x + 3 = 14", extraction_confidence=0.95),
    )
    session = manager.create_session(question, steps, session_id="tutor-1")
    diagnosis = ErrorDiagnosis(
        first_incorrect_step=1,
        error_category=ErrorCategory.DISTRIBUTION,
        mathematical_explanation="When dividing the left side by 2, you must also divide 14 by 2.",
        related_concept="Balancing equations",
        initial_teaching_question="What should happen to the right-hand side (14)?",
    )
    tutor = TutoringService(manager, provider=provider or MockAIProvider())
    intro = tutor.start_from_diagnosis(
        "tutor-1",
        diagnosis,
        verified_prefix=[VerifiedStep(step_number=1, expression="2(x + 3) = 14")],
        learning_objective="Divide both sides by 2",
    )
    return manager, tutor, session, intro


def test_conceptual_understanding_vs_mathematical_correction():
    """Understanding the concept acknowledges it but does not advance without math."""
    mock = MockAIProvider(
        tutoring_result=TutoringLLMOutput(
            feedback="Good thinking!",
            understood_concept=True,
            next_question="Write the resulting equation.",
        )
    )
    _, tutor, session, intro = _setup_linear_session(mock)
    assert intro.current_state == TutoringState.WAITING_FOR_CORRECTION

    resp = asyncio.run(tutor.handle_student_turn("tutor-1", "We should divide both sides by 2."))
    assert resp.is_mathematically_correct is False
    assert resp.current_state == TutoringState.WAITING_FOR_CORRECTION
    assert resp.next_action == "write_corrected_expression"
    assert len(session.verified_steps) == 1  # Still only the prefix step


def test_incorrect_math_correction_and_progressive_hints():
    """Incorrect math keeps student on same objective and progresses hints 1 -> 2 -> 3."""
    _, tutor, session, _ = _setup_linear_session()

    r1 = asyncio.run(tutor.handle_student_turn("tutor-1", "x + 3 = 28"))
    assert r1.is_mathematically_correct is False
    assert r1.current_state == TutoringState.WAITING_FOR_CORRECTION
    assert session.hint_level == 1

    r2 = asyncio.run(tutor.handle_student_turn("tutor-1", "x + 3 = 12"))
    assert session.hint_level == 2
    assert "Simpler example" in r2.feedback

    r3 = asyncio.run(tutor.handle_student_turn("tutor-1", "x + 3 = 10"))
    assert session.hint_level == 3
    assert "Scaffolded step" in r3.feedback

    # Repeated errors cap at level 3 and never reveal the full solution
    r4 = asyncio.run(tutor.handle_student_turn("tutor-1", "x + 3 = 9"))
    assert session.hint_level == 3
    assert "x = 4" not in r4.feedback


def test_hint_and_clarification_requests():
    """Hint and clarification requests do not advance state or mark completion."""
    _, tutor, session, _ = _setup_linear_session()

    hint_resp = asyncio.run(tutor.handle_student_turn("tutor-1", "Can I get a hint? I am stuck."))
    assert hint_resp.current_state == TutoringState.WAITING_FOR_CORRECTION
    assert session.hint_level == 1

    clarify_resp = asyncio.run(tutor.handle_student_turn("tutor-1", "What does balancing equations mean?"))
    assert clarify_resp.clarification_required is True
    assert clarify_resp.current_state == TutoringState.WAITING_FOR_CORRECTION


def test_progression_to_next_objective_and_final_verification():
    """Valid intermediate step advances objective; wrong final fails; valid final completes."""
    mock = MockAIProvider(
        tutoring_result=TutoringLLMOutput(
            feedback="Well done!",
            understood_concept=True,
            next_objective="Subtract 3 from both sides to isolate x",
            next_question="Now subtract 3 from both sides. What do you get?",
        )
    )
    _, tutor, session, _ = _setup_linear_session(mock)

    # Correct intermediate step
    step_ok = asyncio.run(tutor.handle_student_turn("tutor-1", "x + 3 = 7"))
    assert step_ok.is_mathematically_correct is True
    assert step_ok.current_state == TutoringState.WAITING_FOR_NEXT_STEP
    assert session.current_mathematical_expression == "x + 3 = 7"
    assert session.current_learning_objective == "Subtract 3 from both sides to isolate x"

    # Wrong final answer must NOT complete session
    wrong_final = asyncio.run(tutor.handle_student_turn("tutor-1", "x = 10"))
    assert wrong_final.is_mathematically_correct is False
    assert session.is_completed is False
    assert session.current_state == TutoringState.WAITING_FOR_CORRECTION

    # Correct final answer verified against 2(x + 3) = 14
    good_final = asyncio.run(tutor.handle_student_turn("tutor-1", "x = 4"))
    assert good_final.is_mathematically_correct is True
    assert good_final.current_state == TutoringState.COMPLETED
    assert session.is_completed is True
    assert "corrected the earlier mistake" in good_final.feedback


def test_quadratic_multi_root_final_verification():
    """Quadratic final verification checks all roots against the original equation."""
    manager = SessionManager()
    question = ExtractedQuestion(
        original_question="x^2 - 5x + 6 = 0",
        detected_topic=TopicType.QUADRATIC_EQUATIONS,
        detected_problem_type=ProblemType.FACTORIZATION,
        extraction_confidence=0.95,
    )
    manager.create_session(question, (), session_id="quad-1")
    diagnosis = ErrorDiagnosis(
        first_incorrect_step=1,
        error_category=ErrorCategory.ALGEBRAIC_SIGN,
        mathematical_explanation="Check the signs of the factors.",
        related_concept="Factorization",
        initial_teaching_question="What two numbers multiply to +6 and add to -5?",
    )
    mock = MockAIProvider(
        tutoring_result=TutoringLLMOutput(
            feedback="Great factorization!",
            understood_concept=True,
            next_objective="Find both roots of x",
            next_question="What values of x satisfy (x - 2)(x - 3) = 0?",
        )
    )
    tutor = TutoringService(manager, provider=mock)
    tutor.start_from_diagnosis("quad-1", diagnosis)

    r1 = asyncio.run(tutor.handle_student_turn("quad-1", "(x - 2)(x - 3) = 0"))
    assert r1.is_mathematically_correct is True
    assert r1.current_state == TutoringState.WAITING_FOR_NEXT_STEP

    r_final = asyncio.run(tutor.handle_student_turn("quad-1", "x = 2, x = 3"))
    assert r_final.is_mathematically_correct is True
    assert r_final.current_state == TutoringState.COMPLETED
