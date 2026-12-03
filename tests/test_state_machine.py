"""Unit tests for Stage 3 domain models and tutoring state machine."""

import pytest
from pydantic import ValidationError

from backend.models.session_models import (
    ErrorCategory,
    ErrorDiagnosis,
    ExtractedQuestion,
    ProblemType,
    StepValidationStatus,
    StudentStep,
    TopicType,
    TutoringState,
    VerifiedStep,
)
from backend.services.session_manager import (
    InvalidStateTransitionError,
    SessionManager,
)


def _sample_question() -> ExtractedQuestion:
    return ExtractedQuestion(
        original_question="2(x + 3) = 14",
        detected_topic=TopicType.LINEAR_EQUATIONS,
        detected_problem_type=ProblemType.SUBSTITUTION,
        extraction_confidence=0.96,
        uncertain_expressions=(),
    )


def _sample_steps() -> tuple[StudentStep, ...]:
    return (
        StudentStep(
            step_number=1,
            original_expression="x + 3 = 14",
            extraction_confidence=0.95,
            validation_status=StepValidationStatus.INVALID,
        ),
    )


def _sample_diagnosis() -> ErrorDiagnosis:
    return ErrorDiagnosis(
        first_incorrect_step=1,
        error_category=ErrorCategory.DISTRIBUTION,
        mathematical_explanation="Dividing the left side by 2 requires dividing the right side by 2 as well.",
        related_concept="Balancing equations",
        initial_teaching_question="What should happen to the right-hand side (14) when you divide the left-hand side by 2?",
    )


def test_valid_state_transitions():
    """Verify standard tutoring lifecycle transitions succeed."""
    manager = SessionManager()
    session = manager.create_session(_sample_question(), _sample_steps(), session_id="s-valid")
    assert session.current_state == TutoringState.ANALYZING

    manager.record_error_diagnosis(
        "s-valid",
        _sample_diagnosis(),
        learning_objective="Divide both sides by 2",
    )
    assert session.current_state == TutoringState.WAITING_FOR_CORRECTION

    resp = manager.process_student_response(
        "s-valid",
        "x + 3 = 7",
        mathematically_valid=True,
        corrected_expression="x + 3 = 7",
        next_objective="Isolate x by subtracting 3 from both sides",
    )
    assert resp.is_mathematically_correct is True
    assert resp.current_state == TutoringState.WAITING_FOR_NEXT_STEP

    final_resp = manager.process_student_response(
        "s-valid",
        "x = 4",
        mathematically_valid=True,
        corrected_expression="x = 4",
        is_final_answer=True,
    )
    assert final_resp.current_state == TutoringState.COMPLETED
    assert session.is_completed is True


def test_invalid_state_transitions():
    """Verify illegal state transitions raise InvalidStateTransitionError."""
    manager = SessionManager()
    manager.create_session(_sample_question(), _sample_steps(), session_id="s-invalid")

    with pytest.raises(InvalidStateTransitionError):
        manager.transition_to("s-invalid", TutoringState.WAITING_FOR_NEXT_STEP)

    with pytest.raises(InvalidStateTransitionError):
        manager.transition_to("s-invalid", TutoringState.WAITING_FOR_CORRECTION)

    manager.transition_to("s-invalid", TutoringState.UNSUPPORTED)
    with pytest.raises(InvalidStateTransitionError):
        manager.transition_to("s-invalid", TutoringState.ANALYZING)


def test_conceptual_understanding_does_not_advance_session():
    """Student saying 'We should divide by 2.' must not advance or store a verified step."""
    manager = SessionManager()
    session = manager.create_session(_sample_question(), _sample_steps(), session_id="s-concept")
    manager.record_error_diagnosis(
        "s-concept",
        _sample_diagnosis(),
        learning_objective="Divide both sides of 2(x + 3) = 14 by 2",
    )

    resp = manager.process_student_response(
        "s-concept",
        "We should divide by 2.",
        mathematically_valid=False,
        conceptual_understanding_only=True,
    )

    assert resp.is_mathematically_correct is False
    assert resp.current_state == TutoringState.WAITING_FOR_CORRECTION
    assert resp.next_action == "write_corrected_expression"
    assert len(session.verified_steps) == 0
    assert session.current_learning_objective == "Divide both sides of 2(x + 3) = 14 by 2"
    assert session.is_completed is False


def test_corrected_step_storage_and_original_immutability():
    """Verified steps are stored while original question and student steps remain immutable."""
    manager = SessionManager()
    session = manager.create_session(_sample_question(), _sample_steps(), session_id="s-immut")

    # Original question and steps cannot be mutated
    with pytest.raises(ValidationError):
        session.original_question.original_question = "x = 1"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        session.original_student_steps[0].original_expression = "x + 3 = 7"  # type: ignore[misc]

    manager.record_error_diagnosis(
        "s-immut",
        _sample_diagnosis(),
        verified_prefix_steps=[VerifiedStep(step_number=1, expression="2(x + 3) = 14")],
        learning_objective="Divide both sides by 2",
    )

    manager.process_student_response(
        "s-immut",
        "x + 3 = 7",
        mathematically_valid=True,
        corrected_expression="x + 3 = 7",
        next_objective="Solve for x",
    )

    assert [s.expression for s in session.verified_steps] == ["2(x + 3) = 14", "x + 3 = 7"]
    assert session.current_mathematical_expression == "x + 3 = 7"
    # Original student step remains untouched
    assert session.original_student_steps[0].original_expression == "x + 3 = 14"


def test_hint_progression_and_reset():
    """Wrong answers increment hint_level and attempt_count; valid step resets hint_level."""
    manager = SessionManager()
    session = manager.create_session(_sample_question(), _sample_steps(), session_id="s-hints")
    manager.record_error_diagnosis(
        "s-hints",
        _sample_diagnosis(),
        learning_objective="Divide both sides by 2",
    )

    r1 = manager.process_student_response("s-hints", "x + 3 = 28", mathematically_valid=False)
    assert r1.current_state == TutoringState.WAITING_FOR_CORRECTION
    assert session.hint_level == 1
    assert session.attempt_count == 1
    assert session.current_learning_objective == "Divide both sides by 2"

    r2 = manager.process_student_response("s-hints", "x + 3 = 12", mathematically_valid=False)
    assert r2.current_state == TutoringState.WAITING_FOR_CORRECTION
    assert session.hint_level == 2
    assert session.attempt_count == 2

    r3 = manager.process_student_response(
        "s-hints",
        "x + 3 = 7",
        mathematically_valid=True,
        corrected_expression="x + 3 = 7",
        next_objective="Subtract 3 from both sides",
    )
    assert r3.current_state == TutoringState.WAITING_FOR_NEXT_STEP
    assert session.hint_level == 0
    assert session.attempt_count == 3


def test_session_completion_is_terminal():
    """Once COMPLETED, no further transitions are allowed."""
    manager = SessionManager()
    session = manager.create_session(_sample_question(), _sample_steps(), session_id="s-done")
    manager.record_error_diagnosis("s-done", _sample_diagnosis())

    manager.process_student_response(
        "s-done",
        "x = 4",
        mathematically_valid=True,
        corrected_expression="x = 4",
        is_final_answer=True,
    )

    assert session.current_state == TutoringState.COMPLETED
    assert session.is_completed is True

    with pytest.raises(InvalidStateTransitionError):
        manager.transition_to("s-done", TutoringState.WAITING_FOR_CORRECTION)
