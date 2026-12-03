"""Unit tests for Stage 5: Image Extraction and First Error Detection with mocked AI."""

import asyncio
from io import BytesIO
from PIL import Image
import pytest

from backend.models.session_models import (
    ErrorCategory,
    ExtractedQuestion,
    ProblemType,
    StepValidationStatus,
    StudentStep,
    TopicType,
)
from backend.services.ai_provider import (
    AIProviderUnavailableError,
    DiagnosisLLMOutput,
    ImageExtractionResult,
    MockAIProvider,
    RawExtractedStep,
    UnconfiguredAIProvider,
)
from backend.services.error_detection import ErrorDetectionService
from backend.services.image_extraction import ImageExtractionService, ImageValidationError


def _make_png_bytes(width: int = 120, height: int = 80) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_unconfigured_provider_fails_explicitly():
    """Unconfigured provider must raise AIProviderUnavailableError, never fabricate."""
    provider = UnconfiguredAIProvider()
    with pytest.raises(AIProviderUnavailableError):
        asyncio.run(provider.extract_from_image(b"dummy"))


def test_image_extraction_rejects_invalid_and_oversized_images():
    """Empty, corrupt, or oversized files raise ImageValidationError."""
    service = ImageExtractionService(provider=MockAIProvider(), max_image_size_mb=1)

    with pytest.raises(ImageValidationError):
        service.preprocess_image(b"")

    with pytest.raises(ImageValidationError):
        service.preprocess_image(b"not-an-image")

    with pytest.raises(ImageValidationError):
        service.preprocess_image(b"x" * (2 * 1024 * 1024))


def test_image_extraction_preserves_verbatim_steps_and_flags_uncertainty():
    """Verbatim handwriting is preserved; low-confidence steps trigger clarification."""
    mock_result = ImageExtractionResult(
        original_question="2(x + 3) = 14",
        detected_topic=TopicType.LINEAR_EQUATIONS,
        detected_problem_type=ProblemType.SUBSTITUTION,
        overall_confidence=0.92,
        steps=[
            RawExtractedStep(step_number=1, expression="x + 3 = 14", confidence=0.95, symbols=["x", "+"]),
            RawExtractedStep(step_number=2, expression="x = 1?", confidence=0.55, is_uncertain=True),
        ],
        mathematical_symbols=["x", "+", "="],
    )
    service = ImageExtractionService(provider=MockAIProvider(extraction_result=mock_result))
    extracted = asyncio.run(service.extract(_make_png_bytes()))

    assert extracted.needs_clarification is True
    assert "x = 1?" in extracted.uncertain_expressions

    question, steps = service.to_domain_models(extracted)
    assert question.original_question == "2(x + 3) = 14"
    assert steps[0].original_expression == "x + 3 = 14"
    assert steps[0].validation_status == StepValidationStatus.PENDING
    assert steps[1].validation_status == StepValidationStatus.UNCERTAIN


def test_error_detection_uses_sympy_and_prevents_unjustified_ai_override():
    """Stage 4 SymPy catches step 1 error; AI cannot override without explicit reason."""
    question = ExtractedQuestion(
        original_question="x^2 - 5x + 6 = 0",
        detected_topic=TopicType.QUADRATIC_EQUATIONS,
        detected_problem_type=ProblemType.FACTORIZATION,
        extraction_confidence=0.95,
    )
    steps = (
        StudentStep(step_number=1, original_expression="(x + 2)(x - 3) = 0", extraction_confidence=0.95),
        StudentStep(step_number=2, original_expression="x = -2, x = 3", extraction_confidence=0.95),
    )
    # Mock AI mistakenly points to step 2 without override_reason
    mock_diag = DiagnosisLLMOutput(
        detected_method="factorization",
        first_incorrect_step=2,
        error_category=ErrorCategory.ALGEBRAIC_SIGN,
        mathematical_explanation="The factors should multiply to +6 and add to -5.",
        related_concept="Splitting the middle term",
        initial_teaching_question="What do (+2) and (-3) add up to?",
    )
    service = ErrorDetectionService(provider=MockAIProvider(diagnosis_result=mock_diag))
    result = asyncio.run(service.diagnose(question, steps))

    assert result.status == "error_found"
    assert result.diagnosis is not None
    # Authoritative SymPy step 1 is preserved over AI's step 2
    assert result.diagnosis.first_incorrect_step == 1


def test_error_detection_recognizes_valid_alternative_method():
    """Valid elimination steps are accepted as all_valid."""
    question = ExtractedQuestion(
        original_question="2x + y = 7, x - y = 2",
        detected_topic=TopicType.LINEAR_EQUATIONS,
        detected_problem_type=ProblemType.ELIMINATION,
        extraction_confidence=0.95,
    )
    steps = (
        StudentStep(step_number=1, original_expression="3x = 9", extraction_confidence=0.95),
        StudentStep(step_number=2, original_expression="x = 3", extraction_confidence=0.95),
    )
    mock_diag = DiagnosisLLMOutput(
        detected_method="elimination",
        first_incorrect_step=None,
        error_category=ErrorCategory.OTHER,
        mathematical_explanation="All steps are valid.",
        related_concept="Elimination method",
        initial_teaching_question="Great work! What is y?",
    )
    service = ErrorDetectionService(provider=MockAIProvider(diagnosis_result=mock_diag))
    result = asyncio.run(service.diagnose(question, steps))

    assert result.status == "all_valid"
    assert result.diagnosis is None


def test_error_detection_requests_clarification_and_rejects_unsupported_topics():
    """Ambiguous handwriting triggers clarification; unsupported topics are rejected."""
    service = ErrorDetectionService(provider=MockAIProvider())

    ambig_q = ExtractedQuestion(
        original_question="x + 2 = 5",
        detected_topic=TopicType.LINEAR_EQUATIONS,
        extraction_confidence=0.6,
        uncertain_expressions=("x + ?",),
    )
    res_ambig = asyncio.run(service.diagnose(ambig_q, ()))
    assert res_ambig.status == "needs_clarification"

    unsup_q = ExtractedQuestion(
        original_question="sin^2(x) + cos^2(x) = 1",
        detected_topic=TopicType.UNSUPPORTED,
        extraction_confidence=0.95,
    )
    res_unsup = asyncio.run(service.diagnose(unsup_q, ()))
    assert res_unsup.status == "unsupported"
