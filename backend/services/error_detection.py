"""First-incorrect-step detection combining Stage 4 SymPy validation and AI diagnosis."""

import re
from typing import Literal
from pydantic import BaseModel, Field

from backend.math_engine.arithmetic_prog import ArithmeticProgressionValidator
from backend.math_engine.linear_equations import LinearEquationsValidator
from backend.math_engine.parser import ValidationResult, ValidationStatus
from backend.math_engine.quadratic import QuadraticValidator
from backend.models.session_models import (
    ErrorDiagnosis,
    ExtractedQuestion,
    StepValidationStatus,
    StudentStep,
    TopicType,
)
from backend.services.ai_provider import AIProvider, UnconfiguredAIProvider
from backend.services.classification import ClassificationService


class StepFinding(BaseModel):
    """Deterministic validation finding for a single student step."""

    step_number: int
    expression: str
    validation_status: ValidationStatus
    is_valid: bool
    reason: str


class DiagnosisResult(BaseModel):
    """Structured output of the first-error detection pipeline."""

    status: Literal["error_found", "all_valid", "needs_clarification", "unsupported"]
    detected_method: str | None = None
    diagnosis: ErrorDiagnosis | None = None
    step_findings: list[StepFinding] = Field(default_factory=list)
    clarification_message: str | None = None


def _split_linear_system(question_text: str) -> list[str] | None:
    """Extract two equations from a linear system question if present."""
    parts = re.split(r";|,|\band\b", question_text, flags=re.IGNORECASE)
    eqs = [p.strip() for p in parts if "=" in p]
    return eqs if len(eqs) == 2 else None


class ErrorDetectionService:
    """Finds the first incorrect mathematical transition using SymPy + AI diagnosis."""

    def __init__(
        self,
        provider: AIProvider | None = None,
        classifier: ClassificationService | None = None,
    ) -> None:
        self.provider = provider or UnconfiguredAIProvider()
        self.classifier = classifier or ClassificationService()
        self._linear = LinearEquationsValidator()
        self._quadratic = QuadraticValidator()
        self._ap = ArithmeticProgressionValidator()

    def _validate_transition(
        self,
        topic: TopicType,
        original_question: str,
        prev_expr: str,
        curr_expr: str,
    ) -> ValidationResult:
        """Run the appropriate Stage 4 deterministic validator for a step transition."""
        if topic == TopicType.LINEAR_EQUATIONS:
            system_eqs = _split_linear_system(original_question)
            return self._linear.validate_step(
                prev_expr,
                curr_expr,
                context_equations=system_eqs,
            )
        if topic == TopicType.QUADRATIC_EQUATIONS:
            return self._quadratic.validate_step(
                prev_expr,
                curr_expr,
                original_equation=original_question,
            )
        if topic == TopicType.ARITHMETIC_PROGRESSIONS:
            return self._ap.validate_step(prev_expr, curr_expr)

        return ValidationResult(
            status=ValidationStatus.UNSUPPORTED,
            is_valid=False,
            reason="Unsupported topic.",
        )

    async def diagnose(
        self,
        question: ExtractedQuestion,
        steps: tuple[StudentStep, ...],
    ) -> DiagnosisResult:
        """Examine student steps sequentially to locate the first incorrect transition."""
        # 1. Request clarification if handwriting is ambiguous
        uncertain_steps = [s for s in steps if s.validation_status == StepValidationStatus.UNCERTAIN]
        if question.uncertain_expressions or uncertain_steps:
            uncertain_list = list(
                dict.fromkeys(
                    [*question.uncertain_expressions, *(s.original_expression for s in uncertain_steps)]
                )
            )
            return DiagnosisResult(
                status="needs_clarification",
                clarification_message=(
                    f"Some handwritten expressions are unclear: {', '.join(uncertain_list)}. "
                    "Please clarify them before we check your steps."
                ),
            )

        # 2. Enforce supported CBSE Class 10 scope
        cls_result = self.classifier.classify(question)
        if not cls_result.is_supported:
            return DiagnosisResult(
                status="unsupported",
                clarification_message=cls_result.message,
            )

        # 3. Run deterministic Stage 4 validation sequentially
        findings: list[StepFinding] = []
        first_det_error: int | None = None
        all_det_valid = len(steps) > 0

        prev_expr = question.original_question
        # For a 2-equation linear system, use the first equation as prev_expr if needed
        system_eqs = _split_linear_system(question.original_question)
        if question.detected_topic == TopicType.LINEAR_EQUATIONS and system_eqs:
            prev_expr = system_eqs[0]

        for step in steps:
            val_res = self._validate_transition(
                question.detected_topic,
                question.original_question,
                prev_expr,
                step.original_expression,
            )
            findings.append(
                StepFinding(
                    step_number=step.step_number,
                    expression=step.original_expression,
                    validation_status=val_res.status,
                    is_valid=val_res.is_valid,
                    reason=val_res.reason,
                )
            )
            if val_res.status == ValidationStatus.INVALID and first_det_error is None:
                first_det_error = step.step_number
                all_det_valid = False
                break
            if val_res.status != ValidationStatus.VALID:
                all_det_valid = False
            prev_expr = step.original_expression

        # 4. Call AI diagnosis for pedagogical explanation, concept, and teaching question
        llm_out = await self.provider.diagnose_steps(
            question=question,
            steps=steps,
            deterministic_findings=[f.model_dump() for f in findings],
        )

        # Prevent AI from overriding reliable deterministic validation without an explicit reason
        if first_det_error is not None:
            authoritative_step = (
                llm_out.first_incorrect_step
                if (llm_out.first_incorrect_step is not None and llm_out.override_reason)
                else first_det_error
            )
            diagnosis = ErrorDiagnosis(
                first_incorrect_step=authoritative_step,
                error_category=llm_out.error_category,
                mathematical_explanation=llm_out.mathematical_explanation,
                related_concept=llm_out.related_concept,
                initial_teaching_question=llm_out.initial_teaching_question,
            )
            return DiagnosisResult(
                status="error_found",
                detected_method=llm_out.detected_method,
                diagnosis=diagnosis,
                step_findings=findings,
            )

        if all_det_valid and not llm_out.override_reason:
            return DiagnosisResult(
                status="all_valid",
                detected_method=llm_out.detected_method,
                diagnosis=None,
                step_findings=findings,
            )

        if llm_out.first_incorrect_step is not None:
            diagnosis = ErrorDiagnosis(
                first_incorrect_step=llm_out.first_incorrect_step,
                error_category=llm_out.error_category,
                mathematical_explanation=llm_out.mathematical_explanation,
                related_concept=llm_out.related_concept,
                initial_teaching_question=llm_out.initial_teaching_question,
            )
            return DiagnosisResult(
                status="error_found",
                detected_method=llm_out.detected_method,
                diagnosis=diagnosis,
                step_findings=findings,
            )

        return DiagnosisResult(
            status="all_valid",
            detected_method=llm_out.detected_method,
            diagnosis=None,
            step_findings=findings,
        )
