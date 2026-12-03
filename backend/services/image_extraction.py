"""Image preprocessing (Pillow) and handwriting extraction service."""

from io import BytesIO
from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError

from backend.models.session_models import (
    ExtractedQuestion,
    StepValidationStatus,
    StudentStep,
)
from backend.services.ai_provider import (
    AIProvider,
    ImageExtractionResult,
    UnconfiguredAIProvider,
)


class ImageValidationError(ValueError):
    """Raised when an uploaded image is empty, oversized, or unreadable."""


class ImageExtractionService:
    """Preprocesses handwritten images with Pillow and extracts verbatim math."""

    def __init__(
        self,
        provider: AIProvider | None = None,
        max_image_size_mb: int = 5,
        confidence_threshold: float = 0.75,
    ) -> None:
        self.provider = provider or UnconfiguredAIProvider()
        self.max_image_bytes = max_image_size_mb * 1024 * 1024
        self.confidence_threshold = confidence_threshold

    def preprocess_image(self, image_bytes: bytes) -> bytes:
        """Validate, normalize orientation, resize if needed, and enhance contrast."""
        if not image_bytes:
            raise ImageValidationError("Uploaded image is empty.")
        if len(image_bytes) > self.max_image_bytes:
            raise ImageValidationError(
                f"Image exceeds maximum allowed size of {self.max_image_bytes // (1024 * 1024)} MB."
            )

        try:
            with Image.open(BytesIO(image_bytes)) as img:
                img.verify()
            with Image.open(BytesIO(image_bytes)) as img:
                normalized = ImageOps.exif_transpose(img).convert("RGB")
                max_dim = 2048
                if max(normalized.size) > max_dim:
                    normalized.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                enhanced = ImageEnhance.Contrast(normalized).enhance(1.15)
                out_buffer = BytesIO()
                enhanced.save(out_buffer, format="PNG")
                return out_buffer.getvalue()
        except (UnidentifiedImageError, OSError) as exc:
            raise ImageValidationError("Uploaded file is not a valid image.") from exc

    async def extract(
        self,
        image_bytes: bytes,
        solution_image_bytes: bytes | None = None,
    ) -> ImageExtractionResult:
        """Preprocess image(s) and extract question + verbatim student steps via AIProvider."""
        processed_primary = self.preprocess_image(image_bytes)
        processed_solution = (
            self.preprocess_image(solution_image_bytes)
            if solution_image_bytes is not None
            else None
        )
        result = await self.provider.extract_from_image(
            processed_primary,
            mime_type="image/png",
            solution_image_bytes=processed_solution,
            solution_mime_type="image/png",
        )

        # Flag clarification if overall confidence or any step confidence is below threshold
        low_conf_steps = [
            step.expression
            for step in result.steps
            if step.is_uncertain or step.confidence < self.confidence_threshold
        ]
        if low_conf_steps or result.uncertain_expressions or result.overall_confidence < self.confidence_threshold:
            merged_uncertain = list(dict.fromkeys([*result.uncertain_expressions, *low_conf_steps]))
            result = result.model_copy(
                update={
                    "uncertain_expressions": merged_uncertain,
                    "needs_clarification": True,
                }
            )

        return result

    def to_domain_models(
        self,
        extraction: ImageExtractionResult,
    ) -> tuple[ExtractedQuestion, tuple[StudentStep, ...]]:
        """Convert extraction output into immutable domain models without altering text."""
        question = ExtractedQuestion(
            original_question=extraction.original_question,
            detected_topic=extraction.detected_topic,
            detected_problem_type=extraction.detected_problem_type,
            extraction_confidence=extraction.overall_confidence,
            uncertain_expressions=tuple(extraction.uncertain_expressions),
        )
        steps = tuple(
            StudentStep(
                step_number=step.step_number,
                original_expression=step.expression,
                extraction_confidence=step.confidence,
                validation_status=(
                    StepValidationStatus.UNCERTAIN
                    if (step.is_uncertain or step.confidence < self.confidence_threshold)
                    else StepValidationStatus.PENDING
                ),
            )
            for step in sorted(extraction.steps, key=lambda s: s.step_number)
        )
        return question, steps
