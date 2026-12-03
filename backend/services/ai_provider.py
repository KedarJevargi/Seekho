"""Provider-independent AI interface, structured output schemas, Gemini adapter, and mock/fallback providers.

To activate a real AI provider, configure environment variables in `.env`:
    AI_PROVIDER=gemini
    AI_API_KEY=<your_api_key>
    AI_MODEL=gemini-2.5-flash
"""

from abc import ABC, abstractmethod
import base64
import json
import httpx
from pydantic import BaseModel, Field

from backend.models.session_models import (
    ErrorCategory,
    ExtractedQuestion,
    ProblemType,
    StudentStep,
    TopicType,
)


class AIProviderError(RuntimeError):
    """Base error raised when an AI provider call fails."""


class AIProviderUnavailableError(AIProviderError):
    """Raised when no real AI provider is configured or reachable."""


class RawExtractedStep(BaseModel):
    """Single handwritten step extracted from a student's image."""

    step_number: int = Field(..., ge=1)
    expression: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    symbols: list[str] = Field(default_factory=list)
    is_uncertain: bool = False


class ImageExtractionResult(BaseModel):
    """Structured output from image and mathematical extraction."""

    original_question: str = Field(..., min_length=1)
    detected_topic: TopicType = TopicType.UNSUPPORTED
    detected_problem_type: ProblemType | str = ProblemType.UNSUPPORTED
    overall_confidence: float = Field(..., ge=0.0, le=1.0)
    steps: list[RawExtractedStep] = Field(default_factory=list)
    mathematical_symbols: list[str] = Field(default_factory=list)
    diagram_info: str | None = None
    uncertain_expressions: list[str] = Field(default_factory=list)
    needs_clarification: bool = False


class DiagnosisLLMOutput(BaseModel):
    """Structured pedagogical diagnosis returned by the AI reasoning layer."""

    detected_method: str = Field(..., min_length=1)
    first_incorrect_step: int | None = Field(default=None, ge=1)
    error_category: ErrorCategory | str = ErrorCategory.OTHER
    mathematical_explanation: str = Field(..., min_length=1)
    related_concept: str = Field(..., min_length=1)
    initial_teaching_question: str = Field(..., min_length=1)
    override_reason: str | None = None


class TutoringLLMOutput(BaseModel):
    """Structured pedagogical phrasing returned by the AI tutoring layer.

    Note: The LLM cannot set session completion or override SymPy math validation.
    """

    feedback: str = Field(..., min_length=1)
    understood_concept: bool = False
    next_objective: str | None = None
    next_question: str = Field(..., min_length=1)


class AIProvider(ABC):
    """Abstract interface for vision extraction and mathematical diagnosis."""

    @abstractmethod
    async def extract_from_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/png",
        solution_image_bytes: bytes | None = None,
        solution_mime_type: str = "image/png",
    ) -> ImageExtractionResult:
        """Extract the original question and verbatim student steps from one or two images."""

    @abstractmethod
    async def diagnose_steps(
        self,
        question: ExtractedQuestion,
        steps: tuple[StudentStep, ...],
        deterministic_findings: list[dict],
    ) -> DiagnosisLLMOutput:
        """Analyze student steps alongside deterministic SymPy findings."""

    @abstractmethod
    async def generate_tutoring_guidance(
        self,
        context: dict,
    ) -> TutoringLLMOutput:
        """Generate Socratic feedback, concept evaluation, and next single question."""


class UnconfiguredAIProvider(AIProvider):
    """Default provider used when no AI_API_KEY is configured.

    Explicitly fails rather than fabricating successful AI responses.
    """

    async def extract_from_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/png",
        solution_image_bytes: bytes | None = None,
        solution_mime_type: str = "image/png",
    ) -> ImageExtractionResult:
        raise AIProviderUnavailableError(
            "No AI provider configured. Set AI_PROVIDER, AI_API_KEY, and AI_MODEL in .env."
        )

    async def diagnose_steps(
        self,
        question: ExtractedQuestion,
        steps: tuple[StudentStep, ...],
        deterministic_findings: list[dict],
    ) -> DiagnosisLLMOutput:
        raise AIProviderUnavailableError(
            "No AI provider configured. Set AI_PROVIDER, AI_API_KEY, and AI_MODEL in .env."
        )

    async def generate_tutoring_guidance(
        self,
        context: dict,
    ) -> TutoringLLMOutput:
        raise AIProviderUnavailableError(
            "No AI provider configured. Set AI_PROVIDER, AI_API_KEY, and AI_MODEL in .env."
        )


class GeminiAIProvider(AIProvider):
    """Google Gemini REST adapter using httpx with structured JSON outputs."""

    _BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self._api_key = api_key
        self._model = model or "gemini-2.5-flash"

    async def _call_gemini(self, parts: list[dict], system_instruction: str) -> dict:
        url = f"{self._BASE_URL}/{self._model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise AIProviderUnavailableError("Unable to reach Gemini API.") from exc

        if resp.status_code in (401, 403):
            raise AIProviderUnavailableError("Invalid or unauthorized Gemini API key.")
        if resp.status_code >= 400:
            raise AIProviderError(f"Gemini API returned status {resp.status_code}.")

        try:
            body = resp.json()
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise AIProviderError("Gemini API returned an unexpected response structure.") from exc

    async def extract_from_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/png",
        solution_image_bytes: bytes | None = None,
        solution_mime_type: str = "image/png",
    ) -> ImageExtractionResult:
        system_prompt = (
            "You are a precise mathematics OCR assistant for CBSE Class 10. "
            "Extract the original question and the student's ordered handwritten steps VERBATIM. "
            "NEVER silently correct mathematical errors in handwriting. "
            "Use standard ASCII math syntax where possible (e.g. x^2, sqrt(2), =). "
            "Allowed detected_topic values: linear_equations, quadratic_equations, arithmetic_progressions, unsupported. "
            "Allowed detected_problem_type values: substitution, elimination, factorization, quadratic_formula, "
            "nature_of_roots, ap_parameters, ap_nth_term, ap_sum, unsupported. "
            "Return ONLY JSON matching keys: original_question (string), detected_topic, detected_problem_type, "
            "overall_confidence (0..1), steps (array of {step_number, expression, confidence, symbols, is_uncertain}), "
            "mathematical_symbols (string[]), diagram_info (string|null), uncertain_expressions (string[]), needs_clarification (bool)."
        )

        parts: list[dict] = []
        if solution_image_bytes is not None:
            parts.append({"text": "Image 1 is the QUESTION. Image 2 is the student's WRITTEN SOLUTION."})
            parts.append(
                {
                    "inlineData": {
                        "mimeType": mime_type,
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                }
            )
            parts.append(
                {
                    "inlineData": {
                        "mimeType": solution_mime_type,
                        "data": base64.b64encode(solution_image_bytes).decode("ascii"),
                    }
                }
            )
        else:
            parts.append({"text": "Extract the question and any handwritten steps from this image."})
            parts.append(
                {
                    "inlineData": {
                        "mimeType": mime_type,
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                }
            )

        raw = await self._call_gemini(parts, system_prompt)
        try:
            return ImageExtractionResult.model_validate(raw)
        except Exception as exc:
            raise AIProviderError("Extracted output failed schema validation.") from exc

    async def diagnose_steps(
        self,
        question: ExtractedQuestion,
        steps: tuple[StudentStep, ...],
        deterministic_findings: list[dict],
    ) -> DiagnosisLLMOutput:
        system_prompt = (
            "You are a CBSE Class 10 maths tutor diagnosing a student's work. "
            "Respect the deterministic SymPy findings provided; do not reveal the complete final solution. "
            "Generate ONE targeted conceptual teaching question for the first mistake. "
            "Allowed error_category values: arithmetic, algebraic_sign, distribution, transposition, "
            "formula_application, conceptual, other. "
            "Return ONLY JSON matching keys: detected_method, first_incorrect_step (int|null), "
            "error_category, mathematical_explanation, related_concept, initial_teaching_question, override_reason (string|null)."
        )
        prompt_data = {
            "original_question": question.original_question,
            "topic": question.detected_topic.value,
            "steps": [{"step_number": s.step_number, "expression": s.original_expression} for s in steps],
            "deterministic_findings": deterministic_findings,
        }
        raw = await self._call_gemini([{"text": json.dumps(prompt_data)}], system_prompt)
        try:
            return DiagnosisLLMOutput.model_validate(raw)
        except Exception as exc:
            raise AIProviderError("Diagnosis output failed schema validation.") from exc

    async def generate_tutoring_guidance(self, context: dict) -> TutoringLLMOutput:
        system_prompt = (
            "You are a Socratic CBSE Class 10 maths tutor. "
            "Ask ONE question at a time, never reveal the complete solution, and distinguish "
            "conceptual understanding from writing the actual mathematical step. "
            "Return ONLY JSON matching keys: feedback, understood_concept (bool), next_objective (string|null), next_question."
        )
        raw = await self._call_gemini([{"text": json.dumps(context)}], system_prompt)
        try:
            return TutoringLLMOutput.model_validate(raw)
        except Exception as exc:
            raise AIProviderError("Tutoring output failed schema validation.") from exc


class MockAIProvider(AIProvider):
    """Deterministic mock AI provider for automated unit and integration tests."""

    def __init__(
        self,
        extraction_result: ImageExtractionResult | None = None,
        diagnosis_result: DiagnosisLLMOutput | None = None,
        tutoring_result: TutoringLLMOutput | None = None,
        raise_error: Exception | None = None,
    ) -> None:
        self._extraction_result = extraction_result
        self._diagnosis_result = diagnosis_result
        self._tutoring_result = tutoring_result
        self._raise_error = raise_error

    async def extract_from_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/png",
        solution_image_bytes: bytes | None = None,
        solution_mime_type: str = "image/png",
    ) -> ImageExtractionResult:
        if self._raise_error is not None:
            raise self._raise_error
        if self._extraction_result is None:
            raise AIProviderError("MockAIProvider has no scripted extraction_result.")
        return self._extraction_result

    async def diagnose_steps(
        self,
        question: ExtractedQuestion,
        steps: tuple[StudentStep, ...],
        deterministic_findings: list[dict],
    ) -> DiagnosisLLMOutput:
        if self._raise_error is not None:
            raise self._raise_error
        if self._diagnosis_result is None:
            raise AIProviderError("MockAIProvider has no scripted diagnosis_result.")
        return self._diagnosis_result

    async def generate_tutoring_guidance(
        self,
        context: dict,
    ) -> TutoringLLMOutput:
        if self._raise_error is not None:
            raise self._raise_error
        if self._tutoring_result is None:
            raise AIProviderError("MockAIProvider has no scripted tutoring_result.")
        return self._tutoring_result
