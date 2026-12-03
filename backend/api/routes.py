"""FastAPI endpoints for health, image analysis, and interactive tutoring.

Note: Sessions are stored in memory for the prototype and are temporary;
they do not persist across backend restarts.
"""

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from backend.config import Settings, get_settings
from backend.models.schemas import (
    AnalyzeResponse,
    HealthResponse,
    SessionStateResponse,
    StudentVisibleStep,
    TurnRequest,
    TurnResponse,
)
from backend.models.session_models import (
    TopicType,
    TutoringSession,
    TutoringState,
    VerifiedStep,
)
from backend.services.ai_provider import (
    AIProvider,
    AIProviderError,
    AIProviderUnavailableError,
    GeminiAIProvider,
    ImageExtractionResult,
    RawExtractedStep,
    UnconfiguredAIProvider,
)
from backend.services.error_detection import ErrorDetectionService
from backend.services.image_extraction import (
    ImageExtractionService,
    ImageValidationError,
)
from backend.services.session_manager import (
    InvalidStateTransitionError,
    SessionManager,
    SessionNotFoundError,
)
from backend.services.tutoring import TutoringService

router = APIRouter(prefix="/api", tags=["tutor"])

ALLOWED_IMAGE_MIME_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/webp",
        "image/bmp",
        "image/tiff",
    }
)

# Temporary in-memory session store (cleared on backend restart)
_session_manager = SessionManager()


def get_session_manager() -> SessionManager:
    """Return the in-memory session manager instance."""
    return _session_manager


def get_ai_provider(settings: Settings = Depends(get_settings)) -> AIProvider:
    """Return the configured AI provider, or UnconfiguredAIProvider if no key is set."""
    if settings.ai_provider.strip().lower() == "gemini" and settings.ai_api_key.strip():
        return GeminiAIProvider(
            api_key=settings.ai_api_key.strip(),
            model=settings.ai_model.strip() or "gemini-2.5-flash",
        )
    return UnconfiguredAIProvider()


async def _read_validated_image(upload: UploadFile, settings: Settings) -> bytes:
    """Validate MIME type and size of an uploaded image and return its bytes."""
    if not upload.content_type or upload.content_type.lower() not in ALLOWED_IMAGE_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported file type. Please upload a PNG, JPEG, or WebP image.",
        )
    image_bytes = await upload.read()
    max_bytes = settings.max_image_size_mb * 1024 * 1024
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Uploaded image exceeds the {settings.max_image_size_mb} MB limit.",
        )
    return image_bytes


def _visible_original_steps(session: TutoringSession) -> list[StudentVisibleStep]:
    return [
        StudentVisibleStep(step_number=s.step_number, expression=s.original_expression)
        for s in session.original_student_steps
    ]


def _visible_verified_steps(session: TutoringSession) -> list[StudentVisibleStep]:
    return [
        StudentVisibleStep(step_number=s.step_number, expression=s.expression)
        for s in session.verified_steps
    ]


@router.get("/health", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service health and supported CBSE Class 10 topics."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
    )


@router.post("/analyze", response_model=AnalyzeResponse, status_code=status.HTTP_201_CREATED)
async def analyze_solution(
    question_file: UploadFile | None = File(default=None),
    solution_file: UploadFile | None = File(default=None),
    file: UploadFile | None = File(default=None),
    question_text: str | None = Form(default=None),
    written_steps: str | None = Form(default=None),
    chapter: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
    session_manager: SessionManager = Depends(get_session_manager),
    ai_provider: AIProvider = Depends(get_ai_provider),
) -> AnalyzeResponse:
    """Validate uploaded question/solution images (or typed work), diagnose first error, and start a session."""
    detector = ErrorDetectionService(provider=ai_provider)
    tutor = TutoringService(session_manager=session_manager, provider=ai_provider)

    has_q_img = question_file is not None and bool(question_file.filename)
    has_s_img = solution_file is not None and bool(solution_file.filename)
    has_single_img = file is not None and bool(file.filename)

    try:
        if has_q_img or has_s_img or has_single_img:
            extractor = ImageExtractionService(
                provider=ai_provider,
                max_image_size_mb=settings.max_image_size_mb,
            )
            if has_q_img and has_s_img:
                assert question_file is not None and solution_file is not None
                q_bytes = await _read_validated_image(question_file, settings)
                s_bytes = await _read_validated_image(solution_file, settings)
                extraction = await extractor.extract(q_bytes, solution_image_bytes=s_bytes)
            else:
                single_upload = question_file if has_q_img else (solution_file if has_s_img else file)
                assert single_upload is not None
                img_bytes = await _read_validated_image(single_upload, settings)
                extraction = await extractor.extract(img_bytes)

            updates: dict = {}
            if question_text and question_text.strip():
                updates["original_question"] = question_text.strip()
            if chapter and chapter.strip():
                try:
                    updates["detected_topic"] = TopicType(chapter.strip())
                except ValueError:
                    pass
            if updates:
                extraction = extraction.model_copy(update=updates)
        else:
            if not question_text or not question_text.strip():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Please upload an image or enter your maths question.",
                )
            detected_topic = TopicType.UNSUPPORTED
            if chapter and chapter.strip():
                try:
                    detected_topic = TopicType(chapter.strip())
                except ValueError:
                    pass

            step_lines = [
                line.strip()
                for line in (written_steps or "").splitlines()
                if line.strip()
            ]
            extraction = ImageExtractionResult(
                original_question=question_text.strip(),
                detected_topic=detected_topic,
                overall_confidence=1.0,
                steps=[
                    RawExtractedStep(step_number=idx, expression=expr, confidence=1.0)
                    for idx, expr in enumerate(step_lines, start=1)
                ],
            )
            extractor = ImageExtractionService(provider=ai_provider)

        question, steps = extractor.to_domain_models(extraction)
        session = session_manager.create_session(
            original_question=question,
            original_student_steps=steps,
        )
        diag_result = await detector.diagnose(question, steps)
    except ImageValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except AIProviderUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI service is not configured or temporarily unavailable.",
        ) from exc
    except AIProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI service failed to process the uploaded image.",
        ) from exc

    clarification_required = False
    feedback = ""

    if diag_result.status == "needs_clarification":
        session_manager.transition_to(session.session_id, TutoringState.NEEDS_CLARIFICATION)
        clarification_required = True
        feedback = diag_result.clarification_message or "Please clarify the unclear handwriting."
    elif diag_result.status == "unsupported":
        session_manager.transition_to(session.session_id, TutoringState.UNSUPPORTED)
        feedback = diag_result.clarification_message or "This topic is outside the supported CBSE Class 10 scope."
    elif diag_result.status == "all_valid":
        session.verified_steps = [
            VerifiedStep(step_number=s.step_number, expression=s.original_expression)
            for s in steps
        ]
        if steps:
            session.current_mathematical_expression = steps[-1].original_expression
        session_manager.transition_to(session.session_id, TutoringState.COMPLETED)
        feedback = "Great work! All extracted mathematical steps appear valid."
    else:
        assert diag_result.diagnosis is not None
        first_err = diag_result.diagnosis.first_incorrect_step
        verified_prefix = [
            VerifiedStep(step_number=s.step_number, expression=s.original_expression)
            for s in steps
            if s.step_number < first_err
        ]
        tutor_intro = tutor.start_from_diagnosis(
            session_id=session.session_id,
            diagnosis=diag_result.diagnosis,
            verified_prefix=verified_prefix,
            learning_objective=diag_result.diagnosis.related_concept,
        )
        feedback = tutor_intro.feedback

    return AnalyzeResponse(
        session_id=session.session_id,
        current_state=session.current_state,
        topic=session.original_question.detected_topic,
        problem_type=str(session.original_question.detected_problem_type),
        original_question=session.original_question.original_question,
        original_student_steps=_visible_original_steps(session),
        verified_steps=_visible_verified_steps(session),
        current_mathematical_expression=session.current_mathematical_expression,
        current_learning_objective=session.current_learning_objective,
        feedback=feedback,
        clarification_required=clarification_required,
        is_completed=session.is_completed,
    )


@router.post("/sessions/{session_id}/turn", response_model=TurnResponse)
async def submit_student_turn(
    session_id: str,
    payload: TurnRequest,
    session_manager: SessionManager = Depends(get_session_manager),
    ai_provider: AIProvider = Depends(get_ai_provider),
) -> TurnResponse:
    """Process a student response, validate math, update state, and return tutor feedback."""
    try:
        session = session_manager.get(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tutoring session not found. Sessions are temporary and expire on server restart.",
        ) from exc

    if session.current_state in (TutoringState.COMPLETED, TutoringState.UNSUPPORTED):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Session is already in terminal state '{session.current_state.value}'.",
        )

    tutor = TutoringService(session_manager=session_manager, provider=ai_provider)
    try:
        tutor_resp = await tutor.handle_student_turn(session_id, payload.student_response)
    except InvalidStateTransitionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except AIProviderUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI service is not configured or temporarily unavailable.",
        ) from exc
    except AIProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI service failed to process your response.",
        ) from exc

    return TurnResponse(
        session_id=session.session_id,
        current_state=tutor_resp.current_state,
        feedback=tutor_resp.feedback,
        is_mathematically_correct=tutor_resp.is_mathematically_correct,
        clarification_required=tutor_resp.clarification_required,
        next_action=tutor_resp.next_action,
        verified_steps=_visible_verified_steps(session),
        current_mathematical_expression=session.current_mathematical_expression,
        current_learning_objective=session.current_learning_objective,
        hint_level=session.hint_level,
        is_completed=session.is_completed,
    )


@router.get("/sessions/{session_id}", response_model=SessionStateResponse)
async def get_session_state(
    session_id: str,
    session_manager: SessionManager = Depends(get_session_manager),
) -> SessionStateResponse:
    """Return current session state and student-visible progress."""
    try:
        session = session_manager.get(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Tutoring session not found. Sessions are temporary and expire on server restart.",
        ) from exc

    return SessionStateResponse(
        session_id=session.session_id,
        current_state=session.current_state,
        topic=session.original_question.detected_topic,
        original_question=session.original_question.original_question,
        original_student_steps=_visible_original_steps(session),
        verified_steps=_visible_verified_steps(session),
        current_mathematical_expression=session.current_mathematical_expression,
        current_learning_objective=session.current_learning_objective,
        hint_level=session.hint_level,
        attempt_count=session.attempt_count,
        conversation_history=session.conversation_history,
        is_completed=session.is_completed,
    )
