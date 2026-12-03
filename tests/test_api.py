"""Integration tests for Stage 7 FastAPI endpoints using mocked AI providers."""

from io import BytesIO
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.routes import get_ai_provider
from backend.config import Settings, get_settings
from backend.main import app
from backend.models.session_models import ErrorCategory, ProblemType, TopicType
from backend.services.ai_provider import (
    DiagnosisLLMOutput,
    ImageExtractionResult,
    MockAIProvider,
    RawExtractedStep,
    TutoringLLMOutput,
)


def _png_bytes() -> bytes:
    img = Image.new("RGB", (100, 60), color=(255, 255, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _mock_provider() -> MockAIProvider:
    return MockAIProvider(
        extraction_result=ImageExtractionResult(
            original_question="2(x + 3) = 14",
            detected_topic=TopicType.LINEAR_EQUATIONS,
            detected_problem_type=ProblemType.SUBSTITUTION,
            overall_confidence=0.95,
            steps=[
                RawExtractedStep(step_number=1, expression="x + 3 = 14", confidence=0.95),
            ],
        ),
        diagnosis_result=DiagnosisLLMOutput(
            detected_method="balancing_equations",
            first_incorrect_step=1,
            error_category=ErrorCategory.DISTRIBUTION,
            mathematical_explanation="Dividing the left side by 2 requires dividing 14 by 2 as well.",
            related_concept="Balancing equations",
            initial_teaching_question="What should happen to 14 when you divide the left side by 2?",
        ),
        tutoring_result=TutoringLLMOutput(
            feedback="Good thinking!",
            understood_concept=True,
            next_objective="Subtract 3 from both sides to isolate x",
            next_question="Now subtract 3 from both sides. What do you get?",
        ),
    )


def test_analyze_rejects_bad_mime_empty_and_unconfigured():
    """Validate MIME checks, empty image rejection, and 503 when AI is unconfigured."""
    app.dependency_overrides.clear()
    client = TestClient(app)

    bad_mime = client.post(
        "/api/analyze",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_mime.status_code == 415

    empty_img = client.post(
        "/api/analyze",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_img.status_code == 400

    app.dependency_overrides[get_settings] = lambda: Settings(ai_api_key="")
    try:
        unconfigured = client.post(
            "/api/analyze",
            files={"file": ("work.png", _png_bytes(), "image/png")},
        )
        assert unconfigured.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_session_not_found_returns_404():
    """Unknown session_id returns 404 on GET and POST turn."""
    client = TestClient(app)
    assert client.get("/api/sessions/missing-id").status_code == 404
    res = client.post(
        "/api/sessions/missing-id/turn",
        json={"student_response": "x = 4"},
    )
    assert res.status_code == 404


def test_full_api_tutoring_workflow():
    """End-to-end API flow: analyze -> conceptual turn -> wrong math -> valid step -> final -> get."""
    app.dependency_overrides[get_ai_provider] = _mock_provider
    try:
        client = TestClient(app)

        # 1. Analyze uploaded image
        analyze_res = client.post(
            "/api/analyze",
            files={"file": ("attempt.png", _png_bytes(), "image/png")},
        )
        assert analyze_res.status_code == 201
        data = analyze_res.json()
        session_id = data["session_id"]
        assert data["current_state"] == "WAITING_FOR_CORRECTION"
        assert data["original_question"] == "2(x + 3) = 14"
        assert data["original_student_steps"] == [{"step_number": 1, "expression": "x + 3 = 14"}]
        # Ensure internal diagnosis/credentials are not exposed
        assert "error_diagnosis" not in data
        assert "ai_api_key" not in data

        # 2. Conceptual response does not advance
        turn1 = client.post(
            f"/api/sessions/{session_id}/turn",
            json={"student_response": "We should divide both sides by 2."},
        )
        assert turn1.status_code == 200
        assert turn1.json()["is_mathematically_correct"] is False
        assert turn1.json()["current_state"] == "WAITING_FOR_CORRECTION"

        # 3. Wrong mathematical response increments hint_level
        turn2 = client.post(
            f"/api/sessions/{session_id}/turn",
            json={"student_response": "x + 3 = 28"},
        )
        assert turn2.status_code == 200
        assert turn2.json()["is_mathematically_correct"] is False
        assert turn2.json()["hint_level"] == 1

        # 4. Valid intermediate mathematical step
        turn3 = client.post(
            f"/api/sessions/{session_id}/turn",
            json={"student_response": "x + 3 = 7"},
        )
        assert turn3.status_code == 200
        assert turn3.json()["is_mathematically_correct"] is True
        assert turn3.json()["current_state"] == "WAITING_FOR_NEXT_STEP"
        assert turn3.json()["current_mathematical_expression"] == "x + 3 = 7"

        # 5. Valid final answer completes session
        turn4 = client.post(
            f"/api/sessions/{session_id}/turn",
            json={"student_response": "x = 4"},
        )
        assert turn4.status_code == 200
        assert turn4.json()["is_completed"] is True
        assert turn4.json()["current_state"] == "COMPLETED"

        # 6. GET session state reflects completion
        state_res = client.get(f"/api/sessions/{session_id}")
        assert state_res.status_code == 200
        state_data = state_res.json()
        assert state_data["is_completed"] is True
        assert len(state_data["verified_steps"]) == 2
        assert len(state_data["conversation_history"]) > 0

        # 7. Further turns on completed session return 409 Conflict
        turn_after = client.post(
            f"/api/sessions/{session_id}/turn",
            json={"student_response": "x = 4"},
        )
        assert turn_after.status_code == 409
    finally:
        app.dependency_overrides.clear()


def test_analyze_with_optional_chapter_and_mid_session_recovery():
    """Optional chapter/question_text and mid-session GET recovery work seamlessly."""
    app.dependency_overrides[get_ai_provider] = _mock_provider
    try:
        client = TestClient(app)

        analyze_res = client.post(
            "/api/analyze",
            files={"file": ("attempt.png", _png_bytes(), "image/png")},
            data={"question_text": "2(x + 3) = 14", "chapter": "linear_equations"},
        )
        assert analyze_res.status_code == 201
        session_id = analyze_res.json()["session_id"]

        # Request a hint
        hint_res = client.post(
            f"/api/sessions/{session_id}/turn",
            json={"student_response": "Can I get a hint?", "response_type": "hint_request"},
        )
        assert hint_res.status_code == 200
        assert hint_res.json()["hint_level"] == 1

        # Simulate page refresh recovery via GET /api/sessions/{session_id}
        recovered = client.get(f"/api/sessions/{session_id}")
        assert recovered.status_code == 200
        rec_data = recovered.json()
        assert rec_data["session_id"] == session_id
        assert rec_data["is_completed"] is False
        assert rec_data["hint_level"] == 1
        assert len(rec_data["conversation_history"]) >= 3
    finally:
        app.dependency_overrides.clear()


def test_analyze_uncertain_handwriting_and_unsupported_topic():
    """Uncertain handwriting triggers NEEDS_CLARIFICATION; out-of-scope triggers UNSUPPORTED."""
    uncertain_provider = MockAIProvider(
        extraction_result=ImageExtractionResult(
            original_question="2x + ? = 10",
            detected_topic=TopicType.LINEAR_EQUATIONS,
            detected_problem_type=ProblemType.SUBSTITUTION,
            overall_confidence=0.5,
            steps=[RawExtractedStep(step_number=1, expression="2x = ?", confidence=0.4, is_uncertain=True)],
            needs_clarification=True,
        )
    )
    app.dependency_overrides[get_ai_provider] = lambda: uncertain_provider
    try:
        client = TestClient(app)
        res = client.post("/api/analyze", files={"file": ("blur.png", _png_bytes(), "image/png")})
        assert res.status_code == 201
        assert res.json()["current_state"] == "NEEDS_CLARIFICATION"
        assert res.json()["clarification_required"] is True
    finally:
        app.dependency_overrides.clear()

    unsupported_provider = MockAIProvider(
        extraction_result=ImageExtractionResult(
            original_question="sin(x) = 1/2",
            detected_topic=TopicType.UNSUPPORTED,
            detected_problem_type=ProblemType.UNSUPPORTED,
            overall_confidence=0.95,
            steps=[],
        )
    )
    app.dependency_overrides[get_ai_provider] = lambda: unsupported_provider
    try:
        client = TestClient(app)
        res = client.post("/api/analyze", files={"file": ("trig.png", _png_bytes(), "image/png")})
        assert res.status_code == 201
        assert res.json()["current_state"] == "UNSUPPORTED"
    finally:
        app.dependency_overrides.clear()


def test_analyze_written_answer_without_image():
    """Option 2: Students can submit a typed question and written steps without an image."""
    app.dependency_overrides[get_ai_provider] = _mock_provider
    try:
        client = TestClient(app)
        res = client.post(
            "/api/analyze",
            data={
                "question_text": "2(x + 3) = 14",
                "written_steps": "x + 3 = 14\nx = 11",
                "chapter": "linear_equations",
            },
        )
        assert res.status_code == 201
        data = res.json()
        assert data["original_question"] == "2(x + 3) = 14"
        assert len(data["original_student_steps"]) == 2
        assert data["current_state"] == "WAITING_FOR_CORRECTION"
    finally:
        app.dependency_overrides.clear()


def test_analyze_two_images_question_and_solution():
    """Students can upload both a question image and a written solution image."""
    app.dependency_overrides[get_ai_provider] = _mock_provider
    try:
        client = TestClient(app)
        res = client.post(
            "/api/analyze",
            files={
                "question_file": ("question.png", _png_bytes(), "image/png"),
                "solution_file": ("solution.png", _png_bytes(), "image/png"),
            },
        )
        assert res.status_code == 201
        data = res.json()
        assert data["original_question"] == "2(x + 3) = 14"
        assert data["current_state"] == "WAITING_FOR_CORRECTION"
    finally:
        app.dependency_overrides.clear()
