"""Stage 10 QA End-to-End Test Suite across all three CBSE Class 10 topics."""

from io import BytesIO
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.routes import get_ai_provider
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
    img = Image.new("RGB", (140, 90), color=(255, 255, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# --- 1. Pair of Linear Equations in Two Variables ---


def test_qa_linear_correct_alternative_elimination_solution():
    """Valid elimination solution is accepted without forcing substitution."""
    provider = MockAIProvider(
        extraction_result=ImageExtractionResult(
            original_question="2x + y = 7, x - y = 2",
            detected_topic=TopicType.LINEAR_EQUATIONS,
            detected_problem_type=ProblemType.ELIMINATION,
            overall_confidence=0.96,
            steps=[
                RawExtractedStep(step_number=1, expression="3x = 9", confidence=0.95),
                RawExtractedStep(step_number=2, expression="x = 3", confidence=0.95),
            ],
        ),
        diagnosis_result=DiagnosisLLMOutput(
            detected_method="elimination",
            first_incorrect_step=None,
            error_category=ErrorCategory.OTHER,
            mathematical_explanation="All steps are valid.",
            related_concept="Elimination method",
            initial_teaching_question="All steps look great!",
        ),
    )
    app.dependency_overrides[get_ai_provider] = lambda: provider
    try:
        client = TestClient(app)
        res = client.post("/api/analyze", files={"file": ("lin_ok.png", _png_bytes(), "image/png")})
        assert res.status_code == 201
        data = res.json()
        assert data["current_state"] == "COMPLETED"
        assert data["is_completed"] is True
        assert len(data["verified_steps"]) == 2
    finally:
        app.dependency_overrides.clear()


def test_qa_linear_multiple_errors_identifies_first_and_completes_journey():
    """With multiple incorrect steps, identifies FIRST error, preserves original work, and guides to completion."""
    provider = MockAIProvider(
        extraction_result=ImageExtractionResult(
            original_question="2x + y = 7, x - y = 2",
            detected_topic=TopicType.LINEAR_EQUATIONS,
            detected_problem_type=ProblemType.SUBSTITUTION,
            overall_confidence=0.95,
            steps=[
                RawExtractedStep(step_number=1, expression="x = 2 - y", confidence=0.95),  # 1st error (sign)
                RawExtractedStep(step_number=2, expression="2(2 - y) + y = 7", confidence=0.95),  # 2nd error
            ],
        ),
        diagnosis_result=DiagnosisLLMOutput(
            detected_method="substitution",
            first_incorrect_step=1,
            error_category=ErrorCategory.ALGEBRAIC_SIGN,
            mathematical_explanation="Moving -y to the right side of x - y = 2 changes its sign to +y.",
            related_concept="Transposing terms",
            initial_teaching_question="In x - y = 2, what happens to the sign of -y when you move it to the right side?",
        ),
        tutoring_result=TutoringLLMOutput(
            feedback="Yes, moving -y changes it to +y!",
            understood_concept=True,
            next_objective="Substitute x = 2 + y into 2x + y = 7 and solve for x and y",
            next_question="Now substitute x = 2 + y into 2x + y = 7. What equation do you get?",
        ),
    )
    app.dependency_overrides[get_ai_provider] = lambda: provider
    try:
        client = TestClient(app)
        init = client.post("/api/analyze", files={"file": ("lin_err.png", _png_bytes(), "image/png")}).json()
        sid = init["session_id"]
        assert init["current_state"] == "WAITING_FOR_CORRECTION"
        assert len(init["original_student_steps"]) == 2

        # Conceptual understanding only -> must NOT advance
        c_res = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "It becomes positive +y."}).json()
        assert c_res["is_mathematically_correct"] is False
        assert c_res["current_state"] == "WAITING_FOR_CORRECTION"

        # Invalid arithmetic/sign correction -> must NOT accept
        bad_res = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "x = -2 + y"}).json()
        assert bad_res["is_mathematically_correct"] is False
        assert bad_res["hint_level"] == 1

        # Valid correction of step 1 -> advances objective
        ok1 = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "x = 2 + y"}).json()
        assert ok1["is_mathematically_correct"] is True
        assert ok1["current_state"] == "WAITING_FOR_NEXT_STEP"

        # Valid substitution step
        ok2 = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "2(2 + y) + y = 7"}).json()
        assert ok2["is_mathematically_correct"] is True

        # Wrong final answer -> rejected
        bad_final = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "x = 1, y = 5"}).json()
        assert bad_final["is_mathematically_correct"] is False
        assert bad_final["is_completed"] is False

        # Valid final answer -> verified against original system
        good_final = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "x = 3, y = 1"}).json()
        assert good_final["is_mathematically_correct"] is True
        assert good_final["is_completed"] is True
        assert good_final["current_state"] == "COMPLETED"

        # Original student work remained immutable
        state = client.get(f"/api/sessions/{sid}").json()
        assert state["original_student_steps"][0]["expression"] == "x = 2 - y"
        assert state["original_student_steps"][1]["expression"] == "2(2 - y) + y = 7"
    finally:
        app.dependency_overrides.clear()


# --- 2. Quadratic Equations ---


def test_qa_quadratic_factorization_error_and_full_journey():
    """Quadratic equation with sign error in factorization guides student to exact roots."""
    provider = MockAIProvider(
        extraction_result=ImageExtractionResult(
            original_question="x^2 - 5x + 6 = 0",
            detected_topic=TopicType.QUADRATIC_EQUATIONS,
            detected_problem_type=ProblemType.FACTORIZATION,
            overall_confidence=0.94,
            steps=[
                RawExtractedStep(step_number=1, expression="(x + 2)(x - 3) = 0", confidence=0.94),
                RawExtractedStep(step_number=2, expression="x = -2, x = 3", confidence=0.94),
            ],
        ),
        diagnosis_result=DiagnosisLLMOutput(
            detected_method="factorization",
            first_incorrect_step=1,
            error_category=ErrorCategory.ALGEBRAIC_SIGN,
            mathematical_explanation="The product (+2)(-3) = -6, not +6.",
            related_concept="Factoring quadratics",
            initial_teaching_question="What two numbers multiply to +6 and add to -5?",
        ),
        tutoring_result=TutoringLLMOutput(
            feedback="Right, -2 and -3 multiply to +6 and add to -5.",
            understood_concept=True,
            next_objective="Solve for both roots of x",
            next_question="Now find both values of x from (x - 2)(x - 3) = 0.",
        ),
    )
    app.dependency_overrides[get_ai_provider] = lambda: provider
    try:
        client = TestClient(app)
        init = client.post("/api/analyze", files={"file": ("quad.png", _png_bytes(), "image/png")}).json()
        sid = init["session_id"]
        assert init["current_state"] == "WAITING_FOR_CORRECTION"

        # Correct factorization
        ok1 = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "(x - 2)(x - 3) = 0"}).json()
        assert ok1["is_mathematically_correct"] is True

        # Wrong roots
        bad_roots = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "x = -2, x = 3"}).json()
        assert bad_roots["is_mathematically_correct"] is False
        assert bad_roots["is_completed"] is False

        # Valid roots
        ok_final = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "x = 2, x = 3"}).json()
        assert ok_final["is_mathematically_correct"] is True
        assert ok_final["is_completed"] is True
    finally:
        app.dependency_overrides.clear()


# --- 3. Arithmetic Progressions ---


def test_qa_ap_arithmetic_error_and_completion():
    """AP step with arithmetic error is caught, hints progress, and valid final value completes."""
    provider = MockAIProvider(
        extraction_result=ImageExtractionResult(
            original_question="a_n = 2 + (10 - 1)*3",
            detected_topic=TopicType.ARITHMETIC_PROGRESSIONS,
            detected_problem_type=ProblemType.AP_NTH_TERM,
            overall_confidence=0.95,
            steps=[
                RawExtractedStep(step_number=1, expression="a_n = 2 + 10*3", confidence=0.95),
            ],
        ),
        diagnosis_result=DiagnosisLLMOutput(
            detected_method="ap_nth_term",
            first_incorrect_step=1,
            error_category=ErrorCategory.FORMULA_APPLICATION,
            mathematical_explanation="10 - 1 equals 9, not 10.",
            related_concept="nth term of an AP",
            initial_teaching_question="What is 10 - 1 before multiplying by the common difference 3?",
        ),
        tutoring_result=TutoringLLMOutput(
            feedback="Exactly, 10 - 1 = 9.",
            understood_concept=True,
            next_objective="Simplify 2 + 9*3 to find the 10th term",
            next_question="Now simplify a_n = 2 + 27 to get the final value.",
        ),
    )
    app.dependency_overrides[get_ai_provider] = lambda: provider
    try:
        client = TestClient(app)
        init = client.post("/api/analyze", files={"file": ("ap.png", _png_bytes(), "image/png")}).json()
        sid = init["session_id"]
        assert init["current_state"] == "WAITING_FOR_CORRECTION"

        # Request hint
        hint_res = client.post(
            f"/api/sessions/{sid}/turn",
            json={"student_response": "Need a hint", "response_type": "hint_request"},
        ).json()
        assert hint_res["hint_level"] == 1
        assert hint_res["is_completed"] is False

        # Valid intermediate step
        ok1 = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "a_n = 2 + 27"}).json()
        assert ok1["is_mathematically_correct"] is True
        assert ok1["is_completed"] is False

        # Valid final numeric answer
        ok_final = client.post(f"/api/sessions/{sid}/turn", json={"student_response": "a_n = 29"}).json()
        assert ok_final["is_mathematically_correct"] is True
        assert ok_final["is_completed"] is True
        assert ok_final["current_state"] == "COMPLETED"
    finally:
        app.dependency_overrides.clear()
