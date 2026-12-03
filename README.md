# MathMate — AI Maths Tutor (CBSE Class 10)

An interactive AI-powered mathematics tutor for CBSE Class 10 students. MathMate analyzes a student's question image and handwritten attempted solution, preserves their original work, identifies the **first** incorrect mathematical transition using deterministic SymPy validation, and guides the student step-by-step toward the verified final answer.

---

## Supported CBSE Class 10 Topics

MathMate currently supports **only** these three chapters:

1. **Pair of Linear Equations in Two Variables**
   - Substitution method
   - Elimination method
2. **Quadratic Equations**
   - Factorization method
   - Quadratic formula & discriminant
   - Nature of roots
3. **Arithmetic Progressions**
   - Common difference ($d$)
   - $n$th term ($a_n$)
   - Sum of first $n$ terms ($S_n$)

Questions outside these topics are explicitly flagged as unsupported.

---

## Key Features

- **Dual Image Upload**: Upload both the **Question Image** and the **Written Solution Image** (with optional manual question text and chapter selector), or type responses step by step.
- **Deterministic SymPy Validation**: Symbolic validation with a restricted expression parser (no `eval()` or `exec()`), catching sign errors, arithmetic mistakes, and division by zero while recognizing valid alternative methods.
- **First-Error Detection**: Walks student steps sequentially to locate the first invalid transition while keeping original work immutable.
- **Interactive Socratic Tutoring**:
  - Asks one targeted question at a time.
  - Distinguishes conceptual understanding from writing the corrected mathematical expression.
  - Provides progressive hints (levels 0–3) without prematurely revealing the complete solution.
  - Independently verifies the final answer against the original problem.
- **Responsive Frontend**: Vanilla HTML, CSS, and JavaScript with MathJax equation rendering (and plain-text fallback) plus `sessionStorage` session recovery on refresh.

---

## Project Structure

```text
.
├── backend/
│   ├── main.py                  # FastAPI entry point & static frontend serving
│   ├── config.py                # Environment variable configuration
│   ├── api/routes.py            # /api/health, /api/analyze, /api/sessions/*
│   ├── models/                  # Pydantic domain, state machine, and API schemas
│   ├── math_engine/             # Restricted SymPy parser & topic validators
│   └── services/                # Image extraction, diagnosis, tutoring, session store
├── frontend/
│   ├── index.html               # Upload & Tutoring Workspace UI
│   ├── css/style.css            # Responsive light theme
│   └── js/                      # Modular state, API client, upload, and tutor logic
├── tests/                       # Unit, integration, and E2E QA tests
├── .env.example                 # Environment variable template
└── requirements.txt             # Python dependencies
```

---

## Setup & Installation

1. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your AI provider credentials:
   ```env
   AI_PROVIDER=gemini
   AI_API_KEY=your_gemini_api_key
   AI_MODEL=gemini-2.5-flash
   ```

---

## Running the Application

Start the FastAPI backend (which also serves the frontend):

```bash
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open in your browser:
- **App**: http://127.0.0.1:8000/
- **API Docs**: http://127.0.0.1:8000/docs
- **Health Check**: http://127.0.0.1:8000/api/health

---

## Running Tests

```bash
.venv/bin/pytest -v
```

The test suite includes **40 automated tests** covering the SymPy validation engine, tutoring state machine, mocked AI extraction & diagnosis, FastAPI endpoints, and end-to-end topic journeys.

---

## API Endpoints

- `GET /api/health` — Returns service health and supported CBSE Class 10 topics.
- `POST /api/analyze` — Accepts `question_file`, `solution_file` (or `file`), optional `question_text`, `written_steps`, and `chapter`; extracts math, identifies the first error, and returns `session_id` with initial tutoring feedback.
- `POST /api/sessions/{session_id}/turn` — Evaluates the student's mathematical step, conceptual answer, or hint request and returns updated progress.
- `GET /api/sessions/{session_id}` — Returns the current session state and student-visible conversation/verified steps.

---

## Known Limitations

- **Temporary In-Memory Sessions**: Active tutoring sessions are stored in memory and expire if the backend restarts.
- **Live AI Credentials Required**: Image OCR and natural-language tutoring require a valid `AI_API_KEY` in `.env` (without one, `/api/analyze` returns `503 Service Unavailable`).
- **Syllabus Scope**: Only the three CBSE Class 10 topics listed above are supported.
