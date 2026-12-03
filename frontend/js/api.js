/**
 * API client for MathMate FastAPI backend.
 * Validates response contracts and handles network/server errors without fabricating answers.
 */

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function safeFetch(url, options = {}) {
  try {
    return await fetch(url, options);
  } catch {
    throw new ApiError("Backend service is unavailable. Please ensure the server is running.", 0);
  }
}

async function parseJsonOrThrow(response, requiredKeys = []) {
  if (!response.ok) {
    let detail = `Request failed with status ${response.status}.`;
    try {
      const payload = await response.json();
      if (payload && typeof payload.detail === "string") {
        detail = payload.detail;
      }
    } catch {
      // Ignore non-JSON error body
    }
    throw new ApiError(detail, response.status);
  }

  let data;
  try {
    data = await response.json();
  } catch {
    throw new ApiError("Received an invalid JSON response from the server.", response.status);
  }

  if (!data || typeof data !== "object") {
    throw new ApiError("Received an unexpected response format from the server.", response.status);
  }

  for (const key of requiredKeys) {
    if (!(key in data)) {
      throw new ApiError(`Invalid server response: missing '${key}'.`, response.status);
    }
  }

  return data;
}

export async function checkHealth() {
  const response = await safeFetch("/api/health");
  return parseJsonOrThrow(response, ["status", "supported_topics"]);
}

export async function analyzeImage({
  questionFile = null,
  solutionFile = null,
  questionText = "",
  chapter = "",
} = {}) {
  const formData = new FormData();
  if (questionFile) {
    formData.append("question_file", questionFile);
  }
  if (solutionFile) {
    formData.append("solution_file", solutionFile);
  }
  if (questionText.trim()) {
    formData.append("question_text", questionText.trim());
  }
  if (chapter.trim()) {
    formData.append("chapter", chapter.trim());
  }

  const response = await safeFetch("/api/analyze", {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow(response, ["session_id", "current_state", "original_question", "feedback"]);
}

export async function submitTurn(sessionId, studentResponse, responseType = null) {
  const response = await safeFetch(`/api/sessions/${encodeURIComponent(sessionId)}/turn`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      student_response: studentResponse,
      response_type: responseType,
    }),
  });
  return parseJsonOrThrow(response, ["session_id", "current_state", "feedback", "is_mathematically_correct"]);
}

export async function getSessionState(sessionId) {
  const response = await safeFetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
  return parseJsonOrThrow(response, ["session_id", "current_state", "original_question", "verified_steps"]);
}
