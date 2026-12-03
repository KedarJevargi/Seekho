/**
 * Centralized frontend state and sessionStorage persistence for MathMate.
 */
const SESSION_STORAGE_KEY = "mathmate_session_id";

export const appState = {
  screen: "upload",
  sessionId: null,
  currentState: "ANALYZING",
  topic: null,
  originalQuestion: "",
  originalSteps: [],
  verifiedSteps: [],
  firstErrorStepNumber: null,
  currentExpression: "",
  currentObjective: "",
  hintLevel: 0,
  isCompleted: false,
  isLoading: false,
  messages: [],
};

export function getSavedSessionId() {
  try {
    return window.sessionStorage.getItem(SESSION_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function saveSessionId(sessionId) {
  try {
    if (sessionId) {
      window.sessionStorage.setItem(SESSION_STORAGE_KEY, sessionId);
    }
  } catch {
    // Ignore storage quota/privacy mode errors
  }
}

export function clearSavedSessionId() {
  try {
    window.sessionStorage.removeItem(SESSION_STORAGE_KEY);
  } catch {
    // Ignore
  }
}

export function resetSessionState() {
  clearSavedSessionId();
  appState.screen = "upload";
  appState.sessionId = null;
  appState.currentState = "ANALYZING";
  appState.topic = null;
  appState.originalQuestion = "";
  appState.originalSteps = [];
  appState.verifiedSteps = [];
  appState.firstErrorStepNumber = null;
  appState.currentExpression = "";
  appState.currentObjective = "";
  appState.hintLevel = 0;
  appState.isCompleted = false;
  appState.isLoading = false;
  appState.messages = [];
}

function computeFirstErrorStepNumber(originalSteps, verifiedSteps, currentState, isCompleted) {
  const verifiedCount = verifiedSteps.length;
  if (
    !isCompleted &&
    originalSteps.length > verifiedCount &&
    currentState !== "NEEDS_CLARIFICATION" &&
    currentState !== "UNSUPPORTED"
  ) {
    return originalSteps[verifiedCount].step_number;
  }
  return null;
}

export function applyAnalyzeResponse(data) {
  appState.screen = "workspace";
  appState.sessionId = data.session_id;
  saveSessionId(data.session_id);
  appState.currentState = data.current_state;
  appState.topic = data.topic;
  appState.originalQuestion = data.original_question;
  appState.originalSteps = data.original_student_steps || [];
  appState.verifiedSteps = data.verified_steps || [];
  appState.currentExpression = data.current_mathematical_expression || "";
  appState.currentObjective = data.current_learning_objective || "";
  appState.hintLevel = 0;
  appState.isCompleted = Boolean(data.is_completed);
  appState.firstErrorStepNumber = computeFirstErrorStepNumber(
    appState.originalSteps,
    appState.verifiedSteps,
    appState.currentState,
    appState.isCompleted
  );

  appState.messages = [
    {
      role: "tutor",
      kind: "question",
      text: data.feedback,
    },
  ];
}

export function applyTurnResponse(data) {
  appState.currentState = data.current_state;
  appState.verifiedSteps = data.verified_steps || appState.verifiedSteps;
  appState.currentExpression = data.current_mathematical_expression || appState.currentExpression;
  appState.currentObjective = data.current_learning_objective || appState.currentObjective;
  appState.hintLevel = data.hint_level ?? appState.hintLevel;
  appState.isCompleted = Boolean(data.is_completed);
  if (appState.isCompleted) {
    appState.firstErrorStepNumber = null;
  }
}

export function restoreSessionState(data) {
  appState.screen = "workspace";
  appState.sessionId = data.session_id;
  saveSessionId(data.session_id);
  appState.currentState = data.current_state;
  appState.topic = data.topic;
  appState.originalQuestion = data.original_question;
  appState.originalSteps = data.original_student_steps || [];
  appState.verifiedSteps = data.verified_steps || [];
  appState.currentExpression = data.current_mathematical_expression || "";
  appState.currentObjective = data.current_learning_objective || "";
  appState.hintLevel = data.hint_level ?? 0;
  appState.isCompleted = Boolean(data.is_completed);
  appState.firstErrorStepNumber = computeFirstErrorStepNumber(
    appState.originalSteps,
    appState.verifiedSteps,
    appState.currentState,
    appState.isCompleted
  );

  appState.messages = (data.conversation_history || []).map((turn) => ({
    role: turn.role,
    kind: turn.role === "student" ? "response" : "question",
    text: turn.content,
  }));
}
