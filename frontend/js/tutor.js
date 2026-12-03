/**
 * Screen 2: Tutoring workspace rendering, MathJax typesetting, and step interactions.
 * Uses safe DOM creation and textContent exclusively—never injects raw HTML.
 */
import { checkHealth, getSessionState, submitTurn } from "./api.js";
import {
  applyTurnResponse,
  appState,
  getSavedSessionId,
  resetSessionState,
  restoreSessionState,
} from "./state.js";
import { initUploadModule } from "./upload.js";

export function renderMath(element) {
  if (!element) return;
  if (window.MathJax && typeof window.MathJax.typesetPromise === "function") {
    window.MathJax.typesetPromise([element]).catch(() => {
      // Fallback: plain text remains readable
    });
  }
}

function showAlert(message) {
  const alertBox = document.getElementById("global-alert");
  if (!alertBox) return;
  alertBox.textContent = message;
  alertBox.hidden = false;
}

function clearAlert() {
  const alertBox = document.getElementById("global-alert");
  if (!alertBox) return;
  alertBox.textContent = "";
  alertBox.hidden = true;
}

function progressPercentForState(state, isCompleted) {
  if (isCompleted || state === "COMPLETED") return 100;
  const map = {
    ANALYZING: 15,
    NEEDS_CLARIFICATION: 20,
    ERROR_IDENTIFIED: 30,
    EXPLAINING_ERROR: 40,
    WAITING_FOR_CORRECTION: 55,
    VALIDATING_STEP: 65,
    WAITING_FOR_NEXT_STEP: 78,
    VERIFYING_FINAL_ANSWER: 90,
    UNSUPPORTED: 100,
  };
  return map[state] || 25;
}

function renderWorkspace() {
  const uploadScreen = document.getElementById("upload-screen");
  const workspaceScreen = document.getElementById("workspace-screen");
  const newProblemBtn = document.getElementById("new-problem-btn");

  const inWorkspace = appState.screen === "workspace";
  uploadScreen.hidden = inWorkspace;
  workspaceScreen.hidden = !inWorkspace;
  newProblemBtn.hidden = !inWorkspace;

  if (!inWorkspace) return;

  // Progress bar & state badge
  const progressEl = document.getElementById("session-progress");
  const progressLabel = document.getElementById("progress-label");
  const stateBadge = document.getElementById("session-state-badge");

  progressEl.value = progressPercentForState(appState.currentState, appState.isCompleted);
  stateBadge.textContent = appState.currentState.replaceAll("_", " ");
  progressLabel.textContent = appState.isCompleted
    ? "Problem solved and verified!"
    : `Verified steps: ${appState.verifiedSteps.length}`;

  // Original Question (immutable)
  const questionEl = document.getElementById("original-question-display");
  questionEl.textContent = appState.originalQuestion;
  renderMath(questionEl);

  // Original Attempted Steps (preserved; first incorrect step highlighted in red)
  const origList = document.getElementById("original-steps-list");
  origList.replaceChildren();
  appState.originalSteps.forEach((step) => {
    const li = document.createElement("li");
    li.className = "step-item";
    const isFirstErr = step.step_number === appState.firstErrorStepNumber;
    const isUnresolved =
      !appState.isCompleted &&
      appState.firstErrorStepNumber !== null &&
      step.step_number > appState.firstErrorStepNumber;

    if (isFirstErr) {
      li.classList.add("step-error");
    } else if (isUnresolved) {
      li.classList.add("step-pending");
    }

    const exprSpan = document.createElement("span");
    exprSpan.textContent = `Step ${step.step_number}: ${step.expression}`;

    const badge = document.createElement("span");
    badge.className = "step-badge";
    badge.textContent = isFirstErr ? "First error" : isUnresolved ? "Unresolved" : "Original";

    li.append(exprSpan, badge);
    origList.appendChild(li);
  });
  renderMath(origList);

  // Verified Steps (highlighted in green)
  const verifiedList = document.getElementById("verified-steps-list");
  const noVerifiedMsg = document.getElementById("no-verified-msg");
  verifiedList.replaceChildren();
  noVerifiedMsg.hidden = appState.verifiedSteps.length > 0;

  appState.verifiedSteps.forEach((step) => {
    const li = document.createElement("li");
    li.className = "step-item step-valid";

    const exprSpan = document.createElement("span");
    exprSpan.textContent = `Step ${step.step_number}: ${step.expression}`;

    const badge = document.createElement("span");
    badge.className = "step-badge";
    badge.textContent = "Verified";

    li.append(exprSpan, badge);
    verifiedList.appendChild(li);
  });
  renderMath(verifiedList);

  // Objective & Chat Messages
  const objectiveEl = document.getElementById("objective-display");
  objectiveEl.textContent = appState.currentObjective
    ? `Current objective: ${appState.currentObjective}`
    : "Current objective: Follow the tutor's question";

  const chatEl = document.getElementById("chat-messages");
  chatEl.replaceChildren();
  appState.messages.forEach((msg) => {
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    if (msg.role === "student") {
      bubble.classList.add("msg-student");
    } else if (msg.kind === "hint") {
      bubble.classList.add("msg-hint");
    } else {
      bubble.classList.add("msg-tutor");
    }

    const roleLabel = document.createElement("span");
    roleLabel.className = "msg-role";
    roleLabel.textContent =
      msg.role === "student" ? "You" : msg.kind === "hint" ? "Tutor Hint" : "MathMate Tutor";

    const bodyText = document.createElement("div");
    bodyText.textContent = msg.text;

    bubble.append(roleLabel, bodyText);
    chatEl.appendChild(bubble);
  });
  renderMath(chatEl);
  chatEl.scrollTop = chatEl.scrollHeight;

  // Disable inputs when session reaches terminal state
  const isTerminal = appState.isCompleted || appState.currentState === "UNSUPPORTED";
  const inputEl = document.getElementById("student-response-input");
  const submitBtn = document.getElementById("submit-step-btn");
  const hintBtn = document.getElementById("hint-btn");
  inputEl.disabled = isTerminal || appState.isLoading;
  submitBtn.disabled = isTerminal || appState.isLoading;
  hintBtn.disabled = isTerminal || appState.isLoading;
}

async function handleTurnSubmission(studentText, responseType = null) {
  if (!appState.sessionId || !studentText.trim()) return;
  clearAlert();

  appState.messages.push({ role: "student", kind: "response", text: studentText.trim() });
  appState.isLoading = true;
  renderWorkspace();

  try {
    const data = await submitTurn(appState.sessionId, studentText.trim(), responseType);
    applyTurnResponse(data);
    const kind = responseType === "hint_request" ? "hint" : "question";
    appState.messages.push({ role: "tutor", kind, text: data.feedback });
  } catch (err) {
    if (err.status === 404) {
      resetSessionState();
    }
    showAlert(err.message || "Unable to submit your step.");
  } finally {
    appState.isLoading = false;
    renderWorkspace();
  }
}

async function refreshBackendHealth() {
  const badge = document.getElementById("health-status");
  if (!badge) return;
  try {
    const data = await checkHealth();
    badge.textContent = `Service: ${data.status.toUpperCase()}`;
    badge.classList.remove("offline");
    badge.classList.add("ok");
  } catch {
    badge.textContent = "Service: Offline";
    badge.classList.remove("ok");
    badge.classList.add("offline");
  }
}

async function tryRestoreSession() {
  const savedId = getSavedSessionId();
  if (!savedId) return;

  try {
    const data = await getSessionState(savedId);
    restoreSessionState(data);
    renderWorkspace();
  } catch (err) {
    resetSessionState();
    if (err.status === 404) {
      showAlert("Your previous tutoring session expired or was not found. Please upload your question again.");
    } else {
      showAlert(err.message || "Could not restore your previous session.");
    }
    renderWorkspace();
  }
}

function initApp() {
  refreshBackendHealth();
  tryRestoreSession();

  const uploadCtrl = initUploadModule({
    onAnalysisSuccess: () => renderWorkspace(),
    onError: (msg) => showAlert(msg),
    onClearError: () => clearAlert(),
  });

  const turnForm = document.getElementById("turn-form");
  const responseInput = document.getElementById("student-response-input");
  const hintBtn = document.getElementById("hint-btn");
  const newProblemBtn = document.getElementById("new-problem-btn");

  if (responseInput && turnForm) {
    // IME-safe Enter-to-submit (Shift+Enter inserts newline)
    responseInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (event.isComposing || event.keyCode === 229) {
          return;
        }
        turnForm.requestSubmit();
      }
    });

    turnForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      const text = responseInput.value.trim();
      if (!text) return;
      responseInput.value = "";
      await handleTurnSubmission(text);
    });
  }

  if (hintBtn) {
    hintBtn.addEventListener("click", async () => {
      await handleTurnSubmission("Can I get a hint?", "hint_request");
    });
  }

  if (newProblemBtn) {
    newProblemBtn.addEventListener("click", () => {
      clearAlert();
      resetSessionState();
      uploadCtrl?.clearPreview();
      renderWorkspace();
    });
  }

  renderWorkspace();
}

document.addEventListener("DOMContentLoaded", initApp);
