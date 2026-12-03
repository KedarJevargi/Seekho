/**
 * Screen 1: Dual image upload (Question Image + Written Solution Image), preview, and submission.
 */
import { analyzeImage } from "./api.js";
import { applyAnalyzeResponse, appState } from "./state.js";

const MAX_SIZE_BYTES = 5 * 1024 * 1024;
const ALLOWED_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/jpg",
  "image/webp",
  "image/bmp",
  "image/tiff",
]);

function setupImageSlot({
  inputEl,
  dropZoneEl,
  previewContainerEl,
  previewImgEl,
  previewFilenameEl,
  clearBtnEl,
  onError,
  onClearError,
}) {
  let selectedFile = null;
  let objectUrl = null;

  function clear() {
    selectedFile = null;
    if (inputEl) inputEl.value = "";
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    previewImgEl?.removeAttribute("src");
    if (previewFilenameEl) previewFilenameEl.textContent = "";
    if (previewContainerEl) previewContainerEl.hidden = true;
  }

  function handleFile(file) {
    onClearError();
    if (!file) {
      clear();
      return;
    }
    if (!ALLOWED_TYPES.has(file.type.toLowerCase())) {
      clear();
      onError("Unsupported file type. Please choose a PNG, JPEG, or WebP image.");
      return;
    }
    if (file.size > MAX_SIZE_BYTES) {
      clear();
      onError("Image is larger than 5 MB. Please choose a smaller image.");
      return;
    }

    selectedFile = file;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    if (previewImgEl) previewImgEl.src = objectUrl;
    if (previewFilenameEl) {
      previewFilenameEl.textContent = `${file.name} (${Math.round(file.size / 1024)} KB)`;
    }
    if (previewContainerEl) previewContainerEl.hidden = false;
  }

  inputEl?.addEventListener("change", () => {
    handleFile(inputEl.files?.[0] || null);
  });

  if (dropZoneEl) {
    dropZoneEl.addEventListener("dragover", (event) => {
      event.preventDefault();
      dropZoneEl.classList.add("drag-active");
    });
    dropZoneEl.addEventListener("dragleave", () => {
      dropZoneEl.classList.remove("drag-active");
    });
    dropZoneEl.addEventListener("drop", (event) => {
      event.preventDefault();
      dropZoneEl.classList.remove("drag-active");
      const file = event.dataTransfer?.files?.[0] || null;
      handleFile(file);
    });
  }

  clearBtnEl?.addEventListener("click", () => {
    clear();
    onClearError();
  });

  return {
    getFile: () => selectedFile,
    clear,
  };
}

export function initUploadModule({ onAnalysisSuccess, onError, onClearError }) {
  const form = document.getElementById("upload-form");
  const questionInput = document.getElementById("question-text-input");
  const chapterSelect = document.getElementById("chapter-select");
  const startBtn = document.getElementById("start-learning-btn");

  if (!form) return;

  const questionSlot = setupImageSlot({
    inputEl: document.getElementById("question-image-input"),
    dropZoneEl: document.getElementById("question-drop-zone"),
    previewContainerEl: document.getElementById("question-preview-container"),
    previewImgEl: document.getElementById("question-image-preview"),
    previewFilenameEl: document.getElementById("question-preview-filename"),
    clearBtnEl: document.getElementById("clear-question-image-btn"),
    onError,
    onClearError,
  });

  const solutionSlot = setupImageSlot({
    inputEl: document.getElementById("solution-image-input"),
    dropZoneEl: document.getElementById("solution-drop-zone"),
    previewContainerEl: document.getElementById("solution-preview-container"),
    previewImgEl: document.getElementById("solution-image-preview"),
    previewFilenameEl: document.getElementById("solution-preview-filename"),
    clearBtnEl: document.getElementById("clear-solution-image-btn"),
    onError,
    onClearError,
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    onClearError();

    const qFile = questionSlot.getFile();
    const sFile = solutionSlot.getFile();
    const qText = questionInput?.value?.trim() || "";

    if (!qFile && !sFile && !qText) {
      onError("Please upload your question image and/or written solution image (or enter question text).");
      return;
    }

    appState.isLoading = true;
    startBtn.disabled = true;
    startBtn.textContent = "Analyzing...";

    try {
      const data = await analyzeImage({
        questionFile: qFile,
        solutionFile: sFile,
        questionText: qText,
        chapter: chapterSelect?.value || "",
      });
      applyAnalyzeResponse(data);
      onAnalysisSuccess();
    } catch (err) {
      onError(err.message || "Could not analyze your uploaded images.");
    } finally {
      appState.isLoading = false;
      startBtn.disabled = false;
      startBtn.textContent = "Start learning";
    }
  });

  return {
    clearPreview: () => {
      questionSlot.clear();
      solutionSlot.clear();
    },
  };
}
