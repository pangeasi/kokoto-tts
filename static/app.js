const textEl = document.querySelector("#text");
const voiceEl = document.querySelector("#voice");
const speedEl = document.querySelector("#speed");
const speedValueEl = document.querySelector("#speed-value");
const playButton = document.querySelector("#play");
const exportButton = document.querySelector("#export");
const stopButton = document.querySelector("#stop");
const exportProgressEl = document.querySelector("#export-progress");
const exportProgressBarEl = document.querySelector("#export-progress-bar");
const exportProgressValueEl = document.querySelector("#export-progress-value");
const exportProgressDetailEl = document.querySelector("#export-progress-detail");
const statusEl = document.querySelector("#status");
const detailsEl = document.querySelector("#details");
const statusDotEl = document.querySelector("#status-dot");

let audioContext;
let abortController = null;
let playbackQueueTime = 0;
let currentSourceNodes = [];
let pendingBytes = new Uint8Array(0);
let exportPolling = false;
let displayedExportProgress = 0;

function currentPayload() {
  return {
    text: textEl.value,
    voice: voiceEl.value,
    speed: Number(speedEl.value),
  };
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function setExportProgress(progress, detail) {
  exportProgressEl.hidden = false;
  displayedExportProgress = progress;
  exportProgressBarEl.value = progress;
  exportProgressValueEl.textContent = `${progress}%`;
  exportProgressDetailEl.textContent = detail;
}

function resetExportProgress() {
  displayedExportProgress = 0;
  exportProgressBarEl.value = 0;
  exportProgressValueEl.textContent = "0%";
  exportProgressDetailEl.textContent = "Preparando la exportacion...";
}

function hideExportProgress() {
  exportProgressEl.hidden = true;
}

function sleep(ms) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

async function animateExportProgressTo(targetProgress, detail, duration = 420) {
  const safeTarget = Math.max(displayedExportProgress, Math.min(100, targetProgress));
  const startProgress = displayedExportProgress;
  const delta = safeTarget - startProgress;

  if (delta === 0) {
    setExportProgress(safeTarget, detail);
    return;
  }

  const steps = Math.max(1, Math.round(duration / 40));
  for (let step = 1; step <= steps; step += 1) {
    const eased = 1 - (1 - step / steps) ** 2;
    const progress = Math.round(startProgress + delta * eased);
    setExportProgress(progress, detail);
    await sleep(40);
  }
}

function setStatus(kind, title, details) {
  statusEl.textContent = title;
  detailsEl.textContent = details;
  statusDotEl.classList.remove("busy", "error");
  if (kind === "busy") statusDotEl.classList.add("busy");
  if (kind === "error") statusDotEl.classList.add("error");
}

function mergeUint8Arrays(a, b) {
  const merged = new Uint8Array(a.length + b.length);
  merged.set(a, 0);
  merged.set(b, a.length);
  return merged;
}

function consumeAlignedPcmBytes(chunk) {
  const merged = pendingBytes.length ? mergeUint8Arrays(pendingBytes, chunk) : chunk;
  const alignedLength = merged.byteLength - (merged.byteLength % 2);
  pendingBytes = merged.slice(alignedLength);
  return merged.slice(0, alignedLength);
}

function toFloat32(buffer) {
  const pcm = new Int16Array(buffer.buffer, buffer.byteOffset, buffer.byteLength / 2);
  const float = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i += 1) {
    float[i] = pcm[i] / 32768;
  }
  return float;
}

function stopPlayback() {
  if (abortController) {
    abortController.abort();
    abortController = null;
  }
  currentSourceNodes.forEach((node) => node.stop());
  currentSourceNodes = [];
  playbackQueueTime = 0;
  pendingBytes = new Uint8Array(0);
  stopButton.disabled = true;
  playButton.disabled = false;
}

async function getAudioContext() {
  if (!audioContext) {
    audioContext = new AudioContext({ sampleRate: 24000 });
  }
  if (audioContext.state === "suspended") {
    await audioContext.resume();
  }
  return audioContext;
}

function scheduleChunk(ctx, floatChunk) {
  const audioBuffer = ctx.createBuffer(1, floatChunk.length, 24000);
  audioBuffer.getChannelData(0).set(floatChunk);
  const source = ctx.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(ctx.destination);
  const startAt = Math.max(ctx.currentTime + 0.05, playbackQueueTime || 0);
  source.start(startAt);
  playbackQueueTime = startAt + audioBuffer.duration;
  currentSourceNodes.push(source);
  source.onended = () => {
    currentSourceNodes = currentSourceNodes.filter((node) => node !== source);
  };
}

async function loadDefaults() {
  const response = await fetch("/api/voices");
  const payload = await response.json();
  textEl.value = payload.defaultText;
  payload.voices.forEach((voice) => {
    const option = document.createElement("option");
    option.value = voice;
    option.textContent = voice;
    if (voice === payload.defaultVoice) {
      option.selected = true;
    }
    voiceEl.append(option);
  });
}

async function streamAudio() {
  stopPlayback();
  abortController = new AbortController();
  playButton.disabled = true;
  stopButton.disabled = false;
  setStatus("busy", "Conectando", "Preparando el stream de audio...");

  try {
    const ctx = await getAudioContext();
    const response = await fetch("/api/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(currentPayload()),
      signal: abortController.signal,
    });

    if (!response.ok || !response.body) {
      let message = "No se pudo iniciar el stream.";
      try {
        const errorPayload = await response.json();
        message = errorPayload.detail || message;
      } catch {}
      throw new Error(message);
    }

    setStatus("busy", "Reproduciendo", "El audio empezara en cuanto llegue el primer chunk.");
    playbackQueueTime = 0;
    pendingBytes = new Uint8Array(0);

    const reader = response.body.getReader();
    let firstChunk = true;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      const alignedChunk = consumeAlignedPcmBytes(value);
      if (alignedChunk.byteLength === 0) continue;
      scheduleChunk(ctx, toFloat32(alignedChunk));
      if (firstChunk) {
        firstChunk = false;
        setStatus("busy", "En stream", "Recibiendo audio y enviandolo a la salida local.");
      }
    }

    setStatus("ok", "Completado", "El stream termino correctamente.");
  } catch (error) {
    if (error.name === "AbortError") {
      setStatus("ok", "Detenido", "La reproduccion se detuvo manualmente.");
    } else {
      setStatus("error", "Error", error.message || "Fallo inesperado al reproducir.");
    }
  } finally {
    abortController = null;
    playButton.disabled = false;
    stopButton.disabled = true;
  }
}

async function exportWav() {
  if (exportPolling) return;
  exportPolling = true;
  exportButton.disabled = true;
  resetExportProgress();
  setExportProgress(0, "Preparando la exportacion...");
  setStatus("busy", "Exportando", "Generando el archivo WAV completo...");

  try {
    const jobResponse = await fetch("/api/export/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(currentPayload()),
    });

    if (!jobResponse.ok) {
      let message = "No se pudo exportar el WAV.";
      try {
        const errorPayload = await jobResponse.json();
        message = errorPayload.detail || message;
      } catch {}
      throw new Error(message);
    }

    const { jobId } = await jobResponse.json();
    let jobFinished = false;

    while (!jobFinished) {
      await sleep(350);
      const statusResponse = await fetch(`/api/export/jobs/${jobId}`);
      if (!statusResponse.ok) {
        throw new Error("No se pudo consultar el progreso de exportacion.");
      }

      const job = await statusResponse.json();
      if (job.status === "error") {
        throw new Error(job.error || "Fallo inesperado al exportar.");
      }

      if (job.status === "completed") {
        jobFinished = true;
        await animateExportProgressTo(job.progress ?? 100, job.detail || "Exportando...", 260);
      } else {
        await animateExportProgressTo(job.progress ?? 0, job.detail || "Exportando...", 220);
      }
    }

    setStatus("busy", "Descargando", "El WAV ya esta listo. Iniciando la descarga...");
    const response = await fetch(`/api/export/jobs/${jobId}/download`);
    if (!response.ok) {
      let message = "No se pudo descargar el WAV.";
      try {
        const errorPayload = await response.json();
        message = errorPayload.detail || message;
      } catch {}
      throw new Error(message);
    }

    const wavBlob = await response.blob();
    downloadBlob(wavBlob, "kokoro-export.wav");
    setStatus("ok", "Exportado", "El archivo WAV se ha descargado correctamente.");
  } catch (error) {
    setStatus("error", "Error", error.message || "Fallo inesperado al exportar.");
  } finally {
    exportPolling = false;
    exportButton.disabled = false;
    window.setTimeout(() => {
      if (!exportPolling) hideExportProgress();
    }, 1800);
  }
}

speedEl.addEventListener("input", () => {
  speedValueEl.textContent = `${Number(speedEl.value).toFixed(1)}x`;
});

playButton.addEventListener("click", () => {
  streamAudio();
});

exportButton.addEventListener("click", () => {
  exportWav();
});

stopButton.addEventListener("click", () => {
  stopPlayback();
  setStatus("ok", "Detenido", "La reproduccion se detuvo manualmente.");
});

loadDefaults().catch((error) => {
  setStatus("error", "Error", error.message || "No se pudo cargar la aplicacion.");
});
