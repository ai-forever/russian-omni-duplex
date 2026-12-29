import { renderTool, resetTools } from "./cards.js";
import { Playback } from "./playback.js";
import { download, stereoWave, clearDownloads } from "./recording.js";

const el = (id) => document.getElementById(id);
const video = el("video"),
  chat = el("chat"),
  toggle = el("toggle");
const welcome = chat.firstElementChild;
let active,
  lastRecording,
  camera,
  selectedFile,
  previewUrl,
  catalog,
  sourceVersion = 0;

function error(message = "") {
  el("error").hidden = !message;
  el("error").textContent = message;
}
function state(name) {
  const busy = name === "connecting" || name === "live";
  el("state").dataset.state = name;
  el("state").lastElementChild.textContent = {
    idle: "Готов к разговору",
    connecting: "Подключение",
    live: "На связи",
    end: "Разговор завершён",
  }[name];
  toggle.dataset.running = String(busy);
  toggle.textContent =
    name === "connecting" ? "Отменить подключение" : busy ? "Завершить разговор" : "Начать разговор";
  for (const id of ["device", "voice", "file", "prompt", "reset", "scenario"]) {
    el(id).disabled = busy;
  }
  el("listen").inert = busy;
  document.querySelector(".ot-conversation").dataset.active = String(name === "live");
  el("status").textContent =
    name === "live" ? "Слушаю вас" : busy ? "Подключаемся…" : "Начните с голоса";
}
function event(message) {
  if (message.type.startsWith("tool.")) {
    try {
      renderTool(message);
    } catch (err) {
      console.warn("Cannot display tool result", err);
    }
    return;
  }
  if (!["word", "reply"].includes(message.type)) return;
  const follow = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 60;
  welcome.remove();
  const user = message.type === "word";
  let row = user ? chat.lastElementChild : el("reply-" + message.id);
  if (!row || (user && row.dataset.who !== "user")) {
    row = document.createElement("div");
    row.className = "ot-message";
    row.dataset.who = user ? "user" : "model";
    if (!user) row.id = "reply-" + message.id;
    const label = document.createElement("span"),
      bubble = document.createElement("div");
    label.className = "ot-message-author";
    label.textContent = user ? "Вы" : "Ассистент";
    bubble.className = "ot-bubble";
    row.append(label, bubble);
    chat.append(row);
  }
  const bubble = row.lastElementChild;
  bubble.textContent = user ? (bubble.textContent + " " + message.text).trim() : message.text;
  if (follow) chat.scrollTop = chat.scrollHeight;
}

function recordVideo(call) {
  if (!camera || !call?.ready || !window.MediaRecorder) return;
  let recorder;
  try {
    recorder = new MediaRecorder(camera);
  } catch {
    error("Запись видео в этом браузере недоступна.");
    return;
  }
  const chunks = [];
  recorder.ondataavailable = (e) => chunks.push(e.data);
  try {
    recorder.start(1000);
  } catch {
    error("Запись видео в этом браузере недоступна.");
    return;
  }
  const number = ++call.videoCount;
  recorder.onstop = () => {
    if (lastRecording !== call.recording || !chunks.length) return;
    const type = chunks[0].type || recorder.mimeType;
    const name = "video-" + number + (type.includes("mp4") ? ".mp4" : ".webm");
    download(name, new Blob(chunks, { type }));
  };
  call.recorder = recorder;
}
function clearCamera() {
  sourceVersion++;
  if (active?.recorder?.state === "recording") active.recorder.stop();
  camera?.getTracks().forEach((t) => t.stop());
  camera = video.srcObject = null;
  video.hidden = el("clear").disabled = true;
  el("placeholder").hidden = false;
  video.parentElement.dataset.empty = "true";
  for (const id of ["camera", "screen"]) el(id).setAttribute("aria-pressed", "false");
  el("source").textContent = "Видео выключено";
  if (active?.ready && active.ws.readyState === WebSocket.OPEN) {
    active.ws.send(JSON.stringify({ type: "video.clear" }));
  }
}
async function selectSource(id) {
  clearCamera();
  const version = sourceVersion;
  try {
    const source =
      id === "camera"
        ? await navigator.mediaDevices.getUserMedia({ video: true })
        : await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
    if (version !== sourceVersion) return source.getTracks().forEach((t) => t.stop());
    camera = video.srcObject = source;
    source.getVideoTracks()[0].onended = () => {
      if (camera === source) clearCamera();
    };
    video.hidden = el("clear").disabled = false;
    el("placeholder").hidden = true;
    video.parentElement.dataset.empty = "false";
    el(id).setAttribute("aria-pressed", "true");
    el("source").textContent = id === "camera" ? "Камера включена" : "Показ экрана";
    recordVideo(active);
  } catch {
    error("Нет доступа к видеоисточнику.");
  }
}
function sendFrame(call) {
  if (!camera || !video.videoWidth || call.imagePending || call.ws.bufferedAmount > 8192) return;
  const source = camera;
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  call.imagePending = true;
  canvas.toBlob(
    (blob) => {
      if (active !== call || camera !== source || !blob || call.ws.readyState !== WebSocket.OPEN) {
        call.imagePending = false;
        return;
      }
      call.ws.send(new Blob([new Uint8Array([1]), blob]));
    },
    "image/jpeg",
    0.78,
  );
}
async function finishRecording(call) {
  // Drain full frames already queued on the port and the final partial frame locally.
  const port = call.capture.port;
  await new Promise((resolve) => {
    const timeout = setTimeout(resolve, 300);
    port.onmessage = ({ data }) => {
      if (data) call.user.push(data);
      else {
        clearTimeout(timeout);
        resolve();
      }
    };
    port.postMessage("flush");
  });
  port.close();
  call.input.close();
  if (lastRecording === call.recording && (call.user.length || call.replies.length))
    download("conversation.wav", stereoWave(call.user, call.replies, call.rate));
}
function stop(call, reason) {
  if (!call || call !== active) return;
  clearInterval(call.clock);
  clearTimeout(call.timeout);
  clearCamera();
  active = null;
  call.mic?.getTracks().forEach((t) => t.stop());
  call.ws?.close();
  if (!call.ready) call.input?.close();
  call.output?.close();
  if (call.ready) {
    const text = [...chat.querySelectorAll(".ot-message")]
      .map((r) => r.firstElementChild.textContent + ": " + r.lastElementChild.textContent)
      .join("\n");
    download("transcript.txt", new Blob([text], { type: "text/plain;charset=utf-8" }));
    finishRecording(call).catch(() => {
      if (!active && lastRecording === call.recording) error("Не удалось сохранить аудиозапись.");
    });
  }
  if (selectedFile) {
    el("file").value = "";
    preview(null);
  }
  state("end");
  if (reason) error(reason);
}
function play(call, pcm) {
  if (call.playback.end - call.output.currentTime > 1)
    return stop(call, "Воспроизведение отстаёт. Начните новый разговор.");
  const chunk = call.playback.play(pcm);
  if (!chunk) return;
  call.replies.push([chunk.start - call.start, chunk.samples]);
  if (chunk.speaking) call.speakingUntil = call.playback.end;
}
function ready(call, rate) {
  if (call.input.sampleRate !== 16000) throw new Error("Unsupported input rate");
  call.rate = rate;
  call.start = call.output.currentTime;
  call.playback = new Playback(call.output, call.gain, rate);
  const source = call.input.createMediaStreamSource(call.mic);
  const capture = new AudioWorkletNode(call.input, "capture");
  call.capture = capture;
  source.connect(capture).connect(call.input.destination);
  capture.port.onmessage = ({ data }) => {
    if (call !== active || call.ws.readyState !== WebSocket.OPEN) return;
    call.user.push(data);
    if (call.pending >= 8 || call.ws.bufferedAmount > 600000) {
      return stop(call, "Соединение отстаёт. Начните новый разговор.");
    }
    call.pending++;
    call.ws.send(new Blob([new Uint8Array([0]), data]));
  };
  clearTimeout(call.timeout);
  call.ready = true;
  lastRecording = call.recording = Symbol();
  clearDownloads();
  chat.replaceChildren(welcome);
  resetTools(el("scenario").value === "tools", catalog.tools);
  el("time").textContent = "00:00";
  state("live");
  recordVideo(call);
  sendFrame(call);
  call.clock = setInterval(() => {
    sendFrame(call);
    const t = Math.floor(call.output.currentTime - call.start);
    el("time").textContent = [Math.floor(t / 60), t % 60]
      .map((n) => String(n).padStart(2, "0"))
      .join(":");
    el("status").textContent = call.output.currentTime < call.speakingUntil ? "Отвечаю…" : "Слушаю вас";
  }, 500);
}

async function start() {
  if (!selectedFile && !el("voice").value) {
    return error("Выберите голос или загрузите свой образец WAV.");
  }
  const call = (active = { user: [], replies: [], videoCount: 0, pending: 0 });
  state("connecting");
  error();
  el("listen").pause();
  try {
    call.input = new AudioContext({ sampleRate: 16000 });
    call.output = new AudioContext();
    call.gain = call.output.createGain();
    call.gain.connect(call.output.destination);
    call.gain.gain.value = +el("volume").value / 100;
    await Promise.all([
      call.input.resume(),
      call.output.resume(),
      call.input.audioWorklet.addModule("audio.js"),
    ]);
    if (call !== active) return;
    const mic = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: el("device").value || undefined,
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    if (call !== active) return mic.getTracks().forEach((t) => t.stop());
    call.mic = mic;
    mic.getAudioTracks()[0].onended = () => stop(call, "Микрофон отключён.");
    devices();
    const url = new URL("ws", location.href);
    url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = (call.ws = new WebSocket(url));
    ws.binaryType = "arraybuffer";
    call.timeout = setTimeout(() => stop(call, "Истекло время подключения."), 30000);
    ws.onopen = () => {
      if (active !== call) return;
      const prompt = el("prompt").value;
      ws.send(
        JSON.stringify({
          type: "start",
          voice: el("voice").value,
          upload: !!selectedFile,
          tools: el("scenario").value === "tools",
          prompt: prompt === catalog.prompt ? undefined : prompt,
        }),
      );
      if (selectedFile) ws.send(selectedFile);
    };
    ws.onmessage = ({ data }) => {
      if (active !== call) return;
      if (data instanceof ArrayBuffer) return play(call, new Int16Array(data));
      const msg = JSON.parse(data);
      if (msg.type === "busy") stop(call, "Воркер занят. Повторите попытку позже.");
      if (msg.type === "ready") {
        try {
          ready(call, msg.sample_rate);
        } catch {
          stop(call, "Не удалось подключить микрофон. Проверьте устройство или смените браузер.");
        }
      }
      if (msg.type === "video.ack") call.imagePending = false;
      if (msg.type === "step") {
        call.pending--;
        msg.events.forEach(event);
      }
    };
    ws.onclose = ({ code }) => stop(call, code === 1008
      ? "Сервер отклонил данные. Проверьте формат и длительность WAV."
      : "Соединение с воркером закрыто (код " + code + ").");
  } catch {
    stop(call, "Проверьте доступ к микрофону и подключение по HTTPS или localhost.");
  }
}
async function devices() {
  const input = el("device");
  const previous = input.value;
  let all;
  try {
    all = (await navigator.mediaDevices?.enumerateDevices?.()) || [];
  } catch (reason) {
    console.warn("Cannot list microphones. Using the default device.", reason);
    return;
  }
  input.length = 1;
  for (const d of all)
    if (d.kind === "audioinput" && d.deviceId && d.deviceId !== "default") {
      input.add(new Option(d.label || "Микрофон " + input.length, d.deviceId));
    }
  input.value = previous;
  if (input.selectedIndex < 0) input.selectedIndex = 0;
}
navigator.mediaDevices?.addEventListener?.("devicechange", devices);
const uploadedVoice = new Option("Свой WAV", "");

function preview(file) {
  if (file) {
    el("voice").add(uploadedVoice);
    uploadedVoice.selected = true;
  } else {
    uploadedVoice.remove();
    if (el("voice").selectedIndex < 0) el("voice").selectedIndex = 0;
  }
  el("listen").pause();
  el("listen").removeAttribute("src");
  el("listen").load();
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  const name = el("voice").value;
  el("listen").hidden = !(file || name);
  if (file) el("listen").src = previewUrl = URL.createObjectURL(file);
  else if (name) el("listen").src = "voice/" + encodeURIComponent(name);
}
el("voice").onchange = () => {
  error();
  el("file").value = "";
  preview(null);
};
el("file").onchange = () => {
  const file = el("file").files[0];
  error();
  preview(null);
  if (!file) return;
  if (!file.size || file.size > 4194304) {
    el("file").value = "";
    return error("Выберите непустой WAV размером до 4 МБ.");
  }
  preview(file);
};
el("volume").oninput = () => {
  if (active?.gain) active.gain.gain.value = +el("volume").value / 100;
};
el("camera").onclick = () => selectSource("camera");
el("screen").onclick = () => selectSource("screen");
el("clear").onclick = clearCamera;
window.addEventListener("pagehide", () => {
  if (active) stop(active);
  else clearCamera();
});
toggle.onclick = () => (active ? stop(active) : start());

function configure() {
  el("prompt").maxLength = catalog.prompt_max_chars;
  const labels = new Map([
    ["female1", "Женский"],
    ["male1", "Мужской"],
  ]);
  for (const voice of catalog.voices) {
    el("voice").add(new Option(labels.get(voice) ?? voice, voice));
  }
  preview(null);
  el("reset").onclick = () => {
    el("prompt").value = catalog.prompt;
  };
  el("reset").click();
  if (!catalog.tools.length) el("scenario").remove(0);
  el("scenario").onchange = () => {
    const enabled = el("scenario").value === "tools";
    el("network").hidden = !enabled;
    resetTools(enabled, catalog.tools);
  };
  el("scenario").onchange();
  el("external").hidden = !catalog.external;
  for (const item of document.querySelectorAll("[data-video]")) item.hidden = !catalog.video;
  if (!catalog.video) {
    el("external").textContent = "Внешняя модель получает текст разговора и результаты инструментов.";
  }
  state("idle");
  toggle.disabled = false;
}

try {
  const response = await fetch("info", { cache: "no-store" });
  if (!response.ok) {
    error(`Сервер не вернул параметры разговора (HTTP ${response.status}). Обновите страницу.`);
  } else {
    catalog = await response.json();
    configure();
    await devices();
  }
} catch (reason) {
  console.error("Could not initialize the conversation", reason);
  error(
    catalog
      ? "Не удалось настроить интерфейс. Обновите страницу без кэша."
      : "Не удалось получить параметры разговора. Проверьте подключение к серверу.",
  );
}
