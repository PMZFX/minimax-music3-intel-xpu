const $ = (selector) => document.querySelector(selector);
const state = { promptId: null, clientId: crypto.randomUUID(), socket: null, running: false, startedAt: 0 };
const phases = {
  "1": ["dit", "Loading diffusion model", "Preparing the fp16 flow-matching model."],
  "2": ["ar", "Loading composer", "Moving the autoregressive music model onto Intel XPU."],
  "3": ["dav", "Loading audio decoder", "Preparing the DAV waveform decoder."],
  "4": ["ar", "Composing structure", "Generating music frames from your direction and lyrics."],
  "5": ["ar", "Preparing guidance", "Building the classifier-free guidance signal."],
  "6": ["dit", "Preparing latent", "Allocating the acoustic canvas."],
  "7": ["dit", "Sculpting the sound", "Running 30 flow-matching steps on Intel XPU."],
  "8": ["dav", "Decoding audio", "Turning the final latent into stereo waveform."],
  "9": ["dav", "Saving master", "Writing a lossless FLAC master to your output directory."]
};
const presets = {
  ambient: "A luminous ambient instrumental at 70 BPM. Felt piano, bowed glass, slowly evolving analog pads and distant granular textures. No percussion and no vocals. Spacious, intimate production with a gentle rise and a long dissolving outro.",
  synthwave: "A nocturnal synthwave instrumental at 102 BPM in D minor. Pulsing analog bass, gated drum machine, glassy arpeggios and a soaring lead synth. Cinematic, spacious production with a slow build into a wide final section. No vocals.",
  orchestral: "A cinematic orchestral piece at 88 BPM in E minor. Low strings and restrained piano open quietly, joined by brass swells, taiko and a distant mixed choir. Dynamic rise from tension to a triumphant final theme, natural concert-hall depth.",
  lofi: "A dusty lo-fi hip-hop track at 78 BPM. Warm Rhodes chords, lazy boom-bap drums, round bass, vinyl crackle and sparse jazz guitar answers. Hushed intimate vocal low in the mix, soft tape wobble and a rain-soaked late-night mood.",
  rock: "An urgent alternative rock song at 132 BPM. Angular electric guitars, live punchy drums, melodic bass and a raw expressive lead vocal. Quiet tense verses explode into a broad anthemic chorus; organic room sound with restrained compression."
};

function buildBars() { for (let i = 0; i < 42; i++) { const bar = document.createElement("i"); bar.style.animationDelay = `${(i % 11) * 55}ms`; bar.style.height = `${4 + (Math.sin(i * .7) + 1) * 5}px`; $("#bars").append(bar); } }
function setError(message = "") { $("#errorMessage").textContent = message; }
function setPhase(node, value = 0, max = 1) {
  const phase = phases[String(node)] || ["ar", "Working", "MiniMax Music 3 is generating your track."];
  $("#phaseLabel").textContent = phase[1]; $("#phaseDetail").textContent = phase[2];
  const percent = Math.max(1, Math.min(99, Math.round(value / Math.max(max, 1) * 100)));
  $("#progressValue").textContent = `${percent}%`; $("#progressBar").style.width = `${percent}%`;
  document.querySelectorAll(".pipeline li").forEach((item) => { item.classList.toggle("active", item.dataset.phase === phase[0]); });
}
function setRunning(running) {
  state.running = running; $("#generateButton").disabled = running; $("#visualizer").classList.toggle("active", running);
  $("#emptyState").classList.toggle("hidden", running || !$("#resultCard").classList.contains("hidden"));
  $("#progressCard").classList.toggle("hidden", !running);
  if (running) { $("#resultCard").classList.add("hidden"); setPhase("2", 1, 100); }
}
async function api(path, options = {}) { const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options }); const data = await response.json(); if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`); return data; }
async function loadStatus() { try { const status = await api("/api/status"); $("#devicePill").classList.add("online"); $("#deviceText").textContent = status.device.replace("Intel(R) ", ""); } catch { $("#deviceText").textContent = "Backend offline"; } }
async function loadSettings() { const settings = await api("/api/settings"); $("#outputDirectory").value = settings.output_directory; }
function openSocket() {
  if (state.socket && state.socket.readyState < 2) state.socket.close();
  state.socket = new WebSocket(`ws://127.0.0.1:8188/ws?clientId=${state.clientId}`);
  state.socket.onmessage = (event) => {
    if (typeof event.data !== "string") return;
    const message = JSON.parse(event.data); const data = message.data || {};
    if (data.prompt_id && state.promptId && data.prompt_id !== state.promptId) return;
    if (message.type === "executing" && data.node) setPhase(data.node, 2, 100);
    if (message.type === "progress") setPhase(data.node, data.value, data.max);
    if (message.type === "execution_error") fail(data.exception_message || "Generation failed");
    if (message.type === "executing" && data.node === null && state.promptId) finish();
  };
}
async function generate() {
  if (state.running) return;
  setError(); const caption = $("#caption").value.trim(); const lyrics = $("#lyrics").value.trim();
  if (!caption || !lyrics) return setError("Music direction and lyrics/structure are required.");
  setRunning(true); state.startedAt = Date.now(); state.clientId = crypto.randomUUID(); openSocket();
  try {
    const result = await api("/api/generate", { method: "POST", body: JSON.stringify({ caption, lyrics, seconds: Number($("#duration").value), seed: Number($("#seed").value), title: $("#title").value, client_id: state.clientId }) });
    state.promptId = result.prompt_id; pollHistory();
  } catch (error) { fail(error.message); }
}
async function pollHistory() { if (!state.running || !state.promptId) return; try { const history = await api(`/api/history/${state.promptId}`); if (history.state === "complete") return showResult(history.outputs[0]); if (history.state === "error") return fail("The backend reported a generation error."); } catch (error) { console.warn(error); } setTimeout(pollHistory, 2000); }
async function finish() { if (!state.promptId) return; for (let attempt = 0; attempt < 8; attempt++) { const history = await api(`/api/history/${state.promptId}`); if (history.state === "complete") return showResult(history.outputs[0]); await new Promise((resolve) => setTimeout(resolve, 500)); } }
function showResult(output) {
  if (!state.running) return; setRunning(false); $("#progressBar").style.width = "100%"; $("#resultCard").classList.remove("hidden"); $("#emptyState").classList.add("hidden");
  $("#resultTitle").textContent = $("#title").value || "Untitled"; $("#resultPath").textContent = output.path; $("#audioPlayer").src = `${output.url}?t=${Date.now()}`; $("#downloadButton").href = output.url;
  $("#resultDuration").textContent = `${Math.round((Date.now() - state.startedAt) / 1000)}s render`;
  document.querySelectorAll(".pipeline li").forEach((item) => { item.classList.remove("active"); item.classList.add("done"); });
}
function fail(message) { setRunning(false); setError(message); }
function syncDuration(value) { value = Math.max(1, Math.min(300, Number(value) || 1)); $("#duration").value = value; $("#durationRange").value = Math.max(4, value); }

buildBars(); loadStatus(); loadSettings();
$("#captionCount").textContent = `${$("#caption").value.length.toLocaleString()} / 12,000`;
$("#caption").addEventListener("input", (event) => $("#captionCount").textContent = `${event.target.value.length.toLocaleString()} / 12,000`);
$("#durationRange").addEventListener("input", (event) => syncDuration(event.target.value)); $("#duration").addEventListener("input", (event) => syncDuration(event.target.value));
$("#randomSeed").addEventListener("click", () => $("#seed").value = Math.floor(Math.random() * 2 ** 31));
$("#instrumental").addEventListener("change", (event) => { $("#lyrics").disabled = event.target.checked; if (event.target.checked) $("#lyrics").value = "[Intro]\n(instrumental)\n\n[Outro]\n(instrumental)"; else { $("#lyrics").value = "[Verse]\n\n[Chorus]\n\n[Outro]\n"; $("#lyrics").focus(); } });
document.querySelectorAll("[data-preset]").forEach((button) => button.addEventListener("click", () => { $("#caption").value = presets[button.dataset.preset]; $("#caption").dispatchEvent(new Event("input")); }));
$("#clearButton").addEventListener("click", () => { $("#caption").value = ""; $("#lyrics").value = ""; $("#instrumental").checked = false; $("#lyrics").disabled = false; });
$("#generateButton").addEventListener("click", generate); $("#remixButton").addEventListener("click", () => { $("#seed").value = Math.floor(Math.random() * 2 ** 31); generate(); });
document.addEventListener("keydown", (event) => { if ((event.metaKey || event.ctrlKey) && event.key === "Enter") generate(); });
$("#settingsButton").addEventListener("click", () => $("#settingsDialog").showModal());
$("#settingsForm").addEventListener("submit", async (event) => { event.preventDefault(); try { await api("/api/settings", { method: "PUT", body: JSON.stringify({ output_directory: $("#outputDirectory").value }) }); $("#settingsDialog").close(); setError(); } catch (error) { setError(error.message); } });

