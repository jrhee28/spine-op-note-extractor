const $ = (id) => document.getElementById(id);
const state = { session: null, shownAt: null, suggested: "", examples: [] };

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function show(which) {
  for (const id of ["empty", "loading", "result"]) $(id).hidden = id !== which;
  $("error").hidden = true;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}

async function post(url, body) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The request failed. Check the note and try again.");
  return data;
}

function render(r) {
  state.session = r.session;
  const status = $("status");
  status.className = "banner " + r.status;
  status.innerHTML = r.status === "ready"
    ? `<strong>Ready to submit</strong><span class="detail">${esc(r.confidence.label)}. ${esc(r.confidence.detail)}</span>`
    : `<strong>Needs review</strong><span class="detail">${esc(r.flag_reason)} ${esc(r.confidence.detail)}</span>`;

  $("question").hidden = !r.question;
  if (r.question) $("q-text").textContent = r.question.text;

  const rows = r.codes.map((c) => `
    <tr>
      <td class="code">${esc(c.code)}</td>
      <td class="units">${c.units}</td>
      <td>
        <div>${esc(c.description)}</div>
        ${c.basis ? `<div class="basis">Based on: ${esc(c.basis)}</div>` : ""}
        ${c.source ? `<div class="source">"${esc(c.source)}"</div>` : ""}
      </td>
    </tr>`).join("");
  $("codes").innerHTML = rows || `<tr class="none"><td colspan="3">No billable codes from the supported code set were found in this note.</td></tr>`;
  $("rules").textContent = r.rule_check;

  state.suggested = r.code_string;
  $("final").value = r.code_string;
  $("accepted").hidden = true;
  $("accept").disabled = false;
  if (!state.shownAt) state.shownAt = performance.now();
  show("result");
}

async function codeNote() {
  const note = $("note").value.trim();
  if (note.length < 40) { show("empty"); showError("Paste a full operative note first."); return; }
  const reader = document.querySelector('input[name="reader"]:checked').value;
  $("loading-text").textContent = reader === "cloud"
    ? "Reading the note 3 times with the course LLM. This takes about 15 to 30 seconds."
    : "Reading the note with the local model.";
  $("run").disabled = true;
  state.shownAt = null;
  show("loading");
  try {
    render(await post("/api/code", { note, reader }));
  } catch (e) {
    show("empty");
    showError(e.message);
  } finally {
    $("run").disabled = false;
  }
}

async function answer(yes) {
  for (const b of document.querySelectorAll(".q-buttons button")) b.disabled = true;
  try {
    render(await post("/api/answer", { session: state.session, answer: yes }));
  } catch (e) {
    showError(e.message);
  } finally {
    for (const b of document.querySelectorAll(".q-buttons button")) b.disabled = false;
  }
}

async function accept() {
  const seconds = state.shownAt ? (performance.now() - state.shownAt) / 1000 : 0;
  const final = $("final").value.trim();
  try {
    await post("/api/log", {
      session: state.session, final_codes: final, seconds_to_decision: seconds,
      edited: final !== state.suggested, tester: $("tester").value.trim(),
    });
    $("accepted").hidden = false;
    $("accept").disabled = true;
  } catch (e) {
    showError(e.message);
  }
}

async function loadExamples() {
  try {
    state.examples = await (await fetch("/api/examples")).json();
    for (const ex of state.examples) {
      const opt = document.createElement("option");
      opt.value = ex.id;
      opt.textContent = `${ex.title} (${ex.id})`;
      $("sample").append(opt);
    }
  } catch { /* samples are optional */ }
}

function updateCount() {
  const n = $("note").value.length;
  $("count").textContent = `${n.toLocaleString()} characters`;
}

$("run").addEventListener("click", codeNote);
$("note").addEventListener("input", updateCount);
$("note").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) codeNote(); });
$("sample").addEventListener("change", (e) => {
  const ex = state.examples.find((x) => x.id === e.target.value);
  if (ex) { $("note").value = ex.note; updateCount(); show("empty"); }
});
for (const b of document.querySelectorAll(".q-buttons button")) b.addEventListener("click", () => answer(b.dataset.answer === "yes"));
$("copy").addEventListener("click", async () => {
  await navigator.clipboard.writeText($("final").value);
  $("copy").textContent = "Copied";
  setTimeout(() => ($("copy").textContent = "Copy"), 1200);
});
$("accept").addEventListener("click", accept);
loadExamples();
