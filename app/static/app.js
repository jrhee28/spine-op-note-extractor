// Spine Coder workspace. States: paste -> reading -> result -> done (or error).
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const S = { mi: 0, mode: "paste", reader: "cloud", session: null, note: "", rows: [], marks: [], question: null, sel: null,
            shownAt: 0, actions: [], codeset: null, examples: null, exIdx: 0, me: null, final: "" };
const ICON = {
  doc: '<svg class="i" viewBox="0 0 24 24"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></svg>',
  ok: '<svg class="i" viewBox="0 0 24 24"><path d="M5 12.500l4.500 4.500L19 7.500"/></svg>',
  ask: '<svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M9.500 9.500a2.500 2.500 0 1 1 3.500 2.300c-.7.4-1 1-1 1.700M12 17h.01"/></svg>',
  warn: '<svg class="i" viewBox="0 0 24 24"><path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17h.01"/></svg>',
  busy: '<svg class="i spin" viewBox="0 0 24 24"><path d="M12 3a9 9 0 1 0 9 9"/></svg>',
};

// ---------- server ----------
async function api(url, body) {
  const res = await fetch(url, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (res.status === 401) { location.href = "/signin"; throw new Error("signed out"); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) { const e = new Error(typeof data.detail === "string" ? data.detail : "Something went wrong. Try again."); e.limit = data.limit; throw e; }
  return data;
}

async function loadMe() {
  try {
    const me = S.me = await api("/api/me");
    $("me").textContent = me.label;
    $("avatar").textContent = me.label.split(/\s+/).map((w) => w[0]).join("").slice(0, 2).toUpperCase();
    $("quota").hidden = false;
    $("quota-text").textContent = `${me.today} of ${me.daily_cap} notes today`;
    $("quota-bar").style.width = Math.min(100, 100 * me.today / me.daily_cap) + "%";
    $("admin-link").hidden = !me.admin;
  } catch { /* redirected */ }
}

// ---------- screen states ----------
const STUDY = location.pathname === "/study";
const STATE = { paste: ["", "Waiting for a note"], reading: ["busy", "Reading"], error: ["bad", "Not coded"], done: ["ok", "Submitted"] };
function setMode(mode) {
  S.mode = mode;
  const shown = mode !== "paste";
  $("main").classList.toggle("result", shown);
  $("note").hidden = shown; $("doc").hidden = !shown;
  $("note-foot").hidden = shown; $("sample").hidden = shown;
  $("edit").hidden = !shown || mode === "reading"; $("clear").hidden = !shown || mode === "reading";
  $("how").hidden = mode !== "paste";
  $("progress").hidden = mode !== "reading";
  $("result").hidden = mode !== "result";
  $("question").hidden = mode !== "result" || !S.question;
  $("done").hidden = mode !== "done";
  $("fb").hidden = mode !== "done";
  $("codes-foot").hidden = mode !== "result";
  $("fallback").hidden = true;
  $("sub").classList.remove("bad");
  if (mode !== "result") $("notice").hidden = true;
  $("crumb-root").textContent = STUDY ? "Study" : "Coding";
  $("crumb").textContent = STUDY ? (S.studyNote ? `Note ${S.studyNote.position} of ${S.studyNote.total}` : "Results") : shown ? "Operative note" : "New note";
  $("invite").hidden = STUDY || mode !== "paste";
  $("study-end").hidden = mode !== "study-end";
  if (STUDY) { $("edit").hidden = true; $("clear").hidden = true; $("sample").hidden = true; }
  if (STATE[mode]) chip(...STATE[mode]);
  if (mode === "paste") {
    head("doc", "", "No note yet", "Paste an operative note on the left, then select Code note.");
    $("note-meta").textContent = ""; $("codes-meta").innerHTML = "";
    $("doc").classList.remove("focus");
  }
}
function chip(kind, text) { const c = $("state"); c.className = "chip " + kind; c.textContent = text; }
function head(icon, kind, title, sub) {
  $("badge").className = "badge " + kind; $("badge").innerHTML = ICON[icon];
  $("head").textContent = title; $("sub").textContent = sub || "";
}

function tags(codeString) {
  if (!codeString) return '<span class="none">None selected</span>';
  return codeString.split("; ").map((c) => { const [code, units] = c.split(" x"); return `<span class="cpt">${esc(code)}${units ? `<small>× ${esc(units)}</small>` : ""}</span>`; }).join("");
}
function bar(codeString, problems) {
  $("bar-codes").innerHTML = tags(codeString);
  const rule = $("bar-rule");
  rule.className = "rule" + (problems.length ? " bad" : "");
  rule.innerHTML = problems.length ? ICON.warn + esc(problems.join(". ")) : codeString ? ICON.ok + "Passes coding rules" : "";
  $("copy").disabled = !codeString;
}

// ---------- the note ----------
const HEADER = /^[A-Z][A-Z /()&,-]{3,60}:?$/;
function renderNote() {
  const cp = Array.from(S.note);                       // the server counts characters, not UTF-16 units
  const out = [];
  let start = 0;
  for (let i = 0; i <= cp.length; i++) {
    if (i < cp.length && cp[i] !== "\n") continue;
    const line = cp.slice(start, i).join("");
    if (line.trim()) {
      if (HEADER.test(line.trim())) out.push(`<h3>${esc(line.trim().replace(/:$/, ""))}</h3>`);
      else {
        let html = "", at = start;
        for (const m of S.marks.filter((m) => m.start < i && m.end > start)) {
          const a = Math.max(m.start, start), b = Math.min(m.end, i);
          html += esc(cp.slice(at, a).join("")) + `<mark class="${m.color}" data-codes="${m.codes.join(" ")}" tabindex="0" title="Evidence for ${m.codes.join(", ")}">${esc(cp.slice(a, b).join(""))}</mark>`;
          at = b;
        }
        out.push(`<p>${html}${esc(cp.slice(at, i).join(""))}</p>`);
      }
    }
    start = i + 1;
  }
  $("doc").innerHTML = out.join("");
  $("note-meta").textContent = `${cp.length.toLocaleString()} characters`;
}

function paintMarks() {
  const live = new Set(S.rows.filter((r) => r.keep !== false).map((r) => r.code));
  for (const m of document.querySelectorAll("#doc mark")) {
    const codes = m.dataset.codes.split(" ");
    m.classList.toggle("on", S.sel !== null && codes.includes(S.sel));
    m.classList.toggle("off", !codes.some((c) => live.has(c)));
  }
  $("doc").classList.toggle("focus", S.sel !== null && !!document.querySelector("#doc mark.on"));
}

function select(code, scroll) {
  const n = mentions(code);
  if (code === null) { S.sel = null; S.mi = 0; }
  else if (S.sel === code && scroll !== false) S.mi = n > 1 ? (S.mi + 1) % n : 0;   // select again: next mention
  else { S.sel = code; S.mi = 0; }
  for (const li of document.querySelectorAll("#list .row")) li.classList.toggle("sel", li.dataset.code === S.sel);
  paintMarks();
  const on = [...document.querySelectorAll("#doc mark.on")];
  for (const m of on) m.classList.remove("cur");
  const cur = on[S.mi] || on[0];
  if (cur) cur.classList.add("cur");
  if (cur && scroll !== false && S.sel) cur.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  if (S.mode === "result") renderRows();
}

// ---------- the code table ----------
function mentions(code) { return [...document.querySelectorAll("#doc mark")].filter((m) => m.dataset.codes.split(" ").includes(code)).length; }
function renderRows() {
  $("list").innerHTML = S.rows.map((r) => {
    const locked = r.keep === null && S.question;      // waits on the question
    const n = mentions(r.code);
    const basis = r.pending && r.keep === null ? `<span class="tag">${locked ? "Waiting on your answer" : "Your call: the note does not settle it"}</span>`
      : esc(r.basis.replace(" · in question", "")) + (r.color === "q" && !r.pending ? ' · <span class="tag">In question</span>' : "")
        + (n ? ` · ${r.code === S.sel && n > 1 ? `mention ${S.mi + 1} of ${n}, select again for the next` : `${n} mention${n === 1 ? "" : "s"} in the note`}` : "");
    return `<li class="${["row", r.color, r.keep ? "" : "out", r.code === S.sel ? "sel" : ""].join(" ")}" data-code="${r.code}">
      <div><span class="cpt">${r.code}</span></div>
      <div><div class="desc">${esc(r.plain || r.description)}</div>${r.plain ? `<div class="official">${esc(r.description)}</div>` : ""}<div class="basis">${basis}</div></div>
      <div class="units"><button type="button" data-units="-1" aria-label="One unit fewer for ${r.code}">−</button><span aria-label="${r.units} units">${r.units}</span><button type="button" data-units="1" aria-label="One unit more for ${r.code}">+</button></div>
      <button type="button" class="sw" role="switch" aria-checked="${r.keep === true}" aria-label="Include ${r.code}" ${locked ? "disabled" : ""}></button>
    </li>`;
  }).join("");
}

let checkTimer = null;
function kept() { const o = {}; for (const r of S.rows) if (r.keep) o[r.code] = r.units; return o; }
function refresh() {
  renderRows(); paintMarks();
  clearTimeout(checkTimer);
  checkTimer = setTimeout(async () => {
    try { const c = await api("/api/check", { codes: kept() }); S.final = c.code_string; if (S.mode === "result") bar(c.code_string, c.problems); } catch { /* keep the last bar */ }
  }, 60);
}
function act(action, code, extra) { S.actions.push({ t: Math.round((performance.now() - S.shownAt) / 100) / 10, action, code, ...extra }); }

$("list").addEventListener("click", (e) => {
  const li = e.target.closest(".row"); if (!li) return;
  const row = S.rows.find((r) => r.code === li.dataset.code);
  if (e.target.closest(".sw")) { if (e.target.closest(".sw").disabled) return; row.keep = row.keep !== true; act(row.keep ? "keep" : "remove", row.code); refresh(); return; }
  if (e.target.dataset.units) { row.units = Math.min(12, Math.max(1, row.units + Number(e.target.dataset.units))); act("units", row.code, { units: row.units }); refresh(); return; }
  select(row.code);
});
$("doc").addEventListener("click", (e) => { const m = e.target.closest("mark"); if (m) select(m.dataset.codes.split(" ")[0], false); });

// ---------- result ----------
function readsDots(sub) {
  const m = /(\d) of (\d) readings agree|all (\d) readings agree/.exec(sub || "");
  if (!m) return "";
  const of = Number(m[2] || m[3]), on = Number(m[1] || m[3]);
  return `<span class="reads" aria-hidden="true">${Array.from({ length: of }, (_, i) => `<i class="${i < on ? "on" : ""}"></i>`).join("")}</span>${on} of ${of} readings agree`;
}

function showResult(r, keepActions) {
  S.session = r.session; S.marks = r.marks; S.question = r.question; S.sel = null;
  S.rows = r.codes.map((c) => ({ ...c, keep: c.pending ? null : true }));
  if (!keepActions) { S.actions = []; S.shownAt = performance.now(); }
  S.final = r.code_string;
  setMode("result");
  const n = r.codes.filter((c) => !c.pending).length;
  if (r.question) { head("ask", "warn", "One question before you submit", r.sub); chip("warn", "Needs review"); $("q-text").textContent = r.question.text; $("q-hint").textContent = r.question.hint; }
  else if (r.status === "review") { head("warn", "warn", "Check these codes before you submit", r.sub); chip("warn", "Needs review"); }
  else if (!n) { head("doc", "", "No codes found", "No supported spine procedure was found in this note. Open Help to see what is covered, or add a code yourself."); chip("", "No codes"); }
  else { head("ok", "ok", `${n} code${n === 1 ? "" : "s"} ready to submit`, r.sub); chip("ok", "Ready"); }
  $("notice").textContent = r.notice || ""; $("notice").hidden = !r.notice;
  $("codes-meta").innerHTML = readsDots(r.confidence.detail === "Updated with your answer." ? "" : r.confidence.detail) || (r.reader === "local" ? "Local model, 1 reading" : "");
  renderNote(); renderRows(); paintMarks();
  bar(r.code_string, r.rule_problems);
  const q = document.querySelector("#doc mark.q");
  if (q) q.scrollIntoView({ block: "center" });
  loadMe();
}

function progress(ev) {
  const set = (id, cls) => { $(id).className = cls; };
  if (ev.step === "reading") {
    set("p-read", ev.done < ev.of ? "now" : "done"); set("p-compare", "wait"); set("p-choose", "wait");
    $("p-read-detail").textContent = ev.of === 1 ? "One reading by the local model." : `${ev.done} of ${ev.of} readings done.`;
  } else if (ev.step === "deciding") { set("p-read", "done"); set("p-compare", "done"); set("p-choose", "now"); }
}

async function codeNote(readerOverride) {
  const text = $("note").value.trim();
  if (text.length < 40) { head("warn", "bad", "Paste a full note first", "The note needs its procedure list and the description of the operation."); $("note").focus(); return; }
  const reader = readerOverride || S.reader;
  S.note = text; S.marks = []; S.question = null;
  setMode("reading"); renderNote();
  head("busy", "busy", "Reading the note", reader === "cloud" ? "This takes about 15 to 30 seconds." : "This takes a few seconds.");
  progress({ step: "reading", done: 0, of: reader === "cloud" ? 3 : 1 });
  try {
    const res = await fetch("/api/code", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ note: text, reader }) });
    if (res.status === 401) { location.href = "/signin"; return; }
    if (!res.ok) { const d = await res.json().catch(() => ({})); const e = new Error(typeof d.detail === "string" ? d.detail : "The note could not be read. Try again."); e.limit = d.limit; throw e; }
    const stream = res.body.getReader(), decoder = new TextDecoder();
    let buffer = "", got = false;
    for (;;) {
      const { value, done } = await stream.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buffer.indexOf("\n")) >= 0) {
        const ev = JSON.parse(buffer.slice(0, nl)); buffer = buffer.slice(nl + 1);
        if (ev.step === "result") { got = true; showResult(ev.result); }
        else if (ev.step === "error") throw new Error(ev.message);
        else progress(ev);
      }
    }
    if (!got) throw new Error("The connection dropped before the codes arrived. Try again.");
  } catch (e) {
    setMode("error");
    head("warn", "bad", e.limit ? "Limit reached" : "The note was not coded", e.message);
    if (e.limit) chip("bad", "Limit reached");
    $("fallback").hidden = reader !== "cloud";
  }
}

async function answer(kind) {
  if (kind === "skip") {                               // the coder decides the open code by hand
    act("answer", null, { answer: "not stated" });
    S.question = null; $("question").hidden = true;
    head("warn", "warn", "Your call on the code in question", "The note does not settle it. Switch the code in question on or off yourself.");
    refresh(); return;
  }
  for (const b of document.querySelectorAll("#question button")) b.disabled = true;
  try { act("answer", null, { answer: kind }); showResult(await api("/api/answer", { session: S.session, answer: kind === "yes" }), true); }
  catch (e) { $("sub").textContent = e.message; $("sub").classList.add("bad"); }
  finally { for (const b of document.querySelectorAll("#question button")) b.disabled = false; }
}

async function submit() {
  const seconds = (performance.now() - S.shownAt) / 1000;
  $("submit").disabled = true;
  try {
    const r = await api("/api/review", { session: S.session, codes: kept(), seconds, actions: S.actions });
    S.final = r.final; S.sel = null; S.review = r.review; paintMarks();
    setMode("done"); resetFeedback();
    const s = Math.round(seconds);
    head("ok", "ok", "Codes submitted", `Reviewed in ${s} second${s === 1 ? "" : "s"}.`);
    if (STUDY) {
      $("next").textContent = S.studyNote.position < S.studyNote.total ? "Next study note" : "See how you did";
      $("fb").hidden = S.studyNote.condition !== "tool";   // feedback is about Spine Coder's explanations
      head("ok", "ok", "Saved", `Note ${S.studyNote.position} of ${S.studyNote.total} done in ${s} seconds.`);
    }
    $("done-codes").innerHTML = tags(r.final);
    $("next").focus();
  } catch (e) { $("sub").textContent = e.message; $("sub").classList.add("bad"); }
  finally { $("submit").disabled = false; }
}

async function copy(button) {
  try { await navigator.clipboard.writeText(S.final); } catch { return; }
  const old = button.textContent; button.textContent = "Copied"; setTimeout(() => (button.textContent = old), 1200);
}

// ---------- feedback after submit ----------
function resetFeedback() {
  S.evidence = "";
  for (const b of document.querySelectorAll("[data-evidence]")) b.setAttribute("aria-pressed", "false");
  $("fb-comment").value = ""; $("fb-note").textContent = ""; $("fb-note").className = "fb-note"; $("fb-send").disabled = false;
}
for (const b of document.querySelectorAll("[data-evidence]")) b.addEventListener("click", () => {
  S.evidence = b.dataset.evidence;
  for (const x of document.querySelectorAll("[data-evidence]")) x.setAttribute("aria-pressed", x === b);
});
$("fb").addEventListener("submit", async (e) => {
  e.preventDefault();
  const note = $("fb-note");
  try {
    await api("/api/feedback", { review: S.review, evidence: S.evidence || "", comment: $("fb-comment").value });
    note.className = "fb-note"; note.textContent = "Thank you. Your feedback was saved."; $("fb-send").disabled = true;
  } catch (err) { note.className = "fb-note bad"; note.textContent = err.message; }
});

// ---------- add a code ----------
async function openAdder() {
  $("add-box").hidden = false; $("add-open").hidden = true;
  if (!S.codeset) S.codeset = await api("/api/codeset");
  drawAdder(); $("add-input").focus();
}
function drawAdder() {
  const q = $("add-input").value.trim().toLowerCase(), have = new Set(S.rows.map((r) => r.code));
  const words = q.split(/[\s,/]+/).filter(Boolean).map((w) => w.replace(/s$/, ""));
  const score = (c) => {
    if (!words.length) return 1;
    const plain = (c.plain + " " + c.words).toLowerCase(), all = plain + " " + c.description.toLowerCase();
    const tokens = all.split(/[^a-z0-9]+/);
    let s = 0;
    for (const w of words) {
      if (c.code.startsWith(w)) s += 5;
      else if (tokens.some((t) => t.startsWith(w))) s += plain.includes(w) ? 2 : 1;
      else return 0;                                     // every word has to match somewhere
    }
    return s;
  };
  S.hits = S.codeset.filter((c) => !have.has(c.code)).map((c) => [score(c), c]).filter(([s]) => s > 0)
    .sort((a, b) => b[0] - a[0] || a[1].code.localeCompare(b[1].code)).map(([, c]) => c).slice(0, 40);
  $("add-list").innerHTML = S.hits.map((c, i) => `<li><button type="button" data-code="${c.code}"${i === 0 && words.length ? ' class="top"' : ""}><b>${c.code}</b><span>${esc(c.plain)}<small>${esc(c.description)}</small></span></button></li>`).join("")
    || `<li><button type="button" disabled>No code in the supported set matches. Try a procedure (ACDF, TLIF, laminectomy), a region (neck, low back) or hardware (screws, plate, cage).</button></li>`;
}
function closeAdder() { $("add-input").value = ""; $("add-box").hidden = true; $("add-open").hidden = false; }
$("add-open").addEventListener("click", openAdder);
$("add-input").addEventListener("input", drawAdder);
$("add-input").addEventListener("keydown", (e) => {
  if (e.key === "Escape") { closeAdder(); $("add-open").focus(); }
  if (e.key === "Enter" && S.hits && S.hits.length) { e.preventDefault(); addCode(S.hits[0].code); }
});
function addCode(code) {
  const c = S.codeset.find((x) => x.code === code);
  S.rows.push({ code: c.code, units: 1, description: c.description, plain: c.plain, basis: "Added by you", color: "added", pending: false, keep: true });
  S.rows.sort((a, b2) => a.code.localeCompare(b2.code));
  act("add", c.code);
  if (STUDY && S.studyNote && S.studyNote.condition === "manual") {   // coding by hand: keep the search open for the next code
    $("add-input").value = ""; drawAdder(); $("add-input").focus();
  } else closeAdder();
  refresh();
}
$("add-list").addEventListener("click", (e) => { const b = e.target.closest("button[data-code]"); if (b) addCode(b.dataset.code); });

// ---------- wiring ----------
for (const b of document.querySelectorAll("[data-reader]")) b.addEventListener("click", () => {
  S.reader = b.dataset.reader;
  for (const x of document.querySelectorAll("[data-reader]")) x.setAttribute("aria-pressed", x === b);
  $("reader-note").textContent = S.reader === "cloud"
    ? "De-identified notes only. The course LLM reads the note 3 times and is the most accurate."
    : "De-identified notes only. The local model sends the note nowhere else, but is much less accurate.";
});
$("run").addEventListener("click", () => codeNote());
$("use-local").addEventListener("click", () => codeNote("local"));
$("note").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) codeNote(); });
$("sample").addEventListener("click", async () => {
  if (!S.examples) S.examples = await api("/api/examples");
  if (!S.examples.length) return;
  $("note").value = S.examples[S.exIdx++ % S.examples.length].note; $("note").scrollTop = 0;
});
$("edit").addEventListener("click", () => { setMode("paste"); $("note").focus(); });
const fresh = () => { $("note").value = ""; setMode("paste"); $("left").scrollTop = 0; $("note").focus(); };
$("clear").addEventListener("click", fresh);
$("next").addEventListener("click", () => (STUDY ? loadStudy() : fresh()));

// ---------- study: half the notes with Spine Coder, half on your own ----------
function studyBar(n) {
  const dots = Array.from({ length: n.total }, (_, i) => `<i class="${i < n.position ? "on" : ""}"></i>`).join("");
  return `<span class="dots" aria-hidden="true">${dots}</span><span>Note <b>${n.position}</b> of ${n.total} · <b>${esc(n.condition_label)}</b></span>`;
}
async function loadStudy() {
  setMode("reading");
  head("busy", "busy", "Opening the next note", "");
  $("progress").hidden = true;
  let n;
  try { n = await api("/api/study"); } catch (e) { setMode("error"); head("warn", "bad", "The study could not load", e.message); return; }
  if (n.finished) return studyEnd(n);
  S.studyNote = n; S.note = n.note; S.reader = "cloud";
  closeAdder();
  if (n.condition === "tool") {
    showResult(n.result);
  } else {
    S.session = n.session; S.marks = []; S.question = null; S.sel = null; S.rows = []; S.actions = []; S.final = "";
    setMode("result");
    head("doc", "", "Code this note on your own", "Search by procedure, region or hardware (for example ACDF, low back, screws), press Enter to add the top match, and set the units. Codes for an extra level (for example 22552, each extra ACDF level) go in once after the main code, with units set to the number of extra levels. Take the time you need: the study measures how long coding takes, not speed under pressure.");
    chip("", "On your own");
    renderNote(); renderRows(); bar("", []);
    openAdder();
    S.shownAt = performance.now();
  }
  $("crumb").textContent = `Note ${n.position} of ${n.total}`;
  $("codes-meta").innerHTML = studyBar(n);
  $("note-meta").textContent = n.title;
  $("left").scrollTop = 0;
}
async function studyEnd(n) {
  if (!S.codeset) S.codeset = await api("/api/codeset").catch(() => []);
  S.studyNote = null;
  setMode("study-end");
  head("ok", "ok", "Study complete. Thank you.", "Here is how you did. Your answers are saved for our course report.");
  chip("ok", "Finished");
  $("crumb").textContent = "Results";
  $("doc").innerHTML = '<h3>THANK YOU</h3><p>Your times and codes were recorded without the note text. If you have a minute, tell the person who invited you what was confusing or useful.</p>';
  $("note-meta").textContent = "";
  const fmt = (c) => `<div class="cond"><div class="lab">${esc(c.label)}</div><div class="big">${c.median_seconds ?? "–"}<small>seconds, median</small></div><div class="sm">${c.exact} of ${c.n} notes matched the reference codes exactly</div></div>`;
  $("cond-grid").innerHTML = n.summary.conditions.map(fmt).join("");
  const meaning = (codes) => (codes || "").split("; ").filter(Boolean).map((c) => { const code = c.split(" x")[0], info = (S.codeset || []).find((x) => x.code === code); return `<span title="${esc(info ? info.plain : "")}">${esc(c)}</span>`; }).join("; ");
  const refCodes = [...new Set(n.summary.notes.flatMap((r) => (r.reference || "").split("; ").map((c) => c.split(" x")[0])))].filter(Boolean).sort();
  $("study-legend").innerHTML = refCodes.map((c) => { const info = (S.codeset || []).find((x) => x.code === c); return `<li><b>${c}</b> ${esc(info ? info.plain : "")}</li>`; }).join("");
  $("study-notes").innerHTML = n.summary.notes.map((r) => `<tr><td>${esc(r.title)}</td><td>${esc(r.condition)}</td><td class="r">${Math.round(r.seconds)}</td><td class="m">${r.yours ? meaning(r.yours) : "none"}</td><td class="m">${meaning(r.reference)}</td><td><span class="chip ${r.exact ? "ok" : "bad"}">${r.exact ? "Exact" : "Different"}</span></td></tr>`).join("");
}
for (const b of document.querySelectorAll("#question [data-answer]")) b.addEventListener("click", () => answer(b.dataset.answer));
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && S.sel && !$("help").open && document.activeElement.id !== "add-input") select(null, false); });
document.addEventListener("keydown", (e) => {
  if (S.mode !== "result" || !S.question || e.metaKey || e.ctrlKey || e.altKey || /INPUT|TEXTAREA/.test(document.activeElement.tagName) || $("help").open) return;
  if (e.key === "y" || e.key === "Y") answer("yes");
  if (e.key === "n" || e.key === "N") answer("no");
});
$("copy").addEventListener("click", () => copy($("copy")));
$("copy-done").addEventListener("click", () => copy($("copy-done")));
$("submit").addEventListener("click", submit);
$("help-open").addEventListener("click", () => $("help").showModal());
$("help-close").addEventListener("click", () => $("help").close());
$("signout").addEventListener("click", async () => { await fetch("/api/logout", { method: "POST" }); location.href = "/signin"; });
if (STUDY) { document.querySelector('.rail a[href="/"]').removeAttribute("aria-current"); $("study-link").setAttribute("aria-current", "page"); loadStudy(); }
else setMode("paste");
loadMe();
