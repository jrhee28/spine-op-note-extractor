// Spine Coder workspace. States: paste -> reading -> result -> done (or error).
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const S = { mode: "paste", reader: "cloud", session: null, note: "", rows: [], marks: [], question: null, sel: null,
            shownAt: 0, actions: [], codeset: null, examples: null, exIdx: 0, me: null, final: "" };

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
    S.me = await api("/api/me");
    $("me").textContent = `${S.me.label} · ${S.me.today} of ${S.me.daily_cap} today`;
    $("admin-link").hidden = !S.me.admin;
  } catch { /* redirected */ }
}

// ---------- screen states ----------
function setMode(mode) {
  S.mode = mode;
  const result = mode === "result" || mode === "done";
  $("main").classList.toggle("result", mode !== "paste");
  $("note").hidden = mode !== "paste";
  $("doc").hidden = mode === "paste";
  $("under-paste").hidden = mode !== "paste";
  $("under-doc").hidden = !result && mode !== "error";
  $("how").hidden = mode !== "paste";
  $("progress").hidden = mode !== "reading";
  $("result").hidden = mode !== "result";
  $("question").hidden = mode !== "result" || !S.question;
  $("done").hidden = mode !== "done";
  $("fallback").hidden = true;
  $("sub").classList.remove("bad");
  if (mode === "paste") {
    head("Paste a note.", "Put the operative note on the page to the left, then select Code note.");
    $("page-meta").textContent = "paste below";
    $("page").classList.remove("focus");
    bar("", []);
  }
}
function head(title, sub) { $("head").textContent = title; $("sub").textContent = sub || ""; }

function bar(codeString, problems) {
  const codes = $("bar-codes");
  codes.textContent = codeString || "None yet";
  codes.classList.toggle("none", !codeString);
  const rule = $("bar-rule");
  const live = S.mode === "result";
  rule.textContent = !live ? "" : problems.length ? problems.join(". ") : codeString ? "Passes all coding rules" : "No codes selected";
  rule.classList.toggle("bad", live && problems.length > 0);
  $("copy").disabled = !codeString || !live;
  $("submit").disabled = !live;
}

// ---------- the note as a page ----------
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
          html += esc(cp.slice(at, a).join("")) + `<mark class="${m.color}" data-codes="${m.codes.join(" ")}" tabindex="0">${esc(cp.slice(a, b).join(""))}</mark>`;
          at = b;
        }
        out.push(`<p>${html}${esc(cp.slice(at, i).join(""))}</p>`);
      }
    }
    start = i + 1;
  }
  $("doc").innerHTML = out.join("");
  $("page-meta").textContent = `${cp.length.toLocaleString()} characters`;
}

function paintMarks() {
  const kept = new Set(S.rows.filter((r) => r.keep).map((r) => r.code));
  const undecided = new Set(S.rows.filter((r) => r.keep === null).map((r) => r.code));
  for (const m of document.querySelectorAll("#doc mark")) {
    const codes = m.dataset.codes.split(" ");
    m.classList.toggle("on", S.sel !== null && codes.includes(S.sel));
    m.classList.toggle("off", !codes.some((c) => kept.has(c) || undecided.has(c)));
  }
  $("page").classList.toggle("focus", S.sel !== null && !!document.querySelector("#doc mark.on"));
}

function select(code, scroll) {
  S.sel = S.sel === code && !scroll ? null : code;
  for (const li of document.querySelectorAll("#list .item")) li.classList.toggle("sel", li.dataset.code === S.sel);
  paintMarks();
  const first = document.querySelector("#doc mark.on");
  if (first && scroll !== false && S.sel) first.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

// ---------- the code list ----------
function renderRows() {
  $("list").innerHTML = S.rows.map((r) => {
    const cls = ["item", r.color, r.keep ? "" : "out", r.keep === false ? "struck" : "", r.code === S.sel ? "sel" : ""].join(" ");
    const locked = r.keep === null && S.question;      // waits on the question
    return `<li class="${cls}" data-code="${r.code}">
      <span class="swatch"></span>
      <div><div class="num">${r.code}</div>
        <div class="units"><button type="button" data-units="-1" aria-label="One unit fewer for ${r.code}">−</button><span>${r.units} unit${r.units === 1 ? "" : "s"}</span><button type="button" data-units="1" aria-label="One unit more for ${r.code}">+</button></div></div>
      <div><div class="what">${esc(r.description)}</div><div class="basis">${esc(r.basis)}</div></div>
      <div class="seg" role="group" aria-label="Keep or remove ${r.code}">
        <button type="button" data-keep="1" aria-pressed="${r.keep === true}" ${locked ? "disabled" : ""}>Keep</button><button type="button" data-keep="0" aria-pressed="${r.keep === false}" ${locked ? "disabled" : ""}>Remove</button></div>
    </li>`;
  }).join("");
}

let checkTimer = null;
function kept() { const o = {}; for (const r of S.rows) if (r.keep) o[r.code] = r.units; return o; }
function refresh() {
  renderRows();
  paintMarks();
  clearTimeout(checkTimer);
  checkTimer = setTimeout(async () => {
    try { const c = await api("/api/check", { codes: kept() }); S.final = c.code_string; if (S.mode === "result") bar(c.code_string, c.problems); } catch { /* keep the last bar */ }
  }, 60);
}
function act(action, code, extra) { S.actions.push({ t: Math.round((performance.now() - S.shownAt) / 100) / 10, action, code, ...extra }); }

$("list").addEventListener("click", (e) => {
  const li = e.target.closest(".item"); if (!li) return;
  const row = S.rows.find((r) => r.code === li.dataset.code);
  if (e.target.dataset.keep) { row.keep = e.target.dataset.keep === "1"; act(row.keep ? "keep" : "remove", row.code); refresh(); return; }
  if (e.target.dataset.units) { row.units = Math.min(12, Math.max(1, row.units + Number(e.target.dataset.units))); act("units", row.code, { units: row.units }); refresh(); return; }
  select(row.code);
});
$("doc").addEventListener("click", (e) => { const m = e.target.closest("mark"); if (m) select(m.dataset.codes.split(" ")[0], false); });

// ---------- result ----------
function showResult(r, keepActions) {
  S.session = r.session; S.marks = r.marks; S.question = r.question; S.sel = null;
  S.rows = r.codes.map((c) => ({ ...c, keep: c.pending ? null : true }));
  if (!keepActions) { S.actions = []; S.shownAt = performance.now(); }
  S.final = r.code_string;
  setMode("result");
  head(r.headline, r.sub);
  if (r.question) { $("q-text").textContent = r.question.text; $("q-hint").textContent = r.question.hint; }
  renderNote(); renderRows(); paintMarks();
  bar(r.code_string, r.rule_problems);
  if (!r.codes.length) $("sub").textContent = "No supported spine procedure was found in this note. See Help for what is covered, or add a code yourself.";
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
  if (text.length < 40) { head("Paste a note.", "Paste the full operative note first. It needs the procedure list and the description of the operation."); $("sub").classList.add("bad"); $("note").focus(); return; }
  const reader = readerOverride || S.reader;
  S.note = text; S.marks = []; S.question = null;
  setMode("reading"); renderNote();
  head("Reading the note.", reader === "cloud" ? "This takes about 15 to 30 seconds." : "This takes a few seconds.");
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
  } catch (e) { fail(e, reader); }
}

function fail(e, reader) {
  setMode("error");
  head(e.limit ? "Limit reached." : "That did not work.", e.message);
  $("sub").classList.add("bad");
  $("fallback").hidden = reader !== "cloud";
}

async function answer(kind) {
  if (kind === "skip") {                               // the coder decides the open code by hand
    act("answer", null, { answer: "not stated" });
    S.question = null; $("question").hidden = true;
    head($("head").textContent.replace("One question.", "Your call."), "The note does not settle it. Keep or remove the code in question yourself.");
    refresh(); return;
  }
  for (const b of document.querySelectorAll(".q-row button")) b.disabled = true;
  try { act("answer", null, { answer: kind }); showResult(await api("/api/answer", { session: S.session, answer: kind === "yes" }), true); }
  catch (e) { $("sub").textContent = e.message; $("sub").classList.add("bad"); }
  finally { for (const b of document.querySelectorAll(".q-row button")) b.disabled = false; }
}

async function submit() {
  const seconds = (performance.now() - S.shownAt) / 1000;
  $("submit").disabled = true;
  try {
    const r = await api("/api/review", { session: S.session, codes: kept(), seconds, actions: S.actions });
    S.final = r.final; S.sel = null; paintMarks();
    setMode("done");
    head("Submitted.", `Decided in ${Math.round(seconds)} second${Math.round(seconds) === 1 ? "" : "s"}.`);
    $("done-codes").textContent = r.final || "No codes";
    bar(r.final, []);
    $("next").focus();
  } catch (e) { $("submit").disabled = false; $("sub").textContent = e.message; $("sub").classList.add("bad"); }
}

async function copy(button) {
  try { await navigator.clipboard.writeText(S.final); } catch { return; }
  const old = button.textContent; button.textContent = "Copied"; setTimeout(() => (button.textContent = old), 1200);
}

// ---------- add a code ----------
async function openAdder() {
  $("add-box").hidden = false; $("add-open").hidden = true;
  if (!S.codeset) S.codeset = await api("/api/codeset");
  drawAdder(); $("add-input").focus();
}
function drawAdder() {
  const q = $("add-input").value.trim().toLowerCase(), have = new Set(S.rows.map((r) => r.code));
  const hits = S.codeset.filter((c) => !have.has(c.code) && (!q || c.code.includes(q) || q.split(/\s+/).every((w) => c.description.toLowerCase().includes(w)))).slice(0, 40);
  $("add-list").innerHTML = hits.map((c) => `<li><button type="button" data-code="${c.code}"><b>${c.code}</b><span>${esc(c.description)}</span></button></li>`).join("")
    || `<li><button type="button" disabled>No code in the supported set matches.</button></li>`;
}
$("add-open").addEventListener("click", openAdder);
$("add-input").addEventListener("input", drawAdder);
$("add-input").addEventListener("keydown", (e) => { if (e.key === "Escape") { $("add-box").hidden = true; $("add-open").hidden = false; $("add-open").focus(); } });
$("add-list").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-code]"); if (!b) return;
  const c = S.codeset.find((x) => x.code === b.dataset.code);
  S.rows.push({ code: c.code, units: 1, description: c.description, basis: "Added by you", color: "added", pending: false, keep: true });
  S.rows.sort((a, b2) => a.code.localeCompare(b2.code));
  act("add", c.code);
  $("add-input").value = ""; $("add-box").hidden = true; $("add-open").hidden = false;
  refresh();
});

// ---------- wiring ----------
for (const b of document.querySelectorAll("[data-reader]")) b.addEventListener("click", () => {
  S.reader = b.dataset.reader;
  for (const x of document.querySelectorAll("[data-reader]")) x.setAttribute("aria-pressed", x === b);
  $("reader-note").textContent = S.reader === "cloud"
    ? "The course LLM reads the note 3 times and is the most accurate. De-identified notes only."
    : "The local model runs on this server and sends the note nowhere else. It is much less accurate.";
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
$("next").addEventListener("click", fresh);
for (const b of document.querySelectorAll(".q-row button")) b.addEventListener("click", () => answer(b.dataset.answer));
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
setMode("paste");
loadMe();
