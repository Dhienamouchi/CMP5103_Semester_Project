"use strict";
// All server and model text goes through textContent (never innerHTML).
const main = document.getElementById("main");
let timer = null, view = 0;

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...children.flat().filter(c => c != null && c !== false));
  return node;
}

async function api(path, body) {
  const res = await fetch(path, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json();
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : data.detail.map(d => d.loc.at(-1) + ": " + d.msg).join("; "));
  return data;
}

const usd = v => v == null ? "unknown" : "$" + Number(v).toFixed(Number(v) >= 1 ? 2 : 6);
const show = v => v == null ? "unknown" : v;
const pct = (a, b) => b ? (100 * a / b).toFixed(1) + "%" : "n/a";
const duration = s => [Math.floor(s / 3600), Math.floor(s / 60) % 60, Math.floor(s % 60)].map(n => String(n).padStart(2, "0")).join(":");
const date = v => v ? new Date(v).toLocaleString() : "unknown";
const status = s => el("span", { class: "status " + s.split(" ")[0] }, s);
const stat = (label, value, note) => el("div", { class: "stat" }, el("span", {}, label), el("b", {}, value), note && el("span", {}, note));
const table = (head, rows) => el("div", { class: "scroll" }, el("table", {},
  el("thead", {}, el("tr", {}, head.map(h => el("th", { scope: "col" }, h)))),
  el("tbody", {}, rows.map(r => el("tr", {}, r.map(c => c instanceof HTMLTableCellElement ? c : el("td", {}, c)))))));

function bar(label, parts, total, note) {
  const track = el("div", { class: "bar", role: "img", "aria-label": `${label}: ${note}` });
  for (const [name, n] of parts) {
    const seg = el("div", { class: name, title: `${name}: ${n}` });
    seg.style.width = (total ? 100 * n / total : 0) + "%";
    track.append(seg);
  }
  return el("div", { class: "row" }, el("span", {}, label), track, el("span", { class: "muted" }, note));
}

const history = rows => table(["Experiment", "Method", "Model", "Dataset", "Status", "Date", "Charged"], rows.map(r =>
  [el("a", { href: "#results/" + r.id }, r.id), show(r.method), show(r.model), r.dataset, status(r.status), date(r.date), usd(r.cost.charged_usd)]));

async function overview() {
  const d = await api("/api/overview");
  return [el("h1", {}, "Overview"),
    el("div", { class: "stats" },
      stat("Experiments", d.total, d.other ? `${d.other} without results` : null),
      stat("Completed", d.completed), stat("Partial or stopped", d.partial),
      stat("Accuracy", pct(d.correct, d.evaluated), `${d.correct} of ${d.evaluated} evaluated puzzles, all methods`),
      stat("Charged to budget", usd(d.cost.charged_usd), `measured ${usd(d.cost.measured_usd)}`)),
    el("h2", {}, "Accuracy by method"),
    el("div", { class: "panel" }, Object.entries(d.by_method).map(([m, v]) =>
      bar(m, [["correct", v.correct]], v.evaluated, `${v.correct}/${v.evaluated} (${pct(v.correct, v.evaluated)})`)),
      Object.keys(d.by_method).length ? null : "No evaluated puzzles yet."),
    el("h2", {}, "Recent experiments"), history(d.recent)];
}

async function newExperiment() {
  const o = await api("/api/options");
  const field = (label, control) => el("label", {}, label, control);
  const id = el("input", { required: true, pattern: "[A-Za-z0-9_\\-]{1,60}", placeholder: "cot-02", autocomplete: "off" });
  const method = el("select", {}, o.methods.map(m => el("option", { value: m.name }, m.name)));
  const modelSelect = el("select", {}, o.models.map(m => el("option", { value: m }, m)));
  const reps = el("input", { type: "number", min: 1, max: 5, value: 1 });
  const breadth = el("input", { type: "number", min: 1, max: 10, value: 5 });
  const samples = el("input", { type: "number", min: 1, max: 10, value: 3 });
  const tot = el("fieldset", {}, el("legend", {}, "ToT BFS parameters"), field("Beam width (b)", breadth), field("Value samples per state", samples));
  const model = el("p", { class: "muted" }), estimate = el("div", { class: "panel" }), error = el("p", { class: "error", role: "alert" });
  const boxes = o.puzzles.map(p => el("input", { type: "checkbox", value: p.id, checked: true }));
  const confirm = el("input", { type: "checkbox" });
  const submit = el("button", { class: "primary", type: "submit", disabled: true }, "Start experiment");
  const params = () => ({ method: method.value, model: modelSelect.value, puzzle_ids: boxes.filter(b => b.checked).map(b => b.value),
    repetitions: Number(reps.value), breadth: Number(breadth.value), n_evaluate: Number(samples.value) });
  let request = 0;

  async function update() {
    const m = o.methods.find(x => x.name === method.value), mine = ++request;
    tot.hidden = m.name !== "tot_bfs";
    model.textContent = `Reasoning effort ${m.reasoning_effort}, max ${m.max_output_tokens} output tokens (fixed by the method), prompt ${m.prompt_version}.`;
    submit.disabled = !confirm.checked || !params().puzzle_ids.length;
    try {
      const e = await api("/api/estimate", params());
      if (mine !== request) return;
      estimate.replaceChildren(
        el("strong", {}, e.upper_bound_usd ? `Worst-case upper bound: ${usd(e.upper_bound_usd)}` : "No reliable total estimate"),
        el("div", {}, e.upper_bound_usd ? "Every call at its token limits, with every retry used. Actual cost is usually much lower."
          : "The number of ToT calls depends on the model's replies."),
        el("div", { class: "muted" }, `Worst case per call ${usd(e.per_call_worst_usd)}. Budget: ${usd(e.remaining_usd)} left of the ${usd(e.threshold_usd)} safety threshold.`));
    } catch (err) { if (mine === request) estimate.replaceChildren(el("span", { class: "error" }, err.message)); }
  }

  const form = el("form", { onchange: update, onsubmit: async ev => {
    ev.preventDefault();
    submit.disabled = true;
    error.textContent = "";
    try {
      await api("/api/experiments", { ...params(), experiment_id: id.value, confirm: confirm.checked });
      location.hash = "#live";
    } catch (err) { error.textContent = err.message; submit.disabled = false; }
  } },
    field("Model", modelSelect), field("Method", method), model,
    field("Experiment ID (unused)", id),
    el("button", { type: "button", onclick: () => { id.value = `${method.value}-${crypto.randomUUID().slice(0, 8)}`; } }, "Generate random ID"),
    el("fieldset", {}, el("legend", {}, `Puzzles: frozen pilot selection, dataset ${o.dataset}`),
      o.puzzles.map((p, i) => el("label", {}, boxes[i], `${p.id} · ${p.band} · ${p.numbers.join(" ")}`))),
    field("Repetitions (each gets its own ID suffix -r0, -r1, …)", reps), tot, estimate,
    el("fieldset", {}, el("label", {}, confirm, "I understand this sends paid API requests.")), submit, error);
  update();
  return [el("h1", {}, "New experiment"), form];
}

// The live page is rebuilt on every poll: pop a card only the first time it finishes, and
// start the loop animations at the clock's phase so a rebuild does not restart them.
const popped = new Set();

// One line per reply: what was asked, and the gist of the answer.
function stepLine(a) {
  const lines = a.reply.trim().split("\n").filter(Boolean);
  const moves = lines.filter(l => l.includes("left:")).length;
  const [name, gist] = a.step === "proposing next steps" ? ["propose", `${moves} moves`]
    : a.step === "scoring numbers" ? ["score", lines.at(-1)]
    : a.step === "checking an answer" ? ["check", lines.at(-1)] : ["answer", lines.at(-1)];
  return el("li", { title: a.reply }, el("b", {}, name), ` ${a.input.replace("Answer: ", "")} → ${gist ?? ""}`);
}

function cards(e, outcome, activity) {
  return el("div", { class: "cards" }, e.summary.results.map(r => {
    const state = outcome(r), read = e.lenient[r.puzzle_id];
    const done = !["pending", "solving"].includes(state);
    const fresh = done && !popped.has(e.id + r.puzzle_id);
    if (done) popped.add(e.id + r.puzzle_id);
    const tiles = r.numbers.map((n, i) => {
      const tile = el("span", { class: "tile" }, String(n));
      if (state === "solving") tile.style.animationDelay = `${i * 150 - Date.now() % 1200}ms`;
      return tile;
    });
    return el("div", { class: `card ${state.replace(" ", "-")}${fresh ? " fresh" : ""}` },
      el("div", { class: "muted" }, r.puzzle_id),
      el("div", { class: "tiles" }, tiles),
      status(state),
      el("div", { class: "expr" }, read?.answer ?? r.answer ?? ""),
      read ? el("div", { class: "muted" }, `lenient: ${read.correct ? "correct" : "incorrect"}`) : null,
      activity?.[r.puzzle_id] && el("ul", { class: "steps" }, activity[r.puzzle_id].map(stepLine)),
      r.attempts > 0 && el("div", { class: "muted small" }, `${r.attempts} request${r.attempts > 1 ? "s" : ""}`));
  }));
}

function results(e, attempted, current, activity) {
  const s = e.summary;
  if (!s) return [el("div", { class: "panel" }, e.error || "No puzzle results were stored for this experiment; only its cost is known.")];
  const c = s.counts;
  const outcome = r => r.outcome !== "not_evaluated" || !attempted ? r.outcome.replace("_", " ")
    : r.puzzle_id === current ? "solving" : attempted.includes(r.puzzle_id) ? "failed" : "pending";
  const extra = Object.values(e.lenient).filter(x => x.correct).length;
  const exp = kind => el("a", { href: `/api/experiments/${e.id}/export/${kind}`, download: true }, `Export ${kind}`);
  return [
    s.partial && e.status !== "running" && el("p", { class: "partial status" }, `Partial run: ${c.not_evaluated} of ${s.expected} puzzles not evaluated. Accuracy covers evaluated puzzles only.`),
    e.error && el("p", { class: "error" }, e.error),
    el("div", { class: "stats" },
      stat("Accuracy", pct(c.correct, s.evaluated), `${c.correct} of ${s.evaluated} evaluated`),
      extra > 0 && stat("Lenient reading", pct(c.correct + extra, s.evaluated), `${c.correct + extra} of ${s.evaluated}; post-hoc, not the research score`),
      stat("Evaluated", `${s.evaluated}/${s.expected}`),
      stat("Tokens in / out", `${e.cost.input_tokens} / ${e.cost.output_tokens}`, `${e.cost.calls} API calls`),
      stat("Charged to budget", usd(e.cost.charged_usd), `measured ${usd(e.cost.measured_usd)}`)),
    el("div", { class: "panel" },
      bar("Outcomes", ["correct", "incorrect", "incomplete"].map(k => [k, c[k]]), s.expected,
        `${c.correct} / ${c.incorrect} / ${c.incomplete}`),
      el("div", { class: "muted" }, "correct / incorrect / incomplete; the rest is not evaluated")),
    el("h2", {}, "Puzzles"),
    attempted ? cards(e, outcome, activity) : table(["Puzzle", "Numbers", "Outcome", "Answer", "Tokens in / out", "Latency (s)", "Cost"], s.results.map(r =>
      [r.puzzle_id, r.numbers.join(" "), status(outcome(r)),
        el("td", { class: "answer" }, e.lenient[r.puzzle_id]?.answer ?? r.answer ?? "",
          e.lenient[r.puzzle_id] ? el("div", { class: e.lenient[r.puzzle_id].correct ? "correct" : "muted" }, `lenient: ${e.lenient[r.puzzle_id].correct ? "correct" : "incorrect"}; strict read ${r.answer}`) : null,
          r.error ? el("div", { class: "muted" }, r.error) : null),
        `${show(r.input_tokens)} / ${show(r.output_tokens)}`, r.latency_s == null ? "unknown" : r.latency_s.toFixed(2), usd(r.cost_usd)])),
    el("p", {}, exp("summary"), " · ", e.has_raw ? exp("raw") : null)];
}

async function resultsPage(id) {
  const e = await api("/api/experiments/" + encodeURIComponent(id));
  const log = el("pre", {});
  return [el("h1", {}, e.id), el("p", {}, status(e.status), ` · ${show(e.method)} · ${show(e.model)} · dataset ${e.dataset} · ${date(e.date)}`,
    e.params && Object.keys(e.params).length ? ` · b=${e.params.breadth}, n=${e.params.n_evaluate}` : ""),
    results(e),
    el("h2", {}, "Log"), el("button", { onclick: async () => { log.textContent = await (await fetch(`/api/experiments/${e.id}/log`)).text(); } }, "Load log"), log];
}

async function live() {
  const mine = view;
  const j = await api("/api/job");
  if (mine !== view) return [];
  if (!j.ids.length) return [el("h1", {}, "Live execution"), el("p", {}, "Nothing has been started since the server started. ", el("a", { href: "#new" }, "New experiment"))];
  const e = j.experiment, s = e.summary;
  const done = s ? s.evaluated : 0;
  const failed = s ? s.results.filter(r => r.outcome === "not_evaluated" && j.attempted.includes(r.puzzle_id) && r.puzzle_id !== j.current).length : 0;
  if (j.running) timer = setTimeout(render, 1500);
  return [el("h1", {}, "Live execution"),
    el("p", { role: "status" }, status(j.running ? "running" : e.status), ` · ${j.active}`,
      j.ids.length > 1 ? ` (run ${j.ids.indexOf(j.active) + 1} of ${j.ids.length})` : "",
      j.running && j.current ? ` · solving ${j.current}` : ""),
    j.elapsed_s != null && el("p", { class: "muted" }, `Time elapsed ${duration(j.elapsed_s)}`),
    j.running && el("button", { type: "button", disabled: j.stopping, onclick: async () => {
      if (!window.confirm("Stop this run? The request in progress finishes, nothing more is sent, and this experiment ID cannot be run again.")) return;
      try { await api("/api/job/stop", {}); } catch (err) { window.alert(err.message); }
      render();
    } }, j.stopping ? "Stopping…" : "Stop run"),
    s && bar("Progress", [["done", done + failed]], s.expected, `${done} done, ${failed} failed, ${s.expected - done - failed} left`),
    results(e, j.attempted, j.running ? j.current : null, j.activity),
    el("h2", {}, "Log"), el("pre", {}, j.log.join("\n"))];
}

async function historyPage() {
  return [el("h1", {}, "Experiment history"), history(await api("/api/experiments"))];
}

async function render() {
  clearTimeout(timer);
  const mine = ++view;
  const [page, arg] = (location.hash.slice(1) || "overview").split("/");
  for (const a of document.querySelectorAll("nav a")) a.toggleAttribute("aria-current", a.hash === "#" + page);
  const pages = { overview, new: newExperiment, live, history: historyPage, results: () => resultsPage(arg) };
  try {
    const nodes = await (pages[page] || overview)();
    if (mine === view) {
      const y = window.scrollY;
      main.replaceChildren(...nodes.flat().filter(Boolean));
      window.scrollTo(0, y);
    }
  } catch (err) {
    if (mine === view) main.replaceChildren(el("p", { class: "error", role: "alert" }, err.message));
    if (page === "live" && mine === view) timer = setTimeout(render, 5000);
  }
}
window.addEventListener("hashchange", () => { window.scrollTo(0, 0); render(); });
render();
