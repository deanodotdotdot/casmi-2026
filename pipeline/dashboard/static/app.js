"use strict";
// The query dashboard: pick a dataset and a query, read its 25 guesses, their score terms and their spectra.

const TERMS = [
  { k: "class_prior", name: "Class prior", c: "--t1", tip: "The prior less its literature part: the class share (annotated or PubChem-only), natural-product-likeness's share, npflag and npobt" },
  { k: "literature", name: "Literature", c: "--t2", tip: "λ × (log(1 + PubMed count) + log(1 + patent count))" },
  { k: "formula", name: "Formula", c: "--t3", tip: "a × the formula's score against the query's peaks" },
  { k: "spectral", name: "Ranker cosine", c: "--t4", tip: "b × the mean of three ranker checkpoints' cosines (sim67, sim50, final30B)" },
  { k: "simulated", name: "GLACIER", c: "--t5", tip: "c × the cosine with GLACIER's simulated [M+H]+ spectrum at 35 eV (each query's first 100 candidates by the ranker's score)" },
  { k: "fragment", name: "Fragments", c: "--t6", tip: "f × frag + l × loss: the bond-cut fragments and losses that explain the peaks (first 100)" },
  { k: "analogue", name: "Analogues", c: "--t7", tip: "an × the analogue term in its substructure form (first 100)" },
];
const STATUS = [
  ["place 1", "1"], ["places 2 to 25", "2–25"], ["past place 25", "26–100"], ["past place 100", "past 100"],
  ["answer not a candidate", "not a candidate"], ["no candidates", "no candidates"],
];
const ANNOTATIONS = [
  ["in_coconut", "COCONUT"], ["in_taxonomy", "taxonomy"], ["in_pathway", "pathway"], ["in_pubchemlite", "PubChemLite"], ["in_chebi", "ChEBI"],
  ["in_norman", "NORMAN"], ["chebi_id", "ChEBI ID"], ["drugbank", "DrugBank"], ["hmdb", "HMDB"], ["kegg", "KEGG"], ["lipidmaps", "LIPID MAPS"],
  ["metabolights", "MetaboLights"], ["metabolomics_workbench", "Metabolomics Workbench"],
];

const S = {
  datasets: [], dataset: null, queries: [], cols: {}, filtered: [], sort: { key: "molecule_id", dir: 1 },
  status: new Set(STATUS.map((s) => s[0])), molecule: null, data: null, key: null, spectrum: 0, refRow: null, spectra: null,
};
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const dark = () => css("color-scheme") === "dark";
const isNum = (x) => typeof x === "number" && isFinite(x);
const MINUS = "−";
function fmt(x, d = 2) { return isNum(x) ? x.toFixed(d).replace("-", MINUS) : "—"; }
function signed(x, d = 2) { return isNum(x) ? (x > 0 ? "+" : x < 0 ? MINUS : "") + Math.abs(x).toFixed(d) : "—"; }
function pct(x) { if (!isNum(x)) return "—"; if (x >= 0.995) return "100%"; if (x < 0.005) return x > 0 ? "<1%" : "0%"; return Math.round(x * 100) + "%"; }
function svgUrl(smiles, w, h) { return `/api/structure.svg?w=${w}&h=${h}&dark=${dark() ? 1 : 0}&smiles=${encodeURIComponent(smiles)}`; }
async function api(path) {
  const r = await fetch(path);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

// ------------------------------------------------------------------------------------------------ the URL's state
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return { d: p.get("d"), m: p.get("m"), k: p.get("k") };
}
function writeHash() {
  const p = new URLSearchParams();
  if (S.dataset) p.set("d", S.dataset);
  if (S.molecule) p.set("m", S.molecule);
  if (S.key) p.set("k", S.key);
  history.replaceState(null, "", "#" + p.toString());
}

// ------------------------------------------------------------------------------------------------ the datasets and queries
async function start() {
  setupTheme();
  setupTip();
  const h = readHash();
  try {
    const j = await api("/api/datasets");
    S.datasets = j.datasets;
  } catch (e) {
    $("#qtable tbody").innerHTML = `<tr><td class="error">${esc(e.message)}</td></tr>`;
    return;
  }
  const sel = $("#dataset");
  sel.innerHTML = S.datasets.map((d) => `<option value="${esc(d.id)}">${esc(d.name)} (${d.queries.toLocaleString()})</option>`).join("");
  sel.addEventListener("change", () => loadDataset(sel.value));
  $("#search").addEventListener("input", applyFilters);
  $("#fold").addEventListener("change", applyFilters);
  $("#trained").addEventListener("change", applyFilters);
  document.querySelectorAll("#qtable th[data-sort]").forEach((th) => th.addEventListener("click", () => {
    const k = th.dataset.sort;
    S.sort = { key: k, dir: S.sort.key === k ? -S.sort.dir : 1 };
    applyFilters();
  }));
  document.addEventListener("keydown", onKey);
  const first = S.datasets.find((d) => d.id === h.d) ? h.d : S.datasets[0]?.id;
  if (first) { sel.value = first; await loadDataset(first, h.m, h.k); }
}

async function loadDataset(id, molecule, key) {
  S.dataset = id;
  const d = S.datasets.find((x) => x.id === id);
  $("#top-set").innerHTML = `Set of weights <span class="mono">${esc(d.weights_set)}</span> · the library on, the query's own spectra hidden (Kaggle's order) · prepared ${esc(d.date)}`;
  $("#qtable tbody").innerHTML = `<tr><td colspan="6" class="empty">Loading…</td></tr>`;
  const j = await api(`/api/queries?dataset=${encodeURIComponent(id)}`);
  S.cols = Object.fromEntries(j.columns.map((c, i) => [c, i]));
  S.queries = j.rows.map((r) => Object.fromEntries(j.columns.map((c, i) => [c, r[i]])));
  const counts = {};
  S.queries.forEach((q) => { counts[q.status] = (counts[q.status] || 0) + 1; });
  $("#status-chips").innerHTML = STATUS.filter(([s]) => counts[s]).map(([s, label]) =>
    `<button class="chip" type="button" data-status="${esc(s)}" aria-pressed="${S.status.has(s)}">${esc(label)}<span class="n">${counts[s]}</span></button>`).join("");
  document.querySelectorAll("#status-chips .chip").forEach((b) => b.addEventListener("click", (ev) => {
    const s = b.dataset.status;
    if (ev.altKey || ev.metaKey) { S.status = new Set([s]); }  // alt-click: this one only
    else if (S.status.has(s)) S.status.delete(s); else S.status.add(s);
    document.querySelectorAll("#status-chips .chip").forEach((c) => c.setAttribute("aria-pressed", S.status.has(c.dataset.status)));
    applyFilters();
  }));
  applyFilters();
  const m = S.queries.find((q) => q.molecule_id === molecule) ? molecule : S.filtered[0]?.molecule_id;
  if (m) await selectQuery(m, key);
}

function applyFilters() {
  const text = $("#search").value.trim().toLowerCase();
  const fold = $("#fold").value, trained = $("#trained").value;
  S.filtered = S.queries.filter((q) => {
    if (!S.status.has(q.status)) return false;
    if (fold === "dev" && !q.development) return false;
    if (fold === "ext" && q.development) return false;
    if (trained === "trained" && !q.trained_on) return false;
    if (trained === "never" && q.trained_on) return false;
    if (text) {
      const hay = `${q.molecule_id} ${q.answer_key} ${q.answer_formula} ${q.first_key}`.toLowerCase();
      if (!hay.includes(text)) return false;
    }
    return true;
  });
  const { key, dir } = S.sort;
  const val = (q) => (key === "place" ? placeSortValue(q) : q[key]);
  S.filtered.sort((a, b) => {
    const x = val(a), y = val(b);
    if (x === y) return 0;
    if (x === null || x === undefined) return 1;
    if (y === null || y === undefined) return -1;
    return (x < y ? -1 : 1) * dir;
  });
  document.querySelectorAll("#qtable th[data-sort]").forEach((th) =>
    th.setAttribute("aria-sort", th.dataset.sort === key ? (dir > 0 ? "ascending" : "descending") : "none"));
  $("#query-count").textContent = `${S.filtered.length.toLocaleString()} of ${S.queries.length.toLocaleString()} queries`;
  renderQueryTable();
}
function placeSortValue(q) {
  if (isNum(q.place)) return q.place;
  return { "past place 100": 1000, "answer not a candidate": 2000, "no candidates": 3000 }[q.status] ?? 4000;
}
function placeText(q) {
  if (isNum(q.place)) return String(q.place);
  return { "past place 100": ">100", "answer not a candidate": "none", "no candidates": "—" }[q.status] ?? "—";
}

function renderQueryTable() {
  const rows = S.filtered.map((q) => `<tr data-m="${esc(q.molecule_id)}" aria-selected="${q.molecule_id === S.molecule}">
      <td class="id" title="${esc(q.molecule_id)}">${esc(q.molecule_id.replace(/^ev-/, ""))}</td>
      <td class="num ${q.place === 1 ? "place-1" : ""}">${placeText(q)}</td>
      <td>${esc(q.answer_formula)}</td>
      <td class="num">${fmt(q.exact_mass, 1)}</td>
      <td class="num">${isNum(q.n_candidates) ? q.n_candidates.toLocaleString() : "—"}</td>
      <td class="num">${q.place === 1 ? "0" : fmt(q.answer_gap, 1)}</td></tr>`).join("");
  const tb = $("#qtable tbody");
  tb.innerHTML = rows || `<tr><td colspan="6" class="empty">No query passes the filters.</td></tr>`;
  tb.querySelectorAll("tr[data-m]").forEach((tr) => tr.addEventListener("click", () => selectQuery(tr.dataset.m)));
}

// ------------------------------------------------------------------------------------------------ one query
async function selectQuery(m, key) {
  S.molecule = m;
  document.querySelectorAll("#qtable tbody tr").forEach((tr) => tr.setAttribute("aria-selected", tr.dataset.m === m));
  $(`#qtable tr[data-m="${CSS.escape(m)}"]`)?.scrollIntoView({ block: "nearest" });
  $("#gtable tbody").innerHTML = `<tr><td colspan="10" class="empty">Loading…</td></tr>`;
  let j;
  try { j = await api(`/api/query?dataset=${encodeURIComponent(S.dataset)}&molecule=${encodeURIComponent(m)}`); }
  catch (e) { $("#gtable tbody").innerHTML = `<tr><td colspan="10" class="error">${esc(e.message)}</td></tr>`; return; }
  if (S.molecule !== m) return;  // another query was chosen meanwhile
  S.data = j;
  S.spectrum = 0;
  renderQueryHead();
  renderLegend();
  renderGuesses();
  const keys = j.guesses.map((g) => g.key);
  selectGuess(keys.includes(key) ? key : keys[0]);
}

function renderQueryHead() {
  const q = S.data.query;
  const sp = S.data.spectra;
  const good = q.place === 1;
  const where = isNum(q.place) ? `Answer at place ${q.place}` : ({ "past place 100": "Answer past place 100", "answer not a candidate": "Answer not a candidate", "no candidates": "No candidates" }[q.status] || q.status);
  const off = isNum(q.place_library_off) ? `library off: place ${q.place_library_off}` : "";
  const facts = [
    q.development ? `fold ${esc(q.fold)}` : "external-check fold",
    q.trained_on ? "the ranker was trained on the answer" : "the ranker never saw the answer",
    isNum(q.n_target_references_surviving) ? `${q.n_target_references_surviving} reference spectra of the answer left in the library` : null,
    q.pubchem_only === true ? "answer PubChem-only" : q.pubchem_only === false ? "answer annotated" : null,
    q.in_competition_train ? "answer in the competition train file" : null,
  ].filter(Boolean);
  const spectra = sp.map((s) => `${esc(s.adduct)} · ${esc(s.instrument_type)} · ${esc(s.collision_energy || "energy not given")}`).join("; ");
  $("#query-head").innerHTML = `
    <h1 class="mono">${esc(q.molecule_id)}</h1>
    <div class="answer-box">
      <div><div class="place-big ${good ? "good" : ""}">${esc(where)}</div><div class="muted">${esc(off)}</div>
      <div class="muted">answer score ${fmt(q.answer_score)}, gap ${q.place === 1 ? "0" : fmt(q.answer_gap)}</div></div>
      ${q.answer_smiles ? `<img alt="The answer's structure" src="${svgUrl(q.answer_smiles, 300, 210)}" data-tip="The answer: ${esc(q.answer_key)}">` : ""}
    </div>
    <div class="line">Answer <b>${esc(q.answer_formula)}</b> · ${fmt(q.exact_mass, 4)} Da · key <span class="mono">${esc(q.answer_key)}</span></div>
    <div class="line">${sp.length} query spectr${sp.length === 1 ? "um" : "a"}: ${spectra || "none"}</div>
    <div class="line">${isNum(q.n_candidates) ? q.n_candidates.toLocaleString() : "no"} candidates · ${q.n_promoted || 0} promoted by the library${q.isomer_status ? ` · isomer stage: ${esc(String(q.isomer_status).replaceAll("_", " "))}` : ""}</div>
    <div class="line muted">${facts.join(" · ")}</div>`;
}

function renderLegend() {
  const d = S.datasets.find((x) => x.id === S.dataset);
  $("#legend").innerHTML = TERMS.map((t) => `<span data-tip="${esc(t.tip)}"><span class="sw" style="background:var(${t.c})"></span>${esc(t.name)}</span>`).join("")
    + `<span class="note" data-tip="${esc("Each bar is one guess's score split into its terms, on one scale for every row. Negative terms extend left of zero. " + (d?.fragment || ""))}">Bars share one scale · zero at the gap</span>`;
}

// the stacked bar of one guess's terms, on the scale [lo, hi]
function termBar(g, lo, hi, W = innerWidth <= 1700 ? 140 : 200, H = 18) {
  if (!g.scored) return `<span class="muted" data-tip="${esc("Past the stage's first 100 candidates with the library off: the default set's score was not written.")}">score not written</span>`;
  const x = (v) => ((v - lo) / (hi - lo)) * W;
  const z = x(0);
  let pos = 0, neg = 0, parts = "";
  const segs = [];
  for (const t of TERMS) {
    const v = g[t.k];
    if (!isNum(v) || v === 0) continue;
    if (v > 0) { segs.push([t, z + (x(pos) - z), x(pos + v) - x(pos), v]); pos += v; }
    else { segs.push([t, x(neg + v), x(neg) - x(neg + v), v]); neg += v; }
  }
  for (const [t, x0, w, v] of segs) {
    const gap = w > 3 ? 1 : 0;  // the 2px surface gap: 1px off each side
    parts += `<rect x="${(x0 + gap).toFixed(1)}" y="3" width="${Math.max(0.8, w - 2 * gap).toFixed(1)}" height="${H - 6}" fill="var(${t.c})"
      data-tip="${esc(`${t.name}: ${signed(v)}`)}"/>`;
  }
  const r = 4, y0 = 3, y1 = H - 3, xp = x(pos), xn = x(neg);
  const clipP = `M${z},${y0} H${Math.max(z, xp - r)} Q${xp},${y0} ${xp},${y0 + r} V${y1 - r} Q${xp},${y1} ${Math.max(z, xp - r)},${y1} H${z} Z`;
  const clipN = `M${z},${y0} H${Math.min(z, xn + r)} Q${xn},${y0} ${xn},${y0 + r} V${y1 - r} Q${xn},${y1} ${Math.min(z, xn + r)},${y1} H${z} Z`;
  const id = "c" + Math.random().toString(36).slice(2, 9);
  return `<svg width="${W}" height="${H}" role="img" aria-label="score terms">
    <defs><clipPath id="${id}"><path d="${clipP}"/><path d="${clipN}"/></clipPath></defs>
    <g clip-path="url(#${id})">${parts}</g>
    <line x1="${z}" x2="${z}" y1="0" y2="${H}" stroke="var(--axis)" stroke-width="1"/></svg>`;
}

// the library cosine in the guesses table: bold when it promoted the candidate
function libCell(g) {
  if (g.promoted) return `<span class="promoted" data-tip="Promoted: 0.7 or more. Placed among the promoted candidates by this cosine.">${fmt(g.library_cosine, 3)}</span>`;
  if (isNum(g.library_cosine)) return `<span class="muted" data-tip="Under 0.7: not promoted. Placed by score.">${fmt(g.library_cosine, 3)}</span>`;
  if (!g.n_reference) return `<span class="muted" data-tip="No reference spectrum of this structure: placed by score.">none</span>`;
  return `<span class="muted" data-tip="Under 0.7, or no visible reference spectrum under the query's adducts: not promoted, placed by score. The run did not write this candidate's value; the details pane computes it.">&lt;0.7</span>`;
}

function seenBadges(g) {
  const b = [];
  if (g.in_competition_train) b.push(`<span class="badge strong" data-tip="In the competition's train file">Train</span>`);
  if (g.ranker_measured) b.push(`<span class="badge strong" data-tip="The ranker's checkpoints were trained on measured spectra of this structure">Ranker</span>`);
  if (g.ranker_simulated) b.push(`<span class="badge" data-tip="sim50 and sim67 saw GLACIER's simulated spectra of this structure">Sim</span>`);
  if (g.n_reference > 0) b.push(`<span class="badge" data-tip="${esc(`${g.n_reference} reference spectra: ${g.reference_by_adduct}`)}">Ref ${g.n_reference}</span>`);
  if (isNum(g.nearest_measured) && !g.ranker_measured) b.push(`<span class="badge" data-tip="${esc(`The nearest structure the ranker was trained on: Tanimoto ${fmt(g.nearest_measured)} (${g.nearest_measured_key})`)}">near ${fmt(g.nearest_measured)}</span>`);
  return b.join("");
}

function renderGuesses() {
  const gs = S.data.guesses;
  let lo = 0, hi = 0;
  for (const g of gs) {
    if (!g.scored) continue;
    let p = 0, n = 0;
    for (const t of TERMS) { const v = g[t.k]; if (isNum(v)) { if (v > 0) p += v; else n += v; } }
    hi = Math.max(hi, p); lo = Math.min(lo, n);
  }
  if (hi - lo < 1e-9) hi = lo + 1;
  let html = "", pinned = false;
  const top = gs.filter((g) => isNum(g.place) && g.place <= 25);
  const nPromoted = top.filter((g) => g.promoted).length;
  if (top.length && !nPromoted) {
    html += `<tr class="divider rule"><td colspan="10">The library promoted no candidate: the order is by score.</td></tr>`;
  }
  for (const [i, g] of gs.entries()) {
    const inTop = isNum(g.place) && g.place <= 25;
    if (inTop && i === 0 && g.promoted) {
      const all = S.data.query.n_promoted || nPromoted;
      html += `<tr class="divider rule"><td colspan="10"><b>Promoted by the library</b>: ${all} candidate${all === 1 ? "" : "s"} whose reference spectra match the query at a library cosine of 0.7 or more, with the query's own spectra hidden${all > nPromoted ? ` (${nPromoted} of them among the 25)` : ""}. The stage puts them first, <b>ordered by that cosine, not by score</b>.</td></tr>`;
    }
    if (inTop && i > 0 && !g.promoted && gs[i - 1].promoted) {
      html += `<tr class="divider rule"><td colspan="10"><b>Every other candidate, ordered by score.</b></td></tr>`;
    }
    if (!pinned && !inTop) {
      pinned = true;
      const where = isNum(g.place) ? `at place ${g.place}` : "past place 100: the stage did not write its score";
      html += `<tr class="divider"><td colspan="10">The answer stands ${esc(where)}.</td></tr>`;
    }
    const cls = g.is_answer ? "answer" : "";
    const offTip = isNum(g.place_library_off) ? `library off: place ${g.place_library_off}` : "past the first 100 with the library off";
    html += `<tr class="${cls}" data-k="${esc(g.key)}" aria-selected="${g.key === S.key}">
      <td class="place num">${isNum(g.place) ? g.place : "—"}${g.promoted || (isNum(g.place_library_off) && g.place_library_off !== g.place) ? `<span class="off" data-tip="${esc(offTip)}">off ${isNum(g.place_library_off) ? g.place_library_off : ">100"}</span>` : ""}</td>
      <td class="struct"><img loading="lazy" alt="" src="${svgUrl(g.smiles, 248, 172)}"></td>
      <td class="guess"><div class="key">${esc(g.key)}</div><div class="ink2">${esc(g.formula_text || "")}${isNum(g.formula_rank) ? ` <span class="muted" data-tip="The formula's rank by its score">· formula ${g.formula_rank}</span>` : ""}</div>
        <div class="badges">${g.is_answer ? `<span class="badge answer">★ Answer</span>` : ""}<span class="badge">${g.annotated ? "Annotated" : g.annotated === false ? "PubChem-only" : "?"}</span></div></td>
      <td class="num lib">${libCell(g)}</td>
      <td class="num">${fmt(g.score)}</td>
      <td class="num">${g.scored ? signed(g.gap) : "—"}</td>
      <td class="num">${pct(g.share)}</td>
      <td class="bar">${termBar(g, lo, hi)}</td>
      <td><div class="badges">${seenBadges(g)}</div></td>
      <td class="num">${fmt(g.tanimoto_to_answer)}${g.same_formula_as_answer && !g.is_answer ? `<div class="muted" style="font-size:10.5px">same formula</div>` : ""}</td></tr>`;
  }
  const tb = $("#gtable tbody");
  tb.innerHTML = html || `<tr><td colspan="10" class="empty">This query has no candidates.</td></tr>`;
  tb.querySelectorAll("tr[data-k]").forEach((tr) => tr.addEventListener("click", () => selectGuess(tr.dataset.k)));
}

// ------------------------------------------------------------------------------------------------ one guess
function selectGuess(key) {
  S.key = key;
  S.refRow = null;
  writeHash();
  document.querySelectorAll("#gtable tbody tr[data-k]").forEach((tr) => tr.setAttribute("aria-selected", tr.dataset.k === key));
  $(`#gtable tr[data-k="${CSS.escape(key || "")}"]`)?.scrollIntoView({ block: "nearest" });
  renderDetail();
  loadSpectra();
}

function orderText(g) {
  const n = S.data.query.n_promoted || 0;
  const off = isNum(g.place_library_off) ? `with the library off it would stand at place ${g.place_library_off}` : "with the library off it stands past place 100";
  if (g.promoted) return `Promoted: placed among the ${n} promoted candidates by its library cosine, not by its score; ${off}.`;
  if (!isNum(g.place)) return `Not promoted; ${off}.`;
  return n ? `Not promoted: placed by score after the ${n} promoted candidate${n === 1 ? "" : "s"}; ${off}.` : `By score: the library promoted no candidate of this query.`;
}

function libText(c, promoted) {
  if (!isNum(c)) return "no visible reference spectrum under the query's adducts";
  return `${fmt(c, 3)} · ${promoted ? "promoted (0.7 or more)" : "under 0.7, not promoted"}`;
}

function yn(v, yes = "yes", no = "no") { return v ? `<span class="yes">${yes}</span>` : `<span class="no">${no}</span>`; }

function renderDetail() {
  const g = S.data?.guesses.find((x) => x.key === S.key);
  const el = $("#detail");
  if (!g) { el.innerHTML = `<p class="empty">Choose a guess.</p>`; return; }
  const top = S.data.guesses.find((x) => x.scored);  // guess 1, or the first guess with a score when the library put unscored ones first
  const ans = S.data.guesses.find((x) => x.is_answer);
  const cols = [["This guess", g]];
  if (top && top.key !== g.key) cols.push([`Guess ${top.place}`, top]);
  if (ans && ans.key !== g.key && (!top || ans.key !== top.key)) cols.push(["Answer", ans]);
  const termRows = TERMS.map((t) => `<tr><td data-tip="${esc(t.tip)}"><span class="sw" style="background:var(${t.c})"></span>${esc(t.name)}</td>${cols.map(([, x]) => `<td>${x.scored ? signed(x[t.k]) : "—"}</td>`).join("")}</tr>`).join("");
  const ann = ANNOTATIONS.filter(([k]) => g[k]).map(([, n]) => n);
  el.innerHTML = `<div class="detail">
    <h2>Guess ${isNum(g.place) ? g.place : "past 100"} ${g.is_answer ? `<span class="badge answer">★ Answer</span>` : ""} ${g.promoted ? `<span class="badge lib">Library ${fmt(g.library_cosine)}</span>` : ""}</h2>
    <img class="bigstruct" alt="The guess's structure" src="${svgUrl(g.smiles, 428, 290)}">
    <dl class="kv" style="margin-top:8px">
      <dt>Key</dt><dd class="mono">${esc(g.key)}</dd>
      <dt>Formula</dt><dd>${esc(g.formula_text || "—")}${isNum(g.formula_rank) ? ` · formula rank ${g.formula_rank}` : ""}${isNum(g.formula_llr) ? ` · formula score ${fmt(g.formula_llr)}` : ""}</dd>
      <dt>SMILES</dt><dd><span class="smiles">${esc(g.smiles)}</span><button class="btn copy" type="button" id="copy-smiles">Copy</button></dd>
      <dt>PubChem</dt><dd>${isNum(g.cid) && g.cid > 0 ? `<a href="https://pubchem.ncbi.nlm.nih.gov/compound/${g.cid}" target="_blank" rel="noopener noreferrer">CID ${g.cid}</a>` : "—"}</dd>
      <dt>Place, library off</dt><dd>${isNum(g.place_library_off) ? g.place_library_off : "past the first 100"}</dd>
    </dl>

    <h3>Score</h3>
    <table class="terms"><thead><tr><th>Term</th>${cols.map(([n]) => `<th>${esc(n)}</th>`).join("")}</tr></thead>
      <tbody>${termRows}
      <tr class="total"><td>Score</td>${cols.map(([, x]) => `<td>${fmt(x.score)}</td>`).join("")}</tr>
      <tr><td data-tip="The score less the query's highest score">Gap</td>${cols.map(([, x]) => `<td>${x.scored ? signed(x.gap) : "—"}</td>`).join("")}</tr>
      <tr><td data-tip="exp(score) over the sum of exp(score) over the query's first 100 candidates">Share</td>${cols.map(([, x]) => `<td>${pct(x.share)}</td>`).join("")}</tr>
      </tbody></table>
    ${g.scored ? "" : `<p class="plot-note">The stage did not write this candidate's score: it stands past the first 100 with the library off.</p>`}

    <h3>Library (the query's own spectra hidden)</h3>
    <dl class="kv">
      <dt>Library cosine</dt><dd id="libcos">${isNum(g.library_cosine) ? libText(g.library_cosine, g.promoted) : "…"}</dd>
      <dt>How it got its place</dt><dd>${orderText(g)}</dd>
    </dl>

    <h3>Seen before</h3>
    <dl class="kv">
      <dt>Competition train file</dt><dd>${yn(g.in_competition_train)}</dd>
      <dt>Ranker trained on it</dt><dd>${yn(g.ranker_measured)} <span class="muted">(measured spectra)</span></dd>
      <dt>Ranker saw simulations</dt><dd>${yn(g.ranker_simulated)} <span class="muted">(sim50, sim67)</span></dd>
      <dt>Reference spectra</dt><dd>${g.n_reference ? `${g.n_reference}: ${esc(g.reference_by_adduct)}` : "none"}</dd>
      <dt>Nearest trained-on</dt><dd>${isNum(g.nearest_measured) ? `Tanimoto ${fmt(g.nearest_measured)} · <span class="mono">${esc(g.nearest_measured_key)}</span>` : "—"}</dd>
      <dt>Nearest simulated</dt><dd>${isNum(g.nearest_simulated) ? `Tanimoto ${fmt(g.nearest_simulated)} · <span class="mono">${esc(g.nearest_simulated_key)}</span>` : "—"}</dd>
    </dl>

    <h3>Closeness to the answer</h3>
    <dl class="kv">
      <dt>Tanimoto to the answer</dt><dd>${fmt(g.tanimoto_to_answer)}</dd>
      <dt>Same formula</dt><dd>${yn(g.same_formula_as_answer)}</dd>
    </dl>

    <h3>Annotation</h3>
    <dl class="kv">
      <dt>Class</dt><dd>${g.annotated ? "annotated" : g.annotated === false ? "PubChem-only" : "—"}</dd>
      <dt>Annotated in</dt><dd>${ann.length ? esc(ann.join(", ")) : "none"}</dd>
      <dt>npflag (COCONUT or taxonomy)</dt><dd>${yn(g.np_flagged)}</dd>
      <dt>npobt (obtainable)</dt><dd>${yn(g.obtainable)}</dd>
      <dt>PubMed / patents / taxa</dt><dd>${[g.pmid_count, g.patent_count, g.n_taxa].map((v) => (isNum(v) ? v.toLocaleString() : "—")).join(" / ")}</dd>
      <dt>Biological</dt><dd>${yn(g.biological)}</dd>
    </dl>

    <h3>Spectra</h3>
    <div class="spec-tabs" id="spec-tabs"></div>
    <div class="plot-title">The query spectrum</div>
    <div class="plot" id="plot-query"></div>
    <div class="plot-title">Query against GLACIER's simulation</div>
    <p class="plot-note" id="glacier-note">Loading…</p>
    <div class="plot" id="plot-glacier"></div>
    <div class="plot-title">Query against a reference spectrum</div>
    <p class="plot-note" id="ref-note">Loading…</p>
    <select class="reflist" id="reflist" hidden></select>
    <div class="plot" id="plot-ref"></div>
  </div>`;
  $("#copy-smiles")?.addEventListener("click", () => { navigator.clipboard?.writeText(g.smiles); $("#copy-smiles").textContent = "Copied"; });
  renderSpecTabs();
  plotQuery();
}

function renderSpecTabs() {
  const sp = S.data.spectra;
  $("#spec-tabs").innerHTML = sp.map((s, i) => `<button class="chip" type="button" data-i="${i}" aria-pressed="${i === S.spectrum}"
      data-tip="${esc(`${s.spectrum_id} · ${s.instrument_type} · ${s.collision_energy || "energy not given"} · precursor ${fmt(s.precursor_mz, 4)} · ${s.n_peaks} peaks`)}">${i + 1} · ${esc(s.adduct)}</button>`).join("");
  document.querySelectorAll("#spec-tabs .chip").forEach((b) => b.addEventListener("click", () => {
    S.spectrum = Number(b.dataset.i);
    renderSpecTabs();
    plotQuery();
    plotGlacier();
    plotReference();
  }));
}

async function loadSpectra() {
  const key = S.key, m = S.molecule;
  S.spectra = null;
  try {
    const j = await api(`/api/spectra?dataset=${encodeURIComponent(S.dataset)}&molecule=${encodeURIComponent(m)}&key=${encodeURIComponent(key)}`);
    if (S.key !== key || S.molecule !== m) return;
    S.spectra = j;
  } catch (e) {
    if ($("#glacier-note")) $("#glacier-note").textContent = e.message;
    if ($("#ref-note")) $("#ref-note").textContent = e.message;
    return;
  }
  plotGlacier();
  plotReference();
}

// ------------------------------------------------------------------------------------------------ the plots
function stems(mz, it, sign, keep) {
  const x = [], y = [], hx = [], hy = [];
  for (let i = 0; i < mz.length; i++) {
    if (keep && !keep(i)) continue;
    x.push(mz[i], mz[i], null); y.push(0, sign * it[i], null); hx.push(mz[i]); hy.push(sign * it[i]);
  }
  return { x, y, hx, hy };
}
function stemTraces(mz, it, sign, matchedMask, color, name, otherName) {
  const tr = [];
  const parts = matchedMask
    ? [[(i) => matchedMask[i], color, `${name}, matched`], [(i) => !matchedMask[i], css("--unmatched"), `${name}, ${otherName || "unmatched"}`]]
    : [[null, color, name]];
  for (const [keep, c, label] of parts) {
    const s = stems(mz, it, sign, keep);
    if (!s.hx.length) continue;
    tr.push({ x: s.x, y: s.y, mode: "lines", line: { color: c, width: 1.5 }, name: label, hoverinfo: "skip", legendgroup: label });
    tr.push({ x: s.hx, y: s.hy, mode: "markers", marker: { color: c, size: 7, opacity: 0 }, name: label, showlegend: false, legendgroup: label,
      hovertemplate: `${label}<br>m/z %{x:.4f}<br>%{customdata}<extra></extra>`, customdata: s.hy.map((v) => `${Math.round(Math.abs(v) * 100)}%`) });
  }
  return tr;
}
function layout(mirror, extra = {}) {
  const ink2 = css("--ink-2"), grid = css("--grid"), axis = css("--axis"), surface = css("--surface");
  return Object.assign({
    margin: { l: 44, r: 8, t: 6, b: 34 }, height: 230,
    paper_bgcolor: surface, plot_bgcolor: surface,
    font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 11, color: ink2 },
    showlegend: true, legend: { orientation: "h", y: -0.22, x: 0, font: { size: 10.5 } },
    xaxis: { title: { text: "m/z", standoff: 4 }, gridcolor: grid, linecolor: axis, zeroline: false, ticks: "outside", tickcolor: axis },
    yaxis: { range: mirror ? [-1.08, 1.08] : [0, 1.08], gridcolor: grid, linecolor: axis, zeroline: true, zerolinecolor: axis, zerolinewidth: 1,
      tickvals: mirror ? [-1, -0.5, 0, 0.5, 1] : [0, 0.5, 1], ticktext: mirror ? ["100%", "50%", "0", "50%", "100%"] : ["0", "50%", "100%"] },
    hoverlabel: { bgcolor: surface, bordercolor: axis, font: { color: css("--ink") } },
  }, extra);
}
const PLOT_CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines"] };
function precursorShape(p, mirror) {
  if (!isNum(p)) return [];
  return [{ type: "line", x0: p, x1: p, y0: mirror ? -1.05 : 0, y1: 1.05, line: { color: css("--muted"), width: 1 } }];
}
function current() { return S.data?.spectra[S.spectrum]; }
// one m/z range for the three plots of a query spectrum: from below its lowest peak to past its precursor (and the other spectrum's peaks)
function xrange(s, ...others) {
  const all = [...s.mz, ...(isNum(s.precursor_mz) ? [s.precursor_mz] : [])];
  let lo = Math.min(...s.mz), hi = Math.max(...all);
  for (const o of others) if (o && o.length) hi = Math.max(hi, Math.min(Math.max(...o), (isNum(s.precursor_mz) ? s.precursor_mz : hi) + 50));
  if (!isFinite(lo) || !isFinite(hi)) return undefined;
  const pad = Math.max(10, (hi - lo) * 0.04);
  return [Math.max(0, lo - pad), hi + pad];
}

function plotQuery() {
  const s = current(), el = $("#plot-query");
  if (!el) return;
  if (!s) { el.innerHTML = `<p class="empty">No query spectrum.</p>`; return; }
  Plotly.react(el, stemTraces(s.mz, s.intensity, 1, null, css("--query"), `Query ${S.spectrum + 1}, ${s.adduct}`),
    layout(false, { shapes: precursorShape(s.precursor_mz, false), showlegend: false, xaxis: { ...layout(false).xaxis, range: xrange(s) },
      annotations: isNum(s.precursor_mz) ? [{ x: s.precursor_mz, y: 1.05, text: "precursor", showarrow: false, xanchor: "right", font: { size: 10, color: css("--muted") } }] : [] }),
    PLOT_CONFIG);
}

function plotGlacier() {
  const s = current(), el = $("#plot-glacier"), note = $("#glacier-note");
  if (!el || !S.spectra) return;
  const gl = S.spectra.glacier;
  if (!gl.available) { note.textContent = gl.why; Plotly.purge(el); el.innerHTML = ""; return; }
  const per = gl.per_spectrum.find((p) => p.spectrum_id === s.spectrum_id);
  if (!per || !per.comparable) {
    note.textContent = per?.why ? `This spectrum is not compared: ${per.why}.` : "This spectrum is not compared.";
  } else {
    note.textContent = `Cosine ${fmt(per.cosine, 3)}, as GLACIER's term computes it (square-rooted intensities, the peaks below the precursor less 1.5 Da, one-to-one within 0.01 Da or 15 ppm)`
      + (per.shift ? `; the simulation moved by ${fmt(per.shift, 4)} for the negative mode.` : ".");
  }
  const shift = per?.shift || 0;
  const smz = gl.mz.map((v) => v + shift);
  const tr = [
    ...stemTraces(s.mz, s.intensity, 1, per?.query_matched, css("--query"), "Query", "no peak near"),
    ...stemTraces(smz, gl.intensity, -1, per?.simulation_matched, css("--other"), "GLACIER", "no peak near"),
  ];
  Plotly.react(el, tr, layout(true, { shapes: precursorShape(s.precursor_mz, true), xaxis: { ...layout(true).xaxis, range: xrange(s, smz) } }), PLOT_CONFIG);
}

function plotReference() {
  const s = current(), el = $("#plot-ref"), note = $("#ref-note"), sel = $("#reflist");
  if (!el || !S.spectra) return;
  const ref = S.spectra.reference;
  const gk = S.data.guesses.find((x) => x.key === S.key);
  if ($("#libcos")) $("#libcos").textContent = libText(ref.library_cosine, gk?.promoted);
  if (!ref.count) { note.textContent = "The reference library holds no spectrum of this structure."; sel.hidden = true; Plotly.purge(el); el.innerHTML = ""; return; }
  const list = ref.spectra;
  const label = (r) => `${r.adduct} · precursor ${fmt(r.precursor_mz, 3)}${r.cosines[s.spectrum_id] !== undefined ? ` · cosine ${fmt(r.cosines[s.spectrum_id], 3)} with query ${S.spectrum + 1}` : r.same_adduct ? " · other adduct than this query spectrum" : " · no query spectrum of this adduct"}${r.hidden ? " · hidden: the query's own spectrum" : ""}`;
  // the best visible spectrum of this query spectrum's adduct first, unless one was chosen
  if (S.refRow === null || !list.some((r) => r.row === S.refRow)) {
    const cand = list.filter((r) => r.cosines[s.spectrum_id] !== undefined && !r.hidden).sort((a, b) => b.cosines[s.spectrum_id] - a.cosines[s.spectrum_id]);
    S.refRow = (cand[0] || list[0]).row;
  }
  sel.hidden = false;
  sel.innerHTML = list.map((r) => `<option value="${r.row}" ${r.row === S.refRow ? "selected" : ""}>${esc(label(r))}</option>`).join("");
  sel.onchange = () => { S.refRow = Number(sel.value); plotReference(); };
  const r = list.find((x) => x.row === S.refRow);
  const c = r.cosines[s.spectrum_id];
  const per = (ref.per_spectrum || []).map((p, i) => `${i + 1} (${p.adduct}): ${p.best === null ? (p.hidden ? "only hidden spectra" : "none of this adduct") : fmt(p.best, 3)}`);
  const lib = isNum(ref.library_cosine)
    ? `Library cosine ${fmt(ref.library_cosine, 3)}: the mean, over the query spectra, of the best visible reference cosine of each (${per.join("; ")}). `
    : `No visible reference spectrum under the query's adducts, so no library cosine (${per.join("; ")}). `;
  note.textContent = lib + `${ref.count} reference spectr${ref.count === 1 ? "um" : "a"} of this structure${ref.count > ref.shown ? ` (${ref.shown} listed: the best of each query spectrum first)` : ""}. `
    + (c !== undefined ? `This one: cosine ${fmt(c, 3)} with query spectrum ${S.spectrum + 1} (the library's pair cosine: square-rooted intensities, one-to-one within 0.01 Da).` : `This one is not compared with query spectrum ${S.spectrum + 1}: the library compares spectra of the same adduct only.`)
    + (r.hidden ? " It is hidden from this query: it is the query's own spectrum (a twin)." : "");
  const tr = [
    ...stemTraces(s.mz, s.intensity, 1, r.query_matched?.[s.spectrum_id], css("--query"), "Query", "no peak near"),
    ...stemTraces(r.mz, r.intensity, -1, r.reference_matched?.[s.spectrum_id], css("--other"), r.hidden ? "Reference (hidden twin)" : "Reference", "no peak near"),
  ];
  Plotly.react(el, tr, layout(true, { shapes: precursorShape(s.precursor_mz, true), xaxis: { ...layout(true).xaxis, range: xrange(s, r.mz) } }), PLOT_CONFIG);
}

// ------------------------------------------------------------------------------------------------ keys, theme, tooltip
function onKey(ev) {
  if (ev.target.matches("input, select, textarea")) return;
  if (!S.data) return;
  if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
    const keys = S.data.guesses.map((g) => g.key);
    const i = keys.indexOf(S.key) + (ev.key === "ArrowDown" ? 1 : -1);
    if (i >= 0 && i < keys.length) { ev.preventDefault(); selectGuess(keys[i]); }
  } else if (ev.key === "]" || ev.key === "[") {
    const ids = S.filtered.map((q) => q.molecule_id);
    const i = ids.indexOf(S.molecule) + (ev.key === "]" ? 1 : -1);
    if (i >= 0 && i < ids.length) { ev.preventDefault(); selectQuery(ids[i]); }
  }
}

function setupTheme() {
  const b = $("#theme");
  const label = () => { b.textContent = `Theme: ${document.documentElement.dataset.theme || "system"}`; };
  label();
  b.addEventListener("click", () => {
    const order = [undefined, "light", "dark"];
    const next = order[(order.indexOf(document.documentElement.dataset.theme) + 1) % order.length];
    if (next) document.documentElement.dataset.theme = next; else delete document.documentElement.dataset.theme;
    try { if (next) localStorage.setItem("qd-theme", next); else localStorage.removeItem("qd-theme"); } catch (e) { /* storage off */ }
    label();
    rerenderForTheme();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rerenderForTheme);
}
function rerenderForTheme() {
  if (!S.data) return;
  renderQueryHead();
  renderGuesses();
  renderDetail();
  plotGlacier();
  plotReference();
}

function setupTip() {
  const tip = $("#tip");
  document.addEventListener("mouseover", (ev) => {
    const t = ev.target.closest?.("[data-tip]");
    if (!t) { tip.hidden = true; return; }
    tip.textContent = t.getAttribute("data-tip");
    tip.hidden = false;
  });
  document.addEventListener("mousemove", (ev) => {
    if (tip.hidden) return;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let x = ev.clientX + 14, y = ev.clientY + 14;
    if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
    if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  });
  document.addEventListener("mouseleave", () => { tip.hidden = true; });
}

start();
