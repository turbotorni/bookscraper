/* P4 dashboard — vanilla JS + Chart.js 4. Data comes from the Flask JSON API. */
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x) ? "–" : Number(x).toFixed(d));
const pm = (r, m = "balanced_accuracy") => r && r[`${m}_mean`] != null
  ? `${fmt(r[`${m}_mean`])}${r[`${m}_sd`] != null ? " ± " + fmt(r[`${m}_sd`]) : ""}` : "–";
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}

const state = { mode: null, summary: null, charts: {}, poll: null };

/* ---------------------------------------------------------------- theme */
function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("p4-theme"); } catch (e) { /* storage may be blocked */ }
  if (saved) document.documentElement.dataset.theme = saved;
  $("#theme").onclick = () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("p4-theme", next); } catch (e) { /* ignore */ }
    if (state.summary) renderAll();
  };
}

/* ---------------------------------------------------------------- tabs */
function initTabs() {
  $$(".tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
}
function showTab(name) {
  if (!document.getElementById(`tab-${name}`)) name = "overview";
  if (location.hash.slice(1) !== name) history.replaceState(null, "", `#${name}`);
  $$(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  // charts drawn while their tab was hidden have zero size: redraw the visible tab's charts
  if (state.summary && name === "r1") renderR1(state.summary);
  if (state.summary && name === "significance") renderSignificance(state.summary);
  if (name === "books") loadBooks();
  if (name === "r2") loadWeights();
  if (name === "demo") loadDemo();
  if (name === "run") refreshRun();
}

/* ---------------------------------------------------------------- tables */
function table(rows, cols) {
  if (!rows || !rows.length) return `<p class="muted">No rows.</p>`;
  const head = cols.map((c) => `<th class="${c.num ? "num" : ""}">${esc(c.label)}</th>`).join("");
  const body = rows.map((r) => `<tr>${cols.map((c) => {
    const v = c.get ? c.get(r) : r[c.key];
    return `<td class="${c.num ? "num" : ""}">${c.html ? v : esc(v)}</td>`;
  }).join("")}</tr>`).join("");
  return `<div class="tbl"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

/* ---------------------------------------------------------------- chart helpers */
Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", sans-serif';
Chart.defaults.font.size = 12;
Chart.defaults.animation = false;      // deterministic first paint (also for headless screenshots)

const errorBars = {
  id: "errorBars",
  afterDatasetsDraw(chart) {
    const { ctx } = chart;
    chart.data.datasets.forEach((ds, i) => {
      if (!ds.errors) return;
      const meta = chart.getDatasetMeta(i);
      const horizontal = chart.options.indexAxis === "y";
      const scale = horizontal ? chart.scales.x : chart.scales.y;
      ctx.save();
      const area = chart.chartArea;
      ctx.beginPath();
      ctx.rect(area.left, area.top, area.right - area.left, area.bottom - area.top);
      ctx.clip();
      ctx.strokeStyle = css("--ink-2");
      ctx.lineWidth = 1.2;
      meta.data.forEach((el, j) => {
        const e = ds.errors[j];
        const v = ds.data[j];
        if (e == null || v == null) return;
        const a = scale.getPixelForValue(v - e), b = scale.getPixelForValue(v + e);
        ctx.beginPath();
        if (horizontal) {
          ctx.moveTo(a, el.y); ctx.lineTo(b, el.y);
          ctx.moveTo(a, el.y - 4); ctx.lineTo(a, el.y + 4);
          ctx.moveTo(b, el.y - 4); ctx.lineTo(b, el.y + 4);
        } else {
          ctx.moveTo(el.x, a); ctx.lineTo(el.x, b);
          ctx.moveTo(el.x - 4, a); ctx.lineTo(el.x + 4, a);
          ctx.moveTo(el.x - 4, b); ctx.lineTo(el.x + 4, b);
        }
        ctx.stroke();
      });
      ctx.restore();
    });
  },
};
const refLine = {
  id: "refLine",
  afterDatasetsDraw(chart, _a, opts) {
    if (!opts || !opts.lines) return;
    const { ctx, chartArea } = chart;
    opts.lines.forEach((l) => {
      const scale = chart.scales[l.axis];
      const p = scale.getPixelForValue(l.value);
      ctx.save();
      ctx.strokeStyle = l.color || css("--muted");
      ctx.lineWidth = l.width || 1;
      if (l.dash) ctx.setLineDash(l.dash);
      ctx.beginPath();
      if (l.axis === "x") { ctx.moveTo(p, chartArea.top); ctx.lineTo(p, chartArea.bottom); }
      else { ctx.moveTo(chartArea.left, p); ctx.lineTo(chartArea.right, p); }
      ctx.stroke();
      ctx.setLineDash([]);
      if (l.label) {
        ctx.fillStyle = css("--ink-2");
        ctx.font = "12px system-ui";
        const w = ctx.measureText(l.label).width;
        if (l.axis === "x") ctx.fillText(l.label, p + 5 + w > chartArea.right ? p - 5 - w : p + 5, chartArea.top + 12);
        else ctx.fillText(l.label, chartArea.right - ctx.measureText(l.label).width - 2, p - 5);
      }
      ctx.restore();
    });
  },
};
Chart.register(errorBars, refLine);

function baseOptions(extra = {}) {
  const grid = css("--grid"), ink2 = css("--ink-2"), muted = css("--muted");
  return Object.assign({
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: "nearest", intersect: false },
    plugins: {
      legend: { display: false, labels: { color: ink2, boxWidth: 10, boxHeight: 10 } },
      tooltip: { backgroundColor: css("--surface"), titleColor: css("--ink"), bodyColor: ink2,
        borderColor: css("--axis"), borderWidth: 1, padding: 10 },
    },
    scales: {
      x: { grid: { color: grid }, ticks: { color: muted }, border: { color: css("--axis") } },
      y: { grid: { color: grid }, ticks: { color: ink2 }, border: { color: css("--axis") } },
    },
  }, extra);
}
function makeChart(id, config) {
  if (state.charts[id]) state.charts[id].destroy();
  state.charts[id] = new Chart(document.getElementById(id), config);
  return state.charts[id];
}

/* ---------------------------------------------------------------- overview */
function renderOverview(s) {
  const ov = s.overview || {};
  const prim = (s.ablation || []).find((r) => r.model === s.primary_set) || {};
  const meta = (s.ablation || []).find((r) => r.model === "meta") || {};
  const perm = s.permutation || {};
  $("#mock-banner").classList.toggle("hidden", !ov.is_mock);
  const tiles = [
    ["Development books", ov.n_dev, `${ov.n_authors_dev} authors · ${ov.n_heldout} held out`],
    ["Genres", (ov.per_genre || []).length, `popular share ${fmt(ov.label_balance_dev, 2)}`],
    ["Primary model ('all')", fmt(prim.balanced_accuracy_mean), `± ${fmt(prim.balanced_accuracy_sd)} balanced acc.`],
    ["Metadata only", fmt(meta.balanced_accuracy_mean), `± ${fmt(meta.balanced_accuracy_sd)} balanced acc.`],
    ["Permutation p", perm.p_value != null ? Number(perm.p_value).toPrecision(2) : "–", `${perm.n_permutations || 0} shuffles`],
    ["Features", Object.values(ov.features || {}).reduce((a, b) => a + b, 0).toLocaleString(),
      Object.entries(ov.features || {}).map(([k, v]) => `${k} ${v.toLocaleString()}`).join(" · ")],
  ];
  $("#tiles").innerHTML = tiles.map(([k, v, sub]) =>
    `<div class="tile"><div class="k">${esc(k)}</div><div class="v">${esc(v ?? "–")}</div><div class="s">${esc(sub)}</div></div>`).join("");
  $("#genre-table").innerHTML = table(ov.per_genre, [
    { key: "genre", label: "Genre" }, { key: "n", label: "Books", num: true },
    { key: "popular", label: "Popular", num: true }, { key: "unpopular", label: "Unpopular", num: true },
    { key: "n_authors", label: "Authors", num: true },
    { label: "Median downloads", num: true, get: (r) => Math.round(r.downloads_median).toLocaleString() },
  ]);
  const v = ov.validation || { files: {} };
  $("#label-note").innerHTML = (ov.label_source === "team"
    ? "Label = the group's <code>success_category</code> (popularity score above the genre mean; the score mixes Gutenberg downloads with Goodreads ratings and reviews)."
    : "Label = top (popular = 1) vs bottom (0) quartile of downloads <em>within</em> each genre.") + " Held-out authors are excluded.";
  $("#data-dir").innerHTML = `Reading from <code>${esc(ov.data_dir)}</code>`;
  $("#contract-table").innerHTML = table(Object.entries(v.files).map(([name, f]) => ({ name, ...f })), [
    { key: "name", label: "File" },
    { label: "Status", html: true, get: (f) => f.present ? (f.problems && f.problems.length ? `<span class="no">✕ ${esc(f.problems.join("; "))}</span>` : `<span class="yes">✓ ok</span>`) : `<span class="tag">${f.optional ? "not yet (optional)" : "missing"}</span>` },
    { label: "Rows", num: true, get: (f) => f.rows != null ? f.rows.toLocaleString() : "" },
  ]);
}

/* ---------------------------------------------------------------- R1 */
function renderR1(s) {
  const rows = [...(s.ablation || [])].sort((a, b) => b.balanced_accuracy_mean - a.balanced_accuracy_mean);
  const labels = rows.map((r) => r.label && r.label !== r.model ? `${r.model}  (${r.label})` : r.model);
  makeChart("ablation-chart", {
    type: "bar",
    data: { labels, datasets: [{
      data: rows.map((r) => r.balanced_accuracy_mean), errors: rows.map((r) => r.balanced_accuracy_sd),
      backgroundColor: rows.map((r) => r.model === s.primary_set ? css("--s1") : css("--s1") + "99"),
      borderRadius: 4, barPercentage: 0.6, categoryPercentage: 0.9 }] },
    options: baseOptions({
      indexAxis: "y",
      plugins: { ...baseOptions().plugins,
        refLine: { lines: [{ axis: "x", value: 0.5, dash: [4, 4], label: "chance" }] },
        tooltip: { ...baseOptions().plugins.tooltip, callbacks: { label: (c) => {
          const r = rows[c.dataIndex];
          return [`balanced acc ${pm(r)}`, `ROC-AUC ${pm(r, "roc_auc")}`, `accuracy ${pm(r, "accuracy")}`, `params ${r.params || ""}`];
        } } } },
      scales: { ...baseOptions().scales, x: { ...baseOptions().scales.x, min: 0.3, max: 1,
        title: { display: true, text: "balanced accuracy (mean ± SD over folds)", color: css("--ink-2") } },
        y: { ...baseOptions().scales.y, grid: { display: false } } },
    }),
  });
  $("#ablation-table").innerHTML = table(rows, [
    { key: "model", label: "Model" }, { key: "label", label: "Ablation" },
    { label: "Balanced acc.", num: true, get: (r) => pm(r) }, { label: "ROC-AUC", num: true, get: (r) => pm(r, "roc_auc") },
    { label: "Accuracy", num: true, get: (r) => pm(r, "accuracy") }, { label: "F1 (macro)", num: true, get: (r) => pm(r, "f1_macro") },
    { key: "params", label: "Most chosen params" },
  ]);
  // heatmap
  const pg = s.per_genre || [];
  const models = (s.ablation || []).map((r) => r.model);
  const genres = [...new Set(pg.map((r) => r.genre))];
  const lo = 0.3, hi = 0.9;
  const c0 = css("--seq-0"), c1 = css("--seq-1");
  const mix = (t) => {
    const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
    const a = p(c0), b = p(c1);
    return a.map((x, i) => Math.round(x + (b[i] - x) * t));
  };
  // text colour from the cell's own luminance, so it reads in both themes
  const textOn = (rgb) => {
    const L = rgb.map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
    return 0.2126 * L[0] + 0.7152 * L[1] + 0.0722 * L[2] > 0.25 ? "#0b0b0b" : "#ffffff";
  };
  let html = `<table class="heatmap"><thead><tr><th>Genre</th><th class="num">n</th>${models.map((m) => `<th class="num">${esc(m)}</th>`).join("")}</tr></thead><tbody>`;
  genres.forEach((g) => {
    const n = (pg.find((r) => r.genre === g) || {}).n;
    html += `<tr><td>${esc(g)}</td><td class="num">${n}</td>`;
    models.forEach((m) => {
      const r = pg.find((x) => x.genre === g && x.model === m);
      if (!r || r.balanced_accuracy == null) { html += `<td class="cell">–</td>`; return; }
      const t = Math.max(0, Math.min(1, (r.balanced_accuracy - lo) / (hi - lo)));
      const bg = mix(t);
      html += `<td class="cell" style="background:rgb(${bg.join(",")});color:${textOn(bg)}" title="${esc(g)} · ${esc(m)}: ${fmt(r.balanced_accuracy)} (95% CI ${fmt(r.ci_low)}–${fmt(r.ci_high)}, n=${r.n})">${fmt(r.balanced_accuracy, 2)}</td>`;
    });
    html += `</tr>`;
  });
  $("#heatmap").innerHTML = html + `</tbody></table><p class="muted" style="margin-top:8px">Colour: ${lo} (light) → ${hi} (dark). Small genres have wide intervals: hover a cell.</p>`;
  const sg = (v) => `${v >= 0 ? "+" : ""}${fmt(v)}`;
  const pairCols = [{ key: "added", label: "Added" }, { label: "From → to", get: (r) => `${r.from} → ${r.to}` },
    { label: "Difference", num: true, get: (r) => `${sg(r.diff_mean)} ± ${fmt(r.diff_sd)}` },
    { label: "Better in", num: true, get: (r) => `${r.folds_improved}/${r.n_folds} folds` },
    { label: "95% CI", num: true, get: (r) => `${sg(r.ci_low)} to ${sg(r.ci_high)}` }];
  $("#paired-table").innerHTML = (s.paired || []).length ? table(s.paired, pairCols) : `<p class="muted">Not available for this run.</p>`;
  $("#grid-check").innerHTML = (s.grid_check || []).length ? `<details><summary>Check with a wider tuning grid</summary>` +
    table(s.grid_check, [{ key: "model", label: "Model" }, { label: "Main run", num: true, get: (r) => fmt(r.main_run) },
      { label: "Wider grid", num: true, get: (r) => pm(r) }]) +
    ((s.grid_check_paired || []).length ? table(s.grid_check_paired, pairCols) : "") + `</details>` : "";
  const gm = s.genre_models;
  $("#genre-models").innerHTML = gm ? table(gm.rows.filter((r) => r.genre !== "ALL GENRES"), [
    { label: "Genre", get: (r) => r.genre === "ALL GENRES WITH A SEPARATE MODEL" ? "All genres with a separate model" : r.genre },
    { key: "n", label: "Books", num: true },
    ...["separate", "pooled", "others"].map((k) => ({ label: { separate: "Separate model", pooled: "One model, all genres", others: "Other genres only" }[k], num: true,
      get: (r) => r[k] == null ? "too few books" : `${fmt(r[k])} (${fmt(r[k + "_ci_low"], 2)}–${fmt(r[k + "_ci_high"], 2)})` })),
  ]) : `<p class="muted">Not available for this run.</p>`;
  $("#baseline-table").innerHTML = table((s.baselines || []).concat((s.ablation || []).filter((r) => r.model === "meta")), [
    { key: "model", label: "Baseline" }, { label: "Balanced acc.", num: true, get: (r) => pm(r) },
    { label: "Accuracy", num: true, get: (r) => pm(r, "accuracy") }, { label: "ROC-AUC", num: true, get: (r) => pm(r, "roc_auc") },
  ]);
}

/* ---------------------------------------------------------------- significance */
function renderSignificance(s) {
  const p = s.permutation;
  if (p && p.null) {
    const null_ = p.null, nb = Math.min(30, Math.max(8, Math.round(null_.length / 10)));
    const mn = Math.min(...null_, p.observed_balanced_accuracy) - 0.02, mx = Math.max(...null_, p.observed_balanced_accuracy) + 0.02;
    const w = (mx - mn) / nb, counts = Array(nb).fill(0);
    null_.forEach((v) => counts[Math.min(nb - 1, Math.floor((v - mn) / w))]++);
    const centers = counts.map((_, i) => mn + w * (i + 0.5));
    $("#perm-note").innerHTML = `Model <code>${esc(p.model)}</code> with fixed params; ${esc(p.scheme)}. Observed <strong>${fmt(p.observed_balanced_accuracy)}</strong> vs null ${fmt(p.null_mean)} ± ${fmt(p.null_sd)} → <strong>p = ${Number(p.p_value).toPrecision(2)}</strong>.`;
    makeChart("perm-chart", {
      type: "bar",
      data: { labels: centers.map((c) => c.toFixed(3)), datasets: [{ data: counts, backgroundColor: css("--s1") + "88", borderRadius: 3, barPercentage: 1, categoryPercentage: 0.95 }] },
      options: baseOptions({
        plugins: { ...baseOptions().plugins,
          tooltip: { ...baseOptions().plugins.tooltip, callbacks: { title: (c) => `balanced acc ≈ ${c[0].label}`, label: (c) => `${c.raw} shuffles` } },
          refLine: { lines: [{ axis: "x", value: (p.observed_balanced_accuracy - mn) / w - 0.5, color: css("--s2"), width: 2, label: `observed ${fmt(p.observed_balanced_accuracy)}` }] } },
        scales: { x: { ...baseOptions().scales.x, ticks: { color: css("--muted"), maxTicksLimit: 8 }, title: { display: true, text: "balanced accuracy with shuffled labels", color: css("--ink-2") } },
          y: { ...baseOptions().scales.y, title: { display: true, text: "shuffles", color: css("--ink-2") } } },
      }),
    });
  }
  const th = s.threshold || [];
  const models = [...new Set(th.map((r) => r.model))];
  const qs = [...new Set(th.map((r) => r.threshold))].sort();
  const colors = [css("--s1"), css("--s2"), css("--s3")];
  makeChart("threshold-chart", {
    type: "line",
    data: { labels: qs.map((q) => `top/bottom ${Math.round(q * 100)}%`), datasets: models.map((m, i) => {
      const rr = qs.map((q) => th.find((r) => r.model === m && r.threshold === q));
      return { label: m, data: rr.map((r) => r ? r.balanced_accuracy_mean : null), errors: rr.map((r) => r ? r.balanced_accuracy_sd : null),
        borderColor: colors[i % 3], backgroundColor: colors[i % 3], borderWidth: 2, pointRadius: 5, pointHoverRadius: 7, rows: rr };
    }) },
    options: baseOptions({
      interaction: { mode: "index", intersect: false },
      plugins: { ...baseOptions().plugins, legend: { ...baseOptions().plugins.legend, display: true, position: "bottom" },
        refLine: { lines: [{ axis: "y", value: 0.5, dash: [4, 4], label: "chance" }] },
        tooltip: { ...baseOptions().plugins.tooltip, callbacks: { label: (c) => { const r = c.dataset.rows[c.dataIndex]; return r ? `${c.dataset.label}: ${pm(r)} (n=${r.n_rows})` : ""; } } } },
      scales: { ...baseOptions().scales, y: { ...baseOptions().scales.y, suggestedMin: 0.3, suggestedMax: 1, title: { display: true, text: "balanced accuracy", color: css("--ink-2") } } },
    }),
  });
  $("#threshold-table").innerHTML = table(th, [
    { label: "Threshold", get: (r) => `${Math.round(r.threshold * 100)}%` }, { key: "model", label: "Model" },
    { key: "n_rows", label: "Books", num: true }, { label: "Balanced acc.", num: true, get: (r) => pm(r) },
    { label: "ROC-AUC", num: true, get: (r) => pm(r, "roc_auc") },
  ]);
}

/* ---------------------------------------------------------------- R2 weights */
async function loadWeights() {
  if (!state.mode) return;
  const model = $("#w-model").value, fam = $("#w-family").value, q = $("#w-q").value, k = $("#w-k").value;
  let d;
  try { d = await api(`/api/weights/${state.mode}/${encodeURIComponent(model)}?family=${encodeURIComponent(fam)}&q=${encodeURIComponent(q)}&k=${k}`); }
  catch (e) { $("#weights-table").innerHTML = `<p class="muted">No weights for this model yet.</p>`; return; }
  const famSel = $("#w-family");
  const cur = famSel.value;
  famSel.innerHTML = `<option value="">all families</option>` + d.families.map((f) => `<option ${f === cur ? "selected" : ""}>${esc(f)}</option>`).join("");
  const rows = d.rows;
  const ext = Math.max(0.05, ...rows.map((r) => Math.abs(r.mean_weight) + (r.sd_weight || 0))) * 1.05;
  $("#weights-box").style.height = `${Math.max(220, rows.length * 22 + 60)}px`;
  makeChart("weights-chart", {
    type: "bar",
    data: { labels: rows.map((r) => r.feature.split(":").slice(1).join(":") || r.feature), datasets: [{
      data: rows.map((r) => r.mean_weight), errors: rows.map((r) => r.sd_weight),
      backgroundColor: rows.map((r) => (r.mean_weight > 0 ? css("--pos") : css("--neg")) + (r.sign_stability >= 0.8 ? "" : "66")),
      borderRadius: 4, barPercentage: 0.7 }] },
    options: baseOptions({
      indexAxis: "y",
      plugins: { ...baseOptions().plugins, refLine: { lines: [{ axis: "x", value: 0, color: css("--axis") }] },
        tooltip: { ...baseOptions().plugins.tooltip, callbacks: { title: (c) => rows[c[0].dataIndex].feature,
          label: (c) => { const r = rows[c.dataIndex]; return [`weight ${fmt(r.mean_weight)} ± ${fmt(r.sd_weight)}`, `sign stable in ${Math.round(r.sign_stability * 100)}% of folds`, r.mean_weight > 0 ? "→ popular" : "→ unpopular"]; } } } },
      scales: { ...baseOptions().scales, y: { ...baseOptions().scales.y, grid: { display: false }, ticks: { color: css("--ink-2"), autoSkip: false } },
        x: { ...baseOptions().scales.x, min: -ext, max: ext, title: { display: true, text: "← unpopular      mean standardised weight      popular →", color: css("--ink-2") } } },
    }),
  });
  $("#weights-table").innerHTML = table(rows, [
    { key: "feature", label: "Feature" }, { key: "family", label: "Family" },
    { label: "Mean weight", num: true, get: (r) => fmt(r.mean_weight) }, { label: "SD", num: true, get: (r) => fmt(r.sd_weight) },
    { label: "Sign stability", num: true, get: (r) => `${Math.round(r.sign_stability * 100)}%` },
  ]);
}
function renderFamilyShare(s) {
  const fs = ((s.weights || {}).family_share) || [];
  $("#family-share").innerHTML = table(fs, [
    { key: "family", label: "Family" }, { key: "count", label: "Features", num: true },
    { label: "Share of |weight|", num: true, get: (r) => `${(100 * r.share_of_total_abs_weight).toFixed(1)}%` },
  ]) + `<p class="muted" style="margin-top:8px">Many small bigram weights can add up to a large share; compare with the ablation, which measures what each family adds to accuracy.</p>`;
}

/* ---------------------------------------------------------------- R3 / R4 / checks */
function renderChecks(s) {
  const cols = [{ key: "model", label: "Model" }, { label: "Balanced acc.", num: true, get: (r) => pm(r) },
    { label: "ROC-AUC", num: true, get: (r) => pm(r, "roc_auc") }];
  const dd = s.dedup || {};
  $("#dedup").innerHTML = dd.skipped ? `<p class="muted">${esc(dd.skipped)}</p>` :
    table(dd.table, cols.concat([{ key: "n_rows", label: "Books", num: true }])) +
    `<div class="kv" style="margin-top:12px">${Object.entries(dd.stats || {}).map(([k, v]) => `<div>${esc(k.replaceAll("_", " "))}</div><div>${esc(typeof v === "number" && !Number.isInteger(v) ? fmt(v, 4) : v)}</div>`).join("")}</div>` +
    (s.overview && s.overview.is_mock ? `<p class="note">The mock edition groups contain no duplicates, so both rows match. The real comparison needs P2's LSH groups.</p>` : "");
  const ru = s.rules || {};
  $("#rules").innerHTML = ru.skipped ? `<p class="muted">${esc(ru.skipped)}</p>` :
    table(ru.table, cols) +
    `<p class="muted" style="margin-top:10px">Paired fold difference ${fmt(ru.paired_fold_diff_mean)} ± ${fmt(ru.paired_fold_diff_sd)}; better in ${ru.folds_improved}/${ru.n_folds} folds. ${ru.mock ? "<span class='tag'>mock rules</span>" : ""}</p>` +
    table(ru.rule_weights || [], [{ key: "feature", label: "Rule" }, { label: "Weight", num: true, get: (r) => fmt(r.mean_weight) },
      { label: "Stability", num: true, get: (r) => `${Math.round(r.sign_stability * 100)}%` }]) +
    (ru.leakage_note ? `<p class="note">${esc(ru.leakage_note)}</p>` : "");
  const rv = s.random_vs_grouped || {};
  $("#rvg").innerHTML = rv.table ? table(rv.table, cols) +
    `<p class="muted" style="margin-top:10px">Gap (random − grouped): <strong>${rv.gap_balanced_accuracy >= 0 ? "+" : ""}${fmt(rv.gap_balanced_accuracy)}</strong>. ${rv.authors_with_multiple_books} of ${rv.n_authors} authors have more than one book; the more repeat authors, the more a random split would overstate "style".</p>` : `<p class="muted">Not run.</p>`;
  const h = s.heldout;
  $("#heldout").innerHTML = h ? `<div class="kv">
      <div>Run at</div><div>${esc(h.run_at)}</div><div>Model</div><div>${esc(h.model)} · ${esc(JSON.stringify(h.best_params))}</div>
      <div>Held-out books / authors</div><div>${h.n_heldout} / ${h.n_heldout_authors}</div>
      <div>Balanced accuracy</div><div><strong>${fmt(h.balanced_accuracy)}</strong> (95% CI ${fmt(h.balanced_accuracy_ci95[0])}–${fmt(h.balanced_accuracy_ci95[1])})</div>
      <div>ROC-AUC</div><div>${fmt(h.roc_auc)}</div><div>Accuracy</div><div>${fmt(h.accuracy)}</div></div>`
    : `<p class="muted">Not run yet. This is done once, on purpose, from the terminal:<br><code>python -m p4svm final --mode full</code></p>`;
}

/* ---------------------------------------------------------------- books */
let booksTimer = null;
async function loadBooks() {
  if (!state.mode) return;
  const q = $("#b-q").value, g = $("#b-genre").value, wrong = $("#b-wrong").checked ? 1 : 0;
  let d;
  try { d = await api(`/api/predictions/${state.mode}?q=${encodeURIComponent(q)}&genre=${encodeURIComponent(g)}&wrong=${wrong}`); }
  catch (e) { $("#books-table").innerHTML = `<p class="muted">No predictions yet.</p>`; return; }
  $("#books-count").textContent = `${d.n} books${d.n > 500 ? " (first 500 shown)" : ""}`;
  $("#books-table").innerHTML = table(d.rows, [
    { key: "book_id", label: "ID", num: true },
    { label: "Title", html: true, get: (r) => `<a href="https://www.gutenberg.org/ebooks/${r.book_id}" target="_blank" rel="noopener">${esc(r.title)}</a>` },
    { key: "author", label: "Author" }, { key: "genre", label: "Genre" },
    { label: "Downloads (30d)", num: true, get: (r) => Number(r.downloads).toLocaleString() },
    { label: "True", html: true, get: (r) => r.label ? "popular" : "unpopular" },
    { label: "Predicted", html: true, get: (r) => `<span class="${r.correct ? "yes" : "no"}">${r.correct ? "✓" : "✕"} ${r.pred ? "popular" : "unpopular"}</span>` },
    { label: "Score", num: true, get: (r) => fmt(r.score, 2) },
  ]);
}

/* ---------------------------------------------------------------- report */
function md(text) {
  const lines = text.split("\n"); let html = "", inTable = false;
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`(.+?)`/g, "<code>$1</code>");
  lines.forEach((l) => {
    if (/^\|/.test(l)) {
      if (/^\|[-| ]+\|$/.test(l)) return;
      const cells = l.split("|").slice(1, -1).map((c) => inline(c.trim()));
      html += (inTable ? "" : "<table>") + `<tr>${cells.map((c) => `<td>${c}</td>`).join("")}</tr>`; inTable = true; return;
    }
    if (inTable) { html += "</table>"; inTable = false; }
    if (/^# /.test(l)) html += `<h1>${inline(l.slice(2))}</h1>`;
    else if (/^## /.test(l)) html += `<h2>${inline(l.slice(3))}</h2>`;
    else if (/^> /.test(l)) html += `<blockquote>${inline(l.slice(2))}</blockquote>`;
    else if (l.trim()) html += `<p>${inline(l)}</p>`;
  });
  return html + (inTable ? "</table>" : "");
}
async function loadReport() {
  const d = await api(`/api/report/${state.mode}`);
  // join wrapped lines into paragraphs before rendering
  const joined = d.markdown.replace(/([^\n])\n(?=[^\n#|>])/g, "$1 ");
  $("#report").innerHTML = md(joined) || `<p class="muted">No draft yet.</p>`;
}

/* ---------------------------------------------------------------- run */
async function refreshRun() {
  const runs = await api("/api/runs");
  const chosen = $("#run-mode").value;
  $("#run-mode").innerHTML = Object.entries(runs.data_modes).map(([m, info]) =>
    `<option value="${esc(m)}" ${info.exists ? "" : "disabled"}>${esc(m)}${info.exists ? "" : " (no data yet)"}</option>`).join("");
  if (chosen && runs.data_modes[chosen]) $("#run-mode").value = chosen;
  const mode = $("#run-mode").value || "sample";
  const st = await api(`/api/status/${mode}`);
  const log = await api(`/api/log/${mode}?tail=300`);
  $("#run-log").textContent = log.lines.join("\n");
  $("#run-log").scrollTop = $("#run-log").scrollHeight;
  const s = st.status;
  const running = runs.running;
  $("#run-quick").disabled = $("#run-full").disabled = running;
  if (s) {
    $("#progress-bar").style.width = `${Math.round(100 * s.steps_done / s.steps_total)}%`;
    $("#run-msg").textContent = running || s.state === "running" ? `Running step "${s.step}" (${s.steps_done}/${s.steps_total})…` : `${s.state}: ${s.message || ""} (${s.updated})`;
  }
  setPill(s, running);
  if (running && !state.poll) state.poll = setInterval(refreshRun, 1500);
  if (!running && state.poll) { clearInterval(state.poll); state.poll = null; await loadModes(); }
}
async function startRun(quick) {
  const mode = $("#run-mode").value;
  if (mode !== "sample" && !window.confirm(`This replaces the saved results for "${mode}" and can take an hour or more. Continue?`)) return;
  try {
    const r = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode, quick }) });
    const d = await r.json();
    $("#run-msg").textContent = d.ok ? `Started: ${d.cmd}` : d.error;
  } catch (e) { $("#run-msg").textContent = String(e); }
  setTimeout(refreshRun, 600);
}
function setPill(s, running) {
  const pill = $("#status-pill");
  pill.className = "pill";
  if (running) { pill.classList.add("run"); pill.textContent = "running…"; }
  else if (s && s.state === "error") { pill.classList.add("err"); pill.textContent = "last run failed"; }
  else if (state.summary) { pill.classList.add("ok"); pill.textContent = `${state.mode}${state.summary.overview.quick ? " · quick" : ""} · ${state.summary.finished || "partial"}`; }
}

/* ---------------------------------------------------------------- demo */
async function loadDemo() {
  const d = await api("/api/demo").catch(() => null);
  if (!d) { $("#demo").innerHTML = `<p class="muted">Run <code>python -m p4svm demo-20ng</code> first.</p>`; return; }
  const top = d.top_features || [];
  $("#demo").innerHTML = `<h2>Starter task 2: linear SVM on 20 Newsgroups</h2>
    <p class="muted">${esc(d.categories[1])} (1) vs ${esc(d.categories[0])} (0) · ${d.n} posts · 200 synthetic authors · 5 author-grouped folds · nested C tuning · ${d.seconds}s</p>
    ${table(Object.entries(d.metrics).map(([m, v]) => ({ m, ...v })), [{ key: "m", label: "Metric" }, { label: "Mean ± SD", num: true, get: (r) => `${fmt(r.mean)} ± ${fmt(r.sd)}` }])}
    <div class="grid2" style="margin-top:14px">
      <div><h2>→ ${esc(d.categories[1])}</h2>${table(top.filter((r) => r.mean_weight > 0), [{ key: "feature", label: "Feature" }, { label: "Weight", num: true, get: (r) => fmt(r.mean_weight) }, { label: "Stable", num: true, get: (r) => `${Math.round(r.sign_stability * 100)}%` }])}</div>
      <div><h2>→ ${esc(d.categories[0])}</h2>${table(top.filter((r) => r.mean_weight < 0), [{ key: "feature", label: "Feature" }, { label: "Weight", num: true, get: (r) => fmt(r.mean_weight) }, { label: "Stable", num: true, get: (r) => `${Math.round(r.sign_stability * 100)}%` }])}</div>
    </div>`;
}

/* ---------------------------------------------------------------- boot */
function renderAll() {
  const s = state.summary;
  renderOverview(s); renderR1(s); renderSignificance(s); renderFamilyShare(s); renderChecks(s);
  const genres = (s.overview.per_genre || []).map((r) => r.genre);
  $("#b-genre").innerHTML = `<option value="">all genres</option>` + genres.map((g) => `<option>${esc(g)}</option>`).join("");
  loadReport();
  const active = ($(".tabs button.active") || {}).dataset;
  if (active && active.tab === "r2") loadWeights();
  if (active && active.tab === "books") loadBooks();
}
async function loadMode(mode) {
  state.mode = mode;
  try {
    state.summary = await api(`/api/summary/${mode}`);
    renderAll();
    setPill(null, false);
  } catch (e) {
    $("#tiles").innerHTML = `<div class="card">No results for “${esc(mode)}” yet. Open the Run tab.</div>`;
  }
}
async function loadModes() {
  const runs = await api("/api/runs");
  const sel = $("#mode");
  const prev = sel.value;
  sel.innerHTML = runs.runs.map((r) => `<option value="${esc(r.mode)}">${esc(r.mode)}${r.is_mock ? " (mock)" : ""}${r.quick ? " · quick" : ""}</option>`).join("");
  if (!runs.runs.length) { sel.innerHTML = `<option>no results yet</option>`; showTab("run"); return; }
  sel.value = runs.runs.some((r) => r.mode === prev) ? prev : runs.runs[0].mode;
  await loadMode(sel.value);
  if (location.hash.length > 1) showTab(location.hash.slice(1));
  if (runs.running) refreshRun();
}
function init() {
  initTheme(); initTabs();
  $("#mode").onchange = (e) => loadMode(e.target.value);
  ["#w-model", "#w-family", "#w-k"].forEach((s) => ($(s).onchange = loadWeights));
  $("#w-q").oninput = () => { clearTimeout(booksTimer); booksTimer = setTimeout(loadWeights, 250); };
  $("#b-q").oninput = () => { clearTimeout(booksTimer); booksTimer = setTimeout(loadBooks, 250); };
  ["#b-genre", "#b-wrong"].forEach((s) => ($(s).onchange = loadBooks));
  $("#run-quick").onclick = () => startRun(true);
  $("#run-full").onclick = () => startRun(false);
  $("#run-mode").onchange = refreshRun;
  loadModes();
}
init();
