// Health Desk dashboard. All data text goes in through textContent, never innerHTML.
(() => {
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const SVGNS = "http://www.w3.org/2000/svg";
  const svg = (tag, attrs = {}) => {
    const n = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };

  // Plain-language names for every metric the backend can report.
  const METRICS = {
    "hit@1": ["Right policy ranked first", "Share of questions where the top result is a correct policy"],
    "hit@5": ["Right policy in top 5", "Share of questions with a correct policy anywhere in the top 5"],
    "recall@5": ["Recall in top 5", "Share of the needed policies found in the top 5"],
    "precision@5": ["Precision in top 5", "Share of the top 5 policies that are relevant"],
    mrr: ["Rank of first right answer (MRR)", "1.0 means the right policy is always first"],
    "ndcg@5": ["Ranking quality (nDCG@5)", "Rewards right policies ranked higher"],
    final_response_match_v2: ["Correct answer", "LLM judge: same meaning as the reference answer"],
    hallucinations_v1: ["Grounded in policy", "LLM judge: sentences backed by the retrieved policy text"],
    rubric_based_final_response_quality_v1: ["Answer quality rubric", "Verdict line, no guessing, concise, safe"],
    rubric_based_tool_use_quality_v1: ["Search behaviour rubric", "Searches first, focused queries, few calls"],
    policy_tool_called: ["Searched when needed", "Calls the policy search exactly when it should"],
    source_recall: ["Found the right policy", "The answer's policy was among the search results"],
    cites_sources: ["Cites its sources", "Names the right policy; no citation when unanswerable"],
    verdict_accuracy: ["Correct verdict", "Allowed / Not allowed / Needs approval matches the reference"],
    refusal_correct: ["Says “not found” correctly", "Refuses exactly when the policies don't cover it"],
    invocation_duration_v1: ["Seconds per answer", "Average time for the agent to answer"],
    token_usage_v1: ["Tokens per answer", "Average Gemini tokens used"],
    inference_call_count_v1: ["Model calls per answer", "Average Gemini calls per question"],
    tool_call_count_v1: ["Searches per answer", "Average policy searches per question"],
    consistency: ["Same answer on repeat", "Verdict, refusal and sources match across repeated runs"],
  };
  const nameOf = (k) => (METRICS[k] || [k])[0];
  const descOf = (k) => (METRICS[k] || [k, ""])[1];
  const pct = (v) => (v == null ? "–" : `${Math.round(v * 100)}%`);
  const num = (v, d = 2) => (v == null ? "–" : Number(v).toFixed(d));
  const ago = (iso) => {
    if (!iso) return "";
    const s = (Date.now() - new Date(iso).getTime()) / 1000;
    if (s < 90) return "just now";
    if (s < 5400) return `${Math.round(s / 60)} minutes ago`;
    if (s < 129600) return `${Math.round(s / 3600)} hours ago`;
    return `${Math.round(s / 86400)} days ago`;
  };

  const ICONS = {
    pass: "M3 8.5l3 3 7-7",
    fail: "M4 4l8 8M12 4l-8 8",
    warn: "M8 3v6M8 12v.5",
  };
  function chip(kind, word) {
    const c = el("span", `chip ${kind}`);
    if (ICONS[kind]) {
      const s = svg("svg", { viewBox: "0 0 16 16", "aria-hidden": "true" });
      s.appendChild(svg("path", { d: ICONS[kind], fill: "none", stroke: "currentColor", "stroke-width": "2.5", "stroke-linecap": "round" }));
      c.appendChild(s);
    }
    c.appendChild(document.createTextNode(word));
    return c;
  }

  // ---------- tooltip ----------
  const tip = $("tip");
  function showTip(x, y, value, label) {
    tip.replaceChildren(el("b", null, value), el("div", null, label));
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = Math.min(window.innerWidth - r.width - 8, x + 14) + "px";
    tip.style.top = Math.max(8, y - r.height - 10) + "px";
  }
  const hideTip = () => { tip.hidden = true; };

  // ---------- API ----------
  let state = { live: null, runs: [], current: null, latestFull: null, polling: null };
  let token = "";
  try { token = sessionStorage.getItem("healthToken") || ""; } catch (_) { /* storage off */ }

  async function api(path, opts = {}) {
    const res = await fetch(path, opts);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw Object.assign(new Error(body.detail || `Error ${res.status}`), { status: res.status });
    return body;
  }

  // ---------- renderers ----------
  const ORDER = ["none", "healthy", "degraded", "failing"];
  function renderOverall(run, full) {
    const box = $("overall");
    box.replaceChildren();
    // Overall = the worse of this run and the latest full eval, so a quick check
    // can't hide answer-quality problems found by the last full eval.
    let status = run?.summary?.status || "none";
    let reasons = run?.summary?.reasons || [];
    if (full && full !== run && ORDER.indexOf(full.summary?.status) > ORDER.indexOf(status)) {
      status = full.summary.status;
      reasons = reasons.concat((full.summary.reasons || []).map((r) => `Last full eval: ${r}`));
    }
    box.className = "overall " + status;
    const label = { healthy: "Healthy", degraded: "Degraded", failing: "Failing", none: "Not checked" }[status];
    box.appendChild(document.createTextNode(label));
    const merged = full && full !== run && reasons.some((r) => r.startsWith("Last full eval"));
    if (run) box.appendChild(el("small", null, run.mode === "full" ? "Full eval" : merged ? "Incl. last full eval" : "Quick check"));

    $("last-run").textContent = run
      ? `Last ${run.mode === "full" ? "full eval" : "quick check"} finished ${ago(run.finished_at || run.started_at)} (${new Date(run.started_at).toLocaleString()}).`
      : "No checks yet. Run a quick check to start.";
    const ul = $("reasons");
    ul.replaceChildren();
    if (run && !reasons.length) ul.appendChild(el("li", null, "Every check met its target."));
    // Swap metric ids in reason text for their plain names.
    const friendly = (r) => r.replace(/[a-z_@0-9]+(?=\s(?:averaged|is)\b)/g, (k) => (METRICS[k] ? nameOf(k) : k));
    reasons.slice(0, 6).forEach((r) => ul.appendChild(el("li", null, friendly(r))));
  }

  function tile(parent, value, label, target, ok) {
    const t = el("div", "tile");
    t.append(el("div", "v", value), el("div", "l", label));
    if (target) {
      const row = el("div", "t");
      if (ok != null) row.appendChild(chip(ok ? "pass" : "fail", ok ? "On target" : "Below target"));
      row.appendChild(document.createTextNode(target));
      t.appendChild(row);
    }
    parent.appendChild(t);
  }

  function renderTiles(quick, full) {
    const box = $("tiles");
    box.replaceChildren();
    const r = quick?.retrieval?.metrics || {};
    const rt = quick?.retrieval?.thresholds || {};
    const a = full?.agent || {};
    const m = Object.fromEntries((a.metrics || []).map((x) => [x.metric, x]));
    tile(box, pct(r["hit@5"]), "Right policy in top 5", rt["hit@5"] ? `target ${pct(rt["hit@5"])}` : "", r["hit@5"] != null ? r["hit@5"] >= rt["hit@5"] : null);
    tile(box, num(r.mrr), "Rank of first right answer (MRR)", rt.mrr ? `target ${num(rt.mrr)}` : "", r.mrr != null ? r.mrr >= rt.mrr : null);
    const kTile = (key, fmt) => {
      const x = m[key];
      tile(box, x ? fmt(x.mean) : "–", nameOf(key), x?.threshold != null ? `target ${fmt(x.threshold)}` : "", x && x.status !== "info" ? x.status === "passed" : null);
    };
    kTile("verdict_accuracy", pct);
    kTile("hallucinations_v1", pct);
    tile(box, pct(a.case_pass_rate), "Test questions passing", a.case_pass_rate != null ? "every metric met" : "");
    tile(box, pct(a.consistency), "Same answer on repeat", a.consistency != null ? "target 90%" : "", a.consistency != null ? a.consistency >= 0.9 : null);
  }

  function renderSystem(run) {
    const ul = $("system");
    ul.replaceChildren();
    if (!run?.system) { ul.appendChild(el("li", "muted", "Run a check to see results.")); return; }
    run.system.forEach((c) => {
      const li = el("li");
      const icon = chip(c.ok ? "pass" : "fail", "");
      icon.setAttribute("aria-label", c.ok ? "Pass" : "Fail");
      const txt = el("div");
      txt.append(el("b", null, c.name), el("div", "small", c.detail));
      li.append(icon, txt, el("span", "ms", `${c.ms} ms`));
      ul.appendChild(li);
    });
  }

  function barRow(parent, key, value, threshold, status, extra) {
    const row = el("div", "bar-row");
    row.tabIndex = 0;
    const name = el("div", "name");
    name.append(el("b", null, nameOf(key)), el("span", null, descOf(key)));
    const track = el("div", "track");
    const fill = el("div", "fill");
    fill.style.width = `${Math.max(0, Math.min(1, value ?? 0)) * 100}%`;
    track.appendChild(fill);
    if (threshold != null) {
      const mark = el("div", "mark");
      mark.style.left = `${threshold * 100}%`;
      track.appendChild(mark);
    }
    const label = `${nameOf(key)}: ${pct(value)}${threshold != null ? `, target ${pct(threshold)}` : ""}${extra ? `, ${extra}` : ""}`;
    row.setAttribute("aria-label", label);
    const show = (e) => {
      const r = track.getBoundingClientRect();
      showTip(e.clientX ?? r.right, e.clientY ?? r.top, pct(value), `${nameOf(key)}${threshold != null ? ` · target ${pct(threshold)}` : ""}${extra ? ` · ${extra}` : ""}`);
    };
    row.addEventListener("pointermove", show);
    row.addEventListener("focus", show);
    row.addEventListener("pointerleave", hideTip);
    row.addEventListener("blur", hideTip);
    const st = status === "passed" ? chip("pass", "On target") : status === "failed" ? chip("fail", "Below") : chip("info", "");
    row.append(name, track, el("div", "val", pct(value)), st);
    parent.appendChild(row);
  }

  function renderRetrieval(run) {
    const box = $("retrieval");
    box.replaceChildren();
    const r = run?.retrieval;
    if (!r) { box.appendChild(el("p", "muted", "Run a check to see search quality.")); $("retrieval-extra").textContent = ""; return; }
    ["hit@1", "hit@5", "recall@5", "precision@5", "mrr", "ndcg@5"].forEach((k) => {
      const v = r.metrics[k];
      const th = r.thresholds[k];
      barRow(box, k, v, th, th != null ? (v >= th ? "passed" : "failed") : "info");
    });
    const gap = r.metrics.score_gap;
    $("retrieval-extra").textContent =
      `Search takes ${r.latency_ms.p50 ?? "–"} ms (median). ` +
      (gap != null ? `Questions the policies answer score ${num(gap)} higher than ones they don't. ` : "") +
      (r.metrics.below_cutoff_unanswerable != null ? `${pct(r.metrics.below_cutoff_unanswerable)} of unanswerable questions fall below the relevance cutoff.` : "");
  }

  function renderAgent(run) {
    const box = $("agent");
    const eff = $("efficiency");
    box.replaceChildren();
    eff.replaceChildren();
    const a = run?.agent;
    if (!a) {
      box.appendChild(el("p", "muted", "No full eval yet. Select Full eval to score the answers."));
      $("agent-note").textContent = "From the latest full eval.";
      return;
    }
    $("agent-note").textContent = `Full eval from ${ago(run.finished_at)}: ${a.cases_total} questions × ${a.runs_per_case} runs, ${a.inference_seconds} s of answering.` +
      (a.inference_failures?.length ? ` ${a.inference_failures.length} runs errored.` : "");
    a.metrics.filter((m) => !m.informational).forEach((m) =>
      barRow(box, m.metric, m.mean, m.threshold, m.status, m.pass_rate != null ? `${pct(m.pass_rate)} of runs passed` : "")
    );
    if (a.consistency != null) barRow(box, "consistency", a.consistency, 0.9, a.consistency >= 0.9 ? "passed" : "failed");
    a.metrics.filter((m) => m.informational).forEach((m) => {
      const t = el("div", "mini");
      const v = m.metric === "invocation_duration_v1" ? `${num(m.mean, 1)} s` : num(m.mean, m.metric === "token_usage_v1" ? 0 : 1);
      t.append(el("div", "v", v), el("div", "l", nameOf(m.metric)));
      eff.appendChild(t);
    });
  }

  // Small-multiple line chart: one series, crosshair + tooltip, keyboard stepping.
  function sparkline(parent, title, points, fmt, target) {
    const card = el("div", "trend");
    const last = points.length ? points[points.length - 1].v : null;
    card.append(el("h3", null, title), el("div", "now", last == null ? "–" : fmt(last)));
    const W = 240, H = 70, P = 4;
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", tabindex: "0", "aria-label": `${title}, ${points.length} runs, latest ${last == null ? "none" : fmt(last)}` });
    const vals = points.map((p) => p.v).filter((v) => v != null);
    if (vals.length) {
      const lo = Math.min(0, ...vals), hi = Math.max(1, ...vals, target ?? 0);
      const x = (i) => P + (points.length < 2 ? (W - 2 * P) / 2 : (i * (W - 2 * P)) / (points.length - 1));
      const y = (v) => H - P - ((v - lo) / (hi - lo || 1)) * (H - 2 * P);
      [0, 0.5, 1].forEach((g) => s.appendChild(svg("line", { x1: 0, x2: W, y1: y(lo + g * (hi - lo)), y2: y(lo + g * (hi - lo)), stroke: "#E3E8F2", "stroke-width": 1, "vector-effect": "non-scaling-stroke" })));
      if (target != null) s.appendChild(svg("line", { x1: 0, x2: W, y1: y(target), y2: y(target), stroke: "#14213D", "stroke-width": 1.5, "stroke-dasharray": "4 3", "vector-effect": "non-scaling-stroke" }));
      let d = "";
      points.forEach((p, i) => { if (p.v != null) d += `${d ? "L" : "M"}${x(i)},${y(p.v)}`; });
      s.appendChild(svg("path", { d, fill: "none", stroke: "#1E5EFF", "stroke-width": 2, "stroke-linejoin": "round", "vector-effect": "non-scaling-stroke" }));
      const lp = points.length - 1;
      if (last != null) s.appendChild(svg("circle", { cx: x(lp), cy: y(last), r: 4, fill: "#1E5EFF", stroke: "#fff", "stroke-width": 2 }));
      const hair = svg("line", { y1: 0, y2: H, stroke: "#14213D", "stroke-width": 1, "vector-effect": "non-scaling-stroke", visibility: "hidden" });
      s.appendChild(hair);
      let idx = lp;
      const showAt = (i, cx, cy) => {
        idx = Math.max(0, Math.min(lp, i));
        const p = points[idx];
        hair.setAttribute("x1", x(idx)); hair.setAttribute("x2", x(idx)); hair.setAttribute("visibility", "visible");
        showTip(cx, cy, p.v == null ? "–" : fmt(p.v), `${title} · ${new Date(p.t).toLocaleString()}`);
      };
      s.addEventListener("pointermove", (e) => {
        const r = s.getBoundingClientRect();
        showAt(Math.round(((e.clientX - r.left) / r.width * W - P) / ((W - 2 * P) / Math.max(1, lp))), e.clientX, e.clientY);
      });
      s.addEventListener("keydown", (e) => {
        if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
        e.preventDefault();
        const r = s.getBoundingClientRect();
        showAt(idx + (e.key === "ArrowRight" ? 1 : -1), r.left + r.width / 2, r.top);
      });
      s.addEventListener("focus", () => { const r = s.getBoundingClientRect(); showAt(lp, r.left + r.width / 2, r.top); });
      const off = () => { hair.setAttribute("visibility", "hidden"); hideTip(); };
      s.addEventListener("pointerleave", off);
      s.addEventListener("blur", off);
    }
    card.appendChild(s);
    parent.appendChild(card);
  }

  function renderTrends(runs) {
    const box = $("trends");
    box.replaceChildren();
    const done = runs.filter((r) => r.status === "done").slice().reverse();
    const full = done.filter((r) => r.mode === "full");
    const series = [
      ["Right policy in top 5", done.map((r) => ({ t: r.started_at, v: r.retrieval?.["hit@5"] })), pct, 0.9],
      ["Rank of first right answer", done.map((r) => ({ t: r.started_at, v: r.retrieval?.mrr })), (v) => num(v), 0.7],
      ["Correct verdict", full.map((r) => ({ t: r.started_at, v: r.agent?.verdict_accuracy })), pct, 0.9],
      ["Grounded in policy", full.map((r) => ({ t: r.started_at, v: r.agent?.hallucinations_v1 })), pct, 0.8],
      ["Correct answer", full.map((r) => ({ t: r.started_at, v: r.agent?.final_response_match_v2 })), pct, 0.7],
      ["Test questions passing", full.map((r) => ({ t: r.started_at, v: r.summary?.key?.case_pass_rate })), pct, null],
    ];
    series.forEach(([title, pts, fmt, target]) => sparkline(box, title, pts, fmt, target));
  }

  function renderCases(run) {
    const table = $("cases");
    table.replaceChildren();
    const cases = run?.agent?.cases;
    if (!cases?.length) { table.appendChild(el("caption", "muted", "No full eval yet.")); return; }
    const head = el("tr");
    ["Question", "Run", "Expected verdict", "Got", "Policies found", "Result", "Missed"].forEach((h) => head.appendChild(el("th", null, h)));
    const thead = el("thead"); thead.appendChild(head); table.appendChild(thead);
    const tbody = el("tbody");
    const sorted = cases.slice().sort((a, b) => (a.status === "failed") === (b.status === "failed") ? 0 : a.status === "failed" ? -1 : 1);
    sorted.forEach((c) => {
      const tr = el("tr", "case-row");
      tr.tabIndex = 0;
      const missed = Object.entries(c.scores).filter(([, s]) => s.status === "failed").map(([k]) => nameOf(k));
      const verdictText = (v, refusal) => (refusal ? "Not found" : v ? v[0].toUpperCase() + v.slice(1) : "–");
      const q = el("td"); q.append(el("b", null, c.case_id), el("div", "small", c.question));
      const res = el("td"); res.appendChild(c.status === "passed" ? chip("pass", "Passed") : chip("fail", "Failed"));
      tr.append(
        q,
        el("td", null, String((c.repetition ?? 0) + 1)),
        el("td", null, c.gold_verdict ? c.gold_verdict[0].toUpperCase() + c.gold_verdict.slice(1) : "–"),
        el("td", null, verdictText(c.verdict, c.refusal)),
        el("td", "small", c.sources.join(", ") || "–"),
        res,
        el("td", "small", missed.join(", ") || "–")
      );
      const ans = el("tr", "answer");
      ans.hidden = true;
      const td = el("td", null, c.answer || "(no answer)");
      td.colSpan = 7;
      ans.appendChild(td);
      const toggle = () => { ans.hidden = !ans.hidden; tr.setAttribute("aria-expanded", String(!ans.hidden)); };
      tr.addEventListener("click", toggle);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
      tbody.append(tr, ans);
    });
    table.appendChild(tbody);
  }

  function renderHistory(runs) {
    const table = $("history");
    table.replaceChildren();
    if (!runs.length) { table.appendChild(el("caption", "muted", "No runs yet.")); return; }
    const head = el("tr");
    ["Started", "Type", "Started by", "Status", "Result", ""].forEach((h) => head.appendChild(el("th", null, h)));
    const thead = el("thead"); thead.appendChild(head); table.appendChild(thead);
    const tbody = el("tbody");
    runs.forEach((r) => {
      const tr = el("tr", state.current?.run_id === r.run_id ? "current" : "");
      const s = r.summary?.status;
      const result = el("td");
      if (r.status === "running") result.appendChild(chip("info", `Running: ${r.stage || "starting"}`));
      else if (r.status === "error") result.appendChild(chip("fail", "Check errored"));
      else result.appendChild(s === "healthy" ? chip("pass", "Healthy") : s === "degraded" ? chip("warn", "Degraded") : chip("fail", "Failing"));
      const view = el("td");
      if (r.status !== "running") {
        const b = el("button", null, "View");
        b.type = "button";
        b.addEventListener("click", () => loadRun(r.run_id, true));
        view.appendChild(b);
      }
      tr.append(
        el("td", null, new Date(r.started_at).toLocaleString()),
        el("td", null, r.mode === "full" ? "Full eval" : "Quick check"),
        el("td", null, ({ dashboard: "Dashboard", job: "Background job", schedule: "Schedule", cli: "Command line" })[r.trigger] || r.trigger),
        el("td", null, r.status === "done" ? "Finished" : r.status === "running" ? "Running" : "Errored"),
        result,
        view
      );
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
  }

  function renderLive(live) {
    const box = $("live");
    box.replaceChildren();
    const t = live.traffic;
    const add = (v, l) => { const m = el("div", "mini"); m.append(el("div", "v", v), el("div", "l", l)); box.appendChild(m); };
    add(String(t.requests), "Questions");
    add(t.error_rate == null ? "–" : pct(t.error_rate), "Errors");
    add(t.latency_ms.p50 == null ? "–" : `${num(t.latency_ms.p50 / 1000, 1)} s`, "Answer time, median");
    add(t.latency_ms.p95 == null ? "–" : `${num(t.latency_ms.p95 / 1000, 1)} s`, "Answer time, slowest 5%");
    add(t.first_token_ms.p50 == null ? "–" : `${num(t.first_token_ms.p50 / 1000, 1)} s`, "First words appear");
    add(t.refusal_rate == null ? "–" : pct(t.refusal_rate), "Answered “not found”");
    add(t.avg_tokens == null ? "–" : String(Math.round(t.avg_tokens)), "Tokens per answer");
    const idx = live.index;
    $("live-note").textContent = `This server since ${new Date(t.since * 1000).toLocaleString()}. Index ${idx.loaded ? `${idx.snapshot || "local"}, ${idx.chunks ?? "?"} chunks` : "not loaded"}. Model ${live.models.chat}.`;

    const rpm = $("rpm");
    rpm.replaceChildren();
    const maxV = Math.max(1, ...t.requests_per_minute);
    t.requests_per_minute.forEach((v, i) => {
      const b = el("span");
      b.style.height = `${(v / maxV) * 100}%`;
      const minsAgo = 59 - i;
      const label = minsAgo === 0 ? "this minute" : `${minsAgo} min ago`;
      b.addEventListener("pointermove", (e) => showTip(e.clientX, e.clientY, String(v), label));
      b.addEventListener("pointerleave", hideTip);
      rpm.appendChild(b);
    });
    rpm.setAttribute("aria-label", `${t.requests_per_minute.reduce((a, b) => a + b, 0)} questions in the last hour`);
    $("token-row").hidden = !live.admin_token_required;
  }

  // ---------- data flow ----------
  async function loadRun(id, scrollTop) {
    const run = await api(`/api/health/runs/${encodeURIComponent(id)}`);
    state.current = run;
    if (run.mode === "full" && run.agent) state.latestFull = run;
    renderAll();
    if (scrollTop) window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function renderAll() {
    const cur = state.current;
    const full = cur?.mode === "full" ? cur : state.latestFull;
    renderOverall(cur, full);
    renderTiles(cur, full);
    renderSystem(cur);
    renderRetrieval(cur);
    renderAgent(full);
    renderCases(full);
    renderTrends(state.runs);
    renderHistory(state.runs);
  }

  async function refreshRuns() {
    state.runs = await api("/api/health/runs?limit=30");
    const running = state.runs.find((r) => r.status === "running");
    showProgress(running);
    const latestDone = state.runs.find((r) => r.status !== "running");
    const latestFull = state.runs.find((r) => r.mode === "full" && r.status !== "running");
    if (latestFull && state.latestFull?.run_id !== latestFull.run_id) state.latestFull = await api(`/api/health/runs/${latestFull.run_id}`);
    if (latestDone && (!state.current || state.current.run_id !== latestDone.run_id) && !state.pinned) {
      state.current = latestDone.run_id === state.latestFull?.run_id ? state.latestFull : await api(`/api/health/runs/${latestDone.run_id}`);
    }
    renderAll();
    if (running && !state.polling) state.polling = setInterval(() => refreshRuns().catch(() => {}), 3000);
    if (!running && state.polling) { clearInterval(state.polling); state.polling = null; setBusy(false); }
  }

  function showProgress(run) {
    const box = $("progress");
    box.hidden = !run;
    if (!run) return;
    setBusy(true);
    const p = run.progress || { done: 0, total: 0 };
    const frac = p.total ? p.done / p.total : 0.05;
    $("progress-fill").style.width = `${Math.max(5, frac * 100)}%`;
    const stage = { system: "Checking the system", retrieval: "Scoring search", agent: "Running the assistant on test questions" }[run.stage] || "Starting";
    $("progress-text").textContent = `${stage}${p.total ? ` (${p.done} of ${p.total} steps)` : ""}…`;
  }

  function setBusy(b) { $("run-quick").disabled = b; $("run-full").disabled = b; }

  async function start(mode) {
    const msg = $("run-msg");
    msg.textContent = mode === "quick" ? "Running quick check…" : "Starting full eval…";
    setBusy(true);
    state.pinned = false;
    const tok = $("token").value.trim() || token;
    try {
      const out = await api("/api/health/run", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...(tok ? { "X-Admin-Token": tok } : {}) },
        body: JSON.stringify({ mode }),
      });
      if (tok) { token = tok; try { sessionStorage.setItem("healthToken", tok); } catch (_) { /* ignore */ } }
      msg.textContent = mode === "quick" ? "Quick check finished." : out.message || "Full eval started. Progress shows above.";
      if (mode === "full" && out.executor === "cloudrun_job" && !state.polling) state.polling = setInterval(() => refreshRuns().catch(() => {}), 5000);
    } catch (e) {
      msg.textContent = e.status === 401 ? "Enter the admin token to start a check." : e.status === 409 ? "A check is already running. Its progress shows above." : `Couldn't start the check: ${e.message}`;
      if (e.status === 401) $("token-row").hidden = false;
      setBusy(false);
    }
    await refreshRuns().catch(() => {});
    if (mode === "quick") setBusy(false);
  }

  async function refreshLive() {
    try { renderLive(await api("/api/health/live")); } catch (_) { /* keep last render */ }
  }

  $("run-quick").addEventListener("click", () => start("quick"));
  $("run-full").addEventListener("click", () => start("full"));
  document.addEventListener("click", (e) => { if (e.target.closest(".history button")) state.pinned = true; });

  refreshLive();
  setInterval(refreshLive, 15000);
  refreshRuns().catch((e) => { $("run-msg").textContent = `Couldn't load results: ${e.message}`; renderAll(); });
})();
