// Policy Desk UI: streams answers from /api/chat/stream (Server-Sent Events).
// Model text is always inserted as text nodes, never as HTML.
(() => {
  const log = document.getElementById("log");
  const form = document.getElementById("form");
  const q = document.getElementById("q");
  const send = document.getElementById("send");
  const empty = document.getElementById("empty");
  let sessionId = null;
  let busy = false;

  const VERDICTS = [
    [/^allowed with approval/i, "approval", "Needs approval"],
    [/^not allowed/i, "denied", "Not allowed"],
    [/^not covered/i, "uncovered", "Not covered"],
    [/^allowed/i, "allowed", "Allowed"],
  ];

  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const scroll = () => { log.scrollTop = log.scrollHeight; };

  // **bold** -> <b>, everything else plain text.
  function inline(parent, text) {
    text.split(/(\*\*[^*]+\*\*)/g).forEach((part) => {
      if (/^\*\*[^*]+\*\*$/.test(part)) parent.appendChild(el("b", null, part.slice(2, -2)));
      else if (part) parent.appendChild(document.createTextNode(part));
    });
  }

  // Final render: verdict stamp + body + "Sources:" line as caption boxes.
  function renderAnswer(body, answer, retrieved) {
    body.replaceChildren();
    let lines = answer.replace(/\r/g, "").split("\n");

    const first = lines.findIndex((l) => l.trim());
    const m = first >= 0 && lines[first].replace(/\*/g, "").match(/^\s*verdict:\s*(.+)$/i);
    if (m) {
      const hit = VERDICTS.find(([re]) => re.test(m[1].trim()));
      if (hit) {
        body.appendChild(el("div", "stamp " + hit[1], hit[2]));
        lines.splice(first, 1);
      }
    }

    let cited = [];
    const si = lines.findIndex((l) => /^\s*\**sources:?\**/i.test(l));
    if (si >= 0) {
      const rest = lines.slice(si).join(" ").replace(/^\s*\**sources:?\**\s*/i, "");
      cited = rest.split(/;|\s{2,}|,(?![^()]*\))/).map((s) => s.trim()).filter(Boolean);
      lines = lines.slice(0, si);
    }

    const p = el("p");
    inline(p, lines.join("\n").trim());
    body.appendChild(p);

    // Prefer what the answer cites; fall back to the top retrieved policies.
    const notFound = /couldn.t find/i.test(answer);
    const items = cited.length
      ? cited.map((c) => { const [t, ...s] = c.split(/\s*[>›]\s*/); return [t, s.join(" › ")]; })
      : notFound ? [] : retrieved.slice(0, 2).map((r) => [r.title, r.section]);
    if (items.length) {
      const box = el("div", "captions");
      items.forEach(([title, section]) => {
        const c = el("span", "caption");
        c.appendChild(el("b", null, title));
        if (section) c.appendChild(document.createTextNode(" › " + section));
        box.appendChild(c);
      });
      body.appendChild(box);
    }
  }

  function addUser(text) {
    const b = el("div", "balloon user");
    b.appendChild(el("p", null, text));
    log.appendChild(b);
  }

  function thinking(text) {
    const t = el("div", "thinking");
    const dots = el("span", "dots");
    dots.append(el("span"), el("span"), el("span"));
    t.append(dots, el("span", "label", text));
    log.appendChild(t);
    return t;
  }

  // Reveals streamed words one at a time at a steady pace. Gemini often sends several
  // words per chunk; this keeps the "typing" smooth and speeds up if words pile up.
  function makeTyper(target, onTick) {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const queue = [];
    let shown = "", timer = null, waiters = [];
    const render = () => { const t = target(); if (t) { t.replaceChildren(); inline(t, shown); } onTick(); };
    const tick = () => {
      // One word per tick (~25 words/s); only a long backlog (60+ words) speeds it up.
      const n = reduce ? queue.length : queue.length > 60 ? Math.ceil(queue.length / 40) : 1;
      shown += queue.splice(0, n).join("");
      render();
      if (!queue.length) { clearInterval(timer); timer = null; waiters.splice(0).forEach((w) => w()); }
    };
    return {
      push(word) { queue.push(word); if (!timer) timer = setInterval(tick, reduce ? 0 : 40); },
      drain() { return queue.length || timer ? new Promise((r) => waiters.push(r)) : Promise.resolve(); },
      get text() { return shown + queue.join(""); },
    };
  }

  async function ask(message) {
    if (busy) return;
    busy = true;
    send.disabled = true;
    log.setAttribute("aria-busy", "true");
    if (empty) empty.remove();
    addUser(message);

    const status = thinking("Reading your question");
    let bot = null, text = null, caret = null;
    const typer = makeTyper(() => text, scroll);
    scroll();

    const ensureBot = () => {
      if (bot) return;
      status.remove();
      bot = el("div", "balloon bot");
      text = el("p");
      caret = el("span", "caret");
      bot.append(text, caret);
      log.appendChild(bot);
    };

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, session_id: sessionId }),
      });
      if (!res.ok || !res.body) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(
          res.status === 422 ? "Questions can be up to 2,000 characters." : detail.detail || `Server error ${res.status}.`
        );
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buf.indexOf("\n\n")) >= 0) {
          const frame = buf.slice(0, cut);
          buf = buf.slice(cut + 2);
          if (!frame.startsWith("data: ")) continue;
          const ev = JSON.parse(frame.slice(6));

          if (ev.type === "session") sessionId = ev.session_id;
          else if (ev.type === "status") status.querySelector(".label").textContent = ev.text;
          else if (ev.type === "delta") {
            ensureBot();
            typer.push(ev.text);
          } else if (ev.type === "done") {
            ensureBot();
            await typer.drain(); // let the last words finish typing before tidying up
            caret.remove();
            renderAnswer(bot, ev.answer || typer.text || "No answer came back. Ask again.", ev.sources || []);
          } else if (ev.type === "error") {
            throw new Error(ev.message);
          }
          scroll();
        }
      }
      if (caret && caret.isConnected) caret.remove();
    } catch (e) {
      status.remove();
      if (caret) caret.remove();
      const b = el("div", "balloon bot error");
      b.appendChild(el("p", null, `Couldn't get an answer: ${e.message} Check your connection and ask again.`));
      log.appendChild(b);
    } finally {
      busy = false;
      send.disabled = false;
      log.setAttribute("aria-busy", "false");
      q.focus();
      scroll();
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const m = q.value.trim();
    if (!m) return;
    q.value = "";
    q.style.height = "";
    ask(m);
  });
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
  });
  q.addEventListener("input", () => { q.style.height = "auto"; q.style.height = q.scrollHeight + "px"; });
  document.querySelectorAll(".starter").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));
  document.getElementById("new-chat").addEventListener("click", () => location.reload());
})();
