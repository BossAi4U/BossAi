/*
  BOSS AI MODEL V2 — dashboard logic
  Build By @Ali

  Rules this file follows:
   * Every value shown comes from a real endpoint. A metric that cannot be read
     renders as "—", never 0 — a convincing zero is worse than an honest dash.
   * Model and user text is inserted with textContent, never innerHTML. A model
     that outputs <script> must not execute it.
   * Polling pauses when the tab is hidden. Burning CPU on a GPU box to animate
     a chart nobody is watching is waste.
*/
'use strict';

const S = {
  key: localStorage.getItem('boss_key') || '',
  panel: 'chat',
  health: null, caps: null, agent: null, models: null, metrics: null,
  hist: [], chat: [], es: null, timers: [], hidden: false,
};

/* ── helpers ─────────────────────────────────────────────────────────── */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

function el(tag, attrs = {}, kids = []) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;      // never innerHTML
    else if (k === 'html') n.innerHTML = v;        // only for our own markup
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const c of [].concat(kids)) if (c) n.append(c);
  return n;
}
const DASH = '—';
const num = (v, d = 0) => (v === null || v === undefined || Number.isNaN(v))
  ? DASH : Number(v).toFixed(d);
const mb = v => (v === null || v === undefined) ? DASH : `${Math.round(v).toLocaleString()}`;
const gb = v => (v === null || v === undefined) ? DASH : (v / 1024).toFixed(1);
const ms = v => (v === null || v === undefined) ? DASH : (v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(1)} s`);
const bytes = v => {
  if (v === null || v === undefined) return DASH;
  const u = ['B', 'KB', 'MB', 'GB']; let i = 0; v = Number(v);
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(i ? 1 : 0)} ${u[i]}`;
};
const dur = s => {
  if (s === null || s === undefined) return DASH;
  s = Math.floor(s);
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
  return `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h`;
};
const ago = ts => ts ? dur(Date.now() / 1000 - ts) + ' ago' : DASH;

function toast(msg, kind = '') {
  const t = el('div', { class: `toast ${kind}`, text: msg });
  $('#toasts').append(t);
  setTimeout(() => { t.style.opacity = '0'; setTimeout(() => t.remove(), 250); }, 4600);
}

async function api(path, opts = {}) {
  const r = await fetch(path, {
    ...opts,
    credentials: 'same-origin',
    headers: {
      ...(S.key ? { 'X-API-Key': S.key } : {}),
      'X-Requested-With': 'boss-dashboard',
      'Content-Type': 'application/json',
      ...(opts.headers || {}),
    },
  });
  if (r.status === 401) {
    // logged in with username/password and the session ended -> back to login
    if (window.BOSS_SESSION) { location.reload(); throw new Error('session expired'); }
    gate('That key was rejected.'); throw new Error('unauthorised');
  }
  const text = await r.text();
  let body; try { body = text ? JSON.parse(text) : {}; } catch { body = { raw: text }; }
  if (!r.ok) {
    const d = body.detail ?? body.error ?? r.statusText;
    const e = new Error(typeof d === 'string' ? d : JSON.stringify(d));
    e.status = r.status; e.body = body; throw e;
  }
  return body;
}

// A page that refreshes itself builds the new view off-screen (`stage`) and puts it in place in
// one step, keeping the scroll position — no skeleton flash, no jump to the top, no blink.
function swapInPlace(live, stage) {
  const top = live.scrollTop, y = window.scrollY;
  live.replaceChildren(...stage.childNodes);
  live.scrollTop = top;
  window.scrollTo(window.scrollX, y);
}
function skeleton(rows = 3) {
  return el('div', { class: 'card' },
    Array.from({ length: rows }, (_, i) =>
      el('div', { class: 'sk', style: `width:${90 - i * 18}%;margin-bottom:9px` })));
}
function empty(icon, title, detail) {
  return el('div', { class: 'card' }, el('div', { class: 'empty' }, [
    el('div', { class: 'ic', text: icon }),
    el('div', { class: 't', text: title }),
    el('div', { class: 'd', html: detail }),
  ]));
}
function stat(k, v, unit, hint) {
  return el('div', { class: 'card stat' }, [
    el('div', { class: 'k', text: k }),
    el('div', { class: 'v' }, [document.createTextNode(String(v)),
      unit ? el('span', { class: 'u', text: unit }) : null]),
    hint ? el('div', { class: 'h', text: hint }) : null,
  ]);
}
function sparkline(values, { color = 'var(--accent)', max = null, h = 36 } = {}) {
  const pts = values.filter(v => v !== null && v !== undefined);
  if (pts.length < 2) {
    return el('div', { class: 'faint dim', style: `height:${h}px;display:grid;place-items:center`,
      text: 'not enough data yet' });
  }
  const hi = max ?? Math.max(...pts, 1), lo = Math.min(...pts, 0);
  const span = (hi - lo) || 1, W = 100;
  const d = pts.map((v, i) =>
    `${(i / (pts.length - 1)) * W},${h - ((v - lo) / span) * (h - 3) - 1.5}`).join(' ');
  const svg = `<svg class="spark" viewBox="0 0 ${W} ${h}" preserveAspectRatio="none" aria-hidden="true">
    <polyline points="${d}" fill="none" stroke="${color}" stroke-width="1.4"
      vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>`;
  return el('div', { html: svg });
}
function led(state) { return el('span', { class: `led ${state}` }); }
function tag(text, kind = '') { return el('span', { class: `tag ${kind}`, text }); }
// More than one GPU: what each card is doing (null with one card)
function gpuCards(g) {
  const cards = (g && g.cards) || [];
  if (cards.length < 2) return null;
  return el('div', {}, [
    el('h2', { text: `Cards (${cards.length}) — one video per card at a time` }),
    g.chat_on_cpu ? el('div', { class: 'card', style: 'margin-bottom:12px;border-color:var(--warn)' },
      el('div', { class: 'dim', text: 'Every GPU is making a video, so chat answers on the CPU '
        + 'for now — slower, and back on a GPU as soon as one is free.' })) : null,
    el('div', { class: 'grid g2' }, cards.map(c => {
      const pct = c.vram_total_mb ? c.vram_used_mb / c.vram_total_mb * 100 : 0;
      const busy = c.state !== 'free';
      const what = c.state === 'video' ? `making: ${c.job || c.owner || 'a video'}`
        : busy ? 'getting ready for a video' : 'free — chat runs here, the next video starts here';
      return el('div', { class: 'card' }, [
        el('div', { class: 'spread' }, [
          el('div', { class: 'k faint dim', text: `GPU ${c.index}${c.name ? ' · ' + c.name : ''}` }),
          tag(busy ? 'video' : 'free', busy ? 'warn' : 'ok'),
        ]),
        c.available ? el('div', { class: 'meter' },
          [el('i', { class: 'used', style: `width:${pct.toFixed(1)}%` })]) : null,
        el('div', { class: 'h faint dim', style: 'margin-top:8px', text: c.available
          ? `${gb(c.vram_used_mb)} / ${gb(c.vram_total_mb)} GB · ${num(c.utilization_pct, 0)}% busy`
            + ` · ${num(c.temperature_c, 0)}°C` : (c.error || 'not readable') }),
        el('div', { class: 'mono-cell', style: 'margin-top:6px;overflow-wrap:anywhere', text: what }),
      ]);
    })),
  ]);
}
function statusTag(s) {
  const k = { ok: 'ok', done: 'ok', running: 'info', queued: '', pending: '',
    failed: 'bad', error: 'bad', oom: 'bad', empty: 'warn', timeout: 'warn',
    truncated: 'warn', cancelled: 'warn', skipped: 'warn', degraded: 'warn', stopping: 'warn' }[s] ?? '';
  // colour is never the only signal: the word is always there too
  const icon = { ok: '✓', done: '✓', failed: '✕', error: '✕', oom: '✕',
    running: '◌', stopping: '◌', queued: '·', timeout: '!', empty: '!', truncated: '!',
    cancelled: '!', skipped: '!' }[s] ?? '·';
  return el('span', { class: `tag ${k}`, text: `${icon} ${s}` });
}
function foot() {
  return el('div', { class: 'foot' }, [
    el('span', { text: 'BOSS AI MODEL V2' }),
    el('span', { text: '·' }),
    el('b', { text: 'Build By @Ali' }),
    el('span', { text: '·' }),
    el('span', { id: 'foot-ver', text: S.health?.version ? `v${S.health.version}` : DASH }),
    el('span', { text: '·' }),
    el('span', { text: `up ${dur(S.health?.uptime_s)}` }),
  ]);
}

/* ── gate ────────────────────────────────────────────────────────────── */
function gate(msg) {
  $('#gate').style.display = 'grid';
  $('#app').hidden = true;
  if (msg) $('#gatemsg').textContent = msg;
}
async function tryConnect(key) {
  S.key = key.trim();
  if (!S.key) { $('#gatemsg').textContent = 'Enter the key.'; return; }
  $('#gatemsg').textContent = 'checking…';
  try {
    await api('/v1/models');
    localStorage.setItem('boss_key', S.key);
    $('#gate').style.display = 'none';
    $('#app').hidden = false;
    boot();
  } catch (e) {
    $('#gatemsg').textContent = e.status === 401 ? 'rejected' : `failed: ${e.message}`;
  }
}

/* ── panels ──────────────────────────────────────────────────────────── */
const PANELS = {};

/* 1 ── CHAT ─────────────────────────────────────────────────────────── */
PANELS.chat = async function () {
  const main = $('#main');
  main.replaceChildren();
  main.append(
    el('h1', { text: 'Chat' }),
    el('p', { class: 'sub', text:
      'Every answer carries a trace: which models ran, how long each took, and '
      + 'whether synthesis actually helped. Open it when an answer looks wrong.' }),
  );

  const modes = ['automatic', 'standard', 'collective', 'deep_reasoning', 'debate', 'agent'];
  const sel = el('select', { id: 'chatmode', style: 'max-width:190px' },
    modes.map(m => el('option', { value: m, text: m.replace('_', ' ') })));
  sel.value = localStorage.getItem('boss_mode') || 'automatic';
  sel.addEventListener('change', () => {
    localStorage.setItem('boss_mode', sel.value);
    $('#p-mode').textContent = sel.value === 'automatic' ? 'auto' : sel.value;
  });

  // Which model answers: "auto" lets the router pick per question; any
  // installed chat model can be pinned instead (e.g. an uncensored one).
  const modelSel = el('select', { id: 'chatmodel', style: 'max-width:260px', title: 'Which model answers' },
    [el('option', { value: '', text: 'model: auto (best for each question)' })]);
  api('/v1/models').then(r => {
    const chat = (r.data || []).filter(m => m.enabled !== false
      && !(m.capabilities || []).includes('embedding') && !((m.roles || []).length && m.roles.every(x => x === 'embedding'))
      && !/embed/i.test(m.name));
    chat.sort((a, b) => a.name.localeCompare(b.name));
    modelSel.append(...chat.map(m => el('option', { value: m.name,
      text: `${m.name}${m.parameter_size ? ` · ${m.parameter_size}` : ''}` })));
    const saved = localStorage.getItem('boss_model') || '';
    modelSel.value = chat.some(m => m.name === saved) ? saved : '';
    if (!chat.length) modelSel.title = 'No chat models installed yet: download one in Model Hub';
  }).catch(() => {});
  modelSel.addEventListener('change', () => localStorage.setItem('boss_model', modelSel.value));

  const msgs = el('div', { class: 'msgs', id: 'msgs' });
  const ta = el('textarea', { id: 'chatin', rows: '1',
    placeholder: 'Ask anything.  ⏎ to send, shift+⏎ for a new line' });
  const send = el('button', { class: 'btn primary', text: 'Send', onclick: () => doSend() });

  // ── attachments: code/text, PDF, Word, zip -> text; images -> vision model
  S.att = S.att || [];
  const attRow = el('div', { class: 'attrow', id: 'attrow' });
  const picker = el('input', { type: 'file', multiple: '', style: 'display:none',
    accept: ATT_ACCEPT });
  picker.addEventListener('change', () => { addFiles([...picker.files]); picker.value = ''; });
  const clip = el('button', { class: 'clip', title: 'Attach files: code, text, PDF, Word, zip or a photo',
    'aria-label': 'Attach files', html: CLIP_SVG, onclick: () => picker.click() });
  const wrap = el('div', { class: 'chatwrap' },
    [msgs, attRow, el('div', { class: 'composer' }, [clip, ta, send]), picker]);

  main.append(
    el('div', { class: 'row', style: 'margin-bottom:12px' }, [
      el('span', { class: 'dim faint', text: 'mode' }), sel, modelSel,
      el('button', { class: 'btn sm', text: 'Models…', title: 'Download more models',
        onclick: () => go('models') }),
      el('button', { class: 'btn sm', text: 'Clear',
        onclick: () => { S.chat = []; S.att = []; renderAtt(); renderChat(); } }),
    ]),
    wrap,
    foot(),
  );
  renderAtt();

  // drag & drop files onto the chat, paste a screenshot into the box
  wrap.addEventListener('dragover', e => { e.preventDefault(); wrap.classList.add('drop'); });
  wrap.addEventListener('dragleave', e => { if (!wrap.contains(e.relatedTarget)) wrap.classList.remove('drop'); });
  wrap.addEventListener('drop', e => {
    e.preventDefault(); wrap.classList.remove('drop');
    if (e.dataTransfer?.files?.length) addFiles([...e.dataTransfer.files]);
  });
  ta.addEventListener('paste', e => {
    const files = [...(e.clipboardData?.files || [])];
    if (files.length) { e.preventDefault(); addFiles(files); }
  });

  ta.addEventListener('input', () => {
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 180) + 'px';
  });
  ta.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); doSend(); }
  });
  renderChat();
  ta.focus();

  async function doSend() {
    const text = ta.value.trim();
    const att = S.att.filter(a => a.status === 'ready');
    if (S.att.some(a => a.status === 'reading')) { toast('Still reading the attached file — one moment.', 'warn'); return; }
    if (!text && !att.length) return;
    const docs = att.filter(a => a.kind === 'doc');
    const imgs = att.filter(a => a.kind === 'image');
    const question = text || (imgs.length && !docs.length
      ? 'Describe this image in detail.' : 'Please read the attached file(s) and summarise what they contain.');
    // The file text travels as its own message before the question, so the
    // router classifies what the user ASKED, not words inside their file
    // (a README that mentions "video" must not start a video job).
    const attText = docs.map(d =>
      `[Attached file: ${d.name}${d.truncated ? ` — only the first ${d.chars.toLocaleString()} characters fit` : ''}]\n`
      + '```\n' + d.text + '\n```').join('\n\n');
    const content = attText ? `${attText}\n\n${question}` : question;   // for the vision path
    ta.value = ''; ta.style.height = 'auto';
    S.att = S.att.filter(a => a.status !== 'error' && !att.includes(a));
    renderAtt();
    S.chat.push({ role: 'u', body: question, attText,
      files: att.map(a => ({ name: a.name, kind: a.kind, thumb: a.kind === 'image' ? a.dataUrl : null,
        label: attLabel(a) })) });
    const pending = { role: 'a', body: '', pending: true };
    S.chat.push(pending);
    renderChat();

    // a photo goes to the vision model; it answers inline in a few seconds
    if (imgs.length) {
      try {
        const r = await api('/v1/multimodal/vision', { method: 'POST', body: JSON.stringify({
          prompt: content.slice(0, 12000),
          images_b64: imgs.slice(0, 4).map(a => a.b64), max_tokens: 1500 }) });
        pending.body = r.text || '(empty answer)';
        pending.models = r.meta?.model ? [r.meta.model] : null;
      } catch (e) {
        pending.error = true;
        const why = e.body?.detail?.reason || e.message;
        pending.body = e.status === 503
          ? `I cannot look at photos yet: ${why}\n\nInstall a vision model from Model Hub (for example qwen2.5vl:7b or llava:7b), then attach the photo again.`
          : `Request failed: ${e.message}`;
      }
      pending.pending = false;
      renderChat();
      return;
    }

    try {
      // Submit, then poll: a Cloudflare tunnel drops any single request after
      // ~100 s, and a collective answer can take longer than that.
      const sub = await api('/v1/collective/chat/submit', {
        method: 'POST',
        body: JSON.stringify({
          // the agent plans from the last message alone, so it gets the
          // question and the files together
          messages: sel.value === 'agent' && attText
            ? [{ role: 'user', content: content.slice(-PROMPT_BUDGET) }] : chatHistory(),
          mode: sel.value, stream: false, include_trace: true,
          ...(modelSel.value ? { models: [modelSel.value] } : {}),
        }),
      });
      let r = null;
      for (let misses = 0; ;) {
        await new Promise(res => setTimeout(res, 2000));
        let p;
        try { p = await api(`/v1/collective/chat/result/${sub.task_id}`); misses = 0; }
        catch (err) {
          if (/unknown or expired/.test(err.message) || ++misses > 15) throw err;
          continue;  // a network blip on a long answer is not a failure
        }
        if (!p.done) continue;
        if (p.error) throw new Error(p.error);
        r = p.result; break;
      }
      pending.pending = false;
      pending.body = r.answer || '(empty answer)';
      pending.trace = r.trace;
      pending.job_id = r.job_id;
      pending.degraded = r.degraded;
      pending.models = r.models_used;
    } catch (e) {
      pending.pending = false;
      pending.body = `Request failed: ${e.message}`;
      pending.error = true;
    }
    renderChat();
  }
};

/* ── chat attachments ── */
const ATT_ACCEPT = '.txt,.md,.csv,.tsv,.json,.jsonl,.yaml,.yml,.toml,.ini,.xml,.html,.htm,.css,.scss,'
  + '.js,.jsx,.mjs,.ts,.tsx,.vue,.svelte,.py,.ipynb,.java,.kt,.go,.rs,.c,.h,.cpp,.hpp,.cs,.swift,.rb,'
  + '.php,.dart,.sql,.sh,.ps1,.bat,.log,.svg,.pdf,.docx,.zip,image/png,image/jpeg,image/webp,image/gif,'
  + 'text/*,application/json';
const CLIP_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
  + 'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21.4 11.05 12.2 20.24a6 6 0 0 1-8.49-8.49l9.2-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>';
const MAX_ATTACH_MB = 20;
const PROMPT_BUDGET = 56000;   // the server allows 60k characters per request

function fileExt(name) { const m = /\.([a-z0-9]+)$/i.exec(name || ''); return m ? m[1].toLowerCase() : 'file'; }
function readDataUrl(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result); r.onerror = () => rej(new Error('could not read the file'));
    r.readAsDataURL(file);
  });
}
function attLabel(a) {
  if (a.status === 'reading') return 'reading…';
  if (a.status === 'error') return a.error;
  if (a.kind === 'image') return `photo · ${bytes(a.size)}`;
  const n = a.fileCount ? `${a.fileCount} files · ` : '';
  return `${n}${a.chars.toLocaleString()} chars${a.truncated ? ' · cut to fit' : ''}`;
}

async function addFiles(files) {
  for (const f of files) {
    const a = { id: Math.random().toString(36).slice(2), name: f.name, size: f.size,
      kind: /^image\//.test(f.type) || /\.(png|jpe?g|webp|gif|bmp)$/i.test(f.name) ? 'image' : 'doc',
      status: 'reading' };
    S.att.push(a); renderAtt();
    try {
      if (f.size > MAX_ATTACH_MB * 1024 * 1024) throw new Error(`larger than ${MAX_ATTACH_MB} MB`);
      const dataUrl = await readDataUrl(f);
      if (a.kind === 'image') {
        if (f.size > 10 * 1024 * 1024) throw new Error('photo larger than 10 MB');
        a.dataUrl = dataUrl; a.b64 = String(dataUrl).split(',')[1] || '';
      } else {
        const r = await api('/v1/files/extract', { method: 'POST',
          body: JSON.stringify({ name: f.name, data_b64: dataUrl }) });
        if (!r.text) throw new Error(r.note || 'no text in this file');
        Object.assign(a, { text: r.text, chars: r.chars, truncated: r.truncated,
          fileCount: r.kind === 'zip' ? r.file_count : 0, note: r.note });
        if (r.note) toast(`${f.name}: ${r.note}`, 'warn');
      }
      a.status = 'ready';
    } catch (e) {
      a.status = 'error'; a.error = e.message;
    }
    renderAtt();
  }
}

function attChip(a, onRemove) {
  const icon = a.thumb || a.dataUrl
    ? el('img', { src: a.thumb || a.dataUrl, alt: '' })
    : el('span', { class: 'fi', text: fileExt(a.name).slice(0, 4) });
  const cls = a.status === 'error' ? 'bad' : (a.truncated ? 'warn' : '');
  return el('div', { class: `attchip ${cls}`, title: a.error ? `${a.name}: ${a.error}` : a.name }, [icon,
    el('div', { style: 'min-width:0;display:flex;flex-direction:column' }, [
      el('span', { class: 'nm', text: a.name }),
      el('span', { class: 'st', text: a.label || attLabel(a) })]),
    onRemove ? el('button', { class: 'x', text: '×', title: 'Remove', 'aria-label': `Remove ${a.name}`, onclick: onRemove }) : null]);
}

function renderAtt() {
  const row = $('#attrow');
  if (!row) return;
  row.replaceChildren(...S.att.map(a => attChip(a, () => {
    S.att = S.att.filter(x => x !== a); renderAtt();
  })));
}

// The messages sent to the model. Every turn re-sends earlier attachments so
// the model still "has" the file; when that no longer fits, the oldest file
// contents are replaced by a one-line note instead of failing the request.
function chatHistory() {
  const msgs = [];
  for (const m of S.chat) {
    if (m.pending || !m.body || m.error) continue;
    if (m.attText) msgs.push({ role: 'user', content: m.attText, att: m });
    msgs.push({ role: m.role === 'u' ? 'user' : 'assistant', content: m.body });
  }
  let total = msgs.reduce((n, m) => n + m.content.length, 0);
  const lastAtt = [...msgs].reverse().find(m => m.att);
  for (const m of msgs) {
    if (total <= PROMPT_BUDGET) break;
    if (m.att && m !== lastAtt) {
      const short = `[Earlier attachment(s): ${(m.att.files || []).map(f => f.name).join(', ')} — content omitted to fit]`;
      total -= m.content.length - short.length; m.content = short;
    }
  }
  while (total > PROMPT_BUDGET && msgs.length > 2) total -= msgs.shift().content.length;
  // never start the thread with an assistant turn
  while (msgs.length > 1 && msgs[0].role === 'assistant') msgs.shift();
  return msgs.map(({ role, content }) => ({ role, content }));
}

/* ── files in a chat answer ──────────────────────────────────────────────
   Every fenced code block of an answer can be downloaded as a file, and all of them together as
   one ZIP — built right here in the browser, so it works with any model and needs nothing on the
   server. The server only asks the model to name each file (app/deliverables.py). This block has
   no DOM or page state, so tests run it on its own (tests/test_chat_files.py). */
const WANTS_FILES = /\b(?:zip|zipped|archive|download|downloadable|files?|project|folder)\b|\.zip\b|فائل|زپ|ذپ/i;
const LANG_EXT = { python: 'py', py: 'py', javascript: 'js', js: 'js', node: 'js', typescript: 'ts', ts: 'ts',
  tsx: 'tsx', jsx: 'jsx', html: 'html', css: 'css', json: 'json', bash: 'sh', sh: 'sh', shell: 'sh', zsh: 'sh',
  powershell: 'ps1', ps1: 'ps1', bat: 'bat', cmd: 'bat', sql: 'sql', yaml: 'yml', yml: 'yml', toml: 'toml',
  xml: 'xml', markdown: 'md', md: 'md', csv: 'csv', java: 'java', kotlin: 'kt', go: 'go', rust: 'rs', c: 'c',
  cpp: 'cpp', 'c++': 'cpp', csharp: 'cs', cs: 'cs', php: 'php', ruby: 'rb', swift: 'swift', dart: 'dart',
  ini: 'ini', text: 'txt', txt: 'txt', plaintext: 'txt' };
// the last part needs an extension that has a letter in it ("app.config.json", ".env.example"; not "v1.2")
const NAME_RE = /^(?:[\w@+\-]+(?:\.[\w@+\-]+)*\/)*(?:[\w@+\-]*(?:\.[\w@+\-]+)*\.[A-Za-z][A-Za-z0-9]{0,9}|Dockerfile|Makefile|LICENSE)$/;
const MAX_CHAT_FILES = 60;

// A safe relative path ("src/app.py"), or '' when this is not a file name.
function cleanFileName(raw) {
  let n = String(raw || '').trim().replace(/^[`"'*#>\s-]+|[`"'*:,;\s]+$/g, '').replace(/\\/g, '/');
  n = n.replace(/^[A-Za-z]:\//, '').replace(/^\/+/, '');
  n = n.split('/').filter(p => p && p !== '.' && p !== '..').join('/');
  return n.length > 0 && n.length <= 120 && NAME_RE.test(n) ? n : '';
}
function nameFromInfo(info) {      // ```python title="app.py" · ```app.py · ```python:app.py
  for (const tok of String(info || '').split(/[\s:=,]+/)) { const n = cleanFileName(tok); if (n && /[./]/.test(n)) return n; }
  return '';
}
function nameFromLine(line) {      // File: app.py · **app.py** · ### app.py · Create `app.py`:
  const s = String(line || '').trim();
  if (!s || s.length > 160) return '';
  const quoted = [...s.matchAll(/`([^`]+)`|\*\*([^*]+)\*\*/g)].map(m => m[1] || m[2]);
  const bare = s.replace(/^(?:#+\s*|\d+[.)]\s*|[-*]\s+)/, '').replace(/^(?:file\s*name|filename|file|path)\s*[:=]?\s*/i, '');
  for (const c of [...quoted, bare]) { const n = cleanFileName(c); if (n) return n; }
  return '';
}
function nameFromFirstLine(line) { // # file: app.py · // file: app.js · <!-- file: index.html -->
  const m = /^\s*(?:#|\/\/|--|<!--|\/\*)\s*(?:file\s*name|filename|file|path)\s*[:=]\s*(.+?)\s*(?:-->|\*\/)?\s*$/i.exec(line || '');
  return m ? cleanFileName(m[1]) : '';
}

// The files of one answer: [{name, text, named}]. A block counts when it has a file name, or the
// user asked for files, or it is a real piece of code (8+ lines) — not a one-line example.
function extractFiles(text, asked) {
  const lines = String(text || '').split('\n');
  const out = [], used = new Set();
  let unnamed = 0;
  for (let i = 0; i < lines.length && out.length < MAX_CHAT_FILES;) {
    const open = /^\s*`{3,}([^`]*)$/.exec(lines[i]);
    if (!open) { i++; continue; }
    const info = open[1].trim(), body = [];
    let j = i + 1;
    while (j < lines.length && !/^\s*`{3,}\s*$/.test(lines[j])) body.push(lines[j++]);
    let before = '';
    for (let k = i - 1; k >= 0 && k >= i - 3; k--) { if (lines[k].trim()) { before = lines[k]; break; } }
    let name = nameFromInfo(info) || nameFromLine(before) || nameFromFirstLine(body[0]);
    const content = body.join('\n').replace(/\s+$/, '');
    i = j + 1;
    if (!content) continue;
    const named = !!name;
    if (!named && !asked && body.length < 8) continue;
    if (!named) {
      const ext = LANG_EXT[(info.split(/[\s:=,]+/)[0] || '').toLowerCase()] || 'txt';
      name = `file-${++unnamed}.${ext}`;
    }
    let final = name, n = 1;
    while (used.has(final.toLowerCase())) {
      const dot = name.lastIndexOf('.'), at = dot > name.lastIndexOf('/') ? dot : name.length;
      final = `${name.slice(0, at)}-${++n}${name.slice(at)}`;
    }
    used.add(final.toLowerCase());
    out.push({ name: final, text: content + '\n', named });
  }
  return out;
}

// A ZIP of text files, stored (not compressed): small, and no library is needed.
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(bytes) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}
function zipBytes(files, when) {
  const enc = new TextEncoder(), parts = [], central = [];
  const d = when || new Date();
  const dosTime = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
  const dosDate = (Math.max(0, d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
  const u16 = v => [v & 255, (v >>> 8) & 255];
  const u32 = v => [v & 255, (v >>> 8) & 255, (v >>> 16) & 255, (v >>> 24) & 255];
  let offset = 0;
  for (const f of files) {
    const name = enc.encode(f.name), data = enc.encode(f.text), crc = crc32(data);
    const head = new Uint8Array([0x50, 0x4b, 3, 4, ...u16(20), ...u16(0x0800), ...u16(0), ...u16(dosTime), ...u16(dosDate),
      ...u32(crc), ...u32(data.length), ...u32(data.length), ...u16(name.length), ...u16(0)]);
    parts.push(head, name, data);
    central.push({ name, crc, size: data.length, offset });
    offset += head.length + name.length + data.length;
  }
  const dirStart = offset;
  for (const c of central) {
    const h = new Uint8Array([0x50, 0x4b, 1, 2, ...u16(20), ...u16(20), ...u16(0x0800), ...u16(0), ...u16(dosTime), ...u16(dosDate),
      ...u32(c.crc), ...u32(c.size), ...u32(c.size), ...u16(c.name.length), ...u16(0), ...u16(0), ...u16(0), ...u16(0),
      ...u32(0), ...u32(c.offset)]);
    parts.push(h, c.name);
    offset += h.length + c.name.length;
  }
  parts.push(new Uint8Array([0x50, 0x4b, 5, 6, 0, 0, 0, 0, ...u16(central.length), ...u16(central.length),
    ...u32(offset - dirStart), ...u32(dirStart), 0, 0]));
  let total = 0; for (const p of parts) total += p.length;
  const all = new Uint8Array(total); let at = 0;
  for (const p of parts) { all.set(p, at); at += p.length; }
  return all;
}
/* ── end of files in a chat answer ── */

function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = el('a', { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// Under an answer: one button per file and "Download all as .zip" (null: no code in the answer).
function filesBar(body, asked) {
  const files = extractFiles(body, asked);
  if (!files.length) return null;
  const SHOW = 12;
  const now = new Date(), p2 = n => String(n).padStart(2, '0');       // the user's own clock, not UTC
  const stamp = `${now.getFullYear()}${p2(now.getMonth() + 1)}${p2(now.getDate())}-${p2(now.getHours())}${p2(now.getMinutes())}`;
  const chips = files.slice(0, SHOW).map(f => el('button', { class: 'btn sm', type: 'button',
    title: `${f.text.length.toLocaleString()} characters`, text: `⬇ ${f.name}`,
    onclick: () => saveBlob(new Blob([f.text], { type: 'text/plain;charset=utf-8' }), f.name.split('/').pop()) }));
  return el('div', { class: 'filesbar', style: 'margin-top:10px;padding-top:9px;border-top:1px solid var(--line)' }, [
    el('div', { class: 'faint dim', style: 'font-size:12px;margin-bottom:6px',
      text: `${files.length} file${files.length === 1 ? '' : 's'} in this answer` }),
    el('div', { class: 'row', style: 'flex-wrap:wrap;gap:6px' }, [
      el('button', { class: 'btn primary sm', type: 'button', text: `⬇ Download ${files.length === 1 ? 'as' : 'all as'} .zip`,
        onclick: () => saveBlob(new Blob([zipBytes(files)], { type: 'application/zip' }), `BOSS-AI-files-${stamp}.zip`) }),
      ...chips,
      files.length > SHOW ? el('span', { class: 'faint dim', text: `+${files.length - SHOW} more (all are in the ZIP)` }) : null,
    ])]);
}

function renderChat() {
  const box = $('#msgs');
  if (!box) return;
  box.replaceChildren();
  if (!S.chat.length) {
    box.append(empty('◆', 'Nothing yet',
      'Ask a question, or try <code>compare postgres and mysql for our workload</code> '
      + 'to see the collective path and its trace.'));
    return;
  }
  let lastAsk = '';
  for (const m of S.chat) {
    if (m.role === 'u') {
      lastAsk = m.body || '';
      box.append(el('div', { class: 'msg u' }, [
        m.files?.length ? el('div', { class: 'attrow' }, m.files.map(f => attChip(f))) : null,
        el('div', { class: 'body', text: m.body })]));
      continue;
    }
    const kids = [el('div', { class: 'who', text: m.models?.length ? m.models.join(' + ') : 'assistant' })];
    if (m.pending) {
      kids.push(el('div', {}, [el('div', { class: 'sk', style: 'width:72%;margin-bottom:7px' }),
        el('div', { class: 'sk', style: 'width:54%' })]));
    } else {
      kids.push(el('div', { class: 'body', text: m.body }));   // textContent
      if (!m.error) { const fb = filesBar(m.body, WANTS_FILES.test(lastAsk)); if (fb) kids.push(fb); }
      if (m.trace?.path === 'agent' && m.job_id && !m.error) kids.push(el('div', { style: 'margin-top:9px' },
        el('button', { class: 'btn primary sm', type: 'button', text: 'Open Build Studio (download the ZIP there)',
          onclick: () => go('build') })));
      if (m.degraded) kids.push(el('div', { style: 'margin-top:7px' }, tag('! degraded', 'warn')));
      if (m.trace) kids.push(traceView(m.trace));
      if (m.job_id && !m.error) kids.push(voteRow(m.job_id));
    }
    box.append(el('div', { class: 'msg a' }, kids));
  }
  box.scrollTop = box.scrollHeight;
}

function traceView(t) {
  const sp = t.specialists || [];
  const head = [
    `${t.path}`,
    t.classification ? `${t.classification.request_class}` : null,
    `${sp.length} model${sp.length === 1 ? '' : 's'}`,
    `synthesis: ${t.synthesis}`,
    ms(t.total_ms),
  ].filter(Boolean).join('  ·  ');

  const rows = sp.map(s => el('div', { class: 'srow' }, [
    statusTag(s.status),
    el('span', { class: 'm', text: s.model }),
    el('span', { class: 'faint dim', text: s.role }),
    el('span', { class: 't', text: `${ms(s.total_ms)}${s.ttft_ms ? ` · ttft ${ms(s.ttft_ms)}` : ''} · ${s.tokens_out}tok` }),
  ]));
  if (t.classification) {
    rows.push(el('div', { class: 'srow faint dim' },
      el('span', { text: `routed by ${t.classification.matched_rule || t.classification.stage} (confidence ${num(t.classification.confidence, 2)})` })));
  }
  if (t.synthesis_model) {
    rows.push(el('div', { class: 'srow faint dim' },
      el('span', { text: `synthesised by ${t.synthesis_model} in ${ms(t.synthesis_ms)}` })));
  }
  for (const w of (t.warnings || [])) {
    rows.push(el('div', { class: 'srow' }, [tag('!', 'warn'),
      el('span', { class: 'dim', text: w })]));
  }
  if (t.cached && t.cached !== 'no') {
    rows.push(el('div', { class: 'srow' }, [tag(`cached: ${t.cached}`, 'info')]));
  }
  return el('details', { class: 'trace' }, [
    el('summary', {}, [el('span', { text: '▸' }), el('span', { text: head })]),
    el('div', { class: 'inner' }, rows.length ? rows
      : el('div', { class: 'srow faint', text: 'no specialist detail' })),
  ]);
}

function voteRow(jobId) {
  const up = el('button', { text: '↑ good', onclick: () => vote(1, up) });
  const down = el('button', { text: '↓ bad', onclick: () => vote(-1, down) });
  async function vote(v, btn) {
    try {
      await api('/v1/feedback', { method: 'POST',
        body: JSON.stringify({ job_id: jobId, vote: v }) });
      btn.classList.add('done');
      btn.textContent = v > 0 ? '↑ recorded' : '↓ recorded';
      up.disabled = down.disabled = true;
      toast('Feedback recorded — this feeds the training set.', 'ok');
    } catch (e) { toast(`Could not record feedback: ${e.message}`, 'bad'); }
  }
  return el('div', { class: 'vote' }, [up, down]);
}

/* 2 ── GPU ──────────────────────────────────────────────────────────── */
// The metrics poll calls PANELS.gpu('silent') every 4 s: built off-screen, swapped in at once.
PANELS.gpu = async function (how) {
  const live = $('#main');
  const gen = S.gpuGen = (S.gpuGen || 0) + 1;
  if (how !== 'silent') return gpuBuild(live, live, true);
  const stage = el('div');
  await gpuBuild(live, stage, false);
  if (gen !== S.gpuGen || S.panel !== 'gpu' || !document.body.contains(live) || !stage.firstChild) return;
  swapInPlace(live, stage);
};

async function gpuBuild(live, main, first) {
  if (first) main.replaceChildren(el('h1', { text: 'GPU monitor' }),
    el('p', { class: 'sub', text:
      'Live, from NVML. Nothing here is estimated — if a value cannot be read it '
      + 'shows as a dash, not a zero.' }), skeleton(4));

  let g;
  try { g = await api('/v1/gpu/leases'); }
  catch (e) {
    if (!first) return;                 // a blip while refreshing: keep what is on screen, try again next time
    main.replaceChildren(el('h1', { text: 'GPU monitor' }),
      empty('▣', 'Could not read the GPU', e.message)); return; }

  main.replaceChildren(
    el('h1', { text: 'GPU monitor' }),
    el('p', { class: 'sub', text: g.available
      ? `${g.name || 'GPU'} · driver ${g.driver_version || DASH} · compute ${g.compute_capability || DASH}`
      : 'The GPU is not readable, so admission control falls back to the concurrency limit only.' }),
  );

  if (!g.available) {
    main.append(empty('▣', 'GPU not readable',
      (g.error ? `<b>${escapeHtml(g.error)}</b><br><br>` : '')
      + 'The engine still runs: it admits requests by the concurrency limit alone '
      + 'and does not invent VRAM figures.'), foot());
    return;
  }

  const used = g.vram_used_mb, total = g.vram_total_mb, reserve = g.reserve_mb;
  const pctUsed = total ? (used / total) * 100 : 0;
  const pctRes = total ? (reserve / total) * 100 : 0;

  const vramCard = el('div', { class: 'card' }, [
    el('div', { class: 'spread' }, [
      el('div', { class: 'k faint dim', text: 'VRAM' }),
      el('div', { class: 'mono dim', text: `${gb(used)} / ${gb(total)} GB` }),
    ]),
    el('div', { class: 'meter' }, [
      el('i', { class: 'used', style: `width:${pctUsed.toFixed(1)}%` }),
      el('i', { class: 'res', style: `width:${pctRes.toFixed(1)}%` }),
    ]),
    el('div', { class: 'legend' }, [
      el('span', { html: `<i style="background:var(--accent)"></i>in use ${num(pctUsed, 0)}%` }),
      el('span', { html: `<i style="background:var(--warn);opacity:.55"></i>reserve ${mb(reserve)} MB` }),
      el('span', { text: `free ${gb(g.vram_free_mb)} GB` }),
    ]),
    el('div', { class: 'h faint dim', style: 'margin-top:9px', text:
      `committed by leases: ${mb(g.admitted_vram_mb)} MB · concurrency limit ${g.concurrency_limit}`
      + (g.in_oom_cooldown ? ' · OOM COOLDOWN ACTIVE' : '') }),
  ]);

  const hist = S.hist;
  if (g.cards_capped) {
    main.append(el('div', { class: 'card', style: 'border-color:var(--warn,var(--bad))' }, [
      el('b', { text: `BOSS AI is using ${g.video_cards} of this machine's ${g.gpu_count} GPUs. ` }),
      'The totals below count only those. Cause: ',
      el('code', { text: `BOSS_VIDEO_CARDS=${g.video_cards}` }),
      ' in the .env file. To use every GPU, delete that line and run ',
      el('code', { text: 'bash restart.sh' }), '.',
    ]));
  }
  main.append(
    el('div', { class: 'grid g4' }, [
      stat('Utilization', num(g.utilization_pct), '%'),
      stat('Temperature', num(g.temperature_c), '°C'),
      stat('Power', num(g.power_w, 0), 'W', g.power_limit_w ? `limit ${num(g.power_limit_w, 0)} W` : null),
      stat('Queue', g.queue_depth ?? DASH, '', `${g.exclusive_waiting || 0} exclusive waiting`),
    ]),
    gpuCards(g),
    el('h2', { text: 'VRAM & utilization, last few minutes' }),
    el('div', { class: 'grid g2' }, [
      vramCard,
      el('div', { class: 'card' }, [
        el('div', { class: 'k faint dim', text: 'GPU utilization' }),
        sparkline(hist.map(h => h.gpu_util)),
        el('div', { class: 'k faint dim', style: 'margin-top:12px', text: 'VRAM used (MB)' }),
        sparkline(hist.map(h => h.vram_used_mb), { color: 'var(--info)', max: total }),
      ]),
    ]),
  );

  main.append(el('h2', { text: `Active leases (${(g.leases || []).length})` }));
  if (!(g.leases || []).length) {
    main.append(el('div', { class: 'card' }, el('div', { class: 'dim muted',
      text: 'Nothing holds the GPU right now.' })));
  } else {
    main.append(el('div', { class: 'card', style: 'padding:0;overflow:auto' },
      table(['Type', 'Model / owner', 'VRAM', 'Held', 'Expires in'],
        g.leases.map(l => [
          tag(l.on_cpu ? 'CPU' : l.lease_type + ((l.gpus || []).length ? ` · GPU ${l.gpus.join(',')}` : ''),
            l.on_cpu ? '' : l.lease_type === 'EXCLUSIVE' ? 'warn' : 'info'),
          el('span', { class: 'mono-cell', text: l.model || l.owner }),
          `${mb(l.vram_mb)} MB`, `${num(l.held_for_s, 1)}s`, `${num(l.expires_in_s, 0)}s`,
        ]))));
  }

  main.append(el('h2', { text: 'Processes using this GPU' }));
  if (g.processes_supported === false) {
    main.append(el('div', { class: 'card' }, el('div', { class: 'dim muted', text:
      'NVML cannot enumerate processes in this container, so another GPU user '
      + 'would be invisible here. That is reported as unknown, not as none.' })));
  } else if (!(g.processes || []).length) {
    main.append(el('div', { class: 'card' },
      el('div', { class: 'dim muted', text: 'No processes are holding VRAM.' })));
  } else {
    main.append(el('div', { class: 'card', style: 'padding:0;overflow:auto' },
      table(['PID', 'Process', 'VRAM', ''], g.processes.map(p => [
        el('span', { class: 'mono-cell', text: String(p.pid) }),
        p.name || DASH,
        p.used_known ? `${mb(p.used_mb)} MB` : DASH,
        (p.name || '').toLowerCase().includes('ollama') ? tag('ours', 'info')
          : p.is_own ? tag('this app', 'info') : tag('! other — has priority', 'warn'),
      ]))));
    if (g.foreign_vram_mb) {
      main.append(el('div', { class: 'card', style: 'margin-top:10px;border-color:rgba(210,153,34,.3)' },
        el('div', { class: 'dim', text:
          `${mb(g.foreign_vram_mb)} MB is held by a process that is not Ollama — probably `
          + 'your own video system. The arbiter will not take an exclusive lease while '
          + 'that is true: it waits rather than competing.' })));
    }
  }
  main.append(foot());
}

function table(headers, rows) {
  return el('table', {}, [
    el('thead', {}, el('tr', {}, headers.map(h => el('th', { text: h })))),
    el('tbody', {}, rows.map(r => el('tr', {}, r.map(c =>
      el('td', {}, typeof c === 'string' || typeof c === 'number'
        ? document.createTextNode(String(c)) : c))))),
  ]);
}
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

/* 3 ── RUNNING NOW + JOBS ───────────────────────────────────────────── */
/* Everything BOSS AI is doing in the background, in one place. Work (jobs,
   installs, downloads, a film being made, a chat model parked in VRAM) has a
   button to stop it. The core services the app needs have NO button here, so
   a wrong click can never take BOSS AI down. */
PANELS.jobs = async function () {
  const main = $('#main');
  const sub = el('p', { class: 'sub', text:
    'Everything BOSS AI is doing in the background. Work can be stopped here; '
    + 'the core services the app needs are protected and have no stop button.' });
  const box = el('div', {}, skeleton(3));
  const hist = el('div');
  main.replaceChildren(el('h1', { text: 'Running now' }), sub, box, hist);
  await runningNow(box);
  let reading = false;
  const t = setInterval(async () => {
    if (S.panel !== 'jobs' || !box.isConnected) { clearInterval(t); return; }
    if (reading || document.hidden) return;   // never stack slow reads
    reading = true;
    try { await runningNow(box); } finally { reading = false; }
  }, 4000);

  let d;
  try { d = await api('/v1/jobs'); }
  catch (e) { hist.replaceChildren(empty('≡', 'Could not load past jobs', e.message)); return; }
  const past = (d.jobs || []).filter(j => !['queued', 'running'].includes(j.status));
  hist.replaceChildren(el('h2', { text: `Finished jobs (${past.length})` }));
  if (!past.length) hist.append(el('div', { class: 'card' },
    el('div', { class: 'dim muted', text: 'Nothing has finished yet.' })));
  for (const j of past.slice(0, 25)) hist.append(jobCard(j, false));
  hist.append(foot());
};

function stopButton(stop, after) {
  return el('button', { class: 'btn sm danger', type: 'button', text: stop.label, onclick: async ev => {
    if (!confirm(stop.confirm)) return;
    ev.target.disabled = true;
    try {
      await api(stop.url, { method: 'POST', body: stop.body ? JSON.stringify(stop.body) : undefined });
      toast(`${stop.label}: done`, 'ok');
    } catch (e) { toast(e.message, 'bad'); ev.target.disabled = false; }
    after();
  } });
}

async function runningNow(box) {
  let d;
  try { d = await api('/v1/background'); }
  catch (e) {
    box.replaceChildren(el('div', { class: 'card' },
      el('div', { class: 'dim', text: `Could not read what is running: ${e.message}` })));
    return;
  }
  const again = () => runningNow(box);
  const g = d.gpu || {};
  const leases = d.leases || [];
  const parts = [el('div', { class: 'card', style: 'margin-bottom:12px' }, [
    el('div', { class: 'spread' }, [
      el('div', { class: 'row' }, [el('span', { class: `led ${g.available ? 'ok' : ''}` }),
        el('b', { text: g.name || 'GPU' })]),
      el('span', { class: 'mono dim', text: g.available
        ? `${gb(g.vram_used_mb)} / ${gb(g.vram_total_mb)} GB · ${num(g.utilization_pct, 0)}% busy`
        : 'not readable here' }),
    ]),
    el('div', { class: 'h faint dim', style: 'margin-top:6px;overflow-wrap:anywhere', text: leases.length
      ? 'Using the GPU now: ' + leases.map(l =>
        `${l.model} (${l.on_cpu ? 'on the CPU — every GPU is busy'
          : l.type === 'EXCLUSIVE' ? ((l.gpus || []).length ? `GPU ${l.gpus.join(', ')}` : 'whole card')
          : 'shared'})`).join(', ')
      : 'Nothing is using the GPU right now.' }),
    // more than one GPU: one line per card
    ...((g.cards || []).length > 1 ? g.cards.map(c => el('div', { class: 'row', style: 'margin-top:6px;gap:8px' }, [
      tag(c.state === 'free' ? 'free' : 'video', c.state === 'free' ? 'ok' : 'warn'),
      el('span', { class: 'dim', style: 'overflow-wrap:anywhere', text: `GPU ${c.index}: `
        + (c.state === 'video' ? (c.job || c.owner || 'a video')
          : c.state === 'free' ? 'free — chat runs here' : 'getting ready for a video')
        + (c.available ? ` · ${gb(c.vram_used_mb)} / ${gb(c.vram_total_mb)} GB` : '') }),
    ])) : []),
    g.chat_on_cpu ? el('div', { class: 'h', style: 'margin-top:8px;color:var(--warn)', text:
      'Every GPU is making a video, so chat answers on the CPU for now (slower).' }) : null,
  ])];

  const work = d.working || [];
  parts.push(el('h2', { text: `Working now (${work.length})` }));
  if (!work.length) {
    parts.push(el('div', { class: 'card' }, el('div', { class: 'dim muted',
      text: 'Nothing is running in the background.' })));
  }
  for (const w of work) {
    const pct = w.progress == null ? null : Math.round(w.progress * 100);
    parts.push(el('div', { class: 'card', style: 'margin-bottom:10px' }, [
      el('div', { class: 'spread' }, [
        el('div', { class: 'row' }, [statusTag(w.status === 'downloading' ? 'running' : w.status),
          el('b', { text: w.title })]),
        w.stop ? stopButton(w.stop, again)
          : el('span', { class: 'faint dim', text: w.why_no_stop || '' }),
      ]),
      pct === null ? null
        : el('div', { class: 'meter', style: 'margin-top:9px' }, el('i', { class: 'used', style: `width:${pct}%` })),
      el('div', { class: 'h faint dim', style: 'margin-top:6px;overflow-wrap:anywhere',
        text: [pct === null ? null : `${pct}%`, w.detail, w.elapsed_s ? dur(w.elapsed_s) : null]
          .filter(Boolean).join(' · ') }),
    ]));
  }

  const models = d.models_in_vram || [];
  parts.push(el('h2', { text: `Chat models in GPU memory (${models.length})` }));
  if (!models.length) {
    parts.push(el('div', { class: 'card' }, el('div', { class: 'dim muted',
      text: 'No chat model is loaded — the GPU memory is free for video.' })));
  }
  for (const m of models) {
    parts.push(el('div', { class: 'card', style: 'margin-bottom:10px' }, [
      el('div', { class: 'spread' }, [
        el('div', { class: 'row' }, [m.in_use ? tag('answering now', 'info') : tag('parked', ''),
          el('b', { class: 'mono', style: 'overflow-wrap:anywhere', text: m.name })]),
        m.stop ? stopButton(m.stop, again)
          : el('span', { class: 'faint dim', text: 'wait until it is done' }),
      ]),
      el('div', { class: 'h faint dim', style: 'margin-top:6px', text:
        [m.vram_mb ? `${gb(m.vram_mb)} GB of GPU memory` : null,
          m.in_use ? 'answering a message right now' : 'kept ready for the next message']
          .filter(Boolean).join(' · ') }),
    ]));
  }

  parts.push(el('h2', { text: 'Core services — protected' }));
  parts.push(el('div', { class: 'card', style: 'padding:0;overflow:auto' }, table(['Service', 'What it does', 'State'],
    (d.core || []).map(c => [
      el('div', { class: 'row' }, [el('span', { class: `led ${c.state === 'on' ? 'ok' : c.state === 'off' ? 'bad' : ''}` }),
        el('span', { text: c.name })]),
      el('span', { class: 'dim', text: c.about }),
      tag(c.state === 'on' ? '🔒 on' : c.state, c.state === 'on' ? 'ok' : c.state === 'off' ? 'warn' : ''),
    ]))));
  parts.push(el('div', { class: 'h faint dim', style: 'margin-top:6px', text:
    'BOSS AI needs these, so there is no stop button for them here. '
    + 'The video engine can still be turned off on purpose in Video Studio.' }));

  const others = d.other_gpu_programs || [];
  if (others.length) {
    parts.push(el('h2', { text: `Other programs on the GPU (${others.length})` }));
    parts.push(el('div', { class: 'card', style: 'padding:0;overflow:auto' }, table(['PID', 'Program', 'GPU memory'],
      others.map(p => [el('span', { class: 'mono-cell', text: String(p.pid) }), p.name || DASH,
        (p.vram_mb ? `${gb(p.vram_mb)} GB` : DASH) + (p.gpu != null ? ` · GPU ${p.gpu}` : '')]))));
    parts.push(el('div', { class: 'h faint dim', style: 'margin-top:6px', text:
      'Not part of BOSS AI — shown only, never stopped from here. A video waits until they free the card.' }));
  }
  box.replaceChildren(...parts);
}

function jobCard(j, liveish) {
  const pct = Math.round((j.progress || 0) * 100);
  const kids = [
    el('div', { class: 'spread' }, [
      el('div', { class: 'row' }, [
        statusTag(j.status),
        el('span', { class: 'mono-cell', text: j.kind }),
        el('span', { class: 'faint dim mono-cell', text: j.job_id }),
      ]),
      el('div', { class: 'row' }, [
        el('span', { class: 'faint dim', text: `${dur(j.elapsed_s)}${j.eta_s ? ` · eta ${dur(j.eta_s)}` : ''}` }),
        liveish ? el('button', { class: 'btn sm danger', text: 'Cancel',
          onclick: async ev => {
            ev.target.disabled = true;
            try { await api(`/v1/jobs/${j.job_id}/cancel`, { method: 'POST' });
              toast('Cancelled.', 'ok'); PANELS.jobs(); }
            catch (e) { toast(`Could not cancel: ${e.message}`, 'bad'); ev.target.disabled = false; }
          } }) : null,
      ]),
    ]),
  ];
  if (liveish) {
    kids.push(el('div', { class: 'meter' }, el('i', { class: 'used', style: `width:${pct}%` })));
    kids.push(el('div', { class: 'h faint dim', style: 'margin-top:6px',
      text: `${pct}% · ${j.current_step || 'starting'}` }));
  }
  if (j.error) kids.push(el('div', { class: 'dim', style: 'margin-top:8px;color:var(--bad)',
    text: j.error }));
  if ((j.artifacts || []).length) {
    kids.push(el('div', { class: 'row', style: 'margin-top:9px' },
      j.artifacts.map(a => tag(`${(a.path || '').split('/').pop()} · ${bytes(a.size_bytes)}`, 'info'))));
  }
  if (j.result && j.kind === 'agent' && j.result.plan) {
    kids.push(el('details', { class: 'trace', style: 'margin-top:9px' }, [
      el('summary', {}, el('span', { text: `plan — ${j.result.summary || ''}` })),
      el('div', { class: 'inner', style: 'padding:10px' }, planView(j.result.plan)),
    ]));
  }
  return el('div', { class: 'card', style: 'margin-bottom:10px' }, kids);
}

/* 4 ── AGENT ────────────────────────────────────────────────────────── */
PANELS.agent = async function () {
  const main = $('#main');
  main.replaceChildren(el('h1', { text: 'Agent' }),
    el('p', { class: 'sub', text:
      'Plans a request into tool steps and runs them in an isolated container. '
      + 'A tool whose runtime is missing is not offered to the planner.' }),
    skeleton(4));

  let a, jobs;
  try { [a, jobs] = await Promise.all([api('/v1/agent/status'), api('/v1/jobs')]); }
  catch (e) { main.replaceChildren(el('h1', { text: 'Agent' }), empty('⚙', 'Could not load', e.message)); return; }

  main.replaceChildren(el('h1', { text: 'Agent' }),
    el('p', { class: 'sub', text:
      'Plans a request into tool steps and runs them in an isolated container. '
      + 'A tool whose runtime is missing is not offered to the planner.' }));

  const sb = a.sandbox || {};
  main.append(el('div', { class: 'grid g2' }, [
    el('div', { class: 'card' }, [
      el('div', { class: 'spread' }, [
        el('div', { class: 'k faint dim', text: 'Sandbox' }),
        sb.available ? tag('✓ available', 'ok') : tag('✕ disabled', 'bad'),
      ]),
      el('div', { class: 'dim', style: 'margin-top:9px',
        text: sb.available
          ? `Docker ${sb.docker_version || DASH} · image ${sb.image || DASH} · `
            + `${sb.cpus || DASH} cpu · ${mb(sb.memory_mb)} MB · no network · no GPU · non-root`
          : (sb.reason || 'not probed') }),
      !sb.available ? el('div', { class: 'h faint dim', style: 'margin-top:9px', text:
        'Code execution stays off. Model-written code is never run directly on the host — '
        + 'that is deliberate, not a degraded mode.' }) : null,
      el('div', { class: 'row', style: 'margin-top:12px' }, [
        el('button', { class: 'btn sm', text: 'Re-probe', onclick: async ev => {
          ev.target.disabled = true;
          try { await api('/v1/agent/probe', { method: 'POST' }); toast('Re-probed.', 'ok'); PANELS.agent(); }
          catch (e) { toast(e.message, 'bad'); ev.target.disabled = false; }
        } }),
        el('button', { class: 'btn sm', text: 'Re-probe + pull image', onclick: async ev => {
          ev.target.disabled = true; toast('Pulling the sandbox image — this can take a minute.');
          try { await api('/v1/agent/probe?pull=true', { method: 'POST' }); toast('Done.', 'ok'); PANELS.agent(); }
          catch (e) { toast(e.message, 'bad'); ev.target.disabled = false; }
        } }),
      ]),
    ]),
    el('div', { class: 'card' }, [
      el('div', { class: 'k faint dim', text: 'Budgets' }),
      el('div', { class: 'dim mono', style: 'margin-top:9px;line-height:1.9' }, [
        el('div', { text: `max steps          ${a.budget?.max_steps ?? DASH}` }),
        el('div', { text: `max wall clock     ${dur(a.budget?.max_wall_clock_s)}` }),
        el('div', { text: `max GPU-exclusive  ${a.budget?.max_exclusive_gpu_steps ?? DASH}` }),
      ]),
      el('div', { class: 'h faint dim', style: 'margin-top:9px', text:
        'An over-budget run stops and returns partial results, labelled as partial.' }),
    ]),
  ]));

  const tools = Object.entries(a.tools || {});
  main.append(el('h2', { text: `Tools (${tools.filter(([, t]) => t.available).length} of ${tools.length} usable)` }));
  main.append(el('div', { class: 'card', style: 'padding:0;overflow:auto' },
    table(['Tool', 'Risk', 'Status', 'Reason'], tools.map(([n, t]) => [
      el('span', { class: 'mono-cell', text: n }),
      tag(t.risk, t.risk === 'high' ? 'warn' : ''),
      t.available ? tag('✓ usable', 'ok') : tag('✕ off', 'bad'),
      el('span', { class: 'dim faint', text: t.reason || '' }),
    ]))));

  main.append(el('h2', { text: 'Run something' }));
  const inp = el('textarea', { rows: '2', id: 'agentprompt',
    placeholder: 'build a FastAPI todo API with tests and package it' });
  main.append(el('div', { class: 'card' }, [
    inp,
    el('div', { class: 'row', style: 'margin-top:10px' }, [
      el('button', { class: 'btn primary', text: 'Plan and run',
        disabled: !a.available, onclick: async ev => {
          const p = inp.value.trim(); if (!p) return;
          ev.target.disabled = true;
          try {
            const r = await api('/v1/agent/run', { method: 'POST', body: JSON.stringify({ prompt: p }) });
            toast(`Queued as ${r.job_id}.`, 'ok'); go('jobs');
          } catch (e) { toast(e.message, 'bad'); ev.target.disabled = false; }
        } }),
      !a.available ? el('span', { class: 'dim faint', text: a.reason || 'not available' }) : null,
      a.available && !a.code_execution ? el('span', { class: 'dim', style: 'color:var(--warn)',
        text: 'files will be written but not run — output will be marked untested' }) : null,
    ]),
  ]));

  const runs = (jobs.jobs || []).filter(j => j.kind === 'agent');
  main.append(el('h2', { text: `Recent runs (${runs.length})` }));
  if (!runs.length) {
    main.append(el('div', { class: 'card' }, el('div', { class: 'dim muted',
      text: 'No agent runs yet.' })));
  } else {
    for (const j of runs.slice(0, 10)) {
      const kids = [el('div', { class: 'spread' }, [
        el('div', { class: 'row' }, [statusTag(j.status),
          el('span', { class: 'faint dim mono-cell', text: j.job_id })]),
        el('span', { class: 'faint dim', text: dur(j.elapsed_s) }),
      ])];
      if (j.result?.summary) kids.push(el('div', { class: 'dim', style: 'margin-top:7px', text: j.result.summary }));
      for (const u of (j.result?.untested || [])) {
        kids.push(el('div', { class: 'row', style: 'margin-top:7px' },
          [tag('! untested', 'warn'), el('span', { class: 'dim', text: u })]));
      }
      if (j.result?.plan) kids.push(el('div', { style: 'margin-top:11px' }, planView(j.result.plan)));
      if (j.result?.zip) kids.push(el('div', { class: 'h faint dim', style: 'margin-top:9px',
        text: `packaged: ${j.result.zip}` }));
      main.append(el('div', { class: 'card', style: 'margin-bottom:10px' }, kids));
    }
  }
  main.append(foot());
};


/* V6 — Build Studio: project creation and downloadable build history. */
PANELS.build = async function () {
  const main = $('#main');
  main.replaceChildren(el('h1', { text: 'Build Studio' }),
    el('p', { class: 'sub', text: 'Describe a script, website, API or application. BOSS AI plans the work, writes project files in an isolated workspace, runs available checks and packages the result.' }), skeleton(3));
  let status, data;
  try { [status, data] = await Promise.all([api('/v1/agent/status'), api('/v1/projects')]); }
  catch (e) { main.replaceChildren(el('h1', { text: 'Build Studio' }), empty('⌘', 'Could not load Build Studio', e.message)); return; }
  const sb = status.sandbox || {};
  main.replaceChildren(el('h1', { text: 'Build Studio' }),
    el('p', { class: 'sub', text: 'Create software projects from plain-language instructions. Every build stays in its own workspace.' }));
  main.append(el('div', { class: 'grid g2' }, [
    el('div', { class: 'card' }, [
      el('div', { class: 'spread' }, [el('b', { text: 'Build environment' }), sb.available ? tag('Sandbox ready', 'ok') : tag('Files only / execution off', 'warn')]),
      el('p', { class: 'dim', style: 'margin-top:8px', text: sb.available ? `Docker ${sb.docker_version || DASH} · ${sb.cpus || DASH} CPU · ${mb(sb.memory_mb)} MB · isolated, no GPU` : (sb.reason || 'Sandbox has not been probed.') }),
      el('p', { class: 'faint dim h', text: 'When Docker is unavailable, the agent will not execute generated code on the host. Builds may be written but must be treated as untested.' }),
      el('button', { class: 'btn sm', text: 'Check sandbox', onclick: async ev => { ev.target.disabled = true; try { await api('/v1/agent/probe', {method:'POST'}); toast('Sandbox checked.', 'ok'); PANELS.build(); } catch(e) { toast(e.message, 'bad'); ev.target.disabled = false; } } })
    ]),
    el('div', { class: 'card' }, [
      el('b', { text: 'V2 capabilities' }),
      el('div', { class: 'dim', style: 'margin-top:9px;line-height:1.9' }, [
        el('div', { text: '✓ Chat and model orchestration' }), el('div', { text: '✓ Agent planning and file generation' }),
        el('div', { text: '✓ Isolated execution when Docker is available' }), el('div', { text: '✓ ZIP project delivery' }),
        el('div', { text: '○ Live preview / deployment require a configured runtime and are not included as verified features yet' })
      ])
    ])
  ]));

  const prompt = el('textarea', { rows: '5', placeholder: 'Example: Build a responsive task manager website with login, projects, task CRUD, SQLite database, API tests and setup instructions.' });
  const type = el('select', { class: 'input', style: 'min-width:190px', 'aria-label': 'Project type' }, [
    el('option', { value: 'general', text: 'General project' }), el('option', { value: 'script', text: 'Script / CLI' }),
    el('option', { value: 'website', text: 'Website' }), el('option', { value: 'web_app', text: 'Web application' }),
    el('option', { value: 'api', text: 'Backend / API' }), el('option', { value: 'android', text: 'Android app' }),
    el('option', { value: 'desktop', text: 'Desktop application' }), el('option', { value: 'automation', text: 'Automation' })
  ]);
  main.append(el('h2', { text: 'Create a project' }), el('div', { class: 'card' }, [
    el('div', { class: 'row', style: 'margin-bottom:10px' }, [el('label', { class: 'dim', text: 'Project type' }), type]),
    prompt,
    el('div', { class: 'row', style: 'margin-top:10px' }, [
      el('button', { class: 'btn primary', text: 'Plan and build project', disabled: !status.available, onclick: async ev => {
        const p = prompt.value.trim(); if (!p) { toast('Describe what you want to build.', 'bad'); return; }
        ev.target.disabled = true;
        try { const r = await api('/v1/agent/run', { method:'POST', body: JSON.stringify({prompt:p, project_type:type.value, force:true}) }); toast(`Build queued: ${r.job_id}`, 'ok'); go('jobs'); }
        catch(e) { toast(e.message, 'bad'); ev.target.disabled = false; }
      }}),
      el('span', { class: 'faint dim', text: status.available ? 'Builds run as background jobs.' : 'Enable the agent sandbox before starting a build.' })
    ])
  ]));

  const projects = data.projects || [];
  main.append(el('h2', { text: `Project history (${projects.length})` }));
  if (!projects.length) main.append(el('div', { class: 'card' }, el('div', { class: 'dim muted', text: 'No projects yet. Start your first build above.' })));
  for (const project of projects) {
    const card = el('div', { class: 'card', style: 'margin-bottom:10px' }, [
      el('div', { class: 'spread' }, [el('div', { class: 'row' }, [statusTag(project.status), el('span', { class: 'mono-cell', text: project.job_id })]), project.zip_available ? tag(`ZIP · ${bytes(project.zip_size_bytes)}`, 'ok') : tag('No package yet', 'warn')]),
      el('div', { class: 'dim', style: 'margin-top:8px', text: project.summary || `${(project.files || []).length} project file(s)` }),
      el('div', { class: 'h faint dim', style: 'margin-top:6px', text: (project.files || []).slice(0,8).map(f => f.path).join(' · ') || 'Workspace files appear here when generated.' })
    ]);
    if (project.zip_available) card.append(el('button', { class: 'btn sm', style: 'margin-top:10px', text: 'Download project ZIP', onclick: async ev => {
      ev.target.disabled = true;
      try { const r = await fetch(project.download_url, {credentials:'same-origin', headers: S.key ? {'X-API-Key':S.key, 'X-Requested-With':'boss-dashboard'} : {'X-Requested-With':'boss-dashboard'}}); if (!r.ok) throw new Error(`Download failed (${r.status})`); const blob = await r.blob(); const url = URL.createObjectURL(blob); const a = document.createElement('a'); a.href=url; a.download=`BOSS-AI-Project-${project.job_id}.zip`; a.click(); URL.revokeObjectURL(url); }
      catch(e) { toast(e.message, 'bad'); } finally { ev.target.disabled = false; }
    }}));
    main.append(card);
  }
  main.append(foot());
};

function planView(plan) {
  const head = el('div', { class: 'dim', style: 'margin-bottom:9px' }, [
    el('b', { text: plan.goal || 'plan' }),
    plan.deliverable ? el('span', { class: 'faint', text: ` → ${plan.deliverable}` }) : null,
  ]);
  const notes = (plan.notes || []).map(n =>
    el('div', { class: 'row', style: 'margin-bottom:7px' }, [tag('note', 'info'),
      el('span', { class: 'dim', text: n })]));
  const steps = (plan.steps || []).map(s => el('div', { class: `pstep ${s.status}` }, [
    el('div', { class: 'id', text: s.id }),
    el('div', { class: 'mid' }, [
      el('div', { class: 'row' }, [
        el('span', { class: 'tool', text: s.tool }),
        statusTag(s.status),
        s.attempts > 1 ? tag(`${s.attempts} attempts`, 'warn') : null,
        s.duration_ms ? el('span', { class: 'faint dim', text: ms(s.duration_ms) }) : null,
      ]),
      s.why ? el('div', { class: 'why', text: s.why }) : null,
      (s.depends_on || []).length ? el('div', { class: 'dep', text: `after ${s.depends_on.join(', ')}` }) : null,
      s.result && (s.result.error || s.result.stdout || s.result.summary)
        ? el('details', {}, [
            el('summary', { text: s.result.summary || 'output' }),
            el('pre', { text: (s.result.error || '') + (s.result.stdout
              ? `\n--- stdout ---\n${s.result.stdout}` : '') || '(no output)' }),
          ]) : null,
    ]),
  ]));
  return el('div', {}, [head, ...notes, el('div', { class: 'plan' }, steps)]);
}

/* 5 ── MODELS ───────────────────────────────────────────────────────── */
PANELS.models = async function () {
  const main = $('#main');
  main.replaceChildren(el('h1', { text: 'AI Model Hub' }), skeleton(4));
  let local = [], legacy = { data: [] }, roles = {}, catalog = [];
  try {
    [local, legacy, roles, catalog] = await Promise.all([
      api('/v1/model-hub/local').then(x => x.models || []),
      api('/v1/models'), api('/v1/models/roles'), api('/v1/model-hub/catalog').then(x => x.models || [])
    ]);
  } catch (e) { main.replaceChildren(el('h1', {text:'AI Model Hub'}), empty('◈','Could not load model inventory',e.message)); return; }

  const librarySearch = el('input',{type:'search',placeholder:'Filter by name, provider or description',style:'flex:1 1 220px;width:auto'});
  let libCat = 'all';
  const CATS = ['all','chat','uncensored','vision','image','video','audio','embedding'];
  const categoryTabs = el('div',{class:'seg',role:'tablist','aria-label':'Category'});
  const renderTabs=()=>categoryTabs.replaceChildren(...CATS.map(c=>el('button',{role:'tab','aria-selected':String(c===libCat),class:c===libCat?'on':'',
    text:(c==='all'?'All':c[0].toUpperCase()+c.slice(1))+` ${catalog.filter(m=>c==='all'||m.category===c).length}`,
    onclick:()=>{libCat=c;renderTabs();renderCatalog();}})));
  const libraryCards = el('div',{class:'mgrid'});
  // "Fits your GPU": compare the VRAM the catalog asks for with the card the
  // server actually has. No GPU reading → no badge, never a guess.
  const gpuInfo = S.health?.checks?.gpu || {};
  const gpuTotalGb = (gpuInfo.vram_total_mb || 0) / 1024;
  // a video or picture is made on ONE card and never split over several: it has
  // to fit the biggest single card, not the sum of all of them
  const gpuCardGb = (gpuInfo.max_card_vram_mb || gpuInfo.vram_total_mb || 0) / 1024;
  const onOneCard = m => m.category === 'video' || m.category === 'image';
  const needGb = m => { const x = /(\d+(?:\.\d+)?)\s*GB\s*VRAM/i.exec(m.requirements || ''); return x ? Number(x[1]) : null; };
  const pullJob = new Map();   // model_id -> live job, filled by renderJobs
  const renderCatalog=()=>{libraryCards.replaceChildren();const q=librarySearch.value.toLowerCase();const visible=catalog.filter(m=>(libCat==='all'||m.category===libCat)&&(!q||`${m.name} ${m.provider} ${m.description}`.toLowerCase().includes(q)));
    for(const m of visible){
      const done=m.download_status==='downloaded';
      const job=pullJob.get(m.model_id);
      const live=job&&['queued','downloading'].includes(job.status);
      const need=needGb(m);
      const haveGb=onOneCard(m)?gpuCardGb:gpuTotalGb;
      const fit=haveGb&&need!=null?(need<=haveGb+1?tag(`Fits ${Math.round(haveGb)} GB ${onOneCard(m)&&gpuCardGb<gpuTotalGb?'card':'GPU'}`,'ok'):tag(onOneCard(m)&&gpuCardGb<gpuTotalGb?`Too big for one ${Math.round(gpuCardGb)} GB card`:'Needs more VRAM','bad')):null;
      const status=done?tag('Installed','ok'):m.runtime_status==='ready'?tag('Runtime ready','info'):tag('Needs runtime','warn');
      const pct=live&&job.progress!=null?Math.max(0,Math.min(100,Number(job.progress))):null;
      // video models: the engine itself, or an add-on (LTX-2.5, S2V, Animate) that needs the engine first
      const vPath=m.addon&&m.engine_ready?`/v1/video/addons/${m.addon}/setup`:'/v1/video/setup';
      const vLabel=!m.addon?'Setup video on GPU server':m.engine_ready?'Install on GPU server':'Set up the video engine first';
      libraryCards.append(el('article',{class:'card mcard'},[
        el('div',{class:'mhead'},[
          el('span',{class:'mono-badge',text:(m.name||'?').trim()[0].toUpperCase()}),
          el('div',{class:'mtitle'},[el('strong',{text:m.name}),el('span',{class:'faint dim',text:`${m.provider} · ${m.category}`})]),
          fit||status]),
        el('p',{class:'mdesc',text:m.description}),
        el('div',{class:'chips'},[el('span',{class:'chip mono',text:m.size}),el('span',{class:'chip',text:m.requirements}),el('span',{class:'chip',text:m.method==='ollama'?'Ollama':m.method==='video_setup'?'Video engine':'Hugging Face'}),fit?status:null]),
        live?el('div',{class:'mprog'},[el('div',{class:'meter'},[el('i',{class:'used',style:`width:${pct??3}%`})]),
          el('span',{class:'faint dim mono',text:`${pct==null?'starting…':pct.toFixed(0)+'%'}${job.total_human?` · ${job.downloaded_human||bytes(job.downloaded_bytes||0)} of ${job.total_human}`:''}${job.download_speed_bytes_sec?` · ${bytes(job.download_speed_bytes_sec)}/s`:''}`})]):null,
        el('div',{class:'mactions'},[
          m.method==='video_setup'
            ? (done?el('button',{class:'btn primary',text:'Open Video Studio',onclick:()=>go('media')})
                :el('button',{class:'btn primary',text:vLabel,onclick:async ev=>{ev.target.disabled=true;ev.target.textContent='Starting…';try{await api(vPath,{method:'POST'});toast('Setup started — follow it in Video Studio','ok');}catch(e){if(!/already running/i.test(e.message)){toast(e.message,'bad');ev.target.disabled=false;ev.target.textContent=vLabel;return;}}go('media');}}))
          :done?el('span',{class:'btn ready',text:'✓ Installed on server'})
          :live?el('button',{class:'btn danger',text:'Cancel',onclick:async()=>{try{await api(`/v1/model-hub/jobs/${job.job_id}/cancel`,{method:'POST'});toast('Download stopped','info');}catch(e){toast(e.message,'bad');}}})
          :el('button',{class:'btn primary',text:m.method==='ollama'?'Pull to GPU server':'Download to GPU server',onclick:async ev=>{const label=ev.target.textContent;ev.target.disabled=true;ev.target.textContent='Starting…';try{const j=await api('/v1/model-hub/install',{method:'POST',body:JSON.stringify({repo_id:m.model_id,method:m.method})});toast(`Download ${j.status}: ${m.name}`,'ok');PANELS.models();}catch(e){toast(e.message,'bad');ev.target.disabled=false;ev.target.textContent=label;}}}),
          el('button',{class:'btn',text:'Details',onclick:()=>alert(`${m.name}\nProvider: ${m.provider}\nModel ID: ${m.model_id}\nMethod: ${m.method}\nDownload size: ${m.size}\nHardware: ${m.requirements}\nRuntime: ${m.runtime_status}\n${m.compatibility}`)})])
      ]));}
    if(!visible.length)libraryCards.append(empty('◈','No catalog matches','Change category or clear the filter.'));};
  librarySearch.addEventListener('input',renderCatalog);renderTabs();renderCatalog();
  const searchInput = el('input', { class:'input', type:'search', placeholder:'Optional Hugging Face discovery search', style:'min-width:260px;flex:1' });
  const taskInput = el('select', { class:'input', style:'max-width:190px' }, [
    el('option',{value:'',text:'All tasks'}), ...['text-generation','text-to-image','text-to-video','image-to-video','automatic-speech-recognition','text-to-speech','image-text-to-text','feature-extraction'].map(x=>el('option',{value:x,text:x}))
  ]);
  const results = el('div', { class:'stack', style:'margin-top:12px' });
  const installed = el('div', { class:'stack', style:'margin-top:12px' });
  const downloadJobs = el('div', { class:'stack', style:'margin-top:12px' });
  const searchStatus = el('p',{class:'faint dim',text:'Search the public Hugging Face catalog. Gated/private repositories may require an HF_TOKEN configured on the server.'});

  const renderLocal = () => {
    installed.replaceChildren();
    if (!local.length) installed.append(empty('◈','No local model snapshots detected','Search Hugging Face above to install a model, or check your existing model directories.'));
    for (const m of local) {
      const card=el('div',{class:'card'},[
        el('div',{class:'row'},[el('strong',{text:m.id}),tag(m.status,m.runnable?'ok':'warn')]),
        el('p',{class:'faint dim',text:`${m.format} · ${bytes(m.size_bytes)} · ${m.files} files`}),
        el('p',{class:'faint dim',text:m.path}),
        m.runtime_note?el('p',{class:'faint',text:m.runtime_note}):null,
        el('button',{class:'btn sm',text:'Delete snapshot',onclick:async()=>{if(!confirm(`Delete local snapshot ${m.id}?`))return;try{await api(`/v1/model-hub/local/${encodeURIComponent(m.id)}`,{method:'DELETE'});toast('Snapshot deleted','ok');PANELS.models();}catch(e){toast(e.message,'bad');}}}),
        m.runnable?el('button',{class:'btn sm',text:'Prepare in Ollama',onclick:async ev=>{ev.target.disabled=true;try{const r=await api('/v1/model-hub/run',{method:'POST',body:JSON.stringify({model_id:m.id})});toast(`Ready: ${r.ollama_model}`,'ok');}catch(e){toast(e.message,'bad');}finally{ev.target.disabled=false;}}}):tag('Downloaded / detected','warn')
      ]);
      installed.append(card);
    }
  };
  renderLocal();
  try {
    // Live: re-render the job list every 3 s while anything is downloading,
    // and reload the panel once the last one finishes so a pulled model
    // appears in the inventory without a manual refresh.
    let wasActive=false;
    const renderJobs=async()=>{
      if(S.panel!=='models'||!document.body.contains(downloadJobs))return;
      let active;
      try{active=await api('/v1/model-hub/jobs');}catch(_){setTimeout(renderJobs,5000);return;}
      const jobs=(active.jobs||[]);
      const live=jobs.some(j=>['queued','downloading'].includes(j.status));
      if(wasActive&&!live){PANELS.models();return;}
      wasActive=live;
      const hadLive=pullJob.size>0;
      pullJob.clear();
      for(const j of jobs)if(['queued','downloading'].includes(j.status))pullJob.set(j.repo_id,j);
      if(hadLive||pullJob.size)renderCatalog();
      downloadJobs.replaceChildren();
      if(!jobs.length)downloadJobs.append(el('p',{class:'faint dim',text:'No downloads yet. Press Pull / Download on a model above.'}));
      for(const j of jobs)downloadJobs.append(jobCard(j));
      if(live)setTimeout(renderJobs,3000);
    };
    const jobCard=j=>el('div',{class:'card'},[
        el('div',{class:'row'},[el('strong',{class:'mono',text:j.repo_id}),tag(j.status,j.status==='completed'?'ok':j.status==='failed'?'bad':'warn')]),
        ['queued','downloading'].includes(j.status)?el('div',{class:'meter'},[el('i',{class:'used',style:`width:${j.progress==null?3:Math.max(0,Math.min(100,Number(j.progress)))}%`})]):null,
        el('p',{class:'faint dim',style:'margin-top:7px',text:j.method==='ollama'
          ?`${j.progress==null?'starting…':j.progress+'%'}${j.total_human?` · ${j.downloaded_human||'0 B'} of ${j.total_human}`:''} · ${j.message||j.status} · ollama`
          :`${j.progress==null?'Progress not reported':Math.round(j.progress)+'%'} · ${bytes(j.downloaded_bytes||0)}${j.total_human?' of '+j.total_human:''} downloaded ·${j.download_speed_bytes_sec?bytes(j.download_speed_bytes_sec)+'/s':'speed unavailable'} · ${j.files||0} files · ${j.method||'huggingface'}`}),
        j.error?el('p',{class:'faint',text:j.error}):null,
        ['queued','downloading'].includes(j.status)?el('button',{class:'btn sm',text:'Cancel',onclick:async()=>{try{await api(`/v1/model-hub/jobs/${j.job_id}/cancel`,{method:'POST'});toast('Download stopped','info');}catch(e){toast(e.message,'bad');}}}):null,
        ['failed','interrupted','cancelled'].includes(j.status)?el('button',{class:'btn sm',text:'Retry',onclick:async()=>{try{await api(`/v1/model-hub/jobs/${j.job_id}/retry`,{method:'POST'});toast('Retry queued','ok');PANELS.models();}catch(e){toast(e.message,'bad');}}}):null
      ]);
    setTimeout(renderJobs,0);
  } catch (_) {}

  const doSearch=async()=>{
    const q=searchInput.value.trim(); if(!q){toast('Enter a model search term.','bad');return;}
    results.replaceChildren(skeleton(3)); searchStatus.textContent='Searching Hugging Face…';
    try {
      const data=await api(`/v1/model-hub/search?q=${encodeURIComponent(q)}&task=${encodeURIComponent(taskInput.value)}&limit=20`);
      results.replaceChildren(); searchStatus.textContent=`${data.models.length} results · sorted by downloads`;
      if(!data.models.length){results.append(empty('◈','No matching models','Try another search term.'));return;}
      for(const m of data.models){
        const repo=m.id||'unknown';
        results.append(el('div',{class:'card'},[
          el('div',{class:'row'},[el('strong',{text:repo}),tag(m.gated?'Gated':'Public',m.gated?'warn':'ok')]),
          el('p',{class:'faint dim',text:`${m.pipeline_tag||'Task not specified'} · ${Number(m.downloads||0).toLocaleString()} downloads · ${Number(m.likes||0).toLocaleString()} likes${m.size_bytes?` · ${bytes(m.size_bytes)}`:''}`}),
          el('p',{class:'faint dim',text:(m.tags||[]).slice(0,8).join(' · ')}),
          el('button',{class:'btn sm',text:'Install model',onclick:async ev=>{
            if(!confirm(`Download ${repo} to this server? Model repositories can be very large and consume disk space.`))return;
            ev.target.disabled=true;ev.target.textContent='Queueing…';
            try{
              const job=await api('/v1/model-hub/install',{method:'POST',body:JSON.stringify({repo_id:repo})});
              if(job.status==='already_installed'){toast(`${repo} is already installed`,'ok');ev.target.textContent='Installed';return;}
              ev.target.textContent='Queued';
              const card=el('div',{class:'card'},[
                el('div',{class:'row'},[el('strong',{text:repo}),tag('queued','warn')]),
                el('p',{class:'faint dim',text:'Waiting for downloader…'}),
                el('button',{class:'btn sm',text:'Cancel download',onclick:async()=>{try{await api(`/v1/model-hub/jobs/${job.job_id}/cancel`,{method:'POST'});toast('Download stopped','info');}catch(e){toast(e.message,'bad');}}})
              ]);
              downloadJobs.prepend(card);
              const refreshJob=async()=>{
                try{
                  const all=await api('/v1/model-hub/jobs');
                  const current=(all.jobs||[]).find(x=>x.job_id===job.job_id);
                  if(!current)return;
                  const status=current.status||'unknown';
                  card.querySelector('.tag')?.replaceWith(tag(status,status==='completed'?'ok':status==='failed'?'bad':'warn'));
                  const p=card.querySelector('p');
                  if(p)p.textContent=`${bytes(current.downloaded_bytes||0)} downloaded · ${current.files||0} files · ${status}${current.error?` · ${current.error}`:''}`;
                  if(['completed','failed','cancelled'].includes(status)){
                    if(status==='completed'){
                      toast(`Downloaded ${repo}. Runtime compatibility is separate from download status.`,'ok');
                      local=await api('/v1/model-hub/local').then(x=>x.models||[]);renderLocal();ev.target.textContent='Downloaded';
                    }else{ev.target.disabled=false;ev.target.textContent='Install model';if(status==='failed')toast(current.error||`Download failed: ${repo}`,'bad');}
                    return;
                  }
                  setTimeout(refreshJob,1800);
                }catch(e){setTimeout(refreshJob,3500);}
              };
              refreshJob();
            }catch(e){toast(e.message,'bad');ev.target.disabled=false;ev.target.textContent='Install model';}
          }})
        ]));
      }
    }catch(e){results.replaceChildren(empty('!','Hugging Face search failed',e.message));searchStatus.textContent='Search unavailable';}
  };

  main.replaceChildren(
    el('h1',{text:'AI Model Hub'}),
    el('p',{class:'sub',text:`${catalog.length} curated models. Everything downloads straight to the GPU server, never to your browser. The real size is checked first, and a download that will not fit on the disk is stopped before it starts.`}),
    el('div',{class:'row',style:'margin-bottom:16px'},[categoryTabs,librarySearch]),
    libraryCards,
    el('h2',{text:'Downloads in progress'}),downloadJobs,
    el('div',{class:'card',style:'margin-top:26px'},[
      el('h2',{text:'Advanced Hugging Face discovery (optional)',style:'margin-top:0'}),
      el('div',{class:'row',style:'flex-wrap:wrap'},[searchInput,taskInput,el('button',{class:'btn',text:'Search',onclick:doSearch})]),searchStatus,results
    ]),
    el('h2',{text:`Installed / detected locally (${local.length})`}),installed,
    el('h2',{text:`Ollama language models (${(legacy.data||[]).length})`}),
    el('p',{class:'faint dim',text:legacy.discovery_error||'Ollama inventory is separate from downloaded Hugging Face snapshots.'}),
    el('div',{class:'row'},[el('button',{class:'btn sm',text:'Refresh inventory',onclick:()=>PANELS.models()}),el('button',{class:'btn sm',text:'Re-discover Ollama',onclick:async()=>{try{await api('/v1/models/rediscover',{method:'POST'});toast('Ollama scan completed','ok');PANELS.models();}catch(e){toast(e.message,'bad');}}})])
  );
};

PANELS.media = async function () {
  const main = $('#main');
  main.replaceChildren(el('h1', { text: 'Video Studio' }), skeleton(3));

  let caps, items, vs = null;
  try { [caps, items] = await Promise.all([api('/v1/multimodal/status'), api('/v1/media')]); }
  catch (e) { main.replaceChildren(el('h1', { text: 'Video Studio' }), empty('▶', 'Could not load', e.message)); return; }
  try { vs = await api('/v1/video/status'); } catch (_) { vs = null; }

  main.replaceChildren(el('h1', { text: 'Video Studio' }),
    el('p', { class: 'sub', text:
      'Make videos from text or from a photo. Everything runs on the GPU server — '
      + 'the video engine works hidden in the background, you control it from here.' }));

  const studio = el('div');
  main.append(studio);
  renderVideoStudio(studio, vs);

  const c = caps.capabilities || {};
  main.append(el('h2', { text: 'Other media features' }));
  main.append(el('p', { class: 'sub', style: 'margin-top:-6px', text: 'Video only needs “video generation”. '
    + 'The others are optional extras for chat and the agent — “not installed” is not an error.' }));
  main.append(el('div', { class: 'grid g3' },
    Object.entries(c).map(([k, v]) => el('div', { class: 'card' }, [
      el('div', { class: 'spread' }, [
        el('div', { class: 'k faint dim', text: k.replace(/_/g, ' ') }),
        v.available ? tag('✓ on', 'ok') : tag(k === 'video_generation' ? '✕ off' : 'not installed',
          k === 'video_generation' ? 'bad' : 'warn'),
      ]),
      el('div', { class: 'dim', style: 'margin-top:8px;font-size:12.5px',
        text: v.available ? (v.runtime || '') : (v.reason || 'not configured') }),
      v.detail?.measured_peak_vram_mb ? el('div', { class: 'h faint dim', style: 'margin-top:7px',
        text: 'measured peak: ' + Object.entries(v.detail.measured_peak_vram_mb)
          .map(([w, mbv]) => `${w} ${mb(mbv)} MB`).join(', ') }) : null,
    ]))));

  main.append(el('h2', { text: `Generated files (${items.total || 0})` }));
  if (!(items.items || []).length) {
    main.append(el('div', { class: 'card' }, el('div', { class: 'dim muted',
      text: `Nothing generated yet. Output lands in ${items.dir || 'data/media'}.` })));
  } else {
    main.append(el('div', { class: 'gal' }, items.items.map(it => {
      const url = `/v1/media/file?path=${encodeURIComponent(it.path)}`;
      const media = it.kind === 'video'
        ? el('video', { src: url, controls: '', preload: 'metadata' })
        : it.kind === 'audio'
          ? el('div', { style: 'padding:14px' }, el('audio', { src: url, controls: '', style: 'width:100%' }))
          : el('img', { src: url, alt: it.name, loading: 'lazy' });
      const downloadUrl = `/v1/media/file?path=${encodeURIComponent(it.path)}&download=true`;
      return el('div', { class: 'it' }, [media,
        el('div', { class: 'meta' }, [
          el('div', { class: 'nm', text: it.name }),
          el('div', { class: 'faint', text: `${bytes(it.size_bytes)} · ${ago(it.modified)}` }),
          el('a', { class: 'btn sm', href: downloadUrl, download: it.name, text: 'Download file' }),
        ])]);
    })));
  }
  main.append(foot());
};

/* Video studio: one-click setup of the hidden engine, then text/photo → video */
const FILM_SVG = '<svg viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><rect x="2.5" y="5" width="14" height="14" rx="3"/><path d="m16.5 10 5-3v10l-5-3z"/></svg>';

function segPicker(options, initial, onChange) {
  let value = initial;
  const box = el('div', { class: 'seg', role: 'radiogroup' });
  const draw = () => box.replaceChildren(...options.map(([v, label]) => el('button', {
    type: 'button', role: 'radio', 'aria-checked': String(v === value), class: v === value ? 'on' : '',
    text: label, onclick: () => { value = v; draw(); onChange && onChange(v); } })));
  draw();
  return { node: box, get value() { return value; } };
}

function videoLog(lines, open) {
  if (!lines || !lines.length) return null;
  return el('details', { class: 'vlog', ...(open ? { open: '' } : {}) }, [
    el('summary', { text: 'Server output' }),
    el('pre', { text: lines.slice(-40).join('\n') }),
  ]);
}

function renderVideoStudio(box, vs) {
  if (S.panel !== 'media' || !document.body.contains(box)) return;
  clearTimeout(S.videoPoll);
  const again = ms => { S.videoPoll = setTimeout(async () => {
    if (S.panel !== 'media' || !document.body.contains(box)) return;
    const a = document.activeElement;
    if (a && box.contains(a) && /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName)) { again(ms); return; }
    let n = null; try { n = await api('/v1/video/status'); } catch (_) {}
    renderVideoStudio(box, n);
  }, ms); };
  const refresh = async () => { let n = null; try { n = await api('/v1/video/status'); } catch (_) {} renderVideoStudio(box, n); };

  if (!vs) {
    box.replaceChildren(el('div', { class: 'card' }, empty('▶', 'Video status unavailable',
      'Multimodal may be switched off in config/settings.yaml.')));
    return;
  }
  const st = vs.setup || {};

  // 1. setup in progress
  if (st.status === 'running') {
    const pct = Math.max(2, Math.min(100, Number(st.progress) || 0));
    box.replaceChildren(el('div', { class: 'card vcard' }, [
      el('div', { class: 'spread' }, [
        el('div', {}, [
          el('strong', { text: 'Setting up video on the GPU server' }),
          el('div', { class: 'faint dim', text: 'Video engine + PyTorch + Wan 2.2 (~26 GB). You can leave this page — it keeps going.' }),
        ]),
        el('button', { class: 'btn danger sm', text: 'Cancel', onclick: async () => {
          if (!confirm('Stop the video setup? Downloaded files are kept and the next setup resumes.')) return;
          try { await api('/v1/video/setup/cancel', { method: 'POST' }); toast('Cancelling…', 'info'); } catch (e) { toast(e.message, 'bad'); }
        } }),
      ]),
      el('div', { class: 'meter', style: 'height:9px;margin-top:16px' }, [el('i', { class: 'used', style: `width:${pct}%` })]),
      el('div', { class: 'spread', style: 'margin-top:8px' }, [
        el('span', { class: 'dim', text: st.message || 'working…' }),
        el('span', { class: 'mono dim', text: `${Number(st.progress) || 0}%` }),
      ]),
      videoLog(vs.log, false),
    ]), videoForm(vs, refresh, 'running').node);
    again(3000);
    return;
  }

  // 2. not installed yet (or the last attempt failed)
  if (!vs.installed) {
    const failed = ['failed', 'interrupted', 'cancelled'].includes(st.status);
    box.replaceChildren(el('div', { class: 'card vhero' }, [
      el('div', { class: 'vhero-ic', html: FILM_SVG }),
      el('div', { class: 'vhero-txt' }, [
        el('h3', { text: failed ? 'Video setup did not finish' : 'Turn on video generation' }),
        el('p', { class: 'dim', text: failed
          ? (st.error || st.message || 'Something went wrong — see the server output below.')
          : 'One click installs the Wan 2.2 video model and a hidden video engine on the GPU server '
            + '(about 26 GB, 10–20 minutes). Then you make videos right here — from text, or from a photo.' }),
        vs.supported ? null : el('p', { class: 'faint dim', style: 'margin-top:6px', text: vs.unsupported_reason }),
        el('div', { class: 'row', style: 'margin-top:14px' }, [
          el('button', { class: 'btn primary', text: failed ? 'Try again (resumes)' : 'Setup video (Wan 2.2)',
            disabled: !vs.supported, onclick: async ev => {
              ev.target.disabled = true; ev.target.textContent = 'Starting…';
              try { await api('/v1/video/setup', { method: 'POST' }); toast('Video setup started on the GPU server', 'ok'); }
              catch (e) { toast(e.message, 'bad'); }
              refresh();
            } }),
        ]),
      ]),
      failed ? videoLog(vs.log, true) : null,
    ]), videoForm(vs, refresh, 'missing').node);
    return;
  }

  // 3. installed: the studio, unlocked
  const f = videoForm(vs, refresh, null);
  box.replaceChildren(f.node);
  if (S.vJob) trackVideoJob(f.jobBox, S.vJob);
  if (vs.running && !vs.video_available) again(5000);
}

// The video studio itself. `locked` = 'running' (setup in progress) or
// 'missing' (not set up): everything is visible and can be filled in, only
// Generate waits — it unlocks by itself when the setup reaches 100%.
function videoForm(vs, refresh, locked) {
  const running = !!vs.running && !locked;
  const engineBar = locked ? el('div', { class: 'vengine' }, [
    el('span', { class: 'led bad' }),
    el('span', { text: locked === 'running'
      ? 'Setting up — this studio unlocks by itself when the setup above reaches 100%'
      : 'Press Setup above first — then Generate works here' }),
  ]) : el('div', { class: 'vengine' }, [
    el('span', { class: `led ${running ? 'ok' : 'bad'}` }),
    el('span', { text: running ? 'Video engine running' : (vs.stopped_by_user ? 'Video engine is off' : 'Video engine is not running') }),
    el('span', { class: 'faint dim', text: '· Wan 2.2 TI2V 5B' }),
    el('button', { class: 'btn sm', style: 'margin-left:auto', text: running ? 'Turn off' : 'Turn on',
      onclick: async ev => {
        ev.target.disabled = true; ev.target.textContent = running ? 'Stopping…' : 'Starting… (up to 2 min)';
        try {
          const r = await api(`/v1/video/engine/${running ? 'stop' : 'start'}`, { method: 'POST' });
          toast(r.ok ? (running ? 'Video engine off' : 'Video engine on') : ((r.output || []).slice(-1)[0] || 'failed'), r.ok ? 'ok' : 'bad');
        } catch (e) { toast(e.message, 'bad'); }
        refresh();
      } }),
  ]);

  // more than one GPU: say how many cards can make clips, and that one clip uses one card
  const cardsNote = (!locked && Array.isArray(vs.cards_up) && vs.cards_total > 1) ? (() => {
    const up = vs.cards_up.length, all = vs.cards_total;
    return el('div', { class: 'faint dim', style: 'margin:-4px 0 10px 2px;font-size:12px;line-height:1.5' }, [
      el('span', { text: `${up} of ${all} GPUs can make videos now. ` }),
      el('span', { text: 'One clip is made on one GPU (a single clip cannot be split over cards); '
        + 'several clips at once, and the scenes of a 1–20 min film, are made side by side on all of them.' }),
      up < all ? el('span', { style: 'display:block;color:var(--warn,#e0a030)',
        text: `The other ${all - up} GPU(s) have no video engine running — on the server: bash video.sh start` }) : null,
    ]);
  })() : null;

  const prompt = el('textarea', { rows: '4', class: 'vprompt',
    placeholder: 'Describe the video — who or what, what happens, the camera and the light.\n'
      + 'e.g. A red sports car drifting on a wet neon street at night, slow motion, cinematic' });
  prompt.value = S.vPrompt || '';
  prompt.addEventListener('input', () => { S.vPrompt = prompt.value; });

  let imgData = null, imgName = null;
  const preview = el('div', { class: 'vimg' });
  const file = el('input', { type: 'file', accept: 'image/png,image/jpeg,image/webp', style: 'display:none' });
  const pick = el('button', { type: 'button', class: 'btn', text: '+ Start photo (optional)', disabled: !!locked, onclick: () => file.click() });
  file.addEventListener('change', () => {
    const f = file.files[0]; if (!f) return;
    if (f.size > 20 * 1024 * 1024) { toast('That photo is larger than 20 MB', 'bad'); file.value = ''; return; }
    const rd = new FileReader();
    rd.onload = () => {
      imgData = rd.result; imgName = f.name; showHint();
      preview.replaceChildren(el('img', { src: imgData, alt: 'start photo' }),
        el('div', {}, [el('div', { class: 'dim', text: f.name }),
          el('div', { class: 'faint dim', text: 'The video starts from this photo' }),
          el('button', { type: 'button', class: 'btn sm', style: 'margin-top:6px', text: 'Remove',
            onclick: () => { imgData = null; imgName = null; preview.replaceChildren(); file.value = ''; showHint(); } })]));
    };
    rd.readAsDataURL(f);
  });

  // Wan 2.2 S2V (talking photo) needs a voice: typed words spoken by the Urdu
  // voice, or a voice file. Wan 2.2 Animate needs a motion video to copy.
  const mediaSeconds = (src, tag) => new Promise(res => {
    const e = document.createElement(tag);
    e.preload = 'metadata';
    e.onloadedmetadata = () => res(Number.isFinite(e.duration) ? e.duration : null);
    e.onerror = () => res(null);
    e.src = src;
  });
  const mediaPicker = (accept, limitMb, what, onPick) => {
    const input = el('input', { type: 'file', accept, style: 'display:none' });
    const info = el('span', { class: 'faint dim' });
    const btn = el('button', { type: 'button', class: 'btn sm', text: `+ ${what}`, disabled: !!locked, onclick: () => input.click() });
    input.addEventListener('change', () => {
      const f = input.files[0]; if (!f) return;
      if (f.size > limitMb * 1024 * 1024) { toast(`That ${what.toLowerCase()} is larger than ${limitMb} MB`, 'bad'); input.value = ''; return; }
      info.textContent = `Reading ${f.name}…`;
      const rd = new FileReader();
      rd.onload = async () => {
        const sec = await mediaSeconds(rd.result, accept.startsWith('audio') ? 'audio' : 'video');
        onPick(rd.result, f.name, sec);
        info.textContent = `${f.name}${sec ? ` · ${sec.toFixed(1)} s` : ''}`;
      };
      rd.readAsDataURL(f);
    });
    return el('div', { class: 'row' }, [btn, input, info]);
  };
  let voiceData = null, voiceName = null, voiceSec = null;
  let motionData = null, motionName = null, motionSec = null;
  const voiceMode = segPicker([['type', 'Type the words (Urdu voice)'], ['file', 'Upload a voice file']],
    S.vVoiceMode || 'type', v => { S.vVoiceMode = v; drawTalk(); });
  const speech = el('textarea', { rows: '3', class: 'vprompt', dir: 'auto',
    placeholder: 'What should the person say? e.g. السلام علیکم، آج ہم آپ کو ایک نئی چیز دکھائیں گے' });
  speech.value = S.vSpeech || '';
  speech.addEventListener('input', () => { S.vSpeech = speech.value; });
  const voiceFile = mediaPicker('audio/*', 50, 'Voice file', (d, n, s) => { voiceData = d; voiceName = n; voiceSec = s; });
  const voiceBox = el('div', { style: 'margin-top:12px;display:none' }, [
    el('label', { class: 'vlabel', text: 'Voice — the person speaks this' }), voiceMode.node, speech, voiceFile,
    el('div', { class: 'faint dim', text: 'The video is as long as the voice (up to about 48 seconds). Lips, face and body follow the words.' }),
  ]);
  const motionFile = mediaPicker('video/*', 150, 'Motion video', (d, n, s) => { motionData = d; motionName = n; motionSec = s; });
  const motionBox = el('div', { style: 'margin-top:12px;display:none' }, [
    el('label', { class: 'vlabel', text: 'Motion video — the character copies these moves' }), motionFile,
    el('div', { class: 'faint dim', text: 'Someone dancing, talking or walking, one person clearly visible. The result is as long as this video (up to about 45 seconds).' }),
  ]);
  function drawTalk() {
    const m = modelOf(model.value);
    voiceBox.style.display = m && m.needs === 'voice' ? '' : 'none';
    motionBox.style.display = m && m.needs === 'motion' ? '' : 'none';
    const typed = voiceMode.value !== 'file';
    speech.style.display = typed ? '' : 'none';
    voiceFile.style.display = typed ? 'none' : '';
  }

  const size = segPicker([['1280x704', 'Landscape HD'], ['704x1280', 'Portrait HD'], ['832x480', 'Landscape fast'], ['480x832', 'Portrait fast']], S.vSize || '1280x704', v => { S.vSize = v; });
  // Seconds = one clip. Minutes = a long film: Story Studio writes it scene by
  // scene, renders every scene, adds the Urdu voice and joins it into one MP4,
  // all by itself (auto_render), and carries on after a restart.
  const hint = el('span', { class: 'faint dim' });
  const isLong = v => String(v).startsWith('m');
  const showHint = () => {
    const v = length.value;
    const m = modelOf(model.value);
    drawModelBox(); drawTalk();
    if (m && m.needs) {
      const what = m.needs === 'voice' ? 'voice' : 'motion video';
      hint.textContent = (!m.installed ? `${m.label} is not installed yet — see the box under Model. `
        : (!imgData ? `Add the photo of the ${m.needs === 'voice' ? 'person' : 'character'} above. ` : ''))
        + `One video as long as the ${what}; Length does not apply. It takes several minutes per 5 seconds.`;
      gen.textContent = genText;
      return;
    }
    const mNote = !m ? ''
      : !m.installed ? ` ${m.label} is not installed yet — see the box under Model.`
      : isLong(v) ? (m.long_render ? ` Made with ${m.label}.` : ` Long films use Wan 2.2 (5B); ${m.label} is for short clips.`)
      : (!m.t2v && !imgData ? ` ${m.label} needs a start photo — add one above.`
        : (!m.i2v && imgData ? ` ${m.label} works from text only — the start photo is not used.` : ''));
    hint.textContent = (isLong(v)
      ? `${v.slice(1)} min film: written scene by scene, rendered and joined into one MP4 with Urdu voice — automatically. `
        + 'It takes hours on the GPU; you can close the browser. Watch it in Story Studio.'
        + (imgData ? ' (The start photo is used for short clips only.)' : '')
      : 'A 3-second HD clip takes a few minutes. Chat models are unloaded from VRAM while it renders.') + mNote;
    gen.textContent = !isLong(v) ? genText
      : `Make ${v.slice(1)} min video${locked ? ' (after setup)' : ''}`;
  };
  const length = segPicker([['49', '2 sec'], ['81', '3 sec'], ['121', '5 sec'],
    ['m1', '1 min'], ['m5', '5 min'], ['m10', '10 min'], ['m20', '20 min']],
    S.vLen || '81', v => { S.vLen = v; showHint(); });
  const quality = segPicker([['12', 'Fast'], ['20', 'Normal'], ['30', 'Best']], S.vSteps || '20', v => { S.vSteps = v; });
  // Model: Auto = Wan 2.2 5B (text or photo). Every other video model is
  // listed too (Wan 2.2 14B Best, LTX-2.5, workflows added by hand); one that
  // is not installed yet shows how to install it in the box under the picker.
  const models = (vs && vs.models) || [];
  if (!models.some(m => m.id === S.vModel)) S.vModel = 'auto';
  const modelOf = id => models.find(m => m.id === id) || null;
  const model = segPicker([['auto', 'Wan 2.2 5B · Auto'],
    ...models.map(m => [m.id, m.label + (m.installed ? '' : ' (install)')])],
    S.vModel, v => { S.vModel = v; showHint(); });
  const modelBox = el('div', { class: 'faint dim', style: 'margin-top:8px;display:grid;gap:6px' });
  let pollT = null;
  function drawModelBox() {
    clearTimeout(pollT);
    const m = modelOf(model.value);
    if (!m) {
      modelBox.replaceChildren(el('div', { text: 'Wan 2.2 TI2V 5B — from text, or from a start photo. Comes with Video Studio.' }));
      return;
    }
    const st = m.setup || {};
    const parts = [el('div', { text: m.about || '' })];
    if (m.installed) {
      parts.push(el('div', { text: '✓ installed' }));
    } else if (m.addon && st.status === 'running') {
      parts.push(el('div', { text: `Installing… ${st.progress || 0}% — ${st.message || ''}` }));
      pollT = setTimeout(pollAddon, 4000);
    } else if (m.addon) {
      if (['failed', 'interrupted', 'cancelled'].includes(st.status)) {
        parts.push(el('div', { style: 'color:var(--bad)', text: `Last try: ${st.error || st.message || st.status}` }));
      }
      if (m.addon === 'ltx') {
        parts.push(el('div', {}, [
          'LTX-2.5 is gated. Once: open ',
          el('a', { href: 'https://huggingface.co/Lightricks/LTX-2.5', target: '_blank', rel: 'noopener', text: 'huggingface.co/Lightricks/LTX-2.5' }),
          ' (logged in) and press “Agree and access”, make a Read token in ',
          el('a', { href: 'https://huggingface.co/settings/tokens', target: '_blank', rel: 'noopener', text: 'your token settings' }),
          ', then on the server run: ',
          el('code', { text: 'bash /workspace/BossAiModel/set_token.sh' }),
          ' (it asks for the token hidden, checks it, and tells you if the licence is still missing; ',
          el('code', { text: 'bash set_token.sh --check' }),
          ' tests it again).',
        ]));
      }
      if (!vs.installed) {
        parts.push(el('div', { style: 'color:var(--warn,var(--bad))',
          text: 'First set up the video engine (the Setup video button above). This model installs into it.' }));
      }
      parts.push(el('div', {}, [el('button', { class: 'btn sm', type: 'button', disabled: !vs.installed,
        text: `Install ${m.label.split(' · ')[0]}${m.size_gb ? ` (~${m.size_gb} GB)` : ''}`,
        onclick: async ev => {
          ev.target.disabled = true;
          try {
            await api(`/v1/video/addons/${m.addon}/setup`, { method: 'POST' });
            toast(`Installing ${m.label} on the GPU server…`, 'ok');
            m.setup = { status: 'running', progress: 0, message: 'starting…' };
            drawModelBox();
          } catch (e) { toast(e.message, 'bad'); ev.target.disabled = false; }
        } })]));
    } else if (m.install_hint) {
      parts.push(el('div', { text: m.install_hint }));
    }
    modelBox.replaceChildren(...parts);
  }
  async function pollAddon() {
    if (!modelBox.isConnected) return;
    let n = null;
    try { n = await api('/v1/video/status'); } catch (_) {}
    const fresh = n && (n.models || []).find(x => x.id === model.value);
    const cur = modelOf(model.value);
    if (!fresh || !cur) { pollT = setTimeout(pollAddon, 8000); return; }
    Object.assign(cur, fresh);
    if (fresh.installed) { toast(`${fresh.label} is ready`, 'ok'); refresh(); return; }
    showHint();
  }

  async function makeLong(p, w, h) {
    let st = null;
    try { st = await api('/v1/studio/status'); } catch (_) {}
    if (!st || !st.installed) {
      toast('Long videos need Story Studio set up once (Urdu voice + joining). Opening it — press its Setup button.', 'bad');
      go('story'); return;
    }
    const minutes = Number(length.value.slice(1));
    const m = modelOf(model.value);
    if (m && !m.installed) { toast(`${m.label} is not installed yet.`, 'bad'); return; }
    const body = {
      title: p.split(/\s+/).slice(0, 8).join(' ').slice(0, 80),
      idea: p.slice(0, 4000), minutes,
      shape: w >= h ? 'landscape' : 'portrait',
      quality: { 12: 'fast', 20: 'standard', 30: 'high' }[quality.value] || 'standard',
      style: 'realistic', auto_render: true,
      render: (modelOf(model.value) || {}).long_render || 'smart',
    };
    await api('/v1/studio/stories', { method: 'POST', body: JSON.stringify(body) });
    toast(`${minutes} min video started: writing scenes, then it renders and joins by itself.`, 'ok');
    go('story');
  }

  const jobBox = el('div', { class: 'vjob' });
  const canGo = !locked && running && vs.video_available;
  const genText = locked ? 'Generate video (after setup)' : 'Generate video';
  const gen = el('button', { class: 'btn primary vgo', text: genText, disabled: !canGo, onclick: async () => {
    const talk = (modelOf(model.value) || {}).needs || null;
    let p = prompt.value.trim();
    if (!p && talk) {
      p = talk === 'voice' ? 'A person talks to the camera with natural lip movement and expressions'
        : 'The character makes the same moves and expressions as in the motion video';
    }
    if (!p) { toast('Write what the video should show first.', 'bad'); prompt.focus(); return; }
    const [w, h] = size.value.split('x').map(Number);
    if (isLong(length.value) && !talk) {
      gen.disabled = true; gen.textContent = 'Starting…';
      try { await makeLong(p, w, h); } catch (e) { toast(e.message, 'bad'); }
      gen.disabled = !canGo; showHint();
      return;
    }
    const m = modelOf(model.value);
    if (m && !m.installed) { toast(`${m.label} is not installed yet — see the box under Model.`, 'bad'); return; }
    if (m && !m.t2v && !imgData) { toast(`${m.label} needs a start photo — press + Start photo.`, 'bad'); return; }
    const usePhoto = !!imgData && (!m || !!m.i2v);
    const frames = isLong(length.value) ? 81 : Number(length.value);
    const body = { prompt: p, width: w, height: h, frames, fps: 24, steps: Number(quality.value) };
    if (m) body.workflow = usePhoto ? m.i2v : m.t2v;
    if (usePhoto) { body.image_b64 = imgData; body.image_name = imgName; }
    if (talk === 'voice') {
      if (voiceMode.value === 'file') {
        if (!voiceData) { toast('Add the voice file first (+ Voice file).', 'bad'); return; }
        body.audio_b64 = voiceData; body.audio_name = voiceName;
        if (voiceSec) body.audio_seconds = voiceSec;
      } else {
        const t = speech.value.trim();
        if (!t) { toast('Type the words the person should say.', 'bad'); speech.focus(); return; }
        body.speech_text = t;
      }
    } else if (talk === 'motion') {
      if (!motionData) { toast('Add the motion video first (+ Motion video).', 'bad'); return; }
      body.motion_b64 = motionData; body.motion_name = motionName;
      if (motionSec) body.motion_seconds = motionSec;
    }
    gen.disabled = true; gen.textContent = (imgData || voiceData || motionData) ? 'Uploading…' : 'Sending…';
    try {
      const r = await api('/v1/multimodal/video', { method: 'POST', body: JSON.stringify(body) });
      S.vJob = r.job_id;
      toast('Video queued on the GPU server', 'ok');
      trackVideoJob(jobBox, r.job_id);
    } catch (e) { toast(e.message, 'bad'); }
    gen.disabled = !canGo; gen.textContent = genText;
  } });

  const node = el('div', { class: `card vcard${locked ? ' vlocked' : ''}`, style: locked ? 'margin-top:14px' : null }, [
    engineBar,
    cardsNote,
    canGo || locked ? null : el('p', { class: 'faint dim', style: 'margin-top:10px',
      text: running ? 'The engine is up — checking the video workflow…' : 'Turn the video engine on to generate.' }),
    el('label', { class: 'vlabel', text: 'What should happen in the video?' }),
    prompt,
    el('div', { class: 'row', style: 'margin-top:10px' }, [pick, file]),
    preview,
    el('div', { style: 'margin-top:14px' }, [el('label', { class: 'vlabel', text: 'Model' }), model.node, modelBox]),
    voiceBox, motionBox,
    el('div', { class: 'vopts' }, [
      el('div', {}, [el('label', { class: 'vlabel', text: 'Shape' }), size.node]),
      el('div', {}, [el('label', { class: 'vlabel', text: 'Length' }), length.node]),
      el('div', {}, [el('label', { class: 'vlabel', text: 'Quality' }), quality.node]),
    ]),
    el('div', { class: 'row', style: 'margin-top:16px' }, [gen, hint]),
    jobBox,
  ]);
  showHint();
  return { node, jobBox };
}

function trackVideoJob(box, jobId) {
  clearTimeout(S.vJobPoll);
  const tick = async () => {
    if (S.panel !== 'media' || !document.body.contains(box)) return;
    let j;
    try { j = await api(`/v1/jobs/${jobId}`); } catch (e) { box.replaceChildren(); S.vJob = null; return; }
    if (['queued', 'running'].includes(j.status)) {
      const pct = Math.round((j.progress || 0) * 100);
      box.replaceChildren(el('div', { class: 'vjobcard' }, [
        el('div', { class: 'spread' }, [el('strong', { text: j.status === 'queued' ? 'Waiting for the GPU…' : 'Rendering your video' }),
          el('button', { class: 'btn danger sm', text: 'Cancel', onclick: async () => {
            try { await api(`/v1/jobs/${jobId}/cancel`, { method: 'POST' }); toast('Cancelling…', 'info'); } catch (e) { toast(e.message, 'bad'); } } })]),
        el('div', { class: 'meter', style: 'height:8px;margin-top:12px' }, [el('i', { class: 'used', style: `width:${Math.max(2, pct)}%` })]),
        el('div', { class: 'faint dim', style: 'margin-top:7px',
          text: `${j.current_step || j.status} · ${dur(j.elapsed_s || 0)} so far${j.eta_s ? ` · about ${dur(j.eta_s)} left (estimate)` : ''}` }),
      ]));
      S.vJobPoll = setTimeout(tick, 3000);
      return;
    }
    S.vJob = null;
    if (j.status === 'done') {
      const art = (j.artifacts || []).find(a => /\.(mp4|webm|mov|gif)$/i.test(a.path || '')) || (j.artifacts || [])[0];
      const name = art ? String(art.path).split(/[\\/]/).pop() : null;
      let item = null;
      try { const m = await api('/v1/media'); item = (m.items || []).find(i => i.name === name); } catch (_) {}
      const url = item ? `/v1/media/file?path=${encodeURIComponent(item.path)}` : null;
      box.replaceChildren(el('div', { class: 'vjobcard ok' }, [
        el('div', { class: 'spread' }, [el('strong', { text: `✓ Your video is ready · ${dur(j.elapsed_s || 0)}` }),
          url ? el('a', { class: 'btn sm', href: url + '&download=true', download: name, text: 'Download' }) : null]),
        url ? el('video', { src: url, controls: '', autoplay: '', loop: '', playsinline: '', class: 'vresult' })
            : el('p', { class: 'faint dim', text: 'Saved on the server — see Generated files below.' }),
      ]));
    } else {
      box.replaceChildren(el('div', { class: 'vjobcard bad' }, [
        el('strong', { text: j.status === 'cancelled' ? 'Video cancelled' : 'The video failed' }),
        j.error ? el('pre', { text: String(j.error).slice(0, 1500) }) : null,
      ]));
    }
  };
  tick();
}

/* 7 ── EVAL ─────────────────────────────────────────────────────────── */
PANELS.eval = async function () {
  const main = $('#main');
  main.replaceChildren(el('h1', { text: 'Evaluation' }), skeleton(4));

  let r;
  try { r = await api('/v1/eval/report'); }
  catch (e) { main.replaceChildren(el('h1', { text: 'Evaluation' }), empty('◉', 'Could not load', e.message)); return; }

  main.replaceChildren(el('h1', { text: 'Evaluation' }),
    el('p', { class: 'sub', text:
      'Answers one question: is collective mode actually better than your best '
      + 'single model? Run it from the shell — it is GPU-heavy.' }));

  main.append(el('div', { class: 'card' }, [
    el('div', { class: 'k faint dim', text: 'How to run' }),
    el('pre', { style: 'margin-top:9px', text:
      'bash eval.sh --quick              # one prompt per class, fast sanity run\n'
      + 'bash eval.sh                      # all 61 prompts x 4 modes\n'
      + 'bash eval.sh --adversarial-only   # just the traps\n'
      + 'bash eval.sh --resume             # continue an interrupted run' }),
  ]));

  if (!r.exists) {
    main.append(el('div', { style: 'margin-top:14px' },
      empty('◉', 'No evaluation has been run',
        'Until it has, whether the collective beats a single model is an open '
        + 'question. Start with <code>bash eval.sh --quick</code>.')), foot());
    return;
  }

  if (r.is_example) {
    main.append(el('div', { class: 'card', style: 'margin-top:14px;border-color:rgba(210,153,34,.35)' }, [
      el('div', { class: 'row' }, [tag('! example only', 'warn')]),
      el('div', { class: 'dim', style: 'margin-top:8px', text:
        'This report came from a mock server that returns the same text for every '
        + 'model, which is why all modes tie. It proves the harness runs; it says '
        + 'nothing about your models. Run eval.sh to replace it.' }),
    ]));
  }
  main.append(el('h2', { text: r.file }),
    el('div', { class: 'card' }, el('pre', { style: 'max-height:62vh', text: r.markdown })));
  main.append(foot());
};

/* 8 ── MEMORY ───────────────────────────────────────────────────────── */
PANELS.memory = async function () {
  const main = $('#main');
  main.replaceChildren(el('h1', { text: 'Memory & training data' }), skeleton(3));

  let mem, tr;
  try { [mem, tr] = await Promise.all([api('/v1/memory/status'), api('/v1/training/stats')]); }
  catch (e) { main.replaceChildren(el('h1', { text: 'Memory' }), empty('◌', 'Could not load', e.message)); return; }

  main.replaceChildren(el('h1', { text: 'Memory & training data' }),
    el('p', { class: 'sub', text:
      'Conversation memory is per-user and isolated at the database level. The '
      + 'training log is Track B: it collects from day one, and trains only when you say so.' }));

  main.append(el('h2', { text: 'Memory' }));
  main.append(el('div', { class: 'card' }, [
    el('div', { class: 'spread' }, [
      el('div', { class: 'k faint dim', text: `backend: ${mem.backend}` }),
      mem.available ? tag('✓ on', 'ok') : tag('✕ off', ''),
    ]),
    el('div', { class: 'dim', style: 'margin-top:9px',
      text: mem.available ? `${mem.items ?? 0} item(s) across ${mem.users ?? 0} user(s)`
        : (mem.reason || 'disabled') }),
    el('div', { class: 'h faint dim', style: 'margin-top:7px', text: mem.db || '' }),
  ]));

  main.append(el('h2', { text: 'Training data (Track B)' }));
  main.append(el('div', { class: 'grid g4' }, [
    stat('Interactions', (tr.interactions ?? 0).toLocaleString()),
    stat('Feedback events', (tr.feedback_events ?? 0).toLocaleString()),
    stat('Days logged', tr.days ?? 0),
    stat('On disk', bytes(tr.bytes)),
  ]));
  main.append(el('div', { class: 'card', style: 'margin-top:11px' }, [
    el('div', { class: 'dim', text: tr.note || '' }),
    el('div', { class: 'row', style: 'margin-top:12px' }, [
      el('button', { class: 'btn', text: 'Preview dataset', onclick: async ev => {
        ev.target.disabled = true;
        try {
          const d = await api('/v1/training/dataset', { method: 'POST' });
          const box = $('#dsout');
          box.replaceChildren(el('pre', { text: JSON.stringify(d, null, 2) }));
        } catch (e) { toast(e.message, 'bad'); }
        ev.target.disabled = false;
      } }),
      el('span', { class: 'faint dim', text: 'nothing is written or trained by this' }),
    ]),
    el('div', { id: 'dsout', style: 'margin-top:11px' }),
  ]));
  main.append(foot());
};

/* 9 ── SETTINGS ─────────────────────────────────────────────────────── */

/* ── autopilot card ──────────────────────────────────────────────────────
   The chores the engine does on its own. A chore that has NOT run is the
   interesting case, so the reason is shown rather than left blank — the
   usual reason is "the GPU is busy", which is correct behaviour, not a
   fault. */
async function autopilotCard() {
  let d;
  try { d = await api('/v1/autopilot'); }
  catch (e) { return empty('✧', 'Autopilot unreachable', e.message); }

  if (!d.enabled) {
    return el('div', { class: 'card' }, [
      el('div', { class: 'row between' }, [
        el('h3', { text: 'Autopilot' }), tag('off', 'warn')]),
      el('p', { class: 'dim', text: d.reason
        || 'Disabled by autopilot.enabled in config/settings.yaml. '
         + 'Nothing runs on its own; VRAM stays estimated and the evaluation '
         + 'waits for you to run eval.sh.' }),
    ]);
  }

  const busy = d.gpu_busy;
  const head = el('div', { class: 'row between' }, [
    el('h3', { text: 'Autopilot' }),
    el('div', { class: 'row' }, [
      tag(busy ? 'waiting · GPU busy' : 'watching', busy ? 'warn' : 'ok'),
      el('span', { class: 'faint', text: 'idle ' + fmtDur(d.gpu_idle_s) }),
    ]),
  ]);

  const rows = (d.chores || []).map(c => {
    /* A chore that ran but decided NOT to act is not a success — showing it
       green would hide the thing worth seeing, such as "the GPU is not
       readable, so a measurement would be invented". */
    const r = c.last_result || {};
    let detail, kind;
    if (c.last_error) { detail = c.last_error; kind = 'error'; }
    else if (!c.runs) { detail = c.skipped_reason || 'has not run yet'; kind = 'pending'; }
    else if (r.skipped || r.error) { detail = r.skipped || r.error; kind = 'pending'; }
    else { detail = choreSummary(c) || 'done'; kind = 'ok'; }
    return [
      el('span', { text: c.name.replace(/_/g, ' ') }),
      statusTag(kind === 'error' ? 'error' : kind === 'pending' ? 'timeout' : 'ok'),
      /* 'timeout' renders as the neutral amber tag — "it ran, it chose not to act" */
      el('span', { class: 'dim', text: detail, title: c.description || '' }),
      el('span', { class: 'faint nowrap',
        text: c.once ? (c.runs ? 'once · done' : 'once') : (c.runs + '×') }),
      el('span', { class: 'faint nowrap', text: c.runs ? fmtAgo(c.last_run) : '—' }),
    ];
  });

  return el('div', { class: 'card' }, [
    head,
    el('p', { class: 'dim', style: 'margin:6px 0 12px', text:
      busy
        ? 'Chores are paused because the card is in use — by your requests, or '
        + 'by another process such as your video system. They resume on their own.'
        : 'Chores only run on an idle GPU, so your requests and your video '
        + 'system always come first.' }),
    rows.length
      ? table(['Chore', '', 'Last outcome', 'Runs', 'When'], rows)
      : empty('✧', 'No chores enabled', 'Every chore is switched off in config.'),
    el('details', { style: 'margin-top:12px' }, [
      el('summary', { class: 'faint', text: 'What the autopilot will never do' }),
      el('ul', { class: 'dim', style: 'margin:8px 0 0 18px' },
        (d.will_never_do || []).map(t => el('li', { text: t }))),
    ]),
  ]);
}

function choreSummary(c) {
  const r = c.last_result;
  if (!r || typeof r !== 'object') return '';
  if (r.skipped) return r.skipped;
  if (r.error) return r.error;
  if (r.model) return 'measured ' + r.model
    + (r.remaining ? ' — ' + r.remaining + ' still to measure' : ' — all done');
  if (r.changed) return 'switched on: ' + Object.keys(r.changed).join(', ');
  if (r.added) return 'found ' + r.added.join(', ');
  if (r.verdict) return r.verdict;
  if (r.completed) return 'evaluation finished — see the Eval panel';
  if (r.interactions !== undefined)
    return r.interactions + ' interactions, ' + r.promoted + ' promoted';
  if (r.workspaces_swept !== undefined)
    return r.workspaces_swept + ' workspace(s) expired';
  if (r.done) return 'nothing left to do';
  if (r.note) return r.note;
  return '';
}

function fmtAgo(ts) {
  if (!ts) return '—';
  const s = Date.now() / 1000 - ts;
  if (s < 90) return 'just now';
  if (s < 5400) return Math.round(s / 60) + ' min ago';
  if (s < 172800) return Math.round(s / 3600) + ' h ago';
  return Math.round(s / 86400) + ' d ago';
}

function fmtDur(s) {
  if (s === null || s === undefined) return '—';
  if (s < 90) return Math.round(s) + 's';
  if (s < 5400) return Math.round(s / 60) + ' min';
  return (s / 3600).toFixed(1) + ' h';
}

PANELS.settings = async function () {
  const main = $('#main');
  main.replaceChildren(el('h1', { text: 'Settings' }), skeleton(4));

  let cfg;
  try { cfg = await api('/v1/config'); }
  catch (e) { main.replaceChildren(el('h1', { text: 'Settings' }), empty('✦', 'Could not load config', e.message)); return; }

  main.replaceChildren(el('h1', { text: 'Settings' }),
    el('p', { class: 'sub', text:
      'Edited here, a config is validated by actually loading it, the previous '
      + 'version is backed up, and an invalid file is refused. ' + (cfg.note || '') }),
    await autopilotCard(),
    el('h2', { text: 'Configuration', style: 'margin:22px 0 10px' }));

  const names = Object.keys(cfg.files || {});
  const tabs = el('div', { class: 'row', style: 'margin-bottom:12px' });
  const area = el('textarea', { rows: '26', id: 'cfgtext', spellcheck: 'false' });
  let current = names[0];

  function load(name) {
    current = name;
    area.value = cfg.files[name] || '';
    $$('.cfgtab', tabs).forEach(b => b.classList.toggle('primary', b.dataset.n === name));
  }
  for (const n of names) {
    tabs.append(el('button', { class: 'btn sm cfgtab', 'data-n': n, text: n,
      onclick: () => load(n) }));
  }

  const out = el('div', { id: 'cfgout', style: 'margin-top:12px' });
  main.append(tabs, el('div', { class: 'card' }, [area,
    el('div', { class: 'row', style: 'margin-top:11px' }, [
      el('button', { class: 'btn primary', text: 'Validate and save', onclick: async ev => {
        ev.target.disabled = true;
        out.replaceChildren();
        try {
          const r = await api('/v1/config', { method: 'POST',
            body: JSON.stringify({ file: current, content: area.value }) });
          toast(`Saved. ${r.note}`, 'ok');
          out.append(el('div', { class: 'card' }, [
            el('div', { class: 'row' }, [tag('✓ valid', 'ok'),
              el('span', { class: 'dim', text: `backup: ${r.backup}` })]),
            r.restart_required ? el('div', { class: 'row', style: 'margin-top:9px' },
              [tag('! restart needed', 'warn'),
                el('span', { class: 'dim', text: 'bash restart.sh' })]) : null,
            r.diff?.length ? el('pre', { style: 'margin-top:10px', text: r.diff.join('\n') }) : null,
          ]));
        } catch (e) {
          const d = e.body?.detail;
          out.append(el('div', { class: 'card', style: 'border-color:rgba(248,81,73,.35)' }, [
            el('div', { class: 'row' }, [tag('✕ rejected', 'bad'),
              el('span', { class: 'dim', text: 'nothing was written' })]),
            el('pre', { style: 'margin-top:9px',
              text: typeof d === 'object' ? (d.error || JSON.stringify(d, null, 2)) : String(d || e.message) }),
          ]));
        }
        ev.target.disabled = false;
      } }),
      el('button', { class: 'btn sm', text: 'Reload from disk',
        onclick: () => PANELS.settings() }),
      el('span', { class: 'faint dim', text: cfg.dir }),
    ]),
  ]), out);
  load(current);
  main.append(foot());
};

/* 10 ── LOGS ────────────────────────────────────────────────────────── */
PANELS.logs = async function () {
  const main = $('#main');
  main.replaceChildren(el('h1', { text: 'Logs' }),
    el('p', { class: 'sub', text:
      'Structured and already redacted: keys, tokens and credentials are masked '
      + 'on the way in, not on the way out.' }), skeleton(5));

  const levelSel = el('select', { style: 'max-width:150px' },
    ['', 'ERROR', 'WARNING', 'INFO', 'DEBUG'].map(l =>
      el('option', { value: l, text: l || 'all levels' })));
  const ridInp = el('input', { type: 'text', placeholder: 'filter by request id…',
    style: 'max-width:220px' });
  const box = el('div', { class: 'card', style: 'padding:0' });

  async function refresh() {
    try {
      const q = new URLSearchParams({ n: '250' });
      if (levelSel.value) q.set('level', levelSel.value);
      if (ridInp.value.trim()) q.set('request_id', ridInp.value.trim());
      const d = await api(`/v1/logs?${q}`);
      box.replaceChildren();
      if (!(d.lines || []).length) {
        box.append(el('div', { class: 'empty' }, [
          el('div', { class: 'ic', text: '▤' }),
          el('div', { class: 't', text: 'Nothing matching' }),
          el('div', { class: 'd', text: d.note || 'Try a different filter.' }),
        ]));
        return;
      }
      box.append(table(['Time', 'Level', 'Logger', 'Message'], d.lines.map(l => [
        el('span', { class: 'mono-cell faint nowrap', text: (l.ts || '').replace('T', ' ') }),
        statusTag((l.level || '').toLowerCase() === 'error' ? 'error'
          : (l.level || '').toLowerCase() === 'warning' ? 'timeout' : 'ok'),
        el('span', { class: 'mono-cell faint', text: l.logger || '' }),
        el('span', { class: 'dim', text: l.msg || l.raw || '' }),
      ])));
    } catch (e) {
      box.replaceChildren(el('div', { class: 'empty' },
        el('div', { class: 'd', text: e.message })));
    }
  }
  levelSel.addEventListener('change', refresh);
  ridInp.addEventListener('input', () => { clearTimeout(ridInp._t); ridInp._t = setTimeout(refresh, 300); });

  main.replaceChildren(el('h1', { text: 'Logs' }),
    el('p', { class: 'sub', text:
      'Structured and already redacted: keys, tokens and credentials are masked '
      + 'on the way in, not on the way out.' }),
    el('div', { class: 'row', style: 'margin-bottom:12px' }, [
      levelSel, ridInp,
      el('button', { class: 'btn sm', text: 'Refresh', onclick: refresh }),
    ]),
    box, foot());
  refresh();
};

/* ── navigation ──────────────────────────────────────────────────────── */
/* ── STORY STUDIO: characters that stay the same + long Urdu videos ──────── */
const stFile = (rel, dl) => `/v1/studio/file?path=${encodeURIComponent(rel)}${dl ? '&download=true' : ''}`;
const ST_LABEL = {
  draft: 'starting', drawing: 'drawing', choose: 'choose a picture', picked: 'picture chosen',
  posing: 'drawing poses', review: 'check the poses', training: 'training', ready: 'ready',
  planning: 'writing', planned: 'ready to make', rendering: 'making video', assembling: 'joining',
  paused: 'paused', done: 'done', failed: 'failed', new: 'to do', pictures: 'check the pictures',
};
function stTag(s) {
  const kind = { ready: 'ok', done: 'ok', failed: 'bad', paused: 'warn', choose: 'warn', review: 'warn', pictures: 'warn',
    planned: 'info', picked: 'info' }[s] || 'info';
  return tag(ST_LABEL[s] || s, kind);
}
// Form fields survive the page's live refresh: their text is kept in S.stF.
S.stF = S.stF || {};
function keep(node, key) {
  if (S.stF[key] !== undefined) node.value = S.stF[key];
  node.addEventListener(node.tagName === 'SELECT' ? 'change' : 'input', () => { S.stF[key] = node.value; });
  return node;
}
function forget(prefix) { for (const k of Object.keys(S.stF)) if (k.startsWith(prefix)) delete S.stF[k]; }
// GPU time in plain words: "about 45 min", "about 10 h 30 min".
function stTime(min) {
  min = Math.max(1, Math.round(min || 0));
  if (min < 60) return `about ${min} min`;
  const h = Math.floor(min / 60), m = Math.round((min % 60) / 5) * 5;
  return `about ${h} h${m ? ` ${m} min` : ''}`;
}
function stEnds(min) {
  const d = new Date(Date.now() + Math.max(1, min) * 60000);
  const sameDay = d.toDateString() === new Date().toDateString();
  return d.toLocaleString([], sameDay ? { hour: '2-digit', minute: '2-digit' }
    : { weekday: 'short', hour: '2-digit', minute: '2-digit' });
}
// Before the scenes exist: the planner makes one scene per ~8 s of voice,
// a scene of ~8 s needs 2 clips of 5 s.
function stPlanEstimate(st, minutes, quality, render, motion, withChars) {
  const sp = ((st.speed || {})[render] || {})[quality]
    || { clip_s: 240, picture_s: 20, refresh_share: 0.6, join_s: 5, measured: false };
  const per = st.seconds_per_scene || 8;
  const scenes = Math.max(3, Math.min(st.max_scenes || 200, Math.round(minutes * 60 / per)));
  const clipsPer = Math.min(3, Math.ceil((per + 0.2) / 5));
  // in Mix about half the scenes are usually talking / scenery: a still picture with a slow zoom
  const moving = motion === 'mix' ? Math.round(scenes / 2) : scenes;
  const clips = moving * clipsPer;
  const refresh = withChars ? moving * (clipsPer - 1) * sp.picture_s * sp.refresh_share : 0;
  // two GPUs: two scenes render at the same time
  const gpus = Math.max(1, st.gpus || 1);
  const min = ((clips * sp.clip_s + scenes * sp.picture_s + refresh) / gpus + scenes * sp.join_s) / 60;
  return { scenes, clips, still: scenes - moving, min, measured: sp.measured, videoMin: scenes * per / 60 };
}
function stMeter(pct) {
  return el('div', { class: 'meter', style: 'height:8px;margin-top:10px' },
    [el('i', { class: 'used', style: `width:${Math.max(2, Math.min(100, pct || 0))}%` })]);
}

// Story Studio shows itself again every few seconds while something works (a download, a render).
// That refresh ('silent') is built off-screen and swapped in at once, so there is no skeleton
// flash and the page keeps its scroll position. A click or a visit (no argument) still starts
// with the skeleton, as before.
PANELS.story = async function (how) {
  const live = $('#main');
  const gen = S.stGen = (S.stGen || 0) + 1;
  if (how !== 'silent') {
    live.replaceChildren(el('h1', { text: 'Story Studio' }), skeleton(3));
    return storyBuild(live, live);
  }
  const stage = el('div');
  await storyBuild(live, stage);
  if (gen !== S.stGen || S.panel !== 'story' || !document.body.contains(live) || !stage.firstChild) return;
  const a = document.activeElement;
  if (a && live.contains(a) && /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName)) return;   // the user started typing meanwhile
  swapInPlace(live, stage);
};

// `live` is the page; `main` is where the view is built (the page itself, or an off-screen stage).
async function storyBuild(live, main) {
  clearTimeout(S.stPoll);
  let st, chars, stories;
  try {
    st = await api('/v1/studio/status');
    [chars, stories] = st.installed
      ? await Promise.all([api('/v1/studio/characters'), api('/v1/studio/stories')])
      : [{ characters: [] }, { stories: [] }];
  } catch (e) {
    if (main !== live) {                // a blip while refreshing: keep the page, look again soon
      S.stPoll = setTimeout(() => {
        if (S.panel === 'story' && document.body.contains(live)) PANELS.story('silent'); }, 6000);
      return;
    }
    main.replaceChildren(el('h1', { text: 'Story Studio' }), empty('▶', 'Could not load', e.message)); return;
  }
  if (!document.body.contains(live)) return;
  S.stChars = chars.characters || [];

  // Live refresh while something works — but never while the user is typing.
  const again = ms => { clearTimeout(S.stPoll); S.stPoll = setTimeout(() => {
    if (S.panel !== 'story' || !document.body.contains(live)) return;
    const a = document.activeElement;
    if (S.hidden || (a && live.contains(a) && /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName))) { again(ms); return; }
    PANELS.story('silent'); }, ms); };

  main.replaceChildren(el('h1', { text: 'Story Studio' }),
    el('p', { class: 'sub', text: 'Make your own characters once, then long Urdu cartoon videos where they '
      + 'always look the same. Everything runs on the GPU server, step by step, and is saved as it goes.' }));

  // ── setup ──
  if (!st.installed || (st.setup || {}).status === 'running') {
    const s = st.setup || {};
    if (s.status === 'running') {
      main.append(el('div', { class: 'card vcard' }, [
        el('div', { class: 'spread' }, [el('strong', { text: 'Setting up Story Studio on the GPU server' }),
          el('button', { class: 'btn danger sm', text: 'Cancel', onclick: async () => {
            try { await api('/v1/studio/setup/cancel', { method: 'POST' }); } catch (e) { toast(e.message, 'bad'); } } })]),
        stMeter(s.progress),
        el('div', { class: 'spread', style: 'margin-top:8px' }, [el('span', { class: 'dim', text: s.message || 'working…' }),
          el('span', { class: 'mono dim', text: `${s.progress || 0}%` })]),
        videoLog(st.log, false)]));
      again(3000); stLockedPreview(main, st, 'running'); return;
    }
    const failed = ['failed', 'interrupted', 'cancelled'].includes(s.status);
    main.append(el('div', { class: 'card vhero' }, [
      el('div', { class: 'vhero-ic', html: FILM_SVG }),
      el('div', { class: 'vhero-txt' }, [
        el('h3', { text: failed ? 'Story Studio setup did not finish' : 'Turn on Story Studio' }),
        el('p', { class: 'dim', text: failed ? (s.error || s.message || 'See the server output below.')
          : 'Adds a picture model (SDXL), character consistency (IP-Adapter + LoRA training), an Urdu '
            + 'voice and video joining — about 20 GB, 15–30 minutes. Needs the video engine from Video Studio first.' }),
        st.video_installed ? null : el('p', { class: 'faint dim', style: 'margin-top:6px',
          text: 'First set up video in Video Studio — Story Studio builds on it.' }),
        st.supported ? null : el('p', { class: 'faint dim', style: 'margin-top:6px', text: st.unsupported_reason }),
        el('p', { class: 'faint dim', style: 'margin-top:6px',
          text: 'The Urdu voice (Meta MMS-TTS) is licensed for non-commercial use only.' }),
        el('div', { class: 'row', style: 'margin-top:14px' }, [
          el('button', { class: 'btn primary', text: failed ? 'Try again (resumes)' : 'Setup Story Studio',
            disabled: !st.supported || !st.video_installed, onclick: async ev => {
              ev.target.disabled = true;
              try { await api('/v1/studio/setup', { method: 'POST' }); toast('Story Studio setup started', 'ok'); }
              catch (e) { toast(e.message, 'bad'); }
              PANELS.story();
            } }),
          st.video_installed ? null : el('button', { class: 'btn', text: 'Open Video Studio', onclick: () => go('media') }),
        ]),
      ]),
      failed ? videoLog(st.log, true) : null]));
    stLockedPreview(main, st, 'missing'); return;
  }

  // ── status bar ──
  main.append(el('div', { class: 'vengine', style: 'margin-bottom:14px' }, [
    el('span', { class: `led ${st.engine_running ? 'ok' : 'bad'}` }),
    el('span', { text: st.engine_running ? 'Video engine running' : 'Video engine is off — turn it on in Video Studio' }),
    st.busy ? el('span', { class: 'faint dim', text: `· GPU busy: ${st.busy}` }) : null,
    st.engine_running ? null : el('button', { class: 'btn sm', style: 'margin-left:auto', text: 'Open Video Studio', onclick: () => go('media') }),
  ]));

  if (!st.smart_ready) {
    main.append(el('div', { class: 'card vcard', style: 'margin-bottom:14px' }, [
      el('strong', { text: 'Update available: Fast HD mode' }),
      el('p', { class: 'dim', style: 'margin:6px 0 10px', text: 'Makes long videos 2–3 times faster in sharp 1080p '
        + '(an upscaler + frame interpolation, about 100 MB, a few minutes). Your characters and stories stay.' }),
      el('button', { class: 'btn primary sm', text: 'Update Story Studio', onclick: async () => {
        try { await api('/v1/studio/setup', { method: 'POST' }); toast('Updating Story Studio…', 'ok'); }
        catch (e) { toast(e.message, 'bad'); }
        PANELS.story(); } })]));
  }
  // ── Best quality (Wan 2.2 14B) add-on ──
  const best = st.best || {};
  const bs = best.setup || {};
  const bestRunning = bs.status === 'running';
  if (bestRunning) {
    main.append(el('div', { class: 'card vcard', style: 'margin-bottom:14px' }, [
      el('div', { class: 'spread' }, [el('strong', { text: 'Adding Best quality (Wan 2.2 14B)' }),
        el('button', { class: 'btn danger sm', text: 'Cancel', onclick: async () => {
          try { await api('/v1/studio/best/setup/cancel', { method: 'POST' }); } catch (e) { toast(e.message, 'bad'); }
          PANELS.story(); } })]),
      stMeter(bs.progress),
      el('div', { class: 'spread', style: 'margin-top:8px' }, [el('span', { class: 'dim', text: bs.message || 'working…' }),
        el('span', { class: 'mono dim', text: `${bs.progress || 0}%` })])]));
  } else if (!best.installed && S.stBestHide !== true) {
    const failed = ['failed', 'interrupted', 'cancelled'].includes(bs.status);
    main.append(el('div', { class: 'card vcard', style: 'margin-bottom:14px' }, [
      el('strong', { text: failed ? 'Best quality did not finish installing' : 'Optional: Best quality (Wan 2.2 14B)' }),
      el('p', { class: 'dim', style: 'margin:6px 0 10px', text: failed ? (bs.error || bs.message || 'See the server log.')
        : 'The bigger Wan model: clearly better motion, detail and faces, made at 720p and delivered in 1080p. '
          + 'With its 4-step speed-up it takes about 1.5–2 times as long as Fast HD. Download about 31 GB '
          + '(keep ~35 GB of disk free), 15–40 minutes.' }),
      el('div', { class: 'row' }, [
        el('button', { class: 'btn primary sm', text: failed ? 'Try again (resumes)' : 'Add Best quality (~31 GB)', onclick: async () => {
          try { await api('/v1/studio/best/setup', { method: 'POST' }); toast('Downloading Best quality…', 'ok'); }
          catch (e) { toast(e.message, 'bad'); }
          PANELS.story(); } }),
        el('button', { class: 'btn sm', text: 'Not now', onclick: () => { S.stBestHide = true; PANELS.story(); } })])]));
  }
  S.stTab = S.stTab || 'characters';
  const tabs = segPicker([['characters', `Characters (${S.stChars.length})`], ['stories', `Stories (${(stories.stories || []).length})`]],
    S.stTab, v => { S.stTab = v; S.stStory = null; PANELS.story(); });
  main.append(el('div', { style: 'margin-bottom:14px' }, tabs.node));

  const body = el('div');
  main.append(body, foot());
  let working;
  if (S.stTab === 'characters') working = renderCharacters(body, st);
  else if (S.stStory) {
    try { working = await renderStory(body, S.stStory, st, main !== live); }
    catch (e) {                         // a blip while refreshing: keep the page, look again soon
      main.replaceChildren();
      S.stPoll = setTimeout(() => {
        if (S.panel === 'story' && document.body.contains(live)) PANELS.story('silent'); }, 6000);
      return;
    }
  }
  else working = renderStories(body, stories.stories || [], st);
  if (working || st.busy || bestRunning) again(4000);
}

// Before setup: show the whole studio (tabs + forms) so the user sees what is
// coming, but locked — every control is disabled until the setup finishes, and
// the page reloads itself into the working studio once it does.
function stLockedPreview(main, st, why) {
  S.stTab = S.stTab || 'characters';
  S.stStory = null;
  const tabs = segPicker([['characters', 'Characters (0)'], ['stories', 'Stories (0)']],
    S.stTab, v => { S.stTab = v; PANELS.story(); });
  const body = el('div', { class: 'vlocked' });
  main.append(el('div', { class: 'vengine', style: 'margin:14px 0' }, [
    el('span', { class: 'led warn' }),
    el('span', { text: why === 'running'
      ? 'Setting up — this studio unlocks by itself when the setup above reaches 100%'
      : 'Locked — press Setup Story Studio above first, then everything below works' })]),
    el('div', { style: 'margin-bottom:14px' }, tabs.node), body, foot());
  if (S.stTab === 'characters') renderCharacters(body, st);
  else renderStories(body, [], st);
  body.querySelectorAll('button, input, select, textarea').forEach(x => { x.disabled = true; });
}

function renderCharacters(body, st) {
  const name = keep(el('input', { placeholder: 'Name, e.g. Ali', maxlength: '40' }), 'c:name');
  const desc = el('textarea', { rows: '3', class: 'vprompt', maxlength: '400',
    placeholder: 'What does the character look like? e.g. a 10 year old boy, curly black hair, big brown eyes, blue shirt, red sneakers, always smiling' });
  keep(desc, 'c:desc');
  const style = keep(el('select', {}, Object.keys(STYLE_NAMES).map(k => el('option', { value: k, text: STYLE_NAMES[k] }))), 'c:style');
  const create = el('button', { class: 'btn primary', text: 'Create character', onclick: async () => {
    if (!name.value.trim() || !desc.value.trim()) { toast('Give the character a name and describe the look.', 'bad'); return; }
    create.disabled = true;
    try {
      const c = await api('/v1/studio/characters', { method: 'POST',
        body: JSON.stringify({ name: name.value, description: desc.value, style: style.value }) });
      S.stOpen = c.id; forget('c:'); toast(`Drawing ${c.name}…`, 'ok'); PANELS.story();
    } catch (e) { toast(e.message, 'bad'); create.disabled = false; }
  } });
  body.append(el('div', { class: 'card vcard' }, [
    el('strong', { text: 'New character' }),
    el('div', { class: 'faint dim', text: 'Describe the look in detail — hair, clothes, colours. The same words are used for every picture.' }),
    el('div', { class: 'vopts', style: 'margin-top:10px' }, [
      el('div', {}, [el('label', { class: 'vlabel', text: 'Name' }), name]),
      el('div', {}, [el('label', { class: 'vlabel', text: 'Style' }), style])]),
    el('label', { class: 'vlabel', text: 'Look' }), desc,
    el('div', { class: 'row', style: 'margin-top:12px' }, [create, el('span', { class: 'faint dim',
      text: 'Steps: 4 pictures → you pick one → 16 poses → you check them → training (~15–30 min).' })]),
  ]));

  let working = false;
  for (const c of S.stChars) {
    working = working || c.working;
    body.append(characterCard(c));
  }
  if (!S.stChars.length) body.append(el('div', { class: 'card' }, el('div', { class: 'dim muted', text: 'No characters yet.' })));
  return working;
}

const STYLE_NAMES = { cartoon: '2D cartoon', pixar: '3D animated', anime: 'Anime', storybook: 'Storybook', realistic: 'Realistic' };

function characterCard(c) {
  const open = S.stOpen === c.id || c.working || ['choose', 'review'].includes(c.status);
  const act = async (action, payload, msg) => {
    try { await api(`/v1/studio/characters/${c.id}/${action}`, { method: 'POST', body: JSON.stringify(payload || {}) });
      if (msg) toast(msg, 'ok'); }
    catch (e) { toast(e.message, 'bad'); }
    PANELS.story();
  };
  const thumb = c.master ? el('img', { class: 'stthumb', src: stFile(`characters/${c.id}/${c.master}`), alt: c.name }) : el('div', { class: 'stthumb ph' });
  const head = el('div', { class: 'spread', style: 'cursor:pointer', onclick: () => { S.stOpen = open ? null : c.id; PANELS.story(); } }, [
    el('div', { class: 'row' }, [thumb, el('div', {}, [el('strong', { text: c.name }),
      el('div', { class: 'faint dim', text: `${STYLE_NAMES[c.style] || c.style} · ${c.description}`.slice(0, 120) })])]),
    stTag(c.working ? (c.status === 'draft' ? 'drawing' : c.status) : c.status)]);
  const kids = [head];
  if (c.error) kids.push(el('div', { class: 'sterr', text: c.error }));
  if (c.working || ['drawing', 'posing', 'training'].includes(c.status)) {
    kids.push(stMeter(c.progress), el('div', { class: 'faint dim', style: 'margin-top:6px', text: c.message || 'working…' }));
  }
  if (open && !c.working) {
    if (c.status === 'choose' || (c.status === 'draft' && c.candidates.length)) {
      kids.push(el('p', { class: 'dim', style: 'margin-top:10px', text: 'Click the picture that looks right. It becomes the character\'s face for everything.' }),
        el('div', { class: 'stgrid' }, c.candidates.map(f => el('img', { src: stFile(`characters/${c.id}/${f}`), alt: '',
          class: 'stpick', onclick: () => act('pick', { file: f }, 'Picture chosen') }))),
        el('div', { class: 'row', style: 'margin-top:10px' }, [el('button', { class: 'btn', text: 'Draw 4 more', onclick: () => act('more', {}, 'Drawing 4 more…') })]));
    } else if (c.status === 'picked') {
      kids.push(el('div', { class: 'row', style: 'margin-top:12px' }, [
        el('button', { class: 'btn primary', text: 'Next: draw 16 poses', onclick: () => act('poses', {}, 'Drawing poses…') }),
        el('button', { class: 'btn', text: 'Choose another picture', onclick: () => act('more', {}, 'Drawing 4 more…') })]));
    } else if (c.status === 'review') {
      const used = c.dataset.filter(d => d.use).length;
      kids.push(el('p', { class: 'dim', style: 'margin-top:10px', text: `Click a picture to leave it out if it does not look like ${c.name}. ${used} of ${c.dataset.length} will be used (at least 8).` }),
        el('div', { class: 'stgrid' }, c.dataset.map(d => el('div', { class: `stpose ${d.use ? '' : 'off'}`, title: d.pose,
          onclick: () => act('toggle', { file: d.file, use: !d.use }) }, [el('img', { src: stFile(`characters/${c.id}/${d.file}`), alt: d.pose }),
          el('span', { text: d.use ? '✓' : '✕' })]))),
        el('div', { class: 'row', style: 'margin-top:12px' }, [
          el('button', { class: 'btn primary', text: 'Train character (15–30 min)', disabled: used < 8, onclick: () => act('train', {}, 'Training started') }),
          el('button', { class: 'btn', text: 'Draw the poses again', onclick: () => act('poses', {}, 'Drawing poses…') })]));
    } else if (c.status === 'ready') {
      kids.push(el('p', { class: 'dim', style: 'margin-top:10px', text: `${c.name} is trained. Choose ${c.name} when you make a story, and write the name in scenes.` }));
    } else if (c.status === 'draft') {
      kids.push(el('div', { class: 'row', style: 'margin-top:10px' }, [el('button', { class: 'btn primary', text: 'Draw pictures', onclick: () => act('more', {}, 'Drawing…') })]));
    }
    kids.push(el('div', { class: 'row', style: 'margin-top:12px' }, [el('button', { class: 'btn danger sm', text: 'Delete character', onclick: async () => {
      if (!confirm(`Delete ${c.name} and everything trained for it?`)) return;
      try { await api(`/v1/studio/characters/${c.id}`, { method: 'DELETE' }); } catch (e) { toast(e.message, 'bad'); }
      PANELS.story(); } })]));
  }
  return el('div', { class: 'card stcard' }, kids);
}

function renderStories(body, stories, st) {
  const ready = S.stChars.filter(c => c.status === 'ready');
  const title = keep(el('input', { placeholder: 'Title, e.g. Ali aur jadui patang', maxlength: '80' }), 's:title');
  const mode = segPicker([['idea', 'Write it for me (from an idea)'], ['script', 'I have my own Urdu script']], S.stMode || 'idea', v => {
    S.stMode = v; idea.hidden = v !== 'idea'; script.hidden = v !== 'script'; });
  const idea = el('textarea', { rows: '3', class: 'vprompt', placeholder: 'The idea, e.g. Ali finds a magic kite that takes him to a village in the clouds, where he helps a lost bird find its home.' });
  keep(idea, 's:idea');
  const script = el('textarea', { rows: '8', class: 'vprompt', dir: 'rtl', lang: 'ur',
    placeholder: 'اپنی کہانی یہاں لکھیں — ہر پیراگراف ایک منظر بنے گا' });
  keep(script, 's:script');
  idea.hidden = (S.stMode || 'idea') !== 'idea'; script.hidden = !idea.hidden;
  const picked = new Set((S.stF['s:picked'] || []).filter(id => ready.some(c => c.id === id)));
  const charPick = ready.length
    ? el('div', { class: 'row', style: 'flex-wrap:wrap;gap:8px' }, ready.map(c => {
        const b = el('button', { type: 'button', class: picked.has(c.id) ? 'stchip on' : 'stchip', onclick: () => {
          picked.has(c.id) ? picked.delete(c.id) : picked.add(c.id); b.classList.toggle('on'); S.stF['s:picked'] = [...picked]; showEst(); } },
          [el('img', { src: stFile(`characters/${c.id}/${c.master}`), alt: '' }), el('span', { text: c.name })]);
        return b; }))
    : el('div', { class: 'faint dim', text: 'No trained characters yet — train one in the Characters tab for the same look in every scene. You can still make a story without.' });
  const minutes = keep(el('input', { type: 'number', min: '0.5', max: '30', step: '0.5', value: '2', style: 'max-width:110px' }), 's:minutes');
  const style = keep(el('select', {}, Object.keys(STYLE_NAMES).map(k => el('option', { value: k, text: STYLE_NAMES[k] }))), 's:style');
  const shape = segPicker([['landscape', 'Landscape'], ['portrait', 'Portrait'], ['square', 'Square']], S.stF['s:shape'] || 'landscape', v => { S.stF['s:shape'] = v; });
  const quality = segPicker([['fast', 'Fast'], ['standard', 'Normal'], ['high', 'Best']], S.stF['s:quality'] || 'standard', v => { S.stF['s:quality'] = v; showEst(); });
  if (S.stF['s:render'] === 'best' && !(st.best || {}).installed) S.stF['s:render'] = 'smart';
  const render = segPicker([['smart', 'Fast HD 1080p (recommended)'],
    ...((st.best || {}).installed ? [['best', 'Best quality (14B, slower)']] : []),
    ['full', 'Original 720p (slow)']], S.stF['s:render'] || 'smart', v => { S.stF['s:render'] = v; showEst(); });
  const motion = segPicker([['all', 'Animate every scene'], ['mix', 'Mix: animate action only (fastest)']], S.stF['s:motion'] || 'all', v => { S.stF['s:motion'] = v; showEst(); });
  const est = el('div', { class: 'stest' });
  const showEst = () => {
    const m = Math.max(0.5, Math.min(30, Number(minutes.value) || 2));
    const e = stPlanEstimate(st, m, S.stF['s:quality'] || 'standard', S.stF['s:render'] || 'smart',
      S.stF['s:motion'] || 'all', picked.size > 0);
    const capped = e.videoMin + 0.05 < m;
    est.replaceChildren(
      el('strong', { text: `${stTime(e.min)} on the GPU` }),
      el('span', { text: ` · ${e.scenes} scenes · ${e.clips} clips${e.still ? ` · ~${e.still} still scenes` : ''} · if started now, ready around ${stEnds(e.min)}` }),
      el('div', { class: 'faint dim', style: 'margin-top:4px', text: (e.measured
        ? 'Based on the real speed of your GPU from earlier videos.'
        : 'A first guess — after the first clips are made, the times use your GPU\'s real speed.')
        + (capped ? ` One story holds at most ${e.scenes} scenes (~${Math.round(e.videoMin)} min) — make a longer film as two parts.` : '')
        + ' The exact length follows the Urdu voice.' }));
  };
  minutes.addEventListener('input', showEst);
  showEst();
  const make = el('button', { class: 'btn primary', text: 'Write the scenes', onclick: async () => {
    const body = { title: title.value, minutes: Number(minutes.value) || 2, style: style.value,
      shape: shape.value, quality: quality.value, render: render.value, motion: motion.value,
      characters: [...picked] };
    if ((S.stMode || 'idea') === 'idea') body.idea = idea.value; else body.script = script.value;
    if (!(body.idea || body.script || '').trim()) { toast('Write the idea or paste your script first.', 'bad'); return; }
    make.disabled = true;
    try { const s = await api('/v1/studio/stories', { method: 'POST', body: JSON.stringify(body) });
      S.stStory = s.id; forget('s:'); toast('Writing the scenes…', 'ok'); PANELS.story(); }
    catch (e) { toast(e.message, 'bad'); make.disabled = false; }
  } });
  body.append(el('div', { class: 'card vcard' }, [
    el('strong', { text: 'New story' }),
    el('div', { class: 'vopts', style: 'margin-top:10px' }, [el('div', {}, [el('label', { class: 'vlabel', text: 'Title' }), title])]),
    el('div', { style: 'margin-top:10px' }, mode.node), idea, script,
    el('label', { class: 'vlabel', text: 'Characters in this story' }), charPick,
    el('div', { class: 'vopts' }, [
      el('div', {}, [el('label', { class: 'vlabel', text: 'Length (minutes)' }), minutes]),
      el('div', {}, [el('label', { class: 'vlabel', text: 'Style' }), style]),
      el('div', {}, [el('label', { class: 'vlabel', text: 'Shape' }), shape.node]),
      el('div', {}, [el('label', { class: 'vlabel', text: 'Quality' }), quality.node])]),
    el('label', { class: 'vlabel', text: 'Speed' }), render.node,
    el('label', { class: 'vlabel', text: 'Animation' }), motion.node,
    (st.best || {}).installed ? null : el('div', { class: 'faint dim', style: 'margin-top:4px', text: 'Best quality (Wan 2.2 14B) appears here once you add it above.' }),
    el('div', { class: 'faint dim', style: 'margin-top:6px', text: 'Fast HD makes each clip small and fast, then sharpens it to 1080p and '
      + 'smooths the motion (a little calmer than Original). Between clips the faces are refreshed from the '
      + 'character\'s training. Mix: talking and scenery scenes become the picture with a slow camera zoom.' }),
    est,
    el('div', { class: 'row', style: 'margin-top:14px' }, [make, el('span', { class: 'faint dim',
      text: 'Next: the scenes are written (you can edit them) → the pictures are drawn (you check them) → the video is made.' })]),
  ]));
  let working = false;
  for (const s of stories) {
    working = working || s.working;
    body.append(el('div', { class: 'card stcard', style: 'cursor:pointer', onclick: () => { S.stStory = s.id; PANELS.story(); } }, [
      el('div', { class: 'spread' }, [el('div', {}, [el('strong', { text: s.title }),
        el('div', { class: 'faint dim', text: `${s.done_scenes}/${s.scene_count} scenes · ${s.minutes} min · ${STYLE_NAMES[s.style] || s.style}`
          + (s.status !== 'done' && s.scene_count ? ` · ${stTime(s.minutes_left)} left` + (s.working ? ` · ready around ${stEnds(s.minutes_left)}` : '') : '') })]),
        stTag(s.status)]),
      s.working ? stMeter(s.progress) : null,
      s.message ? el('div', { class: 'faint dim', style: 'margin-top:6px', text: s.message }) : null,
      s.error ? el('div', { class: 'sterr', text: s.error }) : null]));
  }
  if (!stories.length) body.append(el('div', { class: 'card' }, el('div', { class: 'dim muted', text: 'No stories yet.' })));
  return working;
}

async function renderStory(body, sid, st, silent) {
  let s;
  try { s = await api(`/v1/studio/stories/${sid}`); }
  catch (e) {
    // a background refresh must not throw the user out of the story because of one network blip:
    // only "this story does not exist" (404) closes it
    if (silent && e.status !== 404) throw e;
    S.stStory = null; body.append(empty('▶', 'Story not found', e.message)); return false; }
  const call = async (action, payload, msg, onOk) => {
    try { await api(`/v1/studio/stories/${sid}/${action}`, { method: 'POST', body: JSON.stringify(payload || {}) });
      if (onOk) onOk(); if (msg) toast(msg, 'ok'); }
    catch (e) { toast(e.message, 'bad'); }
    PANELS.story();
  };
  const busy = s.working;
  const canRender = !busy && s.scenes.length && st.engine_running && s.status !== 'planning';
  const doneN = s.scenes.filter(x => x.status === 'done').length;
  const missingPics = s.scenes.filter(x => x.status !== 'done' && !x.keyframe).length;
  const label = s.status === 'done' ? 'Make again (changed scenes)'
    : (doneN || s.scenes.some(x => (x.clips || []).length) ? 'Continue' : 'Make the video (step 2 of 2)');
  const start = (stage, msg) => call('render', { stage }, msg);
  const startButtons = missingPics
    ? [el('button', { class: 'btn primary', text: s.scenes.some(x => x.keyframe) ? 'Make the missing pictures' : 'Make the pictures (step 1 of 2)',
         disabled: !canRender, onclick: () => start('pictures', 'Drawing the pictures…') }),
       el('button', { class: 'btn', text: s.status === 'pictures' ? 'Skip the check: make the video' : 'Make everything without checking', disabled: !canRender,
         onclick: () => start('all', 'Started on the GPU server') })]
    : [el('button', { class: 'btn primary', text: label, disabled: !canRender, onclick: () => start('all', 'Started on the GPU server') })];
  body.append(el('div', { class: 'card vcard' }, [
    el('div', { class: 'spread' }, [
      el('div', { class: 'row' }, [el('button', { class: 'btn sm', text: '← Stories', onclick: () => { S.stStory = null; PANELS.story(); } }),
        el('strong', { text: s.title })]),
      stTag(s.status)]),
    el('div', { class: 'faint dim', style: 'margin-top:8px',
      text: `${doneN}/${s.scenes.length} scenes done · video ≈ ${s.estimate.video_minutes} min · ${STYLE_NAMES[s.style] || s.style} · ${s.shape}`
        + ` · ${{ smart: 'Fast HD 1080p', best: 'Best quality 1080p' }[s.render] || '720p'}${s.motion === 'mix' ? ` · Mix (${s.estimate.still_scenes} still)` : ''}` }),
    s.status === 'pictures' ? el('div', { class: 'stest', text: 'Step 1 is done: look at every picture below. If a face or a scene looks wrong, '
      + 'press New picture (or change the Picture text and Save). When all look right, press Make the video.' }) : null,
    s.scenes.length && s.status !== 'done' ? el('div', { class: 'stest' }, [
      el('strong', { text: doneN || busy ? `${stTime(s.estimate.minutes_left)} left` : `${stTime(s.estimate.minutes_total)} on the GPU` }),
      el('span', { text: ` · ${s.estimate.clips_left} of ${s.estimate.clips_total} clips to make · `
        + (busy ? `ready around ${stEnds(s.estimate.minutes_left)}` : `if started now, ready around ${stEnds(s.estimate.minutes_left)}`) }),
      el('div', { class: 'faint dim', style: 'margin-top:4px', text: s.estimate.measured
        ? 'Measured from your GPU\'s real speed.' : 'First guess — it becomes exact once the first clips are made.' })]) : null,
    busy || s.status === 'rendering' ? stMeter(s.progress) : null,
    s.message && s.status !== 'pictures' ? el('div', { class: 'dim', style: 'margin-top:8px', text: s.message }) : null,
    s.error ? el('div', { class: 'sterr', text: s.error }) : null,
    el('div', { class: 'row', style: 'margin-top:12px' }, [
      ...(busy ? [el('button', { class: 'btn', text: 'Pause', onclick: () => call('pause', {}, 'Pausing after the current step…') })]
        : startButtons),
      st.engine_running ? null : el('span', { class: 'faint dim', text: 'Turn the video engine on in Video Studio first.' }),
      el('button', { class: 'btn danger sm', style: 'margin-left:auto', text: 'Delete story', onclick: async () => {
        if (!confirm('Delete this story and all its scenes?')) return;
        try { await api(`/v1/studio/stories/${sid}`, { method: 'DELETE' }); } catch (e) { toast(e.message, 'bad'); }
        S.stStory = null; PANELS.story(); } }),
    ]),
    s.final ? el('div', { style: 'margin-top:16px' }, [
      el('video', { src: stFile(`stories/${sid}/${s.final}`), controls: '', class: 'vresult' }),
      el('div', { class: 'row', style: 'margin-top:10px' }, [
        el('a', { class: 'btn primary sm', href: stFile(`stories/${sid}/${s.final}`, true), download: s.final, text: 'Download video' }),
        s.srt ? el('a', { class: 'btn sm', href: stFile(`stories/${sid}/${s.srt}`, true), download: s.srt, text: 'Download Urdu subtitles (.srt)' }) : null])]) : null,
  ]));
  for (const x of s.scenes) {
    const narr = el('textarea', { rows: '2', class: 'vprompt', dir: 'rtl', lang: 'ur', disabled: busy });
    narr.value = x.narration || ''; keep(narr, `e:${sid}:${x.n}:n`);
    const vis = el('textarea', { rows: '2', class: 'vprompt', disabled: busy });
    vis.value = x.visual || ''; keep(vis, `e:${sid}:${x.n}:v`);
    const media = x.video ? el('video', { src: stFile(`stories/${sid}/${x.video}`), controls: '', preload: 'none', class: 'stscene-media',
        poster: x.keyframe ? stFile(`stories/${sid}/${x.keyframe}`) : null })
      : x.keyframe ? el('img', { src: stFile(`stories/${sid}/${x.keyframe}`), class: 'stscene-media', alt: '' }) : null;
    body.append(el('div', { class: 'card stscene' }, [
      el('div', { class: 'spread' }, [el('strong', { text: `Scene ${x.n}` }),
        el('div', { class: 'row' }, [x.seconds ? el('span', { class: 'faint dim', text: `${x.seconds.toFixed(1)} s voice` }) : null, stTag(x.status)])]),
      el('div', { class: 'stscene-row' }, [
        media,
        el('div', { style: 'flex:1;min-width:0' }, [
          el('label', { class: 'vlabel', text: 'Narration (Urdu)' }), narr,
          el('label', { class: 'vlabel', text: 'Picture (English, use character names)' }), vis])]),
      x.error ? el('div', { class: 'sterr', text: x.error }) : null,
      busy ? null : el('div', { class: 'row', style: 'margin-top:10px' }, [
        el('button', { class: 'btn sm', text: 'Save changes', onclick: () => call('scene', { n: x.n, narration: narr.value, visual: vis.value }, 'Saved', () => forget(`e:${sid}:${x.n}:`)) }),
        x.status === 'done' ? el('button', { class: 'btn sm', text: 'Remake this scene', onclick: () => call('redo', { n: x.n, new_picture: true }, 'Will be remade on Continue') }) : null,
        x.status !== 'done' && x.keyframe ? el('button', { class: 'btn sm', text: 'New picture', onclick: () => call('redo', { n: x.n, new_picture: true }, 'A new picture will be drawn') }) : null,
        s.motion === 'mix' ? el('label', { class: 'row faint', style: 'gap:6px;cursor:pointer' }, [
          el('input', { type: 'checkbox', checked: x.moving !== false, onchange: e => call('scene', { n: x.n, moving: e.target.checked },
            e.target.checked ? 'This scene will be animated' : 'This scene will be a still picture with a slow zoom') }),
          el('span', { text: 'Animate' })]) : null,
        el('button', { class: 'btn danger sm', text: 'Delete scene', onclick: () => { if (confirm(`Delete scene ${x.n}?`)) call('delete-scene', { n: x.n }); } })]),
    ]));
  }
  return busy || s.status === 'planning';
}

/* 0 ── DASHBOARD (overview) ─────────────────────────────────────────── */
// A front page made only of what the other pages already read: the same
// /health, /v1/models, /v1/jobs and /v1/media calls. No new endpoints, and a
// value that cannot be read shows "—", like everywhere else.
const HOME_IC = {
  models: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="m12 2.8 8.2 4.6v9.2L12 21.2l-8.2-4.6V7.4z"/><path d="M3.8 7.4 12 12l8.2-4.6M12 12v9.2"/></svg>',
  video: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.6v14.8a.9.9 0 0 0 1.4.8l11.3-7.4a.9.9 0 0 0 0-1.6L8.4 3.8a.9.9 0 0 0-1.4.8z"/></svg>',
  gpu: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M13.6 2 4.5 13.4h6.2L9.6 22l9.9-12.2h-6.4z"/></svg>',
  jobs: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="m6.5 12.5 3.6 3.6 7.4-8"/></svg>',
};
const HOME_TILES = [
  ['chat', 'Chat', 'Talk to your local models', 'c-blue'],
  ['agent', 'Agent', 'Plan and run multi-step tasks', 'c-cyan'],
  ['build', 'Build Studio', 'Turn a description into a project', 'c-violet'],
  ['media', 'Video Studio', 'Text or photo to video', 'c-purple'],
  ['story', 'Story Studio', 'Characters and Urdu cartoon stories', 'c-pink'],
  ['models', 'Model Hub', 'Install and manage models', 'c-green'],
];

function kpi(tone, icon, label, value, note, panel) {
  return el('button', { class: `kpi ${tone}`, type: 'button', onclick: () => go(panel) }, [
    el('span', { class: 'kic', html: HOME_IC[icon] }),
    el('span', { class: 'kbody' }, [
      el('span', { class: 'kl', text: label }),
      el('span', { class: 'kv num', text: value }),
    ]),
    note ? el('span', { class: 'kd', text: note }) : null,
  ]);
}

function homeHero(version) {
  return el('div', { class: 'hhero' }, [
    el('div', { class: 'hwelcome' }, [
      el('span', { class: 'wave', text: '👋' }),
      el('div', {}, [
        el('h1', { text: 'Welcome back!' }),
        el('p', { class: 'sub', text: 'Your AI powerhouse is ready. Explore, create and innovate with BOSS AI.' }),
      ]),
    ]),
    el('div', { class: 'hbanner' }, [
      el('span', { class: 'rocket', text: '🚀' }),
      el('div', {}, [
        el('div', { class: 't' }, [document.createTextNode('BOSS AI '), el('b', { text: 'V2' })]),
        el('div', { class: 'd', text: 'Smarter • Faster • More Powerful' }),
        el('div', { class: 'v faint', text: version ? `v${version}` : '' }),
      ]),
      el('span', { class: 'aichip', text: 'AI' }),
    ]),
  ]);
}

PANELS.home = async function () {
  const main = $('#main');
  main.replaceChildren(homeHero(S.health?.version), skeleton(2));

  const [h, mods, jb, media] = await Promise.all([
    api('/health').catch(() => null),
    api('/v1/models').catch(() => null),
    api('/v1/jobs').catch(() => null),
    api('/v1/media').catch(() => null),
  ]);
  if (!main.isConnected) return;           // the user already moved on
  if (h) S.health = h;

  const g = h?.checks?.gpu || {};
  const o = h?.checks?.ollama || {};
  const models = mods ? (mods.models || mods.data || []) : null;
  const jobs = jb ? (jb.jobs || []) : null;
  const running = jobs ? jobs.filter(j => j.status === 'running').length : null;
  const queued = jobs ? jobs.filter(j => j.status === 'queued').length : null;
  const videos = media ? (media.items || []).filter(i => /\.(mp4|webm|mov|gif)$/i.test(i.name || i.path || '')).length : null;
  const vramPct = g.available && g.vram_total_mb
    ? Math.round((g.vram_total_mb - g.vram_free_mb) / g.vram_total_mb * 100) : null;

  main.replaceChildren(homeHero(h?.version),
    el('div', { class: 'kpis' }, [
      kpi('k-blue', 'models', 'Total Models', models ? String(models.length) : DASH, null, 'models'),
      kpi('k-purple', 'video', 'Videos Generated', videos === null ? DASH : String(videos), null, 'media'),
      kpi('k-green', 'gpu', 'GPU Usage', vramPct === null ? DASH : `${vramPct}%`,
        g.available
          ? (((g.name || '') + (g.cards_capped ? ` · ${g.video_cards} of ${g.gpu_count} GPUs in use` : '')) || null)
          : 'no GPU found', 'gpu'),
      kpi('k-orange', 'jobs', 'Active Jobs', running === null ? DASH : String(running),
        queued ? `${queued} queued` : null, 'jobs'),
    ]));

  // quick launch: every tile opens an existing page
  main.append(el('section', { class: 'hsection' }, [
    el('div', { class: 'hs-head' }, [
      el('div', {}, [el('div', { class: 'hs-t', text: 'Studios & tools' }),
        el('div', { class: 'hs-d', text: 'Jump straight into any part of BOSS AI' })]),
      el('button', { class: 'btn primary sm', type: 'button', text: 'Open chat', onclick: () => go('chat') }),
    ]),
    el('div', { class: 'tiles' }, HOME_TILES.map(([p, t, d, c]) => {
      const ic = $(`.navitem[data-panel="${p}"] .ic svg`);
      return el('button', { class: `tile ${c}`, type: 'button', onclick: () => go(p) }, [
        el('span', { class: 'tic', html: ic ? ic.outerHTML : '' }),
        el('span', { class: 'tt', text: t }),
        el('span', { class: 'td', text: d }),
      ]);
    })),
  ]));

  const recent = (jobs || []).slice(0, 5);
  const kindLed = s => ({ done: 'ok', running: 'info', queued: '', failed: 'bad', cancelled: 'warn' }[s] ?? '');
  main.append(el('div', { class: 'hcols' }, [
    el('div', { class: 'card hpanel' }, [
      el('div', { class: 'spread hp-head' }, [
        el('div', { class: 'hp-t', text: 'Recent Activity' }),
        el('a', { class: 'viewall', href: '#jobs', text: 'View all →' }),
      ]),
      recent.length
        ? el('div', { class: 'alist' }, recent.map(j => el('div', { class: 'arow' }, [
            el('span', { class: `led ${kindLed(j.status)}` }),
            el('span', { class: 'at', text: `${j.kind || 'job'} · ${j.status}` }),
            el('span', { class: 'aw faint', text: j.created_at ? ago(j.created_at) : dur(j.elapsed_s) }),
          ])))
        : el('div', { class: 'faint dim', style: 'padding:6px 0', text: jobs ? 'No jobs yet — videos, agent runs and builds show up here.' : 'Could not load jobs.' }),
    ]),
    el('div', { class: 'card hpanel' }, [
      el('div', { class: 'spread hp-head' }, [
        el('div', { class: 'hp-t', text: 'System Status' }),
        el('a', { class: 'viewall', href: '#gpu', text: 'View all →' }),
      ]),
      el('div', { class: 'alist' }, [
        el('div', { class: 'arow' }, [led(h ? (o.reachable ? 'ok' : 'bad') : ''),
          el('span', { class: 'at', text: 'Ollama' }),
          el('span', { class: `tag ${h ? (o.reachable ? 'ok' : 'bad') : ''}`, text: h ? (o.reachable ? 'Online' : 'Offline') : DASH })]),
        el('div', { class: 'arow' }, [led(g.available ? 'ok' : (g.degraded ? 'warn' : '')),
          el('span', { class: 'at', text: g.available ? (g.name || 'GPU') : 'GPU' }),
          el('span', { class: 'aw faint num', text: g.available ? `${gb(g.vram_total_mb - g.vram_free_mb)} / ${gb(g.vram_total_mb)} GB` : 'not available' })]),
        el('div', { class: 'arow' }, [led('ok'),
          el('span', { class: 'at', text: 'Version' }),
          el('span', { class: 'aw faint num', text: h?.version ? `v${h.version} · up ${dur(h.uptime_s)}` : DASH })]),
      ]),
    ]),
  ]), foot());
};

function go(panel) {
  if (!PANELS[panel]) panel = 'home';
  S.panel = panel;
  location.hash = panel;
  $$('.navitem').forEach(a => a.classList.toggle('active', a.dataset.panel === panel));
  const ht = $('#htitle'), lbl = $(`.navitem[data-panel="${panel}"] .lbl`);
  if (ht) ht.textContent = lbl ? lbl.textContent : panel;
  // Each visit gets a fresh <main>. A slow panel that was left before its data
  // arrived still holds the old (now detached) node, so it can no longer
  // paint itself over the page the user moved on to.
  const old = $('#main');
  if (old) { const fresh = old.cloneNode(false); old.replaceWith(fresh); }
  PANELS[panel]();
}

/* ── live header + polling ───────────────────────────────────────────── */
async function refreshHeader() {
  if (S.hidden) return;
  try {
    const h = await api('/health');
    S.health = h;
    const o = h.checks?.ollama || {};
    $('#p-ollama-led').className = `led ${o.reachable ? 'ok' : 'bad'}`;
    $('#nf-version').textContent = `v${h.version}`;
    $('#nf-uptime').textContent = `up ${dur(h.uptime_s)}`;
    const g = h.checks?.gpu || {};
    $('#p-gpu-led').className = `led ${g.available ? 'ok' : (g.degraded ? 'warn' : '')}`;
    $('#p-gpu').textContent = g.available
      ? `${gb(g.vram_total_mb - g.vram_free_mb)}/${gb(g.vram_total_mb)} GB`
      : DASH;
    const vb = $('#vc-bar');
    if (vb) {
      $('#vc-led').className = $('#p-gpu-led').className;
      if (g.available && g.vram_total_mb) {
        const used = g.vram_total_mb - g.vram_free_mb;
        vb.style.width = `${Math.min(100, Math.max(0, used / g.vram_total_mb * 100)).toFixed(1)}%`;
        $('#vc-val').textContent = `${gb(used)} / ${gb(g.vram_total_mb)} GB`;
        $('#vc-name').textContent = g.name || 'GPU';
        $('#vc-sub').textContent = `VRAM · ${gb(g.vram_free_mb)} GB free`;
      } else {
        vb.style.width = '0';
        $('#vc-val').textContent = DASH;
        $('#vc-sub').textContent = g.degraded ? 'VRAM · GPU degraded' : 'VRAM · no GPU found';
      }
    }
  } catch { /* the gate handles auth; a blip is not worth a toast */ }
  try {
    const j = await api('/v1/jobs');
    const jobs = j.jobs || [];
    const q = jobs.filter(x => x.status === 'queued').length;
    const a = jobs.filter(x => x.status === 'running').length;
    $('#p-queue').textContent = String(q);
    $('#p-jobs').textContent = String(a);
    $('#nb-jobs').textContent = String(q + a);
  } catch { /* ignore */ }
  try {
    // the sidebar count: every piece of background work, not only queue jobs
    const b = await api('/v1/background?light=1');
    $('#nb-jobs').textContent = String((b.working || []).length);
  } catch { /* ignore */ }
}

function startEvents() {
  if (S.es) { S.es.close(); S.es = null; }
  // EventSource cannot set headers, so the metrics stream is polled instead.
  // One extra request every couple of seconds is cheaper than reworking auth.
  const tick = async () => {
    if (S.hidden) return;
    try {
      const m = await api('/v1/metrics');
      S.metrics = m;
      S.hist = (m.history || []).slice(-60);
      $('#nb-models').textContent = String((m.models || []).length);
      if (S.panel === 'gpu') PANELS.gpu('silent');
    } catch { /* ignore */ }
  };
  S.timers.push(setInterval(tick, 4000));
  tick();
}

/* ── command palette ─────────────────────────────────────────────────── */
const COMMANDS = [
  ...Object.keys(PANELS).map(p => ({ label: `Go to ${p}`, run: () => go(p), ic: '→' })),
  { label: 'Re-discover models', ic: '↻', run: async () => {
    await api('/v1/models/rediscover', { method: 'POST' }); toast('Re-discovered.', 'ok'); } },
  { label: 'Re-probe multimodal runtimes', ic: '↻', run: async () => {
    await api('/v1/multimodal/probe', { method: 'POST' }); toast('Re-probed.', 'ok'); } },
  { label: 'Re-probe the agent sandbox', ic: '↻', run: async () => {
    await api('/v1/agent/probe', { method: 'POST' }); toast('Re-probed.', 'ok'); } },
  { label: 'Clear the response cache', ic: '⌫', run: async () => {
    const r = await api('/v1/cache/clear', { method: 'POST' });
    toast(`Cleared ${JSON.stringify(r.cleared)}`, 'ok'); } },
  { label: 'Toggle theme', ic: '◐', run: toggleTheme },
  { label: 'Forget my API key', ic: '⌫', run: () => {
    localStorage.removeItem('boss_key'); location.reload(); } },
  { label: 'Sign out', ic: '⎋', run: async () => {
    try { await fetch('/auth/logout', { method: 'POST', credentials: 'same-origin',
      headers: { 'X-Requested-With': 'boss-dashboard' } }); } catch {}
    location.reload(); } },
];
let cmdSel = 0, cmdList = [];
function openCmd() {
  $('#cmdk').classList.add('open');
  $('#cmdinput').value = ''; $('#cmdinput').focus();
  renderCmd('');
}
function closeCmd() { $('#cmdk').classList.remove('open'); }
function renderCmd(q) {
  q = q.toLowerCase();
  cmdList = COMMANDS.filter(c => c.label.toLowerCase().includes(q));
  cmdSel = 0;
  const box = $('#cmdres');
  box.replaceChildren(...cmdList.map((c, i) => el('div', {
    class: i === cmdSel ? 'sel' : '',
    onclick: () => { closeCmd(); Promise.resolve(c.run()).catch(e => toast(e.message, 'bad')); },
  }, [el('span', { text: c.ic }), el('span', { text: c.label })])));
  if (!cmdList.length) box.replaceChildren(el('div', { class: 'faint', text: 'nothing matches' }));
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next;
  localStorage.setItem('boss_theme', next);
  if (PANELS[S.panel]) PANELS[S.panel]();
}

/* ── boot ────────────────────────────────────────────────────────────── */
function boot() {
  const saved = localStorage.getItem('boss_theme');
  if (saved) document.documentElement.dataset.theme = saved;
  $('#p-mode').textContent = (localStorage.getItem('boss_mode') || 'automatic')
    .replace('automatic', 'auto');

  $$('.navitem').forEach(a => a.addEventListener('click', e => {
    e.preventDefault(); go(a.dataset.panel);
  }));
  $$('[data-go]').forEach(b => b.addEventListener('click', () => go(b.dataset.go)));
  $('#burger').addEventListener('click', () => $('#app').classList.toggle('collapsed'));
  $('#themebtn').addEventListener('click', toggleTheme);
  $('#cmdbtn').addEventListener('click', openCmd);
  $('#hsearch')?.addEventListener('click', openCmd);

  document.addEventListener('keydown', e => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openCmd(); return; }
    if (e.key === 'Escape') { closeCmd(); return; }
    if ($('#cmdk').classList.contains('open')) {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        cmdSel = Math.max(0, Math.min(cmdList.length - 1, cmdSel + (e.key === 'ArrowDown' ? 1 : -1)));
        $$('#cmdres div').forEach((d, i) => d.classList.toggle('sel', i === cmdSel));
      } else if (e.key === 'Enter' && cmdList[cmdSel]) {
        e.preventDefault(); closeCmd();
        Promise.resolve(cmdList[cmdSel].run()).catch(err => toast(err.message, 'bad'));
      }
      return;
    }
    const typing = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);
    if (e.key === '/' && !typing) { e.preventDefault(); go('chat');
      setTimeout(() => $('#chatin')?.focus(), 60); }
  });
  $('#cmdinput').addEventListener('input', e => renderCmd(e.target.value));

  // pause everything when the tab is hidden: no point animating a chart
  // nobody is looking at, on a machine whose CPU the GPU work needs
  document.addEventListener('visibilitychange', () => {
    S.hidden = document.hidden;
    if (!S.hidden) { refreshHeader(); }
  });

  window.addEventListener('hashchange', () => {
    const p = location.hash.slice(1) || 'home';
    if (p !== S.panel) go(p);
  });
  go(location.hash.slice(1) || 'home');
  refreshHeader();
  S.timers.push(setInterval(refreshHeader, 6000));
  startEvents();
}

$('#gatego').addEventListener('click', () => tryConnect($('#gatekey').value));
$('#gatekey').addEventListener('keydown', e => {
  if (e.key === 'Enter') tryConnect($('#gatekey').value);
});
if (window.BOSS_SESSION) {
  // signed in with username + password: the session cookie authenticates every call
  $('#gate').style.display = 'none';
  $('#app').hidden = false;
  boot();
} else if (S.key) tryConnect(S.key); else { $('#gatekey').focus(); }
