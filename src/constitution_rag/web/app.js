// Anuchhed web UI. Plain JavaScript, no build step.
// All text from the API (including model output) is inserted as text nodes via
// h(), never as HTML, so an answer cannot inject markup.
'use strict';

const app = document.getElementById('app');
const state = {
  meta: null,
  contents: null,
  exchanges: [],        // current chat: [{question, standalone, rewritten, response, error, loading}]
  chatId: null,         // current chat id (server-side; the URL is #/chat/<id>)
  chats: [],            // this browser's chats, most recent first
  selected: null,       // {exchange, provisionId, quote}
  provisionCache: new Map(),
};

// Anonymous id for this browser: chats are stored on the server under it. No account or login.
function userId() {
  let id = null;
  try { id = localStorage.getItem('anuchhed-user'); } catch (e) { /* storage blocked */ }
  if (!id) {
    id = (crypto.randomUUID && crypto.randomUUID()) || `u-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
    try { localStorage.setItem('anuchhed-user', id); } catch (e) { /* stays for this page only */ }
  }
  return id;
}
const USER = userId();
async function loadChats() {
  try { state.chats = await getJSON(`/api/chats?user_id=${encodeURIComponent(USER)}`); } catch (e) { state.chats = []; }
  return state.chats;
}
function exchangesFrom(messages) {
  return messages.filter((m) => m.role === 'assistant').map((m) => ({
    question: m.question, standalone: m.standalone, rewritten: m.rewritten, response: m.response, error: null, loading: false,
  }));
}
async function openChat(id) {
  if (state.chatId === id && state.exchanges.length) return true;
  try {
    const d = await getJSON(`/api/chats/${encodeURIComponent(id)}?user_id=${encodeURIComponent(USER)}`);
    state.chatId = id;
    state.exchanges = exchangesFrom(d.messages);
    state.selected = null;
    return true;
  } catch (e) {
    return false;
  }
}

// ---------- helpers ----------
function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2).toLowerCase(), v);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}
const svg = (paths, size = 16, width = 2) => {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  s.setAttribute('width', size); s.setAttribute('height', size); s.setAttribute('viewBox', '0 0 24 24');
  s.setAttribute('fill', 'none'); s.setAttribute('stroke', 'currentColor'); s.setAttribute('stroke-width', width);
  s.setAttribute('stroke-linecap', 'round'); s.setAttribute('stroke-linejoin', 'round'); s.setAttribute('aria-hidden', 'true');
  for (const d of paths) { const p = document.createElementNS('http://www.w3.org/2000/svg', 'path'); p.setAttribute('d', d); s.append(p); }
  return s;
};
const ICON = {
  check: () => svg(['M5 12l5 5 9-10'], 14, 2.4),
  arrow: () => svg(['M5 12h14', 'M13 6l6 6-6 6']),
  close: () => svg(['M6 6l12 12M18 6L6 18'], 18),
  warn: () => svg(['M12 9v4', 'M12 17h.01', 'M10.3 3.9L2 18a2 2 0 0 0 1.7 3h16.6a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z']),
  ext: () => svg(['M14 4h6v6', 'M20 4l-9 9', 'M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5'], 14),
  copy: () => svg(['M9 9h11v11H9z', 'M5 15V5a1 1 0 0 1 1-1h10'], 18),
  down: () => svg(['M12 5v14', 'M5 12l7 7 7-7']),
};
async function getJSON(url, opts) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error((await res.text()) || res.statusText);
  return res.json();
}
async function provision(id) {
  if (!state.provisionCache.has(id)) state.provisionCache.set(id, getJSON(`/api/provisions/${encodeURIComponent(id)}`));
  return state.provisionCache.get(id);
}
function findNode(tree, id) {
  if (tree.id === id) return tree;
  for (const c of tree.children) { const f = findNode(c, id); if (f) return f; }
  return null;
}
function parentOf(tree, id, parent = null) {
  if (tree.id === id) return parent;
  for (const c of tree.children) { const f = parentOf(c, id, tree); if (f !== undefined) return f; }
  return undefined;
}
function subtreeText(node) {
  const lines = [];
  (function walk(n) { if (n.text) lines.push(n.text); n.children.forEach(walk); })(node);
  return lines.join('\n');
}
// Highlight `quote` inside `text`, tolerating amendment brackets and spacing.
function highlighted(text, quote) {
  if (!quote) return [text];
  const norm = (s) => s.replace(/[\[\]]/g, '').replace(/[“”]/g, '"').replace(/\s+/g, ' ');
  let t = text, i = t.toLowerCase().indexOf(quote.toLowerCase());
  if (i < 0) { t = norm(text); i = t.toLowerCase().indexOf(norm(quote).toLowerCase()); }
  if (i < 0) return [text];
  const q = t.slice(i, i + norm(quote).length);
  return [t.slice(0, i), h('mark', {}, q), t.slice(i + q.length)];
}
function statusClass(src) {
  if (!src) return 'pill-grey';
  if (src.status === 'omitted') return 'pill-grey';
  if (src.has_pending || (src.status_label || '').includes('not yet in force')) return 'pill-pending';
  if (src.amended) return 'pill-amber';
  return 'pill-ok';
}
async function copyText(text, btn) {
  try { await navigator.clipboard.writeText(text); if (btn) { const old = btn.getAttribute('aria-label'); btn.setAttribute('aria-label', 'Copied'); setTimeout(() => btn.setAttribute('aria-label', old), 1500); } }
  catch (e) { /* clipboard unavailable; ignore */ }
}

// ---------- routing ----------
function route() {
  const hash = location.hash || '#/';
  document.querySelectorAll('.mainnav a').forEach((a) => a.classList.remove('active'));
  if (hash.startsWith('#/provision/')) {
    document.querySelector('[data-nav="browse"]').classList.add('active');
    renderProvisionPage(decodeURIComponent(hash.slice('#/provision/'.length)));
  } else if (hash.startsWith('#/about')) {
    document.querySelector('[data-nav="about"]').classList.add('active');
    renderAbout();
  } else if (hash.startsWith('#/chat/')) {
    document.querySelector('[data-nav="ask"]').classList.add('active');
    const id = decodeURIComponent(hash.slice('#/chat/'.length));
    openChat(id).then((ok) => { if (ok) renderChat(); else { location.hash = '#/'; } });
  } else {
    document.querySelector('[data-nav="ask"]').classList.add('active');
    renderHome();
  }
  closeSheet();
}
window.addEventListener('hashchange', route);

// ---------- home ----------
const EXAMPLES = [
  ['Fundamental Rights', 'Is education a fundamental right?'],
  ['Look up a provision', 'What does Article 19(1)(a) say?'],
  ['Amendments', 'What did the 106th Amendment add?'],
  ['Schedules', 'Is police a Union or State subject?'],
  ['Comparisons', 'How do Articles 32 and 226 differ?'],
  ['Emergencies', 'What kinds of emergency can be declared?'],
];
function renderHome() {
  const input = h('input', { id: 'q', type: 'text', placeholder: 'e.g. Is education a fundamental right?', autocomplete: 'off', maxlength: 1000 });
  const form = h('form', { class: 'askform', onsubmit: (e) => { e.preventDefault(); if (input.value.trim()) ask(input.value.trim()); } },
    h('label', { for: 'q' }, 'Your question'),
    h('div', { class: 'askbox' }, input, h('button', { type: 'submit', class: 'btn btn-primary' }, 'Ask', ICON.arrow())),
    h('span', { class: 'hint' }, 'Tip: you can also type a reference like “Article 19(1)(a)”, “State List entry 2” or “42nd Amendment”.'));
  app.replaceChildren(h('div', { class: 'home' },
    h('div', {},
      h('h1', {}, 'What would you like to know about the Constitution?'),
      h('p', { class: 'lead' }, 'Every answer cites the exact Article, clause or Schedule entry it comes from. Click a citation to read the official text.')),
    form,
    recentChats(),
    h('section', { class: 'examples', 'aria-labelledby': 'ex' },
      h('h2', { id: 'ex' }, 'Try one of these'),
      h('div', { class: 'example-grid' }, EXAMPLES.map(([tag, q]) =>
        h('button', { type: 'button', class: 'example', onclick: () => ask(q) }, h('small', {}, tag), h('span', {}, q)))))));
  window.scrollTo(0, 0);
  input.focus();
  state.chatId = null;
  state.exchanges = [];
  state.selected = null;
  loadChats().then(() => { const box = document.getElementById('recent'); if (box) box.replaceWith(recentChats()); });
}
function recentChats() {
  const recent = state.chats.slice(0, 5);
  if (!recent.length) return h('span', { id: 'recent' });
  return h('section', { id: 'recent', class: 'examples', 'aria-labelledby': 'rc' },
    h('h2', { id: 'rc' }, 'Your recent chats'),
    h('div', { class: 'recent-list' }, recent.map((c) => h('a', { href: `#/chat/${encodeURIComponent(c.id)}` },
      h('span', {}, c.title), h('small', {}, `${c.message_count / 2} question${c.message_count === 2 ? '' : 's'} · ${when(c.updated_at)}`)))));
}
function when(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  const days = Math.floor((Date.now() - d.getTime()) / 86400000);
  return days < 1 ? 'today' : days < 2 ? 'yesterday' : d.toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
}

// ---------- asking ----------
async function ask(question) {
  const ex = { question, standalone: '', rewritten: false, response: null, error: null, loading: true, started: Date.now() };
  try {
    if (!state.chatId) {
      const chat = await getJSON('/api/chats', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: USER }) });
      state.chatId = chat.id;
      state.exchanges = [];
      state.selected = null;
    }
  } catch (e) {
    ex.error = 'Could not start a new chat. Please try again.';
  }
  const chatId = state.chatId;
  state.exchanges.push(ex);
  const target = `#/chat/${encodeURIComponent(chatId)}`;
  if (location.hash !== target) location.hash = target; else renderChat();
  if (ex.error) { ex.loading = false; renderChat(); return; }
  try {
    const d = await getJSON(`/api/chats/${encodeURIComponent(chatId)}/messages`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: USER, question }) });
    ex.response = d.message.response;
    ex.standalone = d.message.standalone;
    ex.rewritten = d.message.rewritten;
    const i = state.chats.findIndex((c) => c.id === d.chat.id);
    if (i >= 0) state.chats.splice(i, 1);
    state.chats.unshift(d.chat);
    const first = firstCitation(ex.response);
    if (first && window.matchMedia('(min-width: 721px)').matches) state.selected = { exchange: ex, ...first };
  } catch (e) {
    ex.error = 'Something went wrong while answering. Please try again.';
    console.error(e);
  }
  ex.loading = false;
  if (state.chatId === chatId && location.hash === target) renderChat();
}
function firstCitation(r) {
  if (r.claims && r.claims.length) return { provisionId: r.claims[0].citations[0].provision_id, quote: r.claims[0].citations[0].quote };
  if (r.sources && r.sources.length) return { provisionId: r.sources[0].provision_id, quote: '' };
  return null;
}

// ---------- chat ----------
function chatList() {
  const list = h('div', { class: 'chatlist-items' });
  const paint = () => list.replaceChildren(...state.chats.map((c) => {
    const del = h('button', { type: 'button', class: 'chat-del', 'aria-label': `Delete chat: ${c.title}`, title: 'Delete chat',
      onclick: async (e) => {
        const b = e.currentTarget;
        if (b.dataset.armed !== '1') { b.dataset.armed = '1'; b.textContent = 'Delete?'; setTimeout(() => { if (b.isConnected) { b.dataset.armed = ''; b.replaceChildren(ICON.close()); } }, 3000); return; }
        await fetch(`/api/chats/${encodeURIComponent(c.id)}?user_id=${encodeURIComponent(USER)}`, { method: 'DELETE' });
        state.chats = state.chats.filter((x) => x.id !== c.id);
        if (c.id === state.chatId) { location.hash = '#/'; } else paint();
      } }, ICON.close());
    return h('div', { class: `chat-item ${c.id === state.chatId ? 'current' : ''}` },
      h('a', { href: `#/chat/${encodeURIComponent(c.id)}`, 'aria-current': c.id === state.chatId ? 'page' : null }, h('span', {}, c.title), h('small', {}, when(c.updated_at))),
      del);
  }));
  paint();
  if (!state.chats.length) loadChats().then(paint);
  return h('nav', { class: 'chatlist', 'aria-label': 'Your chats' },
    h('a', { class: 'btn btn-secondary newchat', href: '#/' }, '+ New chat'),
    h('h2', {}, 'Your chats'), list,
    h('p', { class: 'hint' }, 'Chats are saved on this server under a random ID kept in this browser. No account needed.'));
}
function renderChat() {
  const conv = h('section', { class: 'conversation', 'aria-label': 'Conversation' });
  for (const ex of state.exchanges) {
    conv.append(h('div', { class: 'qbubble' }, ex.question));
    if (ex.rewritten && ex.standalone) conv.append(h('div', { class: 'interpreted' }, 'Interpreted as: ', h('q', {}, ex.standalone)));
    conv.append(ex.loading ? progressCard(ex) : ex.error ? h('div', { class: 'error', role: 'alert' }, ex.error) : answerCard(ex));
  }
  const input = h('input', { id: 'followup', type: 'text', placeholder: 'Ask a follow-up…', autocomplete: 'off', maxlength: 1000 });
  conv.append(h('form', { class: 'followup', onsubmit: (e) => { e.preventDefault(); if (input.value.trim()) ask(input.value.trim()); } },
    h('label', { for: 'followup', class: 'sr-only' }, 'Ask another question'), input,
    h('button', { type: 'submit', class: 'btn btn-primary', disabled: state.exchanges.some((x) => x.loading) }, 'Ask')));
  const panel = h('aside', { class: 'panel', id: 'panel', 'aria-label': 'Official text of the selected citation', hidden: !state.selected });
  app.replaceChildren(h('div', { class: 'chat' }, chatList(), conv, panel));
  if (state.selected) renderPanel(panel, state.selected);
  const bubbles = conv.querySelectorAll('.qbubble');
  const last = bubbles[bubbles.length - 1];
  if (last) last.scrollIntoView({ block: 'start', behavior: 'smooth' });
  if (!state.exchanges.some((x) => x.loading)) input.focus({ preventScroll: true });
}
function progressCard(ex) {
  const steps = ['Finding relevant provisions', 'Writing the answer', 'Checking citations against the official text'];
  const card = h('article', { class: 'card', 'aria-busy': 'true', 'aria-live': 'polite' });
  const list = h('div', { class: 'progress' });
  card.append(list);
  const paint = () => {
    const t = (Date.now() - ex.started) / 1000;
    const now = t < 1.2 ? 0 : t < 3.5 ? 1 : 2;
    list.replaceChildren(...steps.map((s, i) => h('span', { class: `step ${i < now ? 'done' : i === now ? 'now' : ''}` },
      i < now ? ICON.check() : i === now ? h('span', { class: 'spinner' }) : h('span', { class: 'ring' }), s + (i === now ? '…' : ''))));
  };
  paint();
  const timer = setInterval(() => { if (!ex.loading || !card.isConnected) clearInterval(timer); else paint(); }, 400);
  return card;
}
function chip(ex, cite, source) {
  const sel = state.selected && state.selected.exchange === ex && state.selected.provisionId === cite.provision_id && (state.selected.quote || '') === (cite.quote || '');
  const cls = ['chip'];
  if (source && source.status === 'omitted') cls.push('omitted');
  else if (source && !source.verified) cls.push('unverified');
  else if (source && source.has_pending) cls.push('pending');
  const showDot = source && source.status !== 'omitted' && source.verified && (source.amended || source.has_pending);
  return h('button', { type: 'button', class: cls.join(' '), 'aria-pressed': sel ? 'true' : 'false',
    title: source ? `${source.display_ref} — ${source.heading}` : cite.display_ref,
    onclick: () => select(ex, cite.provision_id, cite.quote) },
    showDot ? h('span', { class: 'dot', 'aria-hidden': 'true' }) : null,
    source && !source.verified ? '! ' : null, cite.display_ref);
}
function select(ex, provisionId, quote) {
  state.selected = { exchange: ex, provisionId, quote: quote || '' };
  renderChat();
  if (window.matchMedia('(max-width: 720px)').matches) openSheet();
}
function answerCard(ex) {
  const r = ex.response;
  const srcById = Object.fromEntries((r.sources || []).map((s) => [s.provision_id, s]));
  const card = h('article', { class: 'card', 'aria-label': 'Answer' });
  const v = r.verification || {};
  const head = h('div', { class: 'card-head' }, h('span', { class: 'eyebrow' }, {
    answer: 'Answer', lookup: 'Official text', not_in_text: 'Not stated in the text', nonexistent: 'No such provision',
    clarify: 'Which one?', decline_advice: 'Can’t advise on your situation', out_of_scope: 'Outside what I cover',
    sources_only: 'Relevant provisions', lookup_only: 'Relevant provisions' }[r.answer_type] || 'Answer'));
  if (v.total) head.append(h('span', { class: 'pill pill-ok' }, ICON.check(), `${v.verified} of ${v.total} statements checked against the official text`));
  card.append(head);
  if (r.summary) card.append(h('p', { class: 'summary' }, r.summary));
  for (const c of r.claims || []) {
    card.append(h('p', { class: 'claim' }, c.text, ' ', c.citations.map((ct) => chip(ex, ct, srcById[ct.provision_id]))));
  }
  if (r.answer_type === 'lookup' && r.sources.length) card.append(lookupBody(ex, r.sources[0]));
  if (r.answer_type === 'clarify') {
    card.append(h('div', { class: 'options' }, r.clarify_options.map((o) =>
      h('button', { type: 'button', class: 'option', onclick: () => ask(o.question) }, h('span', {}, o.label), h('b', {}, o.display_ref)))));
  }
  if (r.notice) card.append(h('div', { class: `notice ${r.answer_type === 'lookup_only' ? 'pending' : ''}` }, ICON.warn(), h('span', {}, r.notice)));
  if (r.sources && r.sources.length && r.answer_type !== 'lookup') {
    const label = r.claims && r.claims.length ? `Sources (${r.sources.length})` : r.answer_type === 'nonexistent' ? 'Did you mean' : 'Closest provisions in the text';
    card.append(h('div', { class: 'sources' }, h('h3', {}, label), r.sources.map((s) => {
      const sel = state.selected && state.selected.exchange === ex && state.selected.provisionId === s.provision_id;
      return h('button', { type: 'button', class: 'source-row', 'aria-pressed': sel ? 'true' : 'false', onclick: () => select(ex, s.provision_id, '') },
        h('span', { class: 'ref' }, s.display_ref), h('span', { class: 'head' }, s.heading),
        h('span', { class: `pill ${statusClass(s)}` }, s.status === 'omitted' ? 'Omitted' : s.has_pending ? 'Pending change' : s.amended ? 'Amended' : 'In force'));
    })));
  }
  const answerText = [r.summary, ...(r.claims || []).map((c) => `${c.text} (${c.citations.map((x) => x.display_ref).join('; ')})`)].filter(Boolean).join('\n');
  const copyBtn = h('button', { type: 'button', class: 'btn btn-icon', 'aria-label': 'Copy answer with citations', onclick: (e) => copyText(answerText, e.currentTarget) }, ICON.copy());
  card.append(h('div', { class: 'card-foot' },
    h('span', {}, `Text as on ${state.meta ? state.meta.edition_human : r.edition} (up to the ${state.meta ? state.meta.latest_amendment + 'th' : ''} Amendment) · Not legal advice`),
    answerText ? copyBtn : null));
  return card;
}
function lookupBody(ex, source) {
  const box = h('div', { class: 'official' }, 'Loading…');
  provision(source.provision_id).then((p) => {
    const node = findNode(p.tree, source.provision_id) || p.tree;
    box.replaceChildren(subtreeText(node) || `${source.display_ref} has been omitted.`);
  }).catch(() => box.replaceChildren('Could not load the text.'));
  return h('div', { style: 'display:flex;flex-direction:column;gap:12px' },
    h('div', {}, h('span', { class: 'crumb' }, source.breadcrumb)),
    h('div', { class: 'ptitle' }, h('span', { class: 'r' }, source.display_ref), h('span', { class: 'h' }, source.heading)),
    h('span', { class: `status ${statusClass(source)}` }, source.status_label),
    box,
    h('div', { class: 'actions' }, h('a', { class: 'btn btn-primary', href: `#/provision/${encodeURIComponent(source.provision_id)}` }, 'Read with amendment history')));
}

// ---------- source panel ----------
async function renderPanel(panel, sel) {
  panel.replaceChildren(h('div', { class: 'panel-head' }, h('span', {}, 'Official text'),
    h('button', { type: 'button', class: 'panel-close', 'aria-label': 'Close source panel', onclick: () => { state.selected = null; closeSheet(); renderChat(); } }, ICON.close())),
  h('div', { class: 'panel-body' }, 'Loading…'));
  let p;
  try { p = await provision(sel.provisionId); } catch (e) { panel.lastChild.replaceChildren('Could not load this provision.'); return; }
  const node = findNode(p.tree, sel.provisionId) || p.tree;
  const parent = parentOf(p.tree, sel.provisionId);
  const src = (sel.exchange && (sel.exchange.response.sources || []).find((s) => s.provision_id === sel.provisionId)) || p.unit;
  const text = subtreeText(node) || `${p.focus_ref} has been omitted.`;
  const events = p.events.filter((e) => e.instrument || e.action.startsWith('pending'));
  const body = h('div', { class: 'panel-body' },
    h('span', { class: 'crumb' }, src.breadcrumb || p.unit.breadcrumb),
    h('h2', { class: 'ptitle' }, h('span', { class: 'r' }, p.focus_ref), h('span', { class: 'h' }, p.unit.heading)),
    h('span', { class: `status ${statusClass(src)}` }, src.status_label),
    h('div', { class: 'official' },
      parent && parent.text && node.id !== p.tree.id ? h('span', { style: 'display:block;margin-bottom:8px;color:#4A535E' }, parent.text) : null,
      ...highlighted(text, sel.quote)),
    sel.quote ? h('span', { class: 'match' }, ICON.check(), 'Highlighted words match the official text exactly') : null,
    events.length ? h('div', { class: 'history' }, h('h3', {}, 'Amendment history (from the official footnotes)'),
      events.slice(0, 6).map((e) => h('p', {}, e.text))) : h('div', { class: 'history' }, h('h3', {}, 'Amendment history'), h('p', {}, 'No amendments recorded.')),
    h('div', { class: 'actions' },
      h('a', { class: 'btn btn-primary', href: `#/provision/${encodeURIComponent(sel.provisionId)}` }, 'Read the full text'),
      p.pdf_url ? h('a', { class: 'btn btn-secondary', href: p.pdf_url, target: '_blank', rel: 'noopener' }, `Official PDF, page ${p.pages[0]}`, ICON.ext()) : null,
      h('button', { type: 'button', class: 'btn btn-secondary', onclick: (e) => copyText(`${p.focus_ref}, Constitution of India (text as on ${state.meta ? state.meta.edition_human : ''})`, e.currentTarget) }, 'Copy citation')));
  panel.replaceChildren(panel.firstChild, body);
}
function openSheet() {
  const b = document.getElementById('sheet-backdrop');
  b.hidden = false;
  b.onclick = () => { state.selected = null; closeSheet(); renderChat(); };
}
function closeSheet() { document.getElementById('sheet-backdrop').hidden = true; }

// ---------- provision reader ----------
async function renderProvisionPage(id) {
  app.replaceChildren(h('div', { class: 'reader' }, h('div', { class: 'doc' }, 'Loading…')));
  let p, contents;
  try { [p, contents] = await Promise.all([provision(id), loadContents()]); }
  catch (e) { app.replaceChildren(h('div', { class: 'reader' }, h('div', { class: 'doc' }, h('h1', {}, 'Not found'), h('p', {}, `There is no provision with the id “${id}”.`)))); return; }
  const unitId = p.tree.id;
  const doc = h('main', { class: 'doc' },
    h('div', { class: 'doc-top' }, h('span', { class: 'crumb' }, p.unit.breadcrumb),
      h('span', { class: 'doc-nav' },
        p.prev ? h('a', { href: `#/provision/${encodeURIComponent(p.prev.id)}` }, `‹ ${p.prev.display_ref}`) : null,
        p.next ? h('a', { href: `#/provision/${encodeURIComponent(p.next.id)}` }, `${p.next.display_ref} ›`) : null)),
    h('h1', {}, h('span', { class: 'r' }, p.unit.display_ref), p.unit.heading ? h('span', { class: 'h' }, p.unit.heading) : null),
    h('div', { class: 'badges' },
      h('span', { class: `pill ${statusClass(p.unit)}` }, p.unit.status_label),
      !p.unit.verified ? h('span', { class: 'pill pill-amber' }, 'Text under verification') : null,
      h('span', { class: 'pill pill-grey' }, `Official PDF page${p.pages[1] > p.pages[0] ? 's' : ''} ${p.pages[0]}${p.pages[1] > p.pages[0] ? '–' + p.pages[1] : ''}`)));
  if (p.focus !== unitId) {
    doc.append(h('div', { class: 'arrived' }, ICON.down(), `You came here from a citation to ${p.focus_ref}. It is highlighted below.`));
  }
  if (p.units.length) {
    doc.append(h('div', { class: 'units-list' }, p.units.map((u) => h('a', { href: `#/provision/${encodeURIComponent(u.id)}` }, h('b', {}, u.display_ref), h('span', {}, u.heading || (u.status === 'omitted' ? 'Omitted' : ''))))));
  }
  const pendingByNode = {};
  for (const e of p.events) if (e.action.startsWith('pending') || e.effect === 'not_in_force') (pendingByNode[e.provision_id] ||= []).push(e);
  const text = h('div', { class: 'text' });
  const renderNode = (n, depth) => {
    const isFocus = n.id === p.focus && p.focus !== unitId;
    const box = h('div', { class: `node ${isFocus ? 'focus' : ''} ${n.status === 'omitted' ? 'omitted' : ''}`, id: `n-${n.id}`, style: depth > 1 ? `margin-left:${Math.min(depth - 1, 3) * 28}px` : null });
    if (n.text) {
      const label = n.id === unitId ? null : n.display_ref.replace(/^Article /, '');
      box.append(h('p', {}, label && ['clause'].includes(n.kind) ? h('a', { class: 'anchor', href: `#/provision/${encodeURIComponent(n.id)}`, 'aria-label': `Link to ${n.display_ref}` }, label) : null, n.text));
    }
    n.children.forEach((c) => box.append(renderNode(c, depth + 1)));
    // After the clause and all its sub-clauses, so the note follows the text it would replace.
    for (const e of pendingByNode[n.id] || []) {
      box.append(h('details', { class: 'pending' }, h('summary', {}, 'Enacted but not in force yet'), h('p', {}, e.text)));
    }
    return box;
  };
  if (p.tree.text || p.tree.children.length) text.append(renderNode(p.tree, 0));
  else if (!p.units.length) text.append(h('p', {}, `${p.unit.display_ref} has been omitted.`));
  doc.append(text);
  const history = p.events.filter((e) => e.instrument || e.action.startsWith('pending'));
  if (history.length) {
    doc.append(h('section', { class: 'history', 'aria-labelledby': 'hist' }, h('h3', { id: 'hist' }, 'Amendment history (from the official footnotes)'),
      h('div', { class: 'events' }, history.map((e) => {
        const pending = e.action.startsWith('pending') || e.effect === 'not_in_force';
        const what = pending ? 'Pending change' : `${e.action.charAt(0).toUpperCase()}${e.action.slice(1)}`;
        const who = e.amendment ? `${e.amendment} Amendment` : '';
        return h('div', { class: `event ${pending ? 'pending' : ''}` }, h('b', {}, [what, who].filter(Boolean).join(' · ') + (e.when ? ` · ${e.when}` : '')), h('span', {}, e.text));
      }))));
  }
  doc.append(h('p', { class: 'hint' }, `Source: ${state.meta ? state.meta.source_title : 'The Constitution of India'}. `,
    p.pdf_url ? h('a', { href: p.pdf_url, target: '_blank', rel: 'noopener' }, `Open the official PDF at page ${p.pages[0]}`) : null));
  app.replaceChildren(h('div', { class: 'reader' }, tocNav(contents, unitId), doc));
  const focus = document.getElementById(`n-${p.focus}`);
  if (focus && p.focus !== unitId) focus.scrollIntoView({ block: 'center' });
  else window.scrollTo(0, 0);
}
async function loadContents() {
  if (!state.contents) state.contents = await getJSON('/api/contents');
  return state.contents;
}
function tocNav(contents, unitId) {
  const results = h('div', { class: 'search-results', 'aria-live': 'polite' });
  const input = h('input', { id: 'find', type: 'text', placeholder: 'e.g. 370, 243ZH, State List 2', autocomplete: 'off' });
  const go = async () => {
    const q = input.value.trim();
    if (!q) return results.replaceChildren();
    const query = /^\d/.test(q) ? `Article ${q}` : q;
    const r = await getJSON(`/api/search?q=${encodeURIComponent(query)}`);
    const missing = r.references.filter((x) => !x.exists);
    results.replaceChildren(...missing.map((m) => h('span', { class: 'hint' }, m.note)),
      ...r.results.slice(0, 6).map((s) => h('a', { href: `#/provision/${encodeURIComponent(s.provision_id)}` }, `${s.display_ref} — ${s.heading}`)));
  };
  const nav = h('nav', { class: 'toc', 'aria-label': 'Contents of the Constitution' },
    h('label', { for: 'find' }, 'Go to a provision'),
    h('form', { onsubmit: (e) => { e.preventDefault(); go(); } }, input), results);
  for (const top of contents) {
    const isCurrent = top.id === unitId || top.units.some((u) => u.id === unitId);
    const title = top.kind === 'preamble' ? 'Preamble' : `${top.display_ref}${top.heading ? ' · ' + titleCase(top.heading) : ''}`;
    if (top.kind === 'preamble') { nav.append(h('a', { href: '#/provision/preamble', style: 'padding:8px 10px;text-decoration:none;font-size:14px' }, 'Preamble')); continue; }
    nav.append(h('details', { open: isCurrent },
      h('summary', {}, title),
      h('div', { class: 'units' }, top.units.map((u) => h('a', { href: `#/provision/${encodeURIComponent(u.id)}`, class: u.status === 'omitted' ? 'omitted' : null, 'aria-current': u.id === unitId ? 'page' : null },
        `${u.display_ref.replace(/^Article /, 'Art. ').replace(/^.*Schedule, /, '')}${u.heading ? ' · ' + u.heading : ''}`)))));
  }
  return nav;
}
function titleCase(s) {
  return s === s.toUpperCase() ? s.toLowerCase().replace(/(^|\s|\[)([a-z])/g, (m, a, b) => a + b.toUpperCase()).replace(/\b(And|Of|The|In|To|For|As|By)\b/g, (w) => w.toLowerCase()).replace(/^./, (c) => c.toUpperCase()) : s;
}

// ---------- about ----------
function renderAbout() {
  const m = state.meta || {};
  app.replaceChildren(h('div', { class: 'about' },
    h('h1', {}, 'About Anuchhed'),
    h('p', {}, 'Anuchhed answers questions about the text of the Constitution of India. It is an independent educational project: it is not legal advice and is not affiliated with the Government of India.'),
    h('h2', {}, 'Source'),
    h('p', {}, `${m.source_title || ''}. The text is current up to the Constitution (One Hundred and Sixth Amendment) Act, 2023. `, m.source_url ? h('a', { href: m.source_url, target: '_blank', rel: 'noopener' }, 'Official PDF') : null),
    h('h2', {}, 'How citations are checked'),
    h('p', {}, 'Every statement must cite a provision that was retrieved for your question. Quoted words are compared with the official text character by character; near misses are replaced by the exact words, and statements that cannot be checked are removed. Citation labels are generated from the database, never written by the model.'),
    h('h2', {}, 'Privacy'),
    h('p', {}, 'Questions are sent to a third-party language model (Google Gemini, with Groq as a fallback) to write the answer, and follow-up questions are sent together with the earlier messages of that chat so they can be understood; on free tiers the provider may use them to improve its services. Please do not include personal information.'),
    h('p', {}, 'Your chats are stored on this server so you can come back to them. They are linked only to a random ID kept in your browser (no account, no name or email). You can delete any chat from the chat list; deleting removes its messages from the server. Clearing your browser data loses access to your chats.')));
}

// ---------- start ----------
getJSON('/api/meta').then((m) => {
  state.meta = m;
  document.getElementById('edition').replaceChildren('Text as on ', h('strong', {}, m.edition_human),
    ` · up to the Constitution (One Hundred and Sixth Amendment) Act, 2023 · Source: Legislative Department, Ministry of Law and Justice`);
}).catch(() => {});
route();
