import 'dotenv/config';
import express from 'express';
import multer from 'multer';
import mammoth from 'mammoth';
import pdf from 'pdf-parse/lib/pdf-parse.js';
import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { fileURLToPath } from 'url';

const dir = path.dirname(fileURLToPath(import.meta.url));
const DATA = path.join(dir, 'data'); fs.mkdirSync(DATA, { recursive: true });
const KEY = process.env.GEMINI_API_KEY;
let MODEL = process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite';
const API = 'https://generativelanguage.googleapis.com/v1beta';
// si el modelo configurado ya no existe, busca uno flash disponible para esta clave
async function pickModel() {
  const r = await fetch(`${API}/models?pageSize=200`, { headers: { 'x-goog-api-key': KEY } });
  const ms = ((await r.json()).models || [])
    .filter(m => m.supportedGenerationMethods?.includes('generateContent') && /flash/.test(m.name) && !/image|tts|live|audio|robot|exp/.test(m.name))
    .map(m => m.name.replace('models/', ''));
  ms.sort((a, b) => (/lite/.test(a) ? 1 : 0) - (/lite/.test(b) ? 1 : 0) || b.localeCompare(a, undefined, { numeric: true }));
  return ms[0];
}
const rd = f => fs.readFileSync(path.join(dir, 'prompts', f), 'utf8');
const system = () => rd('evaluator.md').replace('{{RUBRICA}}', rd('rubrica.md'));

const app = express();
app.use(express.json({ limit: '2mb' }));
app.use(express.static(path.join(dir, 'public')));
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 25e6, files: 5 } });

// ---------- almacenamiento (un JSON por conversación) ----------
const fp = id => path.join(DATA, String(id).replace(/[^\w-]/g, '') + '.json');
const load = id => { try { return JSON.parse(fs.readFileSync(fp(id), 'utf8')); } catch { return null; } };
const save = c => { c.updated = Date.now(); fs.writeFileSync(fp(c.id), JSON.stringify(c)); };
const pub = c => ({ ...c, docs: c.docs.map(({ name, words, size }) => ({ name, words, size })) });

// ---------- extracción de texto ----------
const wc = t => t.split(/\s+/).filter(Boolean).length;
const html2text = h => h
  .replace(/<h([1-6])[^>]*>/g, (_, n) => '\n\n' + '#'.repeat(n) + ' ')
  .replace(/<\/(p|h\d|li|table)>/g, '\n').replace(/<\/t[dh]>/g, ' | ').replace(/<\/tr>/g, '\n')
  .replace(/<li[^>]*>/g, '- ').replace(/<br\s*\/?>/g, '\n').replace(/<[^>]+>/g, '')
  .replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"');

async function extract(f) {
  const name = Buffer.from(f.originalname, 'latin1').toString('utf8');
  const ext = path.extname(name).toLowerCase();
  let text;
  if (ext === '.pdf') text = (await pdf(f.buffer)).text;
  else if (ext === '.docx') text = html2text((await mammoth.convertToHtml({ buffer: f.buffer })).value);
  else if (['.txt', '.md', '.csv'].includes(ext)) text = f.buffer.toString('utf8');
  else throw new Error(`Formato no soportado (${ext}). Usa PDF, DOCX, TXT o MD.`);
  text = text.replace(/\r/g, '').replace(/\n{3,}/g, '\n\n').trim();
  if (!text) throw new Error(`"${name}" no tiene texto legible (¿es un PDF escaneado?).`);
  return { name, text: text.slice(0, 600000), words: wc(text), size: f.size };
}

// ---------- pre-análisis de la rúbrica (heurístico) ----------
const S = [
  ['Introducción', /introducci[oó]n/, 300, 500],
  ['Planteamiento del problema', /(planteamiento|descripci[oó]n|formulaci[oó]n) del problema|problema de investigaci[oó]n/, 500, 800],
  ['Justificación', /justificaci[oó]n/, 300, 500],
  ['Objetivos', /objetivos?( general(es)?)?/, 100, 200],
  ['Alcance y delimitación', /alcances?|delimitaci[oó]n/, 200, 400],
  ['Marco teórico', /marco te[oó]rico|marco conceptual|fundamentos te[oó]ricos/, 1000, 2000],
  ['Estado del arte', /estado del arte|antecedentes|revisi[oó]n de (la )?literatura/, 800, 1500],
  ['Variables o categorías', /variables( o categor[ií]as)?( de an[aá]lisis)?|categor[ií]as de an[aá]lisis/, 200, 400],
  ['Operacionalización', /operacionalizaci[oó]n/, 0, 0],
  ['Referencias bibliográficas', /referencias|bibliograf[ií]a/, 0, 0],
  ['Metodología de investigación', /metodolog[ií]a(?! de desarrollo)( de (la )?investigaci[oó]n)?|dise[ñn]o metodol[oó]gico/, 0, 0],
  ['Metodología de desarrollo', /metodolog[ií]a de desarrollo( tecnol[oó]gico)?|desarrollo tecnol[oó]gico/, 0, 0],
];

function analyze(text) {
  const lines = text.split('\n'), hits = [];
  lines.forEach((l, i) => {
    let t = l.replace(/^#{1,6}\s*/, '').replace(/[*_|]/g, '').trim();
    if (!t || t.length > 90 || /\.{3,}|\s\d+$|[.;,]$/.test(t)) return;
    t = t.replace(/^cap[ií]tulo\s+\w+\s*[.:–-]?\s*/i, '').replace(/^(\d+(\.\d+)*|[ivx]+)[.)–-]?\s+/i, '').toLowerCase();
    if (t.split(/\s+/).length > 12) return;
    const k = S.findIndex(s => new RegExp('^(' + s[1].source + ')').test(t));
    if (k >= 0) hits.push({ k, i });
  });
  // por apartado se elige el encabezado cuyo cuerpo es más largo (evita falsos positivos del índice)
  const best = {};
  hits.forEach((h, j) => {
    const nx = hits.slice(j + 1).find(x => x.k !== h.k);
    const body = lines.slice(h.i + 1, nx ? nx.i : lines.length).join('\n'), w = wc(body);
    if (!best[h.k] || w > best[h.k].w) best[h.k] = { body, w };
  });
  const sections = S.map(([name, , min, max], k) => {
    const b = best[k];
    if (!b) return { name, found: false, words: 0, min, max, status: 'missing', notes: [] };
    const notes = [];
    if (name === 'Objetivos') {
      if (!/general/i.test(b.body)) notes.push('No se detecta objetivo general');
      if (!/espec[ií]fic/i.test(b.body)) notes.push('No se detectan objetivos específicos');
    }
    if (name === 'Operacionalización' && !/\||indicador/i.test(b.body)) notes.push('No se detecta matriz de indicadores/instrumentos');
    if (name.startsWith('Referencias')) notes.push(b.body.split('\n').filter(l => /(19|20)\d\d/.test(l)).length + ' referencias con año');
    const status = max ? (b.w < min * 0.8 ? 'short' : b.w > max * 1.2 ? 'long' : 'ok') : 'found';
    return { name, found: true, words: b.w, min, max, status, notes };
  });
  const citations = (text.match(/\([^()]{2,80}?,?\s(19|20)\d\d[a-z]?\)/g) || []).length;
  return { sections, citations, totalWords: wc(text) };
}

// ---------- API ----------
app.get('/api/chats', (_, res) => res.json(
  fs.readdirSync(DATA).filter(f => f.endsWith('.json')).map(f => load(f.slice(0, -5)))
    .filter(Boolean).map(({ id, title, updated }) => ({ id, title, updated })).sort((a, b) => b.updated - a.updated)));
app.post('/api/chats', (_, res) => {
  const c = { id: crypto.randomUUID(), title: 'Nueva evaluación', docs: [], messages: [], analysis: null };
  save(c); res.json(pub(c));
});
app.get('/api/chats/:id', (req, res) => { const c = load(req.params.id); c ? res.json(pub(c)) : res.status(404).json({ error: 'No existe' }); });
app.delete('/api/chats/:id', (req, res) => { try { fs.unlinkSync(fp(req.params.id)); } catch {} res.json({ ok: true }); });

app.post('/api/chats/:id/files', upload.array('files'), async (req, res) => {
  const c = load(req.params.id); if (!c) return res.status(404).json({ error: 'No existe' });
  try {
    for (const f of req.files || []) c.docs.push(await extract(f));
    c.analysis = analyze(c.docs.map(d => d.text).join('\n\n'));
    if (c.title === 'Nueva evaluación' && c.docs.length) c.title = c.docs[0].name.replace(/\.\w+$/, '').slice(0, 40);
    save(c); res.json(pub(c));
  } catch (e) { res.status(400).json({ error: e.message }); }
});

app.delete('/api/chats/:id/files/:i', (req, res) => {
  const c = load(req.params.id); if (!c) return res.status(404).json({ error: 'No existe' });
  c.docs.splice(+req.params.i, 1);
  c.analysis = c.docs.length ? analyze(c.docs.map(d => d.text).join('\n\n')) : null;
  save(c); res.json(pub(c));
});

app.post('/api/chats/:id/chat', async (req, res) => {
  const c = load(req.params.id); if (!c) return res.status(404).json({ error: 'No existe' });
  if (!KEY) return res.status(500).json({ error: 'Falta GEMINI_API_KEY en el archivo .env' });
  const message = String(req.body.message || '').slice(0, 50000);
  c.messages.push({ role: 'user', content: message });
  if (c.title === 'Nueva evaluación') c.title = message.slice(0, 38) + (message.length > 38 ? '…' : '');
  const ctx = c.docs.length
    ? '\n\n# DOCUMENTOS DEL PROYECTO\n' + c.docs.map(d => `## Archivo: ${d.name}\n${d.text}`).join('\n\n') +
      '\n\n# PRE-ANÁLISIS AUTOMÁTICO (orientativo)\n' + JSON.stringify(c.analysis)
    : '\n\n(El usuario aún no ha cargado ningún documento.)';
  const body = {
    systemInstruction: { parts: [{ text: system() + ctx }] },
    contents: c.messages.map(m => ({ role: m.role === 'user' ? 'user' : 'model', parts: [{ text: m.content }] })),
    generationConfig: { temperature: 0.3 },
  };
  res.set({ 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' });
  const send = o => res.write('data: ' + JSON.stringify(o) + '\n\n');
  const ac = new AbortController(); res.on('close', () => ac.abort());
  let out = '';
  try {
    const post = m => fetch(`${API}/models/${m}:streamGenerateContent?alt=sse`, {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'x-goog-api-key': KEY }, body: JSON.stringify(body), signal: ac.signal });
    let r = await post(MODEL);
    if (r.status === 404) { const m = await pickModel(); if (m) { MODEL = m; console.log('Modelo ajustado a', m); r = await post(m); } }
    if (!r.ok) {
      const t = await r.text(); let msg; try { msg = JSON.parse(t).error.message; } catch { msg = t; }
      throw new Error(r.status === 429 ? 'Se alcanzó el límite de uso de Gemini. Espera un momento e inténtalo de nuevo.'
        : [400, 403].includes(r.status) && /key/i.test(msg) ? 'La GEMINI_API_KEY no es válida. Revisa tu archivo .env.'
        : `Gemini ${r.status}: ${msg.slice(0, 200)}`);
    }
    const dec = new TextDecoder(); let buf = '';
    for await (const ch of r.body) {
      buf += dec.decode(ch, { stream: true });
      const ls = buf.split('\n'); buf = ls.pop();
      for (const l of ls) {
        if (!l.startsWith('data:')) continue;
        try {
          const t = JSON.parse(l.slice(5)).candidates?.[0]?.content?.parts?.map(p => p.text || '').join('') || '';
          if (t) { out += t; send({ t }); }
        } catch {}
      }
    }
  } catch (e) { if (e.name !== 'AbortError') send({ error: e.message }); }
  out ? c.messages.push({ role: 'assistant', content: out }) : c.messages.pop();
  save(c); send({ done: true }); res.end();
});

app.use((e, _req, res, _next) => res.status(400).json({ error: e.message }));
const PORT = process.env.PORT || 3001;
app.listen(PORT, () => console.log(`EvaluaProyectos → http://localhost:${PORT}`));
