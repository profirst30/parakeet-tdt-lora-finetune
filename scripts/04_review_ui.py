"""Local human-in-the-loop review & microphone recording web UI.

Two built-in modes:
  1. Review tab : Clean & approve NeetoRecord/Hex transcripts, sorted by lowest
                  Whisper confidence (avg_logprob) first so jargon/Franglais errors
                  surface immediately.
  2. Record tab : Record 30-50 real short Franglais dictations directly from your
                  Windows microphone (saved as 16 kHz mono WAV, source='mic_dictation')
                  to build a realistic production test set.

Keyboard shortcuts (Review tab):
    Alt+P         : Play / Pause audio
    Alt+R         : Replay from start
    Ctrl+Enter    : Save & Approve -> next pending clip
    Ctrl+Backspace: Reject clip -> next pending clip

Usage:
    uv run python scripts/04_review_ui.py
    # Then open http://127.0.0.1:8765 in your browser
"""

from __future__ import annotations

import argparse
import base64
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from common import (
    CANDIDATES_PATH,
    RAW_HEX_DIR,
    SEGMENTS_DIR,
    CandidateSegment,
    convert_to_wav_16k_mono,
    load_candidates,
    resolve_audio_path,
    save_candidates,
    to_rel_posix,
    upsert_candidates,
)

app = FastAPI(title="Parakeet v3 Dataset Review & Recorder UI")


class ReviewUpdate(BaseModel):
    text: str
    status: Literal["pending", "approved", "rejected"]
    notes: str = ""


class MicRecordingPayload(BaseModel):
    audio_b64: str
    mime_type: str = "audio/webm"
    text: str
    notes: str = ""


HTML_PAGE = """<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Parakeet v3 — Review & Dictée Test Set</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --text:#f8fafc; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --bad:#ef4444; --warn:#f59e0b; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); }
    .wrap { max-width: 940px; margin: 24px auto; padding: 0 20px; }
    header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:14px; }
    h1 { font-size: 1.25rem; margin:0; }
    .tabs { display:flex; gap:8px; margin-bottom:16px; border-bottom:1px solid #334155; padding-bottom:10px; }
    .tab-btn { background:transparent; color:var(--muted); border:1px solid transparent; padding:8px 14px; border-radius:8px; font-weight:600; cursor:pointer; }
    .tab-btn.active { background:var(--card); color:var(--accent); border-color:#334155; }
    .stats { display:flex; gap:10px; flex-wrap:wrap; font-size:0.86rem; }
    .pill { background:var(--card); padding:6px 12px; border-radius:999px; border:1px solid #334155; }
    .pill strong { color:var(--accent); }
    .controls { display:flex; gap:10px; margin-bottom:16px; flex-wrap:wrap; align-items:center; }
    select, button { background:var(--card); color:var(--text); border:1px solid #334155; border-radius:8px; padding:8px 12px; font-size:0.9rem; cursor:pointer; }
    button:hover { border-color: var(--accent); }
    button:disabled { opacity:0.5; cursor:not-allowed; }
    .card { background:var(--card); border:1px solid #334155; border-radius:14px; padding:22px; }
    .meta { display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; color:var(--muted); font-size:0.86rem; margin-bottom:14px; }
    .badge { padding:3px 9px; border-radius:6px; font-weight:600; font-size:0.76rem; text-transform:uppercase; }
    .badge.neetorecord { background:#1d4ed8; color:#dbeafe; }
    .badge.hex { background:#7e22ce; color:#f3e8ff; }
    .badge.mic_dictation { background:#0f766e; color:#ccfbf1; }
    .badge.manual { background:#334155; color:#e2e8f0; }
    .badge.approved { background:#15803d; color:#dcfce7; }
    .badge.rejected { background:#b91c1c; color:#fee2e2; }
    .badge.pending { background:#b45309; color:#fef3c7; }
    .badge.lowconf { background:#92400e; color:#fde68a; }
    .badge.highconf { background:#1e3a8a; color:#bfdbfe; }
    audio { width:100%; margin: 8px 0 16px; }
    label { display:block; font-size:0.85rem; color:var(--muted); margin-bottom:6px; }
    textarea { width:100%; min-height:110px; background:#0b1220; color:var(--text); border:1px solid #475569; border-radius:10px; padding:12px; font-size:1.05rem; line-height:1.5; resize:vertical; }
    textarea:focus { outline:none; border-color:var(--accent); }
    .raw { margin-top:10px; padding:10px 12px; background:#0b1220; border-radius:8px; font-size:0.86rem; color:var(--muted); }
    .actions { display:flex; gap:10px; margin-top:18px; flex-wrap:wrap; align-items:center; }
    .btn-ok { background:#16a34a; border-color:#16a34a; font-weight:600; }
    .btn-bad { background:#dc2626; border-color:#dc2626; font-weight:600; }
    .btn-rec { background:#e11d48; border-color:#e11d48; font-weight:600; }
    .btn-sec { background:#334155; }
    .hints { margin-top:16px; font-size:0.82rem; color:var(--muted); }
    kbd { background:#0b1220; border:1px solid #475569; border-radius:4px; padding:2px 6px; font-size:0.78rem; color:var(--text); }
    .empty { text-align:center; padding:48px 20px; color:var(--muted); }
    .hidden { display:none; }
    .prompt-box { background:#0b1220; border:1px dashed #475569; border-radius:10px; padding:12px 14px; margin-bottom:16px; font-size:0.95rem; }
    .rec-status { font-weight:600; color:var(--accent); }
    .rec-status.live { color:#fb7185; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>Parakeet v3 — Dataset Studio</h1>
      <div class="stats" id="stats"></div>
    </header>

    <div class="tabs">
      <button class="tab-btn active" id="tabReview" onclick="switchTab('review')">📝 Relecture (Tutos / Train)</button>
      <button class="tab-btn" id="tabRecord" onclick="switchTab('record')">🎙️ Enregistrer dictées (Test Set Micro)</button>
    </div>

    <!-- TAB 1: REVIEW -->
    <div id="viewReview">
      <div class="controls">
        <select id="filterSource">
          <option value="all">Toutes sources</option>
          <option value="neetorecord">NeetoRecord (tutos)</option>
          <option value="mic_dictation">Micro (dictées test)</option>
          <option value="hex">Hex</option>
        </select>
        <select id="filterStatus">
          <option value="pending" selected>À relire (pending)</option>
          <option value="all">Tous statuts</option>
          <option value="approved">Approuvés</option>
          <option value="rejected">Rejetés</option>
        </select>
        <select id="sortOrder">
          <option value="lowconf" selected>Tri : Confiance faible d'abord (avg_logprob)</option>
          <option value="chrono">Tri : Ordre chronologique</option>
        </select>
        <button onclick="prevItem()">◀ Précédent</button>
        <button onclick="nextItem()">Suivant ▶</button>
        <span id="counter" style="color:var(--muted); font-size:0.9rem;"></span>
      </div>
      <div class="card" id="editor"></div>
    </div>

    <!-- TAB 2: RECORD -->
    <div id="viewRecord" class="hidden">
      <div class="card">
        <p style="margin-top:0; color:var(--muted); font-size:0.92rem;">
          Enregistre ici <strong>30 à 50 dictées courtes (3–12 s)</strong> en franglais avec ton vrai micro Windows.
          Elles sont converties automatiquement en <strong>WAV 16 kHz mono</strong> et taggées <code>mic_dictation</code> pour constituer ton <strong>Test Set</strong> réaliste.
        </p>

        <div class="prompt-box" id="promptBox">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;">
            <span style="font-size:0.8rem; color:var(--muted);">💡 Inspiration depuis ton historique Hex (optionnel) :</span>
            <button class="btn-sec" style="padding:4px 10px; font-size:0.8rem;" onclick="nextPrompt()">Autre phrase ↻</button>
          </div>
          <div id="promptText" style="color:var(--text);">Aucune suggestion chargée (tu peux aussi dicter librement, ou lancer <code>03_import_hex.py --extract-prompts</code>).</div>
        </div>

        <div class="actions" style="margin-top:0; margin-bottom:14px;">
          <button class="btn-rec" id="btnRec" onclick="toggleRecording()">🎙️ Démarrer l’enregistrement</button>
          <span class="rec-status" id="recStatus">Prêt</span>
        </div>

        <audio id="recPreview" controls class="hidden"></audio>

        <label for="recText">Transcription exacte de ce que tu viens de dire (majuscules, ponctuation, termes EN/FR) :</label>
        <textarea id="recText" placeholder="Ex : Il faut vérifier le KPI de rétention avant de déployer le workflow en prod."></textarea>

        <div class="actions">
          <button class="btn-ok" id="btnSaveRec" onclick="saveRecording()" disabled>✓ Sauvegarder dans le Test Set</button>
          <button class="btn-sec" onclick="clearRecording()">↺ Effacer la prise</button>
        </div>
      </div>
    </div>
  </div>

<script>
let allItems = [];
let filtered = [];
let idx = 0;
let currentTab = 'review';

// Recorder state
let mediaRecorder = null;
let recordedChunks = [];
let recordedBlob = null;
let recTimer = null;
let recStartTs = 0;
let prompts = [];
let promptIdx = 0;

function switchTab(tab) {
  currentTab = tab;
  document.getElementById('viewReview').classList.toggle('hidden', tab !== 'review');
  document.getElementById('viewRecord').classList.toggle('hidden', tab !== 'record');
  document.getElementById('tabReview').classList.toggle('active', tab === 'review');
  document.getElementById('tabRecord').classList.toggle('active', tab === 'record');
  if (tab === 'record' && !prompts.length) loadPrompts();
}

async function fetchAll() {
  const res = await fetch('/api/segments');
  allItems = await res.json();
  renderStats();
  applyFilters(false);
}

async function loadPrompts() {
  try {
    const res = await fetch('/api/prompts');
    prompts = await res.json();
    if (prompts.length) showPrompt();
  } catch (_) {}
}

function showPrompt() {
  if (!prompts.length) return;
  const p = prompts[promptIdx % prompts.length];
  document.getElementById('promptText').textContent = p;
  if (!document.getElementById('recText').value.trim()) {
    document.getElementById('recText').value = p;
  }
}

function nextPrompt() {
  if (!prompts.length) return;
  promptIdx = (promptIdx + 1) % prompts.length;
  document.getElementById('recText').value = prompts[promptIdx];
  showPrompt();
}

function renderStats() {
  const counts = { pending: 0, approved: 0, rejected: 0 };
  let approvedSec = 0;
  let micApproved = 0;
  for (const it of allItems) {
    counts[it.status] = (counts[it.status] || 0) + 1;
    if (it.status === 'approved') {
      approvedSec += it.duration;
      if (it.source === 'mic_dictation' || it.source === 'hex') micApproved++;
    }
  }
  document.getElementById('stats').innerHTML = `
    <span class="pill">Approuvés: <strong>${counts.approved}</strong> (${(approvedSec/60).toFixed(1)} min)</span>
    <span class="pill">Dictées Test: <strong>${micApproved}</strong></span>
    <span class="pill">À relire: <strong>${counts.pending}</strong></span>
    <span class="pill">Rejetés: <strong>${counts.rejected}</strong></span>
  `;
}

function applyFilters(resetIdx = true) {
  const src = document.getElementById('filterSource').value;
  const st = document.getElementById('filterStatus').value;
  const sort = document.getElementById('sortOrder').value;
  filtered = allItems.filter(it =>
    (src === 'all' || it.source === src) &&
    (st === 'all' || it.status === st)
  );
  if (sort === 'lowconf') {
    filtered.sort((a, b) => {
      const la = (a.avg_logprob === null || a.avg_logprob === undefined) ? 999 : a.avg_logprob;
      const lb = (b.avg_logprob === null || b.avg_logprob === undefined) ? 999 : b.avg_logprob;
      return la - lb;
    });
  }
  if (resetIdx || idx >= filtered.length) idx = 0;
  renderCurrent();
}

function renderCurrent() {
  const el = document.getElementById('editor');
  const counter = document.getElementById('counter');
  if (!filtered.length) {
    counter.textContent = '0 / 0';
    el.innerHTML = `<div class="empty">Aucun segment dans ce filtre.<br/>Change de filtre ou lance <code>02_segment_from_transcript.py</code>.</div>`;
    return;
  }
  const it = filtered[idx];
  counter.textContent = `${idx + 1} / ${filtered.length}`;
  let confBadge = '';
  if (it.avg_logprob !== null && it.avg_logprob !== undefined) {
    const cls = it.avg_logprob < -0.5 ? 'lowconf' : 'highconf';
    confBadge = `<span class="badge ${cls}" title="Confiance Whisper (plus c'est bas, plus le segment mérite vérification)">logprob ${it.avg_logprob.toFixed(2)}</span>`;
  }
  el.innerHTML = `
    <div class="meta">
      <div>
        <span class="badge ${it.source}">${it.source}</span>
        <span class="badge ${it.status}">${it.status}</span>
        ${confBadge}
        <strong style="margin-left:8px; color:var(--text);">${escapeHtml(it.recording_title || it.recording_id)}</strong>
      </div>
      <div>${it.segment_id} • <strong>${it.duration.toFixed(2)}s</strong></div>
    </div>
    <audio id="player" controls autoplay src="/api/audio/${encodeURIComponent(it.segment_id)}"></audio>
    <label for="txt">Transcription corrigée (garde majuscules, ponctuation et orthographe exacte EN/FR) :</label>
    <textarea id="txt">${escapeHtml(it.text || '')}</textarea>
    <div class="raw"><strong>Brouillon initial :</strong> ${escapeHtml(it.raw_text || '(vide)')}</div>
    <div class="actions">
      <button class="btn-ok" onclick="saveStatus('approved')">✓ Approuver (Ctrl+Entrée)</button>
      <button class="btn-bad" onclick="saveStatus('rejected')">✕ Rejeter (Ctrl+Backspace)</button>
      <button class="btn-sec" onclick="replay()">↻ Rejouer (Alt+R)</button>
      <button class="btn-sec" onclick="resetToRaw()">↺ Réinitialiser texte</button>
    </div>
    <div class="hints">
      Raccourcis : <kbd>Alt+P</kbd> Lecture/Pause • <kbd>Alt+R</kbd> Rejouer • <kbd>Ctrl+Entrée</kbd> Approuver & suivant • <kbd>Ctrl+Backspace</kbd> Rejeter & suivant
    </div>
  `;
  const ta = document.getElementById('txt');
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);
}

function escapeHtml(str) {
  return str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function replay() { const p = document.getElementById('player'); if (p) { p.currentTime = 0; p.play(); } }
function togglePlay() { const p = document.getElementById('player'); if (p) { p.paused ? p.play() : p.pause(); } }
function resetToRaw() { if (filtered.length) document.getElementById('txt').value = filtered[idx].raw_text || ''; }
function prevItem() { if (filtered.length) { idx = Math.max(0, idx - 1); renderCurrent(); } }
function nextItem() { if (filtered.length) { idx = Math.min(filtered.length - 1, idx + 1); renderCurrent(); } }

async function saveStatus(status) {
  if (!filtered.length) return;
  const it = filtered[idx];
  const text = document.getElementById('txt').value.trim();
  if (status === 'approved' && !text) {
    alert('La transcription ne peut pas être vide pour un segment approuvé.');
    return;
  }
  const res = await fetch(`/api/segments/${encodeURIComponent(it.segment_id)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, status, notes: it.notes || '' })
  });
  if (!res.ok) { alert('Erreur sauvegarde'); return; }
  it.text = text;
  it.status = status;
  renderStats();
  if (document.getElementById('filterStatus').value === 'pending') {
    applyFilters(false);
  } else {
    if (idx < filtered.length - 1) idx++;
    renderCurrent();
  }
}

// --- Browser Microphone Recorder ---
async function toggleRecording() {
  const btn = document.getElementById('btnRec');
  const st = document.getElementById('recStatus');
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    mediaRecorder.stop();
    clearInterval(recTimer);
    btn.textContent = '🎙️ Démarrer l’enregistrement';
    st.classList.remove('live');
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    recordedBlob = null;
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunks.push(e.data); };
    mediaRecorder.onstop = () => {
      stream.getTracks().forEach(t => t.stop());
      recordedBlob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || 'audio/webm' });
      const url = URL.createObjectURL(recordedBlob);
      const preview = document.getElementById('recPreview');
      preview.src = url;
      preview.classList.remove('hidden');
      document.getElementById('btnSaveRec').disabled = false;
      const secs = ((Date.now() - recStartTs) / 1000).toFixed(1);
      st.textContent = `Prise prête (${secs}s) — vérifie le texte et sauvegarde.`;
    };
    recStartTs = Date.now();
    mediaRecorder.start();
    btn.textContent = '⏹️ Arrêter l’enregistrement';
    st.classList.add('live');
    recTimer = setInterval(() => {
      const secs = ((Date.now() - recStartTs) / 1000).toFixed(1);
      st.textContent = `● Enregistrement en cours… ${secs}s`;
    }, 100);
  } catch (err) {
    alert('Impossible d’accéder au micro : ' + err.message);
  }
}

function clearRecording() {
  recordedBlob = null;
  const preview = document.getElementById('recPreview');
  preview.src = '';
  preview.classList.add('hidden');
  document.getElementById('btnSaveRec').disabled = true;
  document.getElementById('recStatus').textContent = 'Prêt';
}

async function saveRecording() {
  if (!recordedBlob) return;
  const text = document.getElementById('recText').value.trim();
  if (!text) { alert('Saisis la transcription exacte avant de sauvegarder.'); return; }

  const btn = document.getElementById('btnSaveRec');
  btn.disabled = true;
  document.getElementById('recStatus').textContent = 'Conversion WAV 16 kHz…';

  const arrayBuf = await recordedBlob.arrayBuffer();
  const bytes = new Uint8Array(arrayBuf);
  let binary = '';
  for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
  const audio_b64 = btoa(binary);

  const res = await fetch('/api/record', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ audio_b64, mime_type: recordedBlob.type || 'audio/webm', text })
  });
  if (!res.ok) {
    const err = await res.text();
    alert('Erreur sauvegarde micro : ' + err);
    btn.disabled = false;
    return;
  }
  const saved = await res.json();
  allItems.push(saved);
  renderStats();
  clearRecording();
  document.getElementById('recText').value = '';
  document.getElementById('recStatus').textContent = `✓ Sauvegardé (${saved.segment_id}, ${saved.duration.toFixed(1)}s) !`;
  if (prompts.length) nextPrompt();
}

document.getElementById('filterSource').addEventListener('change', () => applyFilters(true));
document.getElementById('filterStatus').addEventListener('change', () => applyFilters(true));
document.getElementById('sortOrder').addEventListener('change', () => applyFilters(true));
document.addEventListener('keydown', (e) => {
  if (currentTab !== 'review') return;
  if (e.ctrlKey && e.key === 'Enter') { e.preventDefault(); saveStatus('approved'); }
  else if (e.ctrlKey && e.key === 'Backspace') { e.preventDefault(); saveStatus('rejected'); }
  else if (e.altKey && e.key.toLowerCase() === 'r') { e.preventDefault(); replay(); }
  else if (e.altKey && e.key.toLowerCase() === 'p') { e.preventDefault(); togglePlay(); }
});

fetchAll();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


@app.get("/api/segments", response_model=list[CandidateSegment])
def get_segments() -> list[CandidateSegment]:
    return load_candidates(CANDIDATES_PATH)


@app.get("/api/prompts", response_model=list[str])
def get_prompts() -> list[str]:
    prompts_file = RAW_HEX_DIR / "prompts.txt"
    if not prompts_file.exists():
        return []
    return [ln.strip() for ln in prompts_file.read_text(encoding="utf-8").splitlines() if ln.strip()]


@app.get("/api/audio/{segment_id}")
def get_audio(segment_id: str) -> FileResponse:
    records = load_candidates(CANDIDATES_PATH)
    rec = next((r for r in records if r.segment_id == segment_id), None)
    if rec is None:
        raise HTTPException(status_code=404, detail="Segment not found")
    wav_path = resolve_audio_path(rec.audio_filepath)
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail=f"Audio file missing: {wav_path}")
    return FileResponse(wav_path, media_type="audio/wav")


@app.put("/api/segments/{segment_id}", response_model=CandidateSegment)
def update_segment(segment_id: str, update: ReviewUpdate) -> CandidateSegment:
    records = load_candidates(CANDIDATES_PATH)
    target = next((r for r in records if r.segment_id == segment_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Segment not found")
    target.text = update.text.strip()
    target.status = update.status
    target.notes = update.notes
    save_candidates(records, CANDIDATES_PATH)
    return target


@app.post("/api/record", response_model=CandidateSegment)
def save_mic_recording(payload: MicRecordingPayload) -> CandidateSegment:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    try:
        raw_bytes = base64.b64decode(payload.audio_b64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 audio: {exc}") from exc

    ext = ".ogg" if "ogg" in payload.mime_type else ".webm"
    seg_id = f"mic_{uuid.uuid4().hex[:10]}"
    out_wav = SEGMENTS_DIR / "mic_dictation" / f"{seg_id}.wav"

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        dur = convert_to_wav_16k_mono(tmp_path, out_wav)
    except (subprocess.CalledProcessError, OSError) as exc:
        raise HTTPException(status_code=500, detail=f"ffmpeg conversion failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    seg = CandidateSegment(
        segment_id=seg_id,
        source="mic_dictation",
        recording_id=seg_id,
        recording_title="Dictée micro (Test Set)",
        audio_filepath=to_rel_posix(out_wav),
        duration=dur,
        raw_text=text,
        text=text,
        status="approved",
        notes=payload.notes,
    )
    upsert_candidates([seg], CANDIDATES_PATH)
    return seg


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch local audio review & mic recorder UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    args = parser.parse_args()
    print(f"Dataset Studio UI running at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
