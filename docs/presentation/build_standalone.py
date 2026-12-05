#!/usr/bin/env python3
"""Génère une présentation HTML 100 % autonome hors-ligne depuis deck.json, deck.css et slides/*.html.

Usage:
    python docs/presentation/build_standalone.py
"""
from __future__ import annotations

import base64
import html
import json
import mimetypes
import re
from pathlib import Path

PRES_DIR = Path(__file__).resolve().parent
SLIDES_DIR = PRES_DIR / "slides"
DECK_JSON = PRES_DIR / "deck.json"
DECK_CSS = PRES_DIR / "deck.css"
OUT_HTML = PRES_DIR / "presentation_standalone.html"

IMG_SRC_RE = re.compile(r'(<img\b[^>]*?\bsrc=")([^"]+)(")', re.IGNORECASE)
CONNECTOR_RE = re.compile(r"<x-connector\b([^>]*)></x-connector>", re.IGNORECASE)
FOOT_NUM_RE = re.compile(r'(<p\b[^>]*class="[^"]*\bnum\b[^"]*"[^>]*)(></p>)', re.IGNORECASE)


def resolve_asset(src: str) -> Path:
    """Résout un chemin d'image local relativement au dossier présentation, slides ou racine du dépôt."""
    candidates = [
        PRES_DIR / src,
        SLIDES_DIR / src,
        PRES_DIR.parents[1] / src,
    ]
    for path in candidates:
        resolved = path.resolve()
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"Image locale introuvable pour src={src!r} (essayé: {candidates})")


def embed_images(slide_html: str) -> tuple[str, int]:
    """Remplace les images locales par des data-URI base64."""
    count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal count
        prefix, src, suffix = match.groups()
        if src.startswith(("data:", "http://", "https://")):
            return match.group(0)
        asset_path = resolve_asset(src)
        mime, _ = mimetypes.guess_type(asset_path.name)
        mime = mime or "application/octet-stream"
        encoded = base64.b64encode(asset_path.read_bytes()).decode("ascii")
        count += 1
        return f"{prefix}data:{mime};base64,{encoded}{suffix}"

    return IMG_SRC_RE.sub(_replace, slide_html), count


def render_connectors(slide_html: str) -> str:
    """Remplace les éléments personnalisés <x-connector> par des flèches SVG vectorielles propres."""
    def _replace(match: re.Match[str]) -> str:
        attrs = match.group(1)
        color_m = re.search(r"color\s*:\s*([^;\"]+)", attrs)
        color = color_m.group(1).strip() if color_m else "#7F5A1C"
        width_m = re.search(r"width\s*:\s*(\d+)px", attrs)
        width = int(width_m.group(1)) if width_m else 56
        return (
            f'<div class="connector" style="width:{width}px; flex:0 0 {width}px; display:flex; '
            f'align-items:center; justify-content:center" aria-hidden="true">'
            f'<svg viewBox="0 0 {width} 24" width="{width}" height="24" fill="none">'
            f'<line x1="4" y1="12" x2="{width - 12}" y2="12" stroke="{color}" stroke-width="3" stroke-linecap="round"/>'
            f'<polyline points="{width - 20},5 {width - 10},12 {width - 20},19" stroke="{color}" '
            f'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
            f"</svg></div>"
        )

    return CONNECTOR_RE.sub(_replace, slide_html)


def stamp_slide_number(slide_html: str, index: int, total: int, is_backup: bool) -> str:
    """Injecte un numéro de page déterministe (identique à l'écran et en export PDF)."""
    label = f"B{index}" if is_backup else str(index)
    return FOOT_NUM_RE.sub(rf'\1 data-page="{label}"\2', slide_html)


STANDALONE_EXTRA_CSS = """
/* === Standalone runtime, typography fallback & print rules === */
:root {
  --serif: 'EB Garamond', Georgia, 'Times New Roman', serif;
  --sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif;
}

*, *::before, *::after { box-sizing: border-box; }

html, body {
  margin: 0;
  padding: 0;
  width: 100%;
  height: 100%;
  background: #0F131C;
  overflow: hidden;
  -webkit-font-smoothing: antialiased;
}

#stage {
  position: fixed;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
}

#deck {
  position: relative;
  width: 1920px;
  height: 1080px;
  transform-origin: center center;
  box-shadow: 0 24px 80px rgba(0, 0, 0, 0.55);
  counter-reset: page 0;
}

#deck > section {
  position: absolute;
  inset: 0;
  width: 1920px;
  height: 1080px;
  overflow: hidden;
  opacity: 0;
  visibility: hidden;
  pointer-events: none;
}

#deck > section.active {
  opacity: 1;
  visibility: visible;
  pointer-events: auto;
  z-index: 2;
}

#deck > section:not(.active) .in {
  animation: none !important;
}

#deck > section aside {
  display: none;
}

.foot .num::after {
  content: attr(data-page);
}

/* Crisp table defaults matching deck aesthetic */
table {
  border-collapse: collapse;
  border-spacing: 0;
}
th, td {
  padding: 10px 14px;
  border-bottom: 1px solid var(--rule);
  vertical-align: middle;
}
th {
  font-weight: 600;
  color: var(--ink);
  border-bottom: 2px solid var(--ink);
}
tr:last-child td {
  border-bottom: 1px solid var(--rule);
}

/* Subtle bottom HUD (screen only) */
#hud {
  position: fixed;
  right: 20px;
  bottom: 16px;
  z-index: 100;
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 8px 14px;
  border-radius: 999px;
  background: rgba(22, 27, 38, 0.82);
  color: #EAE5D8;
  font-family: var(--sans);
  font-size: 13px;
  letter-spacing: 0.3px;
  backdrop-filter: blur(8px);
  border: 1px solid rgba(201, 164, 92, 0.35);
  user-select: none;
}
#hud button {
  background: transparent;
  border: 1px solid rgba(234, 229, 216, 0.25);
  color: #EAE5D8;
  border-radius: 6px;
  padding: 3px 9px;
  font-size: 12px;
  cursor: pointer;
  font-family: var(--sans);
}
#hud button:hover {
  background: rgba(201, 164, 92, 0.25);
  border-color: #C9A45C;
}
#hud .sep {
  opacity: 0.35;
}
#hud .badge {
  color: #C9A45C;
  font-weight: 600;
}

/* Speaker notes overlay (toggle with N) */
#notes-panel {
  position: fixed;
  left: 50%;
  bottom: 64px;
  transform: translateX(-50%);
  width: min(960px, calc(100vw - 48px));
  max-height: 36vh;
  overflow-y: auto;
  z-index: 95;
  background: rgba(22, 27, 38, 0.94);
  color: #F5F2EA;
  border: 1px solid #C9A45C;
  border-radius: 10px;
  padding: 18px 24px;
  box-shadow: 0 18px 48px rgba(0, 0, 0, 0.55);
  font-family: var(--sans);
  display: none;
}
#notes-panel.open {
  display: block;
}
#notes-panel .notes-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 10px;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 1.5px;
  color: #C9A45C;
  font-weight: 600;
}
#notes-panel .notes-body {
  font-size: 16px;
  line-height: 1.55;
  color: #EAE5D8;
  margin: 0;
}

/* === Print / Export PDF HD (exact 1 slide per 16:9 landscape page) === */
@page {
  size: 1920px 1080px;
  margin: 0;
}

@media print {
  html, body {
    width: 1920px !important;
    height: auto !important;
    background: transparent !important;
    overflow: visible !important;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }
  #hud, #notes-panel {
    display: none !important;
  }
  #stage {
    position: static !important;
    display: block !important;
    overflow: visible !important;
  }
  #deck {
    position: static !important;
    width: 1920px !important;
    height: auto !important;
    transform: none !important;
    box-shadow: none !important;
  }
  #deck > section {
    position: relative !important;
    inset: auto !important;
    width: 1920px !important;
    height: 1080px !important;
    opacity: 1 !important;
    visibility: visible !important;
    pointer-events: auto !important;
    page-break-after: always;
    break-after: page;
    page-break-inside: avoid;
    break-inside: avoid;
  }
  #deck > section:last-child {
    page-break-after: auto;
    break-after: auto;
  }
  .in {
    animation: none !important;
    opacity: 1 !important;
    transform: none !important;
  }
}
"""

STANDALONE_JS = """
(function () {
  const deck = document.getElementById('deck');
  const slides = Array.from(deck.querySelectorAll(':scope > section'));
  const counterEl = document.getElementById('hud-counter');
  const sectionEl = document.getElementById('hud-section');
  const notesPanel = document.getElementById('notes-panel');
  const notesBody = document.getElementById('notes-body');
  const notesTitle = document.getElementById('notes-title');
  const btnPrev = document.getElementById('btn-prev');
  const btnNext = document.getElementById('btn-next');
  const btnNotes = document.getElementById('btn-notes');
  const btnPrint = document.getElementById('btn-print');

  let current = 0;

  function scaleDeck() {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const scale = Math.min(vw / 1920, vh / 1080);
    deck.style.transform = `scale(${scale})`;
  }

  function showSlide(idx, updateHash = true) {
    current = Math.max(0, Math.min(slides.length - 1, idx));
    slides.forEach((s, i) => {
      s.classList.toggle('active', i === current);
    });
    const active = slides[current];
    const isBackup = active.dataset.backup === 'true';
    const label = isBackup ? `Backup · ${current + 1}/${slides.length}` : `${current + 1} / ${slides.length}`;
    counterEl.textContent = label;
    sectionEl.textContent = active.dataset.section || '';

    const aside = active.querySelector('aside');
    notesTitle.textContent = `Notes orateur — Slide ${current + 1}/${slides.length} (${active.id})`;
    notesBody.textContent = aside ? aside.textContent.trim() : 'Aucune note pour cette diapositive.';

    if (updateHash && active.id) {
      history.replaceState(null, '', '#' + active.id);
    }
  }

  function toggleNotes() {
    notesPanel.classList.toggle('open');
  }

  function next() { showSlide(current + 1); }
  function prev() { showSlide(current - 1); }

  window.addEventListener('resize', scaleDeck);
  window.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    switch (e.key) {
      case 'ArrowRight':
      case 'ArrowDown':
      case 'PageDown':
      case ' ':
        e.preventDefault();
        next();
        break;
      case 'ArrowLeft':
      case 'ArrowUp':
      case 'PageUp':
        e.preventDefault();
        prev();
        break;
      case 'Home':
        e.preventDefault();
        showSlide(0);
        break;
      case 'End':
        e.preventDefault();
        showSlide(slides.length - 1);
        break;
      case 'n':
      case 'N':
        e.preventDefault();
        toggleNotes();
        break;
      case 'f':
      case 'F':
        e.preventDefault();
        if (!document.fullscreenElement) {
          document.documentElement.requestFullscreen?.();
        } else {
          document.exitFullscreen?.();
        }
        break;
      case 'Escape':
        notesPanel.classList.remove('open');
        break;
    }
  });

  btnPrev.addEventListener('click', prev);
  btnNext.addEventListener('click', next);
  btnNotes.addEventListener('click', toggleNotes);
  btnPrint.addEventListener('click', () => window.print());

  // Support initial hash navigation (#slide_id or #3)
  let initial = 0;
  if (location.hash) {
    const target = location.hash.slice(1);
    const byId = slides.findIndex((s) => s.id === target);
    if (byId >= 0) {
      initial = byId;
    } else if (/^\\d+$/.test(target)) {
      initial = parseInt(target, 10) - 1;
    }
  }

  scaleDeck();
  showSlide(initial, false);
})();
"""


def build() -> Path:
    deck = json.loads(DECK_JSON.read_text(encoding="utf-8"))
    deck_css = DECK_CSS.read_text(encoding="utf-8")
    order: list[str] = deck["order"]
    title: str = deck.get("title", "Présentation")

    # Map each slide id to its section description
    section_starts: dict[str, str] = {}
    for sec in deck.get("sections", {}).values():
        section_starts[sec["start"]] = sec["description"]

    slide_blocks: list[str] = []
    current_section = ""
    total_images = 0
    backup_idx = 0

    for idx, slide_id in enumerate(order, start=1):
        if slide_id in section_starts:
            current_section = section_starts[slide_id]
        is_backup = slide_id.startswith("backup_") or "backup" in current_section.lower()
        if is_backup:
            backup_idx += 1

        slide_path = SLIDES_DIR / f"{slide_id}.html"
        if not slide_path.is_file():
            raise FileNotFoundError(f"Slide manquante dans deck.json: {slide_path}")

        raw = slide_path.read_text(encoding="utf-8").strip()
        raw, n_imgs = embed_images(raw)
        total_images += n_imgs
        raw = render_connectors(raw)
        raw = stamp_slide_number(raw, backup_idx if is_backup else idx, len(order), is_backup)

        # Attach section metadata on <section ...>
        sec_attr = (
            f' data-section="{html.escape(current_section)}"'
            f' data-backup="{"true" if is_backup else "false"}"'
        )
        raw = re.sub(r"^<section\b", "<section" + sec_attr, raw, count=1)
        slide_blocks.append(raw)

    slides_html = "\n\n".join(slide_blocks)
    out = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
{deck_css}
{STANDALONE_EXTRA_CSS}
</style>
</head>
<body>
<div id="stage">
  <main id="deck" aria-label="{html.escape(title)}">
{slides_html}
  </main>
</div>

<div id="notes-panel" role="region" aria-label="Notes orateur">
  <div class="notes-head">
    <span id="notes-title">Notes orateur</span>
    <span>Touche N ou Échap pour fermer</span>
  </div>
  <p id="notes-body" class="notes-body"></p>
</div>

<nav id="hud" aria-label="Contrôles de présentation">
  <span id="hud-section" class="badge"></span>
  <span class="sep">|</span>
  <button id="btn-prev" type="button" title="Diapositive précédente (←)">←</button>
  <span id="hud-counter">1 / {len(order)}</span>
  <button id="btn-next" type="button" title="Diapositive suivante (→ / Espace)">→</button>
  <span class="sep">|</span>
  <button id="btn-notes" type="button" title="Afficher/masquer les notes orateur (N)">Notes (N)</button>
  <button id="btn-print" type="button" title="Imprimer / Exporter PDF 16:9">PDF</button>
</nav>

<script>
{STANDALONE_JS}
</script>
</body>
</html>
"""
    OUT_HTML.write_text(out, encoding="utf-8")
    print(
        f"Generated {OUT_HTML.relative_to(PRES_DIR.parents[1])} "
        f"({len(order)} slides, {total_images} embedded image(s), {OUT_HTML.stat().st_size / 1024:.1f} KiB)"
    )
    return OUT_HTML


if __name__ == "__main__":
    build()
