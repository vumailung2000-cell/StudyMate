"""Output writer for StudyMate Transcript Verification (HTML, JSON, CSV) without overwriting."""
from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Any

from .aligner import TextNormalizer
from .i18n import DEFAULT_LOCALE, load_all_locales, validate_locales
from .loaders import TranscriptSource


def create_unique_output_dir(base_dir: Path, prefix: str = "powerbi") -> Path:
    """Create a fresh run directory like verification_out/powerbi_20261215_01 without overwriting."""
    base_dir.mkdir(parents=True, exist_ok=True)
    date_tag = datetime.now().strftime("%Y%m%d")
    for idx in range(1, 1000):
        candidate = base_dir / f"{prefix}_{date_tag}_{idx:02d}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
    raise RuntimeError(f"Could not allocate unique output directory under {base_dir}")


def _escape_script_json(data: Any) -> str:
    """Serialize JSON safely for inline <script> embedding."""
    raw = json.dumps(data, ensure_ascii=False)
    return raw.replace("</", "<\\/")


def build_report_payload(
    analysis: dict[str, Any],
    sources: dict[str, TranscriptSource],
    normalizer: TextNormalizer,
    audio_file: Path | None = None,
    audio_sha256: str | None = None,
    course_name: str = "",
    glossary_path: Path | None = None,
    glossary_sha256: str | None = None,
) -> dict[str, Any]:
    """Assemble the canonical JSON report payload with complete provenance metadata."""
    created_at = datetime.now().isoformat(timespec="seconds")
    duration_sec = None
    for src in sources.values():
        if src.audio_duration_sec:
            duration_sec = src.audio_duration_sec
            break

    sources_meta: dict[str, Any] = {}
    sources_with_timestamps: list[str] = []
    for key in ("notebooklm", "breeze", "paraformer"):
        if key in sources:
            src = sources[key]
            if src.has_timestamps:
                sources_with_timestamps.append(key)
            sources_meta[key] = {
                "provided": True,
                "display_name": src.display_name,
                "path": src.path,
                "sha256": src.sha256,
                "has_timestamps": src.has_timestamps,
                "segment_count": len(src.segments),
                "text_length": len(src.full_text),
                "encoding_error": src.encoding_error,
                "warnings": src.warnings,
            }
        else:
            sources_meta[key] = {"provided": False}

    inferred_timestamps = [
        {
            "unit_id": item["unit_id"],
            "source": k,
            "start": slot["start"],
            "end": slot["end"],
            "alignment_confidence": slot["alignment_confidence"],
        }
        for item in analysis["items"]
        for k, slot in item["sources"].items()
        if slot["timestamp_status"] == "estimated"
    ]

    return {
        "tool": "StudyMate Transcript Verification",
        "version": "1.0.0",
        "created_at": created_at,
        "course_name": course_name,
        "audio": {
            "file_name": audio_file.name if audio_file else None,
            "path": str(audio_file) if audio_file else None,
            "sha256": audio_sha256,
            "duration_sec": duration_sec,
        },
        "glossary": {
            "path": str(glossary_path) if glossary_path else None,
            "sha256": glossary_sha256,
        },
        "opencc_config": normalizer.opencc_config,
        "normalization_rules": normalizer.rules_description,
        "anchor_source": analysis["anchor_source"],
        "sources_with_timestamps": sources_with_timestamps,
        "inferred_timestamp_count": len(inferred_timestamps),
        "inferred_timestamps": inferred_timestamps,
        "sources": sources_meta,
        "pairwise_similarity": analysis["pairwise_similarity"],
        "summary": analysis["summary"],
        "items": analysis["items"],
    }


def render_html_report(payload: dict[str, Any]) -> str:
    """Render standalone 3-language (vi / en / zh-TW) HTML verification report."""
    locales = load_all_locales()
    errors = validate_locales(locales)
    if errors:
        raise ValueError("i18n validation failed: " + "; ".join(errors))

    payload_json = _escape_script_json(payload)
    locales_json = _escape_script_json(locales)

    return f"""<!DOCTYPE html>
<html lang="{DEFAULT_LOCALE}">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title data-i18n="app.title">StudyMate – Công cụ Đối chiếu &amp; Xác minh Transcript</title>
  <style>
    :root {{
      --bg: #f5f7fb;
      --card: #ffffff;
      --border: #dce3ee;
      --text: #1c2434;
      --muted: #5a677d;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --ok-bg: #e8f7ee;
      --ok-text: #166534;
      --warn-bg: #fff4e5;
      --warn-text: #9a3412;
      --err-bg: #feecec;
      --err-text: #991b1b;
      --info-bg: #eaf2ff;
      --info-text: #1e40af;
      --diff-bg: #fde68a;
      --diff-text: #7c2d12;
      --radius: 10px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Noto Sans TC", "Microsoft JhengHei", "PingFang TC", "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }}
    header {{
      background: var(--card);
      border-bottom: 1px solid var(--border);
      padding: 16px 24px;
      position: sticky;
      top: 0;
      z-index: 20;
    }}
    .header-top {{
      max-width: 1380px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    .brand h1 {{
      margin: 0;
      font-size: 1.25rem;
      color: var(--text);
    }}
    .brand p {{
      margin: 2px 0 0;
      font-size: 0.9rem;
      color: var(--muted);
    }}
    .lang-box {{
      display: flex;
      align-items: center;
      gap: 8px;
      background: var(--bg);
      border: 1px solid var(--border);
      padding: 6px 10px;
      border-radius: 8px;
    }}
    .lang-box label {{
      font-size: 0.85rem;
      font-weight: 600;
      color: var(--text);
    }}
    .lang-box select {{
      font-family: inherit;
      font-size: 0.9rem;
      padding: 4px 8px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #fff;
      cursor: pointer;
    }}
    .nav-bar {{
      max-width: 1380px;
      margin: 10px auto 0;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 0.88rem;
    }}
    .nav-bar a {{
      color: var(--primary);
      text-decoration: none;
      font-weight: 600;
    }}
    .nav-bar a:hover {{ text-decoration: underline; }}
    main {{
      max-width: 1380px;
      margin: 20px auto 48px;
      padding: 0 20px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }}
    .disclaimer {{
      background: var(--info-bg);
      color: var(--info-text);
      border: 1px solid #bfdbfe;
      border-radius: var(--radius);
      padding: 10px 14px;
      font-size: 0.9rem;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px 18px;
    }}
    .card h2 {{
      margin: 0 0 12px;
      font-size: 1.05rem;
    }}
    .stats-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 10px;
    }}
    .stat-item {{
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }}
    .stat-label {{
      font-size: 0.8rem;
      color: var(--muted);
    }}
    .stat-value {{
      font-size: 1.05rem;
      font-weight: 700;
      margin-top: 2px;
      word-break: break-word;
    }}
    .audio-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      margin-top: 8px;
    }}
    .btn {{
      font-family: inherit;
      font-size: 0.88rem;
      font-weight: 600;
      padding: 7px 13px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: #fff;
      color: var(--text);
      cursor: pointer;
    }}
    .btn:hover {{ background: var(--bg); }}
    .btn-primary {{
      background: var(--primary);
      border-color: var(--primary);
      color: #fff;
    }}
    .btn-primary:hover {{ background: var(--primary-hover); }}
    .btn-sm {{
      padding: 4px 9px;
      font-size: 0.82rem;
    }}
    .alert {{
      margin-top: 8px;
      padding: 8px 12px;
      border-radius: 7px;
      font-size: 0.88rem;
      display: none;
    }}
    .alert.show {{ display: block; }}
    .alert-error {{ background: var(--err-bg); color: var(--err-text); border: 1px solid #fecaca; }}
    .alert-success {{ background: var(--ok-bg); color: var(--ok-text); border: 1px solid #bbf7d0; }}
    .alert-warn {{ background: var(--warn-bg); color: var(--warn-text); border: 1px solid #fed7aa; }}
    .filter-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}
    .filter-btn.active {{
      background: var(--primary);
      border-color: var(--primary);
      color: #fff;
    }}
    .search-input {{
      flex: 1 1 240px;
      font-family: inherit;
      font-size: 0.9rem;
      padding: 7px 11px;
      border: 1px solid var(--border);
      border-radius: 7px;
    }}
    .meta-bar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-top: 10px;
      font-size: 0.86rem;
      color: var(--muted);
    }}
    .segment-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 16px;
      margin-bottom: 14px;
    }}
    .segment-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border);
    }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }}
    .badge-ok {{ background: var(--ok-bg); color: var(--ok-text); }}
    .badge-warn {{ background: var(--warn-bg); color: var(--warn-text); }}
    .badge-err {{ background: var(--err-bg); color: var(--err-text); }}
    .badge-info {{ background: var(--info-bg); color: var(--info-text); }}
    .cols-3 {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-top: 12px;
    }}
    @media (max-width: 960px) {{
      .cols-3 {{ grid-template-columns: 1fr; }}
    }}
    .src-col {{
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }}
    .src-title {{
      font-size: 0.82rem;
      font-weight: 700;
      color: var(--muted);
      margin-bottom: 6px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }}
    .src-text {{
      font-size: 0.96rem;
      word-break: break-word;
      overflow-wrap: anywhere;
    }}
    .diff-mark {{
      background: var(--diff-bg);
      color: var(--diff-text);
      padding: 0 2px;
      border-radius: 3px;
    }}
    .empty-text {{
      color: var(--muted);
      font-style: italic;
      font-size: 0.88rem;
    }}
    .details-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 10px;
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px dashed var(--border);
      font-size: 0.86rem;
    }}
    .detail-box {{
      background: #fafcff;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
    }}
    .detail-box h4 {{
      margin: 0 0 6px;
      font-size: 0.84rem;
      color: var(--muted);
    }}
    .detail-box ul {{
      margin: 0;
      padding-left: 18px;
    }}
    .notes-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px;
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px dashed var(--border);
    }}
    .note-field label {{
      display: block;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 4px;
    }}
    .note-field textarea, .status-select {{
      width: 100%;
      font-family: inherit;
      font-size: 0.86rem;
      padding: 6px 8px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #fff;
    }}
    .note-field textarea {{
      min-height: 54px;
      resize: vertical;
    }}
    .ai-box {{
      margin-top: 8px;
      font-size: 0.82rem;
      color: var(--muted);
      background: #f8fafc;
      border: 1px dashed var(--border);
      border-radius: 6px;
      padding: 6px 10px;
    }}
    .hidden-input {{ display: none; }}
    .pagination-bar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin: 12px 0;
      padding: 10px 14px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      font-size: 0.88rem;
    }}
    .pagination-group {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .pagination-bar select {{
      font-family: inherit;
      font-size: 0.86rem;
      padding: 4px 8px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #fff;
    }}
    .btn:disabled {{
      opacity: 0.5;
      cursor: not-allowed;
    }}
  </style>
</head>
<body>
  <header>
    <div class="header-top">
      <div class="brand">
        <h1 data-i18n="app.title"></h1>
        <p data-i18n="app.subtitle"></p>
      </div>
      <div class="lang-box">
        <label for="langSelect" data-i18n="language.label"></label>
        <select id="langSelect" aria-label="Language Selector">
          <option value="vi" data-i18n="language.vi">Tiếng Việt</option>
          <option value="en" data-i18n="language.en">English</option>
          <option value="zh-TW" data-i18n="language.zh_tw">繁體中文</option>
        </select>
      </div>
    </div>
    <nav class="nav-bar">
      <a href="#overviewSection" data-i18n="navigation.overview"></a>
      <a href="#audioSection" data-i18n="navigation.audio"></a>
      <a href="#comparisonSection" data-i18n="navigation.comparison"></a>
      <a href="#exportSection" data-i18n="navigation.review"></a>
    </nav>
  </header>

  <main>
    <div class="disclaimer" data-i18n="app.disclaimer"></div>

    <section id="overviewSection" class="card">
      <h2 data-i18n="overview.title"></h2>
      <div id="overviewGrid" class="stats-grid"></div>
    </section>

    <section id="audioSection" class="card">
      <h2 data-i18n="audio.title"></h2>
      <div style="font-size:0.88rem;color:var(--muted);" data-i18n="audio.help"></div>
      <div class="audio-row">
        <input id="audioFileInput" class="hidden-input" type="file" accept="audio/*,video/*" />
        <button id="selectAudioBtn" class="btn btn-primary" type="button" data-i18n="audio.select_file"></button>
        <button id="replayBtn" class="btn" type="button" data-i18n="audio.replay"></button>
        <span id="audioFileStatus" style="font-size:0.88rem;color:var(--muted);"></span>
      </div>
      <div class="audio-row">
        <audio id="audioPlayer" controls style="width:100%;max-width:760px;"></audio>
      </div>
      <div id="audioAlert" class="alert alert-error"></div>
    </section>

    <section id="filterSection" class="card">
      <h2 data-i18n="filter.title"></h2>
      <div class="filter-row" id="filterButtons">
        <button class="btn filter-btn active" data-filter="all" type="button" data-i18n="filter.all"></button>
        <button class="btn filter-btn" data-filter="agreed" type="button" data-i18n="filter.agreed"></button>
        <button class="btn filter-btn" data-filter="disagreement" type="button" data-i18n="filter.disagreement"></button>
        <button class="btn filter-btn" data-filter="glossary" type="button" data-i18n="filter.glossary"></button>
        <button class="btn filter-btn" data-filter="english" type="button" data-i18n="filter.english"></button>
        <button class="btn filter-btn" data-filter="needs_review" type="button" data-i18n="filter.needs_review"></button>
        <input id="searchInput" class="search-input" type="search" data-i18n-placeholder="filter.search_placeholder" />
        <button id="resetFiltersBtn" class="btn" type="button" data-i18n="common.reset_filters"></button>
      </div>
      <div class="meta-bar">
        <span id="showingCount"></span>
        <span data-i18n="common.tooltip_diff"></span>
      </div>
    </section>

    <section id="exportSection" class="card">
      <h2 data-i18n="notes.title"></h2>
      <div class="audio-row">
        <button id="exportJsonBtn" class="btn btn-primary" type="button" data-i18n="notes.export_json"></button>
        <span id="storageHint" style="font-size:0.86rem;color:var(--muted);"></span>
      </div>
      <div id="exportAlert" class="alert alert-success"></div>
    </section>

    <section id="comparisonSection">
      <h2 style="margin:0 0 12px;font-size:1.08rem;" data-i18n="comparison.title"></h2>
      <div id="paginationTop" class="pagination-bar">
        <div class="pagination-group">
          <button id="prevPageBtn" class="btn btn-sm" type="button" data-i18n="pagination.prev"></button>
          <span id="pageInfoTop"></span>
          <button id="nextPageBtn" class="btn btn-sm" type="button" data-i18n="pagination.next"></button>
        </div>
        <div class="pagination-group">
          <label for="pageSizeSelect" data-i18n="pagination.per_page"></label>
          <select id="pageSizeSelect">
            <option value="25" selected>25</option>
            <option value="50">50</option>
            <option value="100">100</option>
            <option value="0" data-i18n="pagination.all">Tất cả</option>
          </select>
        </div>
      </div>
      <div id="segmentsContainer"></div>
      <div id="paginationBottom" class="pagination-bar">
        <div class="pagination-group">
          <button id="prevPageBtnBottom" class="btn btn-sm" type="button" data-i18n="pagination.prev"></button>
          <span id="pageInfoBottom"></span>
          <button id="nextPageBtnBottom" class="btn btn-sm" type="button" data-i18n="pagination.next"></button>
        </div>
      </div>
    </section>
  </main>

  <script id="i18n-data" type="application/json">{locales_json}</script>
  <script id="report-data" type="application/json">{payload_json}</script>
  <script>
    (function () {{
      const LOCALES = JSON.parse(document.getElementById("i18n-data").textContent);
      const REPORT = JSON.parse(document.getElementById("report-data").textContent);
      const LANG_STORAGE_KEY = "studymate_verification_lang";
      const NOTES_STORAGE_KEY = "studymate_verification_notes_" + (REPORT.created_at || "default");

      let currentLang = "{DEFAULT_LOCALE}";
      let currentFilter = "all";
      let searchQuery = "";
      let currentPage = 1;
      let pageSize = 25;
      let storageAvailable = true;
      let loadedAudioName = "";
      let loadedAudioUrl = "";
      let lastPlayRange = null;
      let activeStopEnd = null;
      let activeAudioAlertKey = "";
      let activeExportAlertKey = "";
      let notesState = {{}};

      function safeGetStorage(key) {{
        try {{
          return window.localStorage.getItem(key);
        }} catch (_) {{
          storageAvailable = false;
          return null;
        }}
      }}

      function safeSetStorage(key, value) {{
        try {{
          window.localStorage.setItem(key, value);
        }} catch (_) {{
          storageAvailable = false;
        }}
      }}

      function t(key, vars) {{
        const dict = LOCALES[currentLang] || LOCALES["{DEFAULT_LOCALE}"];
        let text = Object.prototype.hasOwnProperty.call(dict, key) ? dict[key] : key;
        if (vars) {{
          Object.keys(vars).forEach(function (k) {{
            text = text.replace("{{" + k + "}}", String(vars[k]));
          }});
        }}
        return text;
      }}

      function escapeHtml(str) {{
        return String(str || "")
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");
      }}

      function formatSec(sec) {{
        if (typeof sec !== "number" || !isFinite(sec)) return "";
        const m = Math.floor(sec / 60);
        const s = (sec % 60).toFixed(1).padStart(4, "0");
        return String(m).padStart(2, "0") + ":" + s;
      }}

      function loadNotes() {{
        const raw = safeGetStorage(NOTES_STORAGE_KEY);
        if (raw) {{
          try {{ notesState = JSON.parse(raw) || {{}}; }} catch (_) {{ notesState = {{}}; }}
        }}
      }}

      function getItemNote(item) {{
        const key = String(item.unit_id);
        if (!notesState[key]) {{
          notesState[key] = {{
            status: item.verification_status || "pending",
            confirmed: "",
            uncertain: "",
            vi_note: ""
          }};
        }}
        return notesState[key];
      }}

      function saveNotes() {{
        safeSetStorage(NOTES_STORAGE_KEY, JSON.stringify(notesState));
      }}

      function applyStaticTranslations() {{
        document.documentElement.lang = currentLang;
        document.title = t("app.title");
        document.querySelectorAll("[data-i18n]").forEach(function (el) {{
          el.textContent = t(el.getAttribute("data-i18n"));
        }});
        document.querySelectorAll("[data-i18n-placeholder]").forEach(function (el) {{
          el.setAttribute("placeholder", t(el.getAttribute("data-i18n-placeholder")));
        }});
        const statusEl = document.getElementById("audioFileStatus");
        if (loadedAudioName) {{
          statusEl.textContent = t("audio.loaded_file") + " " + loadedAudioName;
        }} else {{
          statusEl.textContent = t("audio.no_file_selected");
        }}
        const hintEl = document.getElementById("storageHint");
        hintEl.textContent = storageAvailable ? t("notes.save_local_hint") : t("notes.storage_unavailable");
        if (activeAudioAlertKey) {{
          document.getElementById("audioAlert").textContent = t(activeAudioAlertKey);
        }}
        if (activeExportAlertKey) {{
          document.getElementById("exportAlert").textContent = t(activeExportAlertKey);
        }}
      }}

      function renderOverview() {{
        const s = REPORT.summary;
        const providedSources = Object.keys(REPORT.sources).filter(function (k) {{
          return REPORT.sources[k] && REPORT.sources[k].provided;
        }});
        const sourceLabels = providedSources.map(function (k) {{
          return t("transcript." + k);
        }}).join(" · ");
        const dataStatus = providedSources.length === 3
          ? t("overview.data_status_full")
          : t("overview.data_status_partial");
        const durText = REPORT.audio && REPORT.audio.duration_sec
          ? REPORT.audio.duration_sec + " " + t("overview.seconds_unit")
          : t("overview.unknown");

        const cards = [
          [t("overview.audio_file"), (REPORT.audio && REPORT.audio.file_name) || t("overview.unknown")],
          [t("overview.duration"), durText],
          [t("overview.sources"), sourceLabels || t("overview.unknown")],
          [t("overview.data_status"), dataStatus],
          [t("overview.opencc"), REPORT.opencc_config || t("overview.unknown")],
          [t("overview.total_segments"), s.total_segments],
          [t("overview.agreed_segments"), s.agreed_segments],
          [t("overview.review_segments"), s.needs_review_segments],
          [t("overview.term_hits"), s.glossary_hit_segments],
          [t("overview.english_hits"), s.english_hit_segments]
        ];

        const grid = document.getElementById("overviewGrid");
        grid.innerHTML = cards.map(function (pair) {{
          return '<div class="stat-item"><div class="stat-label">' + escapeHtml(pair[0]) +
            '</div><div class="stat-value">' + escapeHtml(pair[1]) + '</div></div>';
        }}).join("");
      }}

      function renderDiffSpans(spans, fallbackText, isProvided) {{
        if (!isProvided) {{
          return '<span class="empty-text">' + escapeHtml(t("transcript.source_not_provided")) + '</span>';
        }}
        if (!fallbackText) {{
          return '<span class="empty-text">' + escapeHtml(t("transcript.no_data")) + '</span>';
        }}
        if (!spans || !spans.length) {{
          return escapeHtml(fallbackText);
        }}
        return spans.map(function (sp) {{
          const safe = escapeHtml(sp.text);
          return sp.diff ? '<span class="diff-mark">' + safe + '</span>' : safe;
        }}).join("");
      }}

      function categoryBadgeClass(cat) {{
        if (cat === "all_agree") return "badge-ok";
        if (cat === "two_agree_one_differs") return "badge-warn";
        if (cat === "all_differ") return "badge-err";
        return "badge-info";
      }}

      function matchesFilter(item) {{
        const note = getItemNote(item);
        if (currentFilter === "agreed" && item.agreement_category !== "all_agree") return false;
        if (currentFilter === "disagreement" && item.agreement_category === "all_agree") return false;
        if (currentFilter === "glossary" && (!item.glossary_matches || !item.glossary_matches.length)) return false;
        if (currentFilter === "english" && (!item.english_terms || !item.english_terms.length)) return false;
        if (currentFilter === "needs_review" && (!item.needs_review || note.status === "verified")) return false;

        if (searchQuery) {{
          const q = searchQuery.toLowerCase();
          const haystack = [
            item.sources.notebooklm.text,
            item.sources.breeze.text,
            item.sources.paraformer.text,
            (item.english_terms || []).join(" "),
            note.confirmed,
            note.uncertain,
            note.vi_note
          ].join(" ").toLowerCase();
          if (haystack.indexOf(q) === -1) return false;
        }}
        return true;
      }}

      function renderTimestampControls(item) {{
        if (item.timestamp_status === "exact" && item.start !== null && item.end !== null) {{
          return '<button class="btn btn-sm play-ts-btn" type="button" data-start="' + item.start + '" data-end="' + item.end + '">' +
            '▶ ' + formatSec(item.start) + ' – ' + formatSec(item.end) + ' (' + escapeHtml(t("audio.play")) + ')</button>' +
            ' <span class="badge badge-info">' + escapeHtml(t("audio.timestamp_exact")) + '</span>';
        }}
        if (item.timestamp_status === "estimated" && item.start !== null && item.end !== null) {{
          return '<button class="btn btn-sm play-ts-btn" type="button" data-start="' + item.start + '" data-end="' + item.end + '">' +
            '▶ ' + formatSec(item.start) + ' – ' + formatSec(item.end) + '</button>' +
            ' <span class="badge badge-warn">' + escapeHtml(t("audio.timestamp_estimated")) + '</span>';
        }}
        if (item.timestamp_status === "invalid") {{
          return '<span class="badge badge-err">' + escapeHtml(t("audio.timestamp_invalid")) + '</span>';
        }}
        return '<span class="badge badge-info">' + escapeHtml(t("audio.timestamp_none")) + '</span>';
      }}

      function renderSegments() {{
        const container = document.getElementById("segmentsContainer");
        const filtered = REPORT.items.filter(matchesFilter);
        document.getElementById("showingCount").textContent = t("filter.showing_count", {{
          shown: filtered.length,
          total: REPORT.items.length
        }});

        const totalPages = pageSize > 0 ? Math.max(1, Math.ceil(filtered.length / pageSize)) : 1;
        if (currentPage > totalPages) currentPage = totalPages;
        if (currentPage < 1) currentPage = 1;

        const pageText = t("pagination.page_info", {{ page: currentPage, total_pages: totalPages }});
        document.getElementById("pageInfoTop").textContent = pageText;
        document.getElementById("pageInfoBottom").textContent = pageText;
        document.getElementById("prevPageBtn").disabled = currentPage <= 1;
        document.getElementById("prevPageBtnBottom").disabled = currentPage <= 1;
        document.getElementById("nextPageBtn").disabled = currentPage >= totalPages;
        document.getElementById("nextPageBtnBottom").disabled = currentPage >= totalPages;

        if (!filtered.length) {{
          container.innerHTML = '<div class="card"><span class="empty-text">' + escapeHtml(t("filter.empty_result")) + '</span></div>';
          return;
        }}

        const pageItems = pageSize > 0
          ? filtered.slice((currentPage - 1) * pageSize, currentPage * pageSize)
          : filtered;

        container.innerHTML = pageItems.map(function (item) {{
          const note = getItemNote(item);
          const catKey = "comparison.category." + item.agreement_category;
          const catBadge = '<span class="badge ' + categoryBadgeClass(item.agreement_category) + '">' + escapeHtml(t(catKey)) + '</span>';
          const majorityNote = item.agreement_category === "two_agree_one_differs"
            ? '<div style="margin-top:6px;font-size:0.82rem;color:var(--warn-text);">' + escapeHtml(t("comparison.majority_warning")) + '</div>'
            : "";

          const cols = ["notebooklm", "breeze", "paraformer"].map(function (k) {{
            const provided = REPORT.sources[k] && REPORT.sources[k].provided;
            const slot = item.sources[k];
            let tsHint = "";
            if (slot.timestamp_status === "estimated" && slot.start !== null) {{
              tsHint = '<span class="badge badge-warn">' + escapeHtml(t("audio.timestamp_estimated")) + ' (' + Math.round((slot.alignment_confidence || 0) * 100) + '%)</span>';
            }}
            return '<div class="src-col">' +
              '<div class="src-title"><span>' + escapeHtml(t("transcript." + k)) + '</span>' + tsHint + '</div>' +
              '<div class="src-text">' + renderDiffSpans(item.diff_spans[k], slot.text, provided) + '</div>' +
              '</div>';
          }}).join("");

          const reasonsHtml = (item.reasons && item.reasons.length)
            ? '<ul>' + item.reasons.map(function (r) {{ return '<li>' + escapeHtml(t("reason." + r)) + '</li>'; }}).join("") + '</ul>'
            : '<span class="empty-text">' + escapeHtml(t("comparison.no_issues")) + '</span>';

          const glossaryHtml = (item.glossary_matches && item.glossary_matches.length)
            ? '<ul>' + item.glossary_matches.map(function (g) {{
                let line = '<strong>' + escapeHtml(g.canonical_zh) + '</strong>';
                if (g.pinyin) line += ' <code>' + escapeHtml(g.pinyin) + '</code>';
                if (g.en) line += ' — ' + escapeHtml(g.en);
                if (g.vi) line += ' (' + escapeHtml(g.vi) + ')';
                if (g.alias_hits && g.alias_hits.length) {{
                  const aliases = g.alias_hits.map(function (a) {{
                    return t("transcript." + a.source) + ': "' + a.original_alias + '"';
                  }}).join(", ");
                  line += '<br/><span class="badge badge-warn">' + escapeHtml(t("comparison.alias_detected")) + '</span> ' +
                    escapeHtml(t("comparison.original_alias")) + ': ' + escapeHtml(aliases);
                }}
                return '<li>' + line + '</li>';
              }}).join("") + '</ul>'
            : '<span class="empty-text">—</span>';

          const englishHtml = (item.english_terms && item.english_terms.length)
            ? item.english_terms.map(function (tok) {{ return '<span class="badge badge-info" style="margin:2px;">' + escapeHtml(tok) + '</span>'; }}).join(" ")
            : '<span class="empty-text">—</span>';

          const confText = item.alignment_confidence !== null && item.alignment_confidence !== undefined
            ? ' · ' + escapeHtml(t("audio.confidence_label")) + ': ' + Math.round(item.alignment_confidence * 100) + '%'
            : '';

          return '<article class="segment-card" data-unit-id="' + item.unit_id + '">' +
            '<div class="segment-header">' +
              '<div><strong>' + escapeHtml(t("comparison.segment_id")) + ' #' + item.unit_id + '</strong> ' + catBadge +
              '<span style="font-size:0.82rem;color:var(--muted);">' + confText + '</span></div>' +
              '<div>' + renderTimestampControls(item) + '</div>' +
            '</div>' +
            majorityNote +
            '<div class="cols-3">' + cols + '</div>' +
            '<div class="details-grid">' +
              '<div class="detail-box"><h4>' + escapeHtml(t("comparison.reasons_title")) + '</h4>' + reasonsHtml + '</div>' +
              '<div class="detail-box"><h4>' + escapeHtml(t("comparison.glossary_title")) + '</h4>' + glossaryHtml + '</div>' +
              '<div class="detail-box"><h4>' + escapeHtml(t("comparison.english_terms")) + '</h4>' + englishHtml + '</div>' +
            '</div>' +
            '<div class="ai-box">' + escapeHtml(t("review.ai_placeholder")) + '</div>' +
            '<div class="notes-grid">' +
              '<div class="note-field">' +
                '<label>' + escapeHtml(t("review.status_label")) + '</label>' +
                '<select class="status-select" data-field="status" data-unit-id="' + item.unit_id + '">' +
                  '<option value="pending"' + (note.status === "pending" ? " selected" : "") + '>' + escapeHtml(t("review.pending")) + '</option>' +
                  '<option value="ai_suggested"' + (note.status === "ai_suggested" ? " selected" : "") + '>' + escapeHtml(t("review.ai_suggested")) + '</option>' +
                  '<option value="verified"' + (note.status === "verified" ? " selected" : "") + '>' + escapeHtml(t("review.verified")) + '</option>' +
                  '<option value="insufficient_data"' + (note.status === "insufficient_data" ? " selected" : "") + '>' + escapeHtml(t("review.insufficient_data")) + '</option>' +
                '</select>' +
              '</div>' +
              '<div class="note-field">' +
                '<label>' + escapeHtml(t("notes.confirmed_label")) + '</label>' +
                '<textarea data-field="confirmed" data-unit-id="' + item.unit_id + '" placeholder="' + escapeHtml(t("notes.confirmed_placeholder")) + '">' + escapeHtml(note.confirmed) + '</textarea>' +
              '</div>' +
              '<div class="note-field">' +
                '<label>' + escapeHtml(t("notes.uncertain_label")) + '</label>' +
                '<textarea data-field="uncertain" data-unit-id="' + item.unit_id + '" placeholder="' + escapeHtml(t("notes.uncertain_placeholder")) + '">' + escapeHtml(note.uncertain) + '</textarea>' +
              '</div>' +
              '<div class="note-field">' +
                '<label>' + escapeHtml(t("notes.vi_note_label")) + '</label>' +
                '<textarea data-field="vi_note" data-unit-id="' + item.unit_id + '" placeholder="' + escapeHtml(t("notes.vi_note_placeholder")) + '">' + escapeHtml(note.vi_note) + '</textarea>' +
              '</div>' +
            '</div>' +
          '</article>';
        }}).join("");
      }}

      function renderAll() {{
        applyStaticTranslations();
        renderOverview();
        renderSegments();
      }}

      function showAudioError(key) {{
        activeAudioAlertKey = key;
        const alertEl = document.getElementById("audioAlert");
        alertEl.textContent = t(key);
        alertEl.classList.add("show");
      }}

      function clearAudioError() {{
        activeAudioAlertKey = "";
        const alertEl = document.getElementById("audioAlert");
        alertEl.textContent = "";
        alertEl.classList.remove("show");
      }}

      function playRange(startSec, endSec) {{
        const player = document.getElementById("audioPlayer");
        if (!loadedAudioName || !player.src) {{
          showAudioError("audio.error_no_file");
          return;
        }}
        if (!isFinite(startSec) || startSec < 0) {{
          showAudioError("audio.error_invalid_time");
          return;
        }}
        clearAudioError();
        lastPlayRange = {{ start: startSec, end: endSec }};
        activeStopEnd = isFinite(endSec) ? endSec : null;
        player.currentTime = startSec;
        player.play().catch(function () {{
          showAudioError("audio.error_load");
        }});
      }}

      // Initialize language from localStorage (default: vi)
      const savedLang = safeGetStorage(LANG_STORAGE_KEY);
      if (savedLang && Object.prototype.hasOwnProperty.call(LOCALES, savedLang)) {{
        currentLang = savedLang;
      }}
      loadNotes();

      const langSelect = document.getElementById("langSelect");
      langSelect.value = currentLang;
      langSelect.addEventListener("change", function () {{
        if (Object.prototype.hasOwnProperty.call(LOCALES, langSelect.value)) {{
          currentLang = langSelect.value;
          safeSetStorage(LANG_STORAGE_KEY, currentLang);
          renderAll();
        }}
      }});

      // Audio controls
      const audioInput = document.getElementById("audioFileInput");
      const audioPlayer = document.getElementById("audioPlayer");
      document.getElementById("selectAudioBtn").addEventListener("click", function () {{
        audioInput.click();
      }});
      audioInput.addEventListener("change", function () {{
        const file = audioInput.files && audioInput.files[0];
        if (!file) return;
        clearAudioError();
        if (loadedAudioUrl) URL.revokeObjectURL(loadedAudioUrl);
        loadedAudioName = file.name;
        loadedAudioUrl = URL.createObjectURL(file);
        audioPlayer.src = loadedAudioUrl;
        applyStaticTranslations();
      }});
      audioPlayer.addEventListener("error", function () {{
        if (loadedAudioName) showAudioError("audio.error_load");
      }});
      audioPlayer.addEventListener("timeupdate", function () {{
        if (activeStopEnd !== null && isFinite(activeStopEnd) && audioPlayer.currentTime >= activeStopEnd + 0.3) {{
          audioPlayer.pause();
          activeStopEnd = null;
        }}
      }});
      document.getElementById("replayBtn").addEventListener("click", function () {{
        if (!lastPlayRange) {{
          showAudioError(loadedAudioName ? "audio.error_invalid_time" : "audio.error_no_file");
          return;
        }}
        playRange(lastPlayRange.start, lastPlayRange.end);
      }});

      // Filters, search & pagination
      document.getElementById("filterButtons").addEventListener("click", function (ev) {{
        const btn = ev.target.closest(".filter-btn");
        if (!btn) return;
        currentFilter = btn.getAttribute("data-filter");
        currentPage = 1;
        document.querySelectorAll(".filter-btn").forEach(function (b) {{
          b.classList.toggle("active", b === btn);
        }});
        renderSegments();
      }});
      document.getElementById("searchInput").addEventListener("input", function (ev) {{
        searchQuery = ev.target.value.trim();
        currentPage = 1;
        renderSegments();
      }});
      document.getElementById("resetFiltersBtn").addEventListener("click", function () {{
        currentFilter = "all";
        searchQuery = "";
        currentPage = 1;
        document.getElementById("searchInput").value = "";
        document.querySelectorAll(".filter-btn").forEach(function (b) {{
          b.classList.toggle("active", b.getAttribute("data-filter") === "all");
        }});
        renderSegments();
      }});
      function changePage(delta) {{
        currentPage += delta;
        renderSegments();
        document.getElementById("comparisonSection").scrollIntoView({{ behavior: "smooth", block: "start" }});
      }}
      document.getElementById("prevPageBtn").addEventListener("click", function () {{ changePage(-1); }});
      document.getElementById("nextPageBtn").addEventListener("click", function () {{ changePage(1); }});
      document.getElementById("prevPageBtnBottom").addEventListener("click", function () {{ changePage(-1); }});
      document.getElementById("nextPageBtnBottom").addEventListener("click", function () {{ changePage(1); }});
      document.getElementById("pageSizeSelect").addEventListener("change", function (ev) {{
        pageSize = parseInt(ev.target.value, 10) || 0;
        currentPage = 1;
        renderSegments();
      }});

      // Delegate segment actions (play timestamp, edit notes/status)
      document.getElementById("segmentsContainer").addEventListener("click", function (ev) {{
        const playBtn = ev.target.closest(".play-ts-btn");
        if (playBtn) {{
          playRange(parseFloat(playBtn.getAttribute("data-start")), parseFloat(playBtn.getAttribute("data-end")));
        }}
      }});
      document.getElementById("segmentsContainer").addEventListener("change", function (ev) {{
        const el = ev.target;
        const unitId = el.getAttribute("data-unit-id");
        const field = el.getAttribute("data-field");
        if (unitId && field) {{
          const item = REPORT.items.find(function (x) {{ return String(x.unit_id) === String(unitId); }});
          if (item) {{
            const note = getItemNote(item);
            note[field] = el.value;
            saveNotes();
            if (field === "status" && currentFilter === "needs_review") {{
              renderSegments();
            }}
          }}
        }}
      }});
      document.getElementById("segmentsContainer").addEventListener("input", function (ev) {{
        const el = ev.target;
        if (el.tagName !== "TEXTAREA") return;
        const unitId = el.getAttribute("data-unit-id");
        const field = el.getAttribute("data-field");
        if (unitId && field) {{
          const item = REPORT.items.find(function (x) {{ return String(x.unit_id) === String(unitId); }});
          if (item) {{
            const note = getItemNote(item);
            note[field] = el.value;
            saveNotes();
            if (field === "status" && currentFilter === "needs_review") {{
              renderSegments();
            }}
          }}
        }}
      }});

      // Export review notes as separate JSON
      document.getElementById("exportJsonBtn").addEventListener("click", function () {{
        const exportObj = {{
          exported_at: new Date().toISOString(),
          ui_language: currentLang,
          report_created_at: REPORT.created_at,
          audio_file: REPORT.audio && REPORT.audio.file_name,
          opencc_config: REPORT.opencc_config,
          reviews: REPORT.items.map(function (item) {{
            const note = getItemNote(item);
            return {{
              unit_id: item.unit_id,
              start: item.start,
              end: item.end,
              timestamp_status: item.timestamp_status,
              agreement_category: item.agreement_category,
              verification_status: note.status,
              confirmed_content: note.confirmed,
              uncertain_content: note.uncertain,
              vi_note: note.vi_note
            }};
          }})
        }};
        const blob = new Blob([JSON.stringify(exportObj, null, 2)], {{ type: "application/json;charset=utf-8" }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "verification_notes_" + new Date().toISOString().slice(0, 10) + ".json";
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);

        activeExportAlertKey = "notes.export_success";
        const alertEl = document.getElementById("exportAlert");
        alertEl.textContent = t(activeExportAlertKey);
        alertEl.classList.add("show");
      }});

      renderAll();
    }})();
  </script>
</body>
</html>
"""


def write_verification_outputs(
    out_dir: Path,
    payload: dict[str, Any],
) -> dict[str, Path]:
    """Write comparison_report.html, comparison.json, review_items.csv, verification_summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison_json = out_dir / "comparison.json"
    summary_json = out_dir / "verification_summary.json"
    review_csv = out_dir / "review_items.csv"
    report_html = out_dir / "comparison_report.html"

    comparison_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary_data = {
        "tool": payload["tool"],
        "version": payload["version"],
        "created_at": payload["created_at"],
        "course_name": payload["course_name"],
        "audio": payload["audio"],
        "opencc_config": payload["opencc_config"],
        "normalization_rules": payload["normalization_rules"],
        "anchor_source": payload["anchor_source"],
        "sources_with_timestamps": payload["sources_with_timestamps"],
        "inferred_timestamp_count": payload["inferred_timestamp_count"],
        "sources": payload["sources"],
        "pairwise_similarity": payload["pairwise_similarity"],
        "summary": payload["summary"],
    }
    summary_json.write_text(
        json.dumps(summary_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with review_csv.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "unit_id",
                "start",
                "end",
                "timestamp_status",
                "alignment_confidence",
                "agreement_category",
                "verification_status",
                "needs_review",
                "reasons",
                "notebooklm_text",
                "breeze_text",
                "paraformer_text",
                "english_terms",
                "glossary_terms",
            ]
        )
        for item in payload["items"]:
            writer.writerow(
                [
                    item["unit_id"],
                    item["start"] if item["start"] is not None else "",
                    item["end"] if item["end"] is not None else "",
                    item["timestamp_status"],
                    item["alignment_confidence"] if item["alignment_confidence"] is not None else "",
                    item["agreement_category"],
                    item["verification_status"],
                    item["needs_review"],
                    "; ".join(item["reasons"]),
                    item["sources"]["notebooklm"]["text"],
                    item["sources"]["breeze"]["text"],
                    item["sources"]["paraformer"]["text"],
                    "; ".join(item["english_terms"]),
                    "; ".join(g["canonical_zh"] for g in item["glossary_matches"]),
                ]
            )

    report_html.write_text(render_html_report(payload), encoding="utf-8")

    return {
        "html": report_html,
        "comparison_json": comparison_json,
        "summary_json": summary_json,
        "review_csv": review_csv,
    }
