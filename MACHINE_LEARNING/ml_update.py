#!/usr/bin/env python3
"""
Convert ML.md → ML.html for local viewing.

The HTML is a single self-contained file: CSS, search/menu JS, and jQuery are
inlined so you can copy ML.html to Windows and open it without the vendor/
folder. (A relative script src="vendor/jquery-….js" would 404 after that copy,
and Menu / Search would do nothing.)

Run manually after editing the markdown:
    python3 ml_update.py

Optional:
    python3 ml_update.py --input ML.md --output ML.html
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

try:
    import markdown
except ImportError:
    print(
        "Missing dependency: install with  pip install markdown",
        file=sys.stderr,
    )
    sys.exit(1)


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "ML.md"
DEFAULT_OUTPUT = HERE / "ML.html"
JQUERY_REL = "vendor/jquery-3.7.1.min.js"

# Approximate GitHub Flavored Markdown heading IDs so in-doc #anchors keep working.
# GitHub removes punctuation (including / and —) but leaves the surrounding spaces,
# which become "--" after spaces → hyphens (do not collapse whitespace first).
_NON_SLUG_RE = re.compile(r"[^\w\- ]+", re.UNICODE)


def github_slugify(value: str, separator: str = "-", encoding: str | None = None) -> str:
    """Slugify heading text the way GitHub Flavored Markdown usually does."""
    text = str(value).strip().lower()
    text = _NON_SLUG_RE.sub("", text)
    text = text.strip()
    text = text.replace(" ", separator)
    return text or "section"


CSS = r"""
:root {
  --bg: #ffffff;
  --fg: #24292f;
  --muted: #57606a;
  --border: #d0d7de;
  --code-bg: #f6f8fa;
  --pre-bg: #f6f8fa;
  --link: #0969da;
  --link-hover: #0550ae;
  --table-stripe: #f6f8fa;
  --blockquote-border: #d0d7de;
  --hr: #d0d7de;
  --heading: #1f2328;
  --selection: #0969da33;
  --shadow: 0 1px 2px rgba(27, 31, 36, 0.04);
  --radius: 6px;
  --content-width: 52rem;
  --topbar-h: 3.25rem;
  --sidebar-w: 19.5rem;
  --font-body: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
  --sidebar-bg: #f6f8fa;
  --sidebar-fg: #24292f;
  --hit-bg: #ddf4ff;
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0d1117;
    --fg: #e6edf3;
    --muted: #8b949e;
    --border: #30363d;
    --code-bg: #161b22;
    --pre-bg: #161b22;
    --link: #2f81f7;
    --link-hover: #58a6ff;
    --table-stripe: #161b22;
    --blockquote-border: #3d444d;
    --hr: #30363d;
    --heading: #e6edf3;
    --selection: #2f81f733;
    --shadow: none;
    --sidebar-bg: #161b22;
    --sidebar-fg: #e6edf3;
    --hit-bg: #122445;
  }
}

*,
*::before,
*::after {
  box-sizing: border-box;
}

html {
  scroll-behavior: smooth;
  -webkit-text-size-adjust: 100%;
  text-size-adjust: 100%;
}

body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font-family: var(--font-body);
  font-size: 16px;
  line-height: 1.6;
  word-wrap: break-word;
  overflow-wrap: anywhere;
}

::selection {
  background: var(--selection);
}

.js-required {
  margin: 0;
  padding: 0.55rem 0.85rem;
  background: #fff8c5;
  color: #24292f;
  border-bottom: 1px solid #d4a72c;
  font-size: 0.9rem;
}

.js-required[hidden] {
  display: none !important;
}

@media (prefers-color-scheme: dark) {
  .js-required {
    background: #3d2f00;
    color: #e6edf3;
    border-bottom-color: #9e6a03;
  }
}

/* —— Top bar / search —— */
.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  display: flex;
  align-items: center;
  gap: 0.6rem;
  min-height: var(--topbar-h);
  padding: 0.45rem 0.75rem;
  background: color-mix(in srgb, var(--bg) 92%, transparent);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--border);
}

.topbar-btn {
  flex: 0 0 auto;
  appearance: none;
  border: 1px solid var(--border);
  background: var(--code-bg);
  color: var(--fg);
  border-radius: var(--radius);
  padding: 0.4rem 0.65rem;
  font: inherit;
  font-size: 0.875rem;
  font-weight: 600;
  cursor: pointer;
  line-height: 1.2;
}

.topbar-btn:hover,
.topbar-btn:focus-visible {
  border-color: var(--link);
  outline: none;
}

.search-wrap {
  position: relative;
  flex: 1 1 auto;
  min-width: 0;
  max-width: 40rem;
}

#doc-search {
  width: 100%;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--fg);
  border-radius: var(--radius);
  padding: 0.45rem 0.7rem;
  font: inherit;
  font-size: 0.95rem;
}

#doc-search:focus {
  outline: 2px solid var(--link);
  outline-offset: 1px;
}

#search-results {
  display: none;
  position: absolute;
  left: 0;
  right: 0;
  top: calc(100% + 0.25rem);
  max-height: min(60vh, 22rem);
  overflow: auto;
  -webkit-overflow-scrolling: touch;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
  z-index: 50;
}

#search-results.open {
  display: block;
}

#search-results .result {
  display: block;
  width: 100%;
  text-align: left;
  border: 0;
  border-bottom: 1px solid var(--border);
  background: transparent;
  color: var(--fg);
  padding: 0.55rem 0.75rem;
  font: inherit;
  font-size: 0.875rem;
  cursor: pointer;
}

#search-results .result:last-child {
  border-bottom: 0;
}

#search-results .result:hover,
#search-results .result:focus,
#search-results .result.active {
  background: var(--hit-bg);
  outline: none;
}

#search-results .result .section {
  display: block;
  color: var(--muted);
  font-size: 0.75rem;
  margin-top: 0.1rem;
}

#search-results .empty,
#search-results .hint {
  padding: 0.75rem;
  color: var(--muted);
  font-size: 0.875rem;
}

.topbar-title {
  display: none;
  flex: 0 1 auto;
  font-size: 0.875rem;
  font-weight: 600;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

@media (min-width: 900px) {
  .topbar-title {
    display: block;
    max-width: 12rem;
  }
}

/* —— Left sidebar TOC —— */
.sidebar {
  position: fixed;
  top: 0;
  left: 0;
  z-index: 60;
  width: min(var(--sidebar-w), 92vw);
  height: 100vh;
  height: 100dvh;
  background: var(--sidebar-bg);
  color: var(--sidebar-fg);
  border-right: 1px solid var(--border);
  transform: translateX(-105%);
  transition: transform 0.2s ease;
  display: flex;
  flex-direction: column;
  box-shadow: 4px 0 24px rgba(0, 0, 0, 0.08);
}

.sidebar.is-open,
body.nav-locked .sidebar {
  transform: translateX(0);
}

.sidebar-header {
  flex: 0 0 auto;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem 0.75rem;
  padding: 0.65rem 0.75rem;
  border-bottom: 1px solid var(--border);
  background: var(--bg);
}

.sidebar-header h2 {
  margin: 0;
  font-size: 0.95rem;
  font-weight: 700;
  flex: 1 1 auto;
}

.sidebar-header label {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.8rem;
  color: var(--muted);
  cursor: pointer;
  user-select: none;
}

.sidebar-header input[type="checkbox"] {
  accent-color: var(--link);
}

.sidebar-nav {
  flex: 1 1 auto;
  overflow: auto;
  -webkit-overflow-scrolling: touch;
  padding: 0.4rem 0.5rem 1.5rem;
  font-size: 0.78rem;
  line-height: 1.3;
}

.sidebar-filter-empty {
  display: none;
  padding: 0.75rem;
  color: var(--muted);
}

.sidebar-backdrop {
  display: none;
  position: fixed;
  inset: 0;
  z-index: 55;
  background: rgba(15, 20, 25, 0.35);
}

body.nav-open:not(.nav-locked) .sidebar-backdrop {
  display: block;
}

body.nav-locked {
  padding-left: min(var(--sidebar-w), 92vw);
}

body.nav-locked .topbar {
  left: min(var(--sidebar-w), 92vw);
  width: calc(100% - min(var(--sidebar-w), 92vw));
}

@media (max-width: 719px) {
  body.nav-locked {
    padding-left: 0;
  }
  body.nav-locked .topbar {
    left: 0;
    width: 100%;
  }
}

/* Compact TOC typography */
.toc-compact {
  margin: 0;
}

.toc-compact .toc-group {
  margin: 0.15rem 0 0.35rem;
  border: 1px solid var(--border);
  border-radius: 4px;
  background: var(--bg);
}

.toc-compact .toc-group > summary {
  list-style: none;
  cursor: pointer;
  font-weight: 650;
  font-size: 0.8rem;
  padding: 0.35rem 0.45rem;
  color: var(--heading);
  user-select: none;
}

.toc-compact .toc-group > summary::-webkit-details-marker {
  display: none;
}

.toc-compact .toc-group > summary::before {
  content: "▸";
  display: inline-block;
  width: 0.9em;
  color: var(--muted);
  transition: transform 0.15s ease;
}

.toc-compact .toc-group[open] > summary::before {
  transform: rotate(90deg);
}

.toc-compact .toc-group > summary:hover {
  background: var(--table-stripe);
}

.toc-compact ol,
.toc-compact ul {
  margin: 0;
  padding: 0.2rem 0.5rem 0.45rem 1.85rem;
}

.toc-compact li {
  margin: 0;
  padding: 0.05rem 0;
}

.toc-compact li + li {
  margin-top: 0;
}

.toc-compact a {
  color: var(--link);
  text-decoration: none;
  display: inline;
}

.toc-compact a:hover {
  text-decoration: underline;
  color: var(--link-hover);
}

.toc-compact a.is-active {
  font-weight: 700;
  background: var(--hit-bg);
  border-radius: 3px;
  padding: 0 0.15rem;
}

.toc-compact .toc-group.is-filtered-out,
.toc-compact li.is-filtered-out {
  display: none;
}

.toc-compact h3 {
  display: none; /* groups use summary instead */
}

.toc-compact h4 {
  display: block;
  margin: 0.35rem 0 0.15rem;
  padding: 0 0.35rem;
  font-size: 0.72rem;
  font-weight: 700;
  color: var(--muted);
  text-transform: none;
  letter-spacing: 0;
}

.page {
  width: min(100%, var(--content-width));
  margin: 0 auto;
  padding: 1.25rem 1rem 4rem;
}

@media (min-width: 768px) {
  .page {
    padding: 2rem 1.5rem 5rem;
  }
}

.markdown-body h1,
.markdown-body h2,
.markdown-body h3,
.markdown-body h4,
.markdown-body h5,
.markdown-body h6 {
  color: var(--heading);
  font-weight: 600;
  line-height: 1.25;
  margin-top: 1.6em;
  margin-bottom: 0.6em;
  scroll-margin-top: calc(var(--topbar-h) + 0.75rem);
}

.markdown-body h1 {
  font-size: 2rem;
  padding-bottom: 0.3em;
  border-bottom: 1px solid var(--border);
  margin-top: 0;
}

.markdown-body h2 {
  font-size: 1.5rem;
  padding-bottom: 0.3em;
  border-bottom: 1px solid var(--border);
}

.markdown-body h3 {
  font-size: 1.25rem;
}

.markdown-body h4 {
  font-size: 1.05rem;
}

.markdown-body p,
.markdown-body ul,
.markdown-body ol,
.markdown-body dl,
.markdown-body table,
.markdown-body pre,
.markdown-body blockquote {
  margin-top: 0;
  margin-bottom: 1rem;
}

.markdown-body ul,
.markdown-body ol {
  padding-left: 1.6em;
}

.markdown-body li + li {
  margin-top: 0.25em;
}

.markdown-body a {
  color: var(--link);
  text-decoration: none;
}

.markdown-body a:hover {
  color: var(--link-hover);
  text-decoration: underline;
}

.markdown-body a:focus-visible {
  outline: 2px solid var(--link);
  outline-offset: 2px;
  border-radius: 2px;
}

.markdown-body hr {
  height: 0;
  margin: 1.75rem 0;
  border: 0;
  border-top: 1px solid var(--hr);
}

.markdown-body strong {
  font-weight: 600;
}

.markdown-body blockquote {
  margin-left: 0;
  padding: 0 1em;
  color: var(--muted);
  border-left: 0.25em solid var(--blockquote-border);
}

.markdown-body code {
  font-family: var(--font-mono);
  font-size: 0.875em;
  background: var(--code-bg);
  padding: 0.15em 0.4em;
  border-radius: 4px;
  border: 1px solid var(--border);
}

.markdown-body pre {
  background: var(--pre-bg);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 0.85rem 1rem;
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  box-shadow: var(--shadow);
  line-height: 1.45;
}

.markdown-body pre code {
  background: transparent;
  border: 0;
  padding: 0;
  font-size: 0.85em;
  white-space: pre;
  word-break: normal;
  overflow-wrap: normal;
}

.markdown-body .table-wrap {
  width: 100%;
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  margin-bottom: 1rem;
  border: 1px solid var(--border);
  border-radius: var(--radius);
}

.markdown-body table {
  border-collapse: collapse;
  width: 100%;
  margin-bottom: 0;
  display: table;
  font-size: 0.95em;
}

.markdown-body th,
.markdown-body td {
  padding: 0.55rem 0.75rem;
  border: 1px solid var(--border);
  text-align: left;
  vertical-align: top;
}

.markdown-body th {
  font-weight: 600;
  background: var(--table-stripe);
}

.markdown-body tr:nth-child(2n) {
  background: var(--table-stripe);
}

.markdown-body img {
  max-width: 100%;
  height: auto;
}

.toc-stub {
  margin: 0 0 1.25rem;
  padding: 0.75rem 0.9rem;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--code-bg);
  font-size: 0.95rem;
}

.toc-stub button {
  appearance: none;
  border: 0;
  background: none;
  color: var(--link);
  font: inherit;
  font-weight: 600;
  cursor: pointer;
  padding: 0;
  text-decoration: underline;
}

.site-footer {
  margin-top: 3rem;
  padding-top: 1rem;
  border-top: 1px solid var(--border);
  color: var(--muted);
  font-size: 0.85rem;
}

@media print {
  .topbar,
  .sidebar,
  .sidebar-backdrop {
    display: none !important;
  }
  body.nav-locked {
    padding-left: 0 !important;
  }
  body {
    background: #fff;
    color: #000;
  }
  .page {
    max-width: none;
    padding: 0;
  }
  .markdown-body a {
    color: inherit;
    text-decoration: underline;
  }
  .markdown-body pre,
  .markdown-body .table-wrap {
    break-inside: avoid;
  }
}
"""


JS = r"""
(function ($) {
  "use strict";

  if (!$) {
    return;
  }

  var STORAGE_KEY = "ml-nav-locked";
  var $body = $(document.body);
  var $sidebar = $("#sidebar");
  var $backdrop = $("#sidebar-backdrop");
  var $search = $("#doc-search");
  var $results = $("#search-results");
  var $lock = $("#nav-lock");
  var searchIndex = [];
  var activeResult = -1;
  var hideTimer = null;

  function isLocked() {
    return $body.hasClass("nav-locked");
  }

  function openNav() {
    $body.addClass("nav-open");
    $sidebar.addClass("is-open").attr("aria-hidden", "false");
    $("#nav-toggle").attr("aria-expanded", "true");
  }

  function closeNav() {
    if (isLocked()) return;
    $body.removeClass("nav-open");
    $sidebar.removeClass("is-open").attr("aria-hidden", "true");
    $("#nav-toggle").attr("aria-expanded", "false");
  }

  function setLocked(locked) {
    $body.toggleClass("nav-locked", locked);
    $lock.prop("checked", locked);
    try {
      localStorage.setItem(STORAGE_KEY, locked ? "1" : "0");
    } catch (e) {}
    if (locked) {
      openNav();
    } else {
      // stay open until focus leaves
      openNav();
    }
  }

  function scheduleAutoHide() {
    if (isLocked()) return;
    clearTimeout(hideTimer);
    hideTimer = setTimeout(function () {
      if (!$sidebar.is(":hover") && !$sidebar.find(":focus").length) {
        closeNav();
      }
    }, 180);
  }

  function cancelAutoHide() {
    clearTimeout(hideTimer);
  }

  function buildSearchIndex() {
    searchIndex = [];
    $(".markdown-body h2[id], .markdown-body h3[id], .markdown-body h4[id]").each(function () {
      var $h = $(this);
      var id = $h.attr("id");
      if (!id || id === "contents") return;
      var title = $.trim($h.text());
      if (!title) return;
      var section = "";
      var $prevH2 = $h.is("h2") ? $h : $h.prevAll("h2").first();
      if ($prevH2.length && !$h.is("h2")) section = $.trim($prevH2.text());
      searchIndex.push({
        id: id,
        title: title,
        titleLower: title.toLowerCase(),
        section: section,
        sectionLower: section.toLowerCase()
      });
    });
  }

  function renderResults(query) {
    var q = $.trim(query || "").toLowerCase();
    $results.empty();
    activeResult = -1;

    if (!q) {
      $results.removeClass("open").attr("aria-hidden", "true");
      filterToc("");
      return;
    }

    filterToc(q);

    var hits = [];
    for (var i = 0; i < searchIndex.length; i++) {
      var item = searchIndex[i];
      if (item.titleLower.indexOf(q) !== -1 || item.sectionLower.indexOf(q) !== -1) {
        hits.push(item);
        if (hits.length >= 40) break;
      }
    }

    if (!hits.length) {
      $results.append($('<div class="empty"/>').text('No matches for "' + query + '"'));
    } else {
      for (var j = 0; j < hits.length; j++) {
        var h = hits[j];
        var $btn = $('<button type="button" class="result"/>')
          .attr("data-id", h.id)
          .append($("<strong/>").text(h.title));
        if (h.section) {
          $btn.append($('<span class="section"/>').text(h.section));
        }
        $results.append($btn);
      }
    }
    $results.addClass("open").attr("aria-hidden", "false");
  }

  function filterToc(q) {
    var $groups = $(".toc-compact .toc-group");
    if (!q) {
      $groups.removeClass("is-filtered-out");
      $(".toc-compact li").removeClass("is-filtered-out");
      $("#sidebar-filter-empty").hide();
      return;
    }
    var any = false;
    $groups.each(function () {
      var $g = $(this);
      var groupHit = $.trim($g.find("summary").text()).toLowerCase().indexOf(q) !== -1;
      var linkHits = 0;
      $g.find("li").each(function () {
        var $li = $(this);
        var text = $.trim($li.text()).toLowerCase();
        var hit = groupHit || text.indexOf(q) !== -1;
        $li.toggleClass("is-filtered-out", !hit);
        if (hit) linkHits++;
      });
      var show = groupHit || linkHits > 0;
      $g.toggleClass("is-filtered-out", !show);
      if (show) {
        any = true;
        if (!$g.prop("open")) $g.prop("open", true);
      }
    });
    $("#sidebar-filter-empty").toggle(!any);
  }

  function goToId(id) {
    if (!id) return;
    var el = document.getElementById(id);
    if (!el) return;
    history.pushState(null, "", "#" + id);
    el.scrollIntoView({ behavior: "smooth", block: "start" });
    $(".toc-compact a").removeClass("is-active");
    $('.toc-compact a[href="#' + id + '"]').addClass("is-active");
    $results.removeClass("open").attr("aria-hidden", "true");
    $search.val("");
    filterToc("");
    if (!isLocked()) closeNav();
  }

  function moveActive(delta) {
    var $items = $results.find(".result");
    if (!$items.length) return;
    activeResult = (activeResult + delta + $items.length) % $items.length;
    $items.removeClass("active").eq(activeResult).addClass("active")[0]
      .scrollIntoView({ block: "nearest" });
  }

  // Init lock from storage
  var saved = null;
  try {
    saved = localStorage.getItem(STORAGE_KEY);
  } catch (e) {}
  if (saved === "1") {
    setLocked(true);
  } else {
    $sidebar.attr("aria-hidden", "true");
  }

  buildSearchIndex();

  $("#nav-toggle, #open-toc-btn").on("click", function (e) {
    e.preventDefault();
    if ($body.hasClass("nav-open") || isLocked()) {
      if (!isLocked()) closeNav();
      else openNav();
    } else {
      openNav();
    }
  });

  $("#nav-close").on("click", function () {
    if (isLocked()) setLocked(false);
    closeNav();
  });

  $lock.on("change", function () {
    setLocked($lock.is(":checked"));
  });

  $backdrop.on("click", function () {
    closeNav();
  });

  $sidebar.on("mouseenter focusin", cancelAutoHide);
  $sidebar.on("mouseleave focusout", function (e) {
    var related = e.relatedTarget;
    if (related && $sidebar[0].contains(related)) return;
    scheduleAutoHide();
  });

  $(document).on("keydown", function (e) {
    if (e.key === "Escape") {
      $results.removeClass("open");
      if (!isLocked()) closeNav();
    }
  });

  // Debounced search (jQuery / AJAX-style async feel)
  var searchReq = 0;
  $search.on("input", function () {
    var q = $search.val();
    var req = ++searchReq;
    $results.html('<div class="hint">Searching…</div>').addClass("open");
    // microtask delay mimics async / AJAX without a server
    setTimeout(function () {
      if (req !== searchReq) return;
      renderResults(q);
    }, 120);
  });

  $search.on("focus", function () {
    if ($.trim($search.val())) renderResults($search.val());
  });

  $search.on("keydown", function (e) {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      moveActive(1);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      moveActive(-1);
    } else if (e.key === "Enter") {
      var $active = $results.find(".result.active");
      if (!$active.length) $active = $results.find(".result").first();
      if ($active.length) {
        e.preventDefault();
        goToId($active.attr("data-id"));
      }
    } else if (e.key === "Escape") {
      $results.removeClass("open");
      $search.blur();
    }
  });

  $results.on("click", ".result", function () {
    goToId($(this).attr("data-id"));
  });

  $(document).on("click", function (e) {
    if (!$(e.target).closest(".search-wrap").length) {
      $results.removeClass("open").attr("aria-hidden", "true");
    }
  });

  $(".toc-compact").on("click", "a[href^='#']", function () {
    var id = ($(this).attr("href") || "").slice(1);
    $(".toc-compact a").removeClass("is-active");
    $(this).addClass("is-active");
    if (!isLocked()) {
      // allow hash navigation then hide
      setTimeout(closeNav, 50);
    }
    if (id) {
      var el = document.getElementById(id);
      if (el) {
        // keep default hash behavior; ensure scroll margin respected
      }
    }
  });

  // "Back to Contents" links open the drawer
  $(document).on("click", 'a[href="#contents"]', function (e) {
    e.preventDefault();
    openNav();
    history.pushState(null, "", "#contents");
    $("#sidebar-nav").scrollTop(0);
  });

  // Highlight TOC for current hash on load
  if (location.hash && location.hash.length > 1) {
    var hid = location.hash.slice(1);
    $('.toc-compact a[href="#' + hid + '"]').addClass("is-active");
  }

  var banner = document.getElementById("js-required");
  if (banner) banner.hidden = true;
})(typeof jQuery !== "undefined" ? jQuery : null);
"""


HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>{title}</title>
  <style>
{css}
  </style>
</head>
<body>
  <p id="js-required" class="js-required" role="status">
    Menu and Search need JavaScript. If they do nothing, Windows may have blocked
    this file: in Explorer right-click it → Properties → check <strong>Unblock</strong> → reopen.
  </p>
  <a id="contents"></a>
  <header class="topbar" role="banner">
    <button type="button" class="topbar-btn" id="nav-toggle" aria-controls="sidebar" aria-expanded="false">Menu</button>
    <div class="search-wrap">
      <label class="visually-hidden" for="doc-search" style="position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);">Search</label>
      <input type="search" id="doc-search" placeholder="Search topics…" autocomplete="off" enterkeyhint="search">
      <div id="search-results" role="listbox" aria-label="Search results" aria-hidden="true"></div>
    </div>
    <div class="topbar-title">{title}</div>
  </header>

  <div id="sidebar-backdrop" class="sidebar-backdrop" aria-hidden="true"></div>

  <aside id="sidebar" class="sidebar" aria-label="Table of contents" aria-hidden="true">
    <div class="sidebar-header">
      <h2>Contents</h2>
      <label title="Keep the menu open while you read">
        <input type="checkbox" id="nav-lock"> Lock open
      </label>
      <button type="button" class="topbar-btn" id="nav-close">Close</button>
    </div>
    <div id="sidebar-filter-empty" class="sidebar-filter-empty">No matching topics</div>
    <nav id="sidebar-nav" class="sidebar-nav toc-compact">
{toc}
    </nav>
  </aside>

  <main class="page">
    <article class="markdown-body">
{body}
    </article>
    <footer class="site-footer">
      Generated from <code>{source_name}</code> via <code>ml_update.py</code>. Edit the markdown, then re-run the script.
    </footer>
  </main>

  {jquery_tag}
  <script>
{js}
  </script>
</body>
</html>
"""


TOC_STUB = """\
<div class="toc-stub" id="contents-stub">
  <strong>Contents</strong> live in the left menu.
  Use <button type="button" id="open-toc-btn">Menu</button>,
  press <strong>Lock open</strong> to keep it visible, or search from the top bar.
</div>
"""


def jquery_script_tag() -> str:
    """Inline jQuery so ML.html works after a copy to Windows (no vendor/ folder)."""
    path = HERE / JQUERY_REL
    if path.is_file():
        code = path.read_text(encoding="utf-8").strip()
        # A literal </script> inside an inline script would close the tag early.
        code = re.sub(r"</script>", r"<\\/script>", code, flags=re.IGNORECASE)
        return f"<script>\n{code}\n</script>"
    return '<script src="https://code.jquery.com/jquery-3.7.1.min.js"></script>'


def wrap_tables(body: str) -> str:
    """Wrap tables for horizontal scroll on narrow screens."""
    return re.sub(
        r"(<table>.*?</table>)",
        r'<div class="table-wrap">\1</div>',
        body,
        flags=re.DOTALL | re.IGNORECASE,
    )


def extract_title(md_text: str, fallback: str = "Machine Learning") -> str:
    for line in md_text.splitlines():
        if line.startswith("# "):
            return line[2:].strip() or fallback
    return fallback


def split_contents(md_text: str) -> tuple[str, str, str]:
    """
    Return (pre_contents, contents_md, body_md).
    Contents = from '## Contents' up to (but not including) the next H2.
    """
    match = re.search(r"^## Contents\s*$", md_text, re.MULTILINE)
    if not match:
        return md_text, "", ""

    start = match.start()
    after = md_text[match.end() :]
    next_h2 = re.search(r"^## .+", after, re.MULTILINE)
    if not next_h2:
        return md_text[:start], md_text[start:], ""

    end = match.end() + next_h2.start()
    pre = md_text[:start]
    contents = md_text[start:end]
    body = md_text[end:]
    return pre, contents, body


def convert_markdown(md_text: str) -> str:
    extensions = [
        "tables",
        "fenced_code",
        "sane_lists",
        "smarty",
        "toc",
        "attr_list",
    ]
    extension_configs = {
        "toc": {
            "permalink": False,
            "slugify": github_slugify,
            "toc_depth": "1-6",
        },
    }
    try:
        body = markdown.markdown(
            md_text,
            extensions=extensions,
            extension_configs=extension_configs,
            output_format="html5",
        )
    except Exception:
        body = markdown.markdown(
            md_text,
            extensions=["tables", "fenced_code", "sane_lists", "toc"],
            extension_configs={
                "toc": {"permalink": False, "slugify": github_slugify}
            },
            output_format="html5",
        )
    return wrap_tables(body)


def compact_toc_html(contents_md: str) -> str:
    """Turn the Contents markdown into a compact collapsible nav."""
    if not contents_md.strip():
        return "<p>No contents found.</p>"

    # Drop the "## Contents" heading; keep ### groups + lists
    lines = contents_md.splitlines()
    if lines and lines[0].startswith("## Contents"):
        lines = lines[1:]
    trimmed = "\n".join(lines).strip()
    raw = convert_markdown(trimmed)

    # Wrap each h3 + following siblings until next h3 in <details>
    parts: list[str] = []
    # Split on h3 tags
    tokens = re.split(r"(<h3[^>]*>.*?</h3>)", raw, flags=re.DOTALL | re.IGNORECASE)
    preamble = tokens[0].strip()
    if preamble:
        parts.append(f'<div class="toc-preamble">{preamble}</div>')

    i = 1
    while i < len(tokens):
        heading = tokens[i]
        chunk = tokens[i + 1] if i + 1 < len(tokens) else ""
        i += 2
        title = re.sub(r"<[^>]+>", "", heading).strip()
        title_esc = html.escape(title)
        # Remove nested h3 from chunk if any leftover
        chunk = chunk.strip()
        parts.append(
            f'<details class="toc-group" open>'
            f"<summary>{title_esc}</summary>"
            f"{chunk}"
            f"</details>"
        )

    return "\n".join(parts) if parts else raw


def build_html(md_text: str, source_name: str) -> str:
    title = extract_title(md_text)
    pre, contents_md, rest = split_contents(md_text)

    # Keep document title from pre; omit duplicate blank Contents in body
    pre_html = convert_markdown(pre) if pre.strip() else ""
    body_html = convert_markdown(rest) if rest.strip() else ""
    toc_html = compact_toc_html(contents_md)

    article = "\n".join(
        p for p in (pre_html, TOC_STUB, body_html) if p
    )

    jquery_tag = jquery_script_tag()

    return HTML_TEMPLATE.format(
        title=html.escape(title),
        css=CSS.strip(),
        js=JS.strip(),
        toc=toc_html,
        body=article,
        source_name=html.escape(source_name),
        jquery_tag=jquery_tag,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert ML.md to a local, mobile-friendly ML.html."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Markdown source (default: {DEFAULT_INPUT.name})",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"HTML destination (default: {DEFAULT_OUTPUT.name})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.input.resolve()
    dest = args.output.resolve()

    if not source.is_file():
        print(f"Input not found: {source}", file=sys.stderr)
        return 1

    md_text = source.read_text(encoding="utf-8")
    html_out = build_html(md_text, source.name)
    dest.write_text(html_out, encoding="utf-8")
    print(f"Wrote {dest} ({len(html_out):,} bytes) from {source.name}")
    jquery_path = HERE / JQUERY_REL
    if jquery_path.is_file():
        print("jQuery is inlined in the HTML — copy ML.html alone; vendor/ is not required.")
    else:
        print(
            f"Note: {JQUERY_REL} missing — HTML falls back to CDN jQuery "
            "(needs network when opened).",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
