#!/usr/bin/env python3
"""Build standalone PDFs for the suggested complement texts (C1..C5).

The body files were extracted verbatim from the main manuscript during the
50-page reduction. Each wrapper reuses the official UFS/DEC class, pulls
cross-references from the main manuscript (../main.aux via xr) and compiles
its own short ABNT reference list from ../referencias.bib.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANUSCRIPT = HERE.parent


def count_words(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").split())


def wrapper(entry: dict) -> str:
    ident = entry["id"]
    title = entry["title"]
    chapter = entry["source_chapter"]
    sections = "; ".join(entry.get("source_sections", []))
    body = entry["body_filename"]
    return rf"""% Gerado automaticamente por build_complementos.py
\documentclass{{ufs-dec-abntex2}}
\usepackage{{xr}}
\externaldocument{{../main}}
\graphicspath{{{{../}}{{../figuras/}}}}
\begin{{document}}
\chapter*{{{title}}}
\label{{ap:comp_{ident}}}
\begin{{center}}
\small\textit{{Texto de Complemento Sugerido --- Monografia de TCC (DEC/CCET/UFS) --- Gustavo Alexandre Souza Mello (2026)}}\\
\footnotesize Origem: {chapter} --- Seções: {sections}
\end{{center}}
\input{{{body}}}
\bibliography{{../referencias}}
\end{{document}}
"""


def compile_one(entry: dict) -> tuple[bool, int | None, str]:
    stem = Path(entry["pdf_filename"]).stem
    tex = HERE / f"{stem}.tex"
    tex.write_text(wrapper(entry), encoding="utf-8")
    env = os.environ.copy()
    env["TEXINPUTS"] = f"{MANUSCRIPT}:{HERE}:{env.get('TEXINPUTS', '')}"
    log = HERE / f"{stem}.log"
    cmds = [
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
        ["bibtex", stem],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
    ]
    for idx, cmd in enumerate(cmds):
        r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True)
        if r.returncode != 0:
            out = (r.stdout or b"").decode("utf-8", "replace") + "\n" + (r.stderr or b"").decode("utf-8", "replace")
            return False, None, f"{cmd[0]} failed ({r.returncode}): {out[-1200:]}"
    pdf = HERE / entry["pdf_filename"]
    if not pdf.exists():
        return False, None, "pdf not produced"
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", info)
    pages = int(m.group(1)) if m else None
    # Remove LaTeX intermediates but keep tex, pdf, body, manifest
    for ext in (".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".lof", ".lot", ".loq"):
        p = HERE / f"{stem}{ext}"
        if p.exists():
            p.unlink()
    return True, pages, "ok"


def main() -> int:
    manifest_path = HERE / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []
    for entry in manifest:
        body = HERE / entry["body_filename"]
        entry["word_count"] = count_words(body)
        ok, pages, msg = compile_one(entry)
        entry["pdf_pages"] = pages
        print(f"{entry['id']}: {msg} pages={pages} words={entry['word_count']}")
        if not ok:
            errors.append((entry["id"], msg))
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if errors:
        for ident, msg in errors:
            print(f"ERROR {ident}: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
