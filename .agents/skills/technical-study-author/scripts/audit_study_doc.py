#!/usr/bin/env python3
r"""
Pre-compile hygiene validator for paired technical study documents (.md and .tex).

Checks enforced:
1. Zero explicit insight-staging labels (e.g., "eureka", "momento eureka", "descoberta surpreendente").
2. Zero Markdown syntax leaks in .tex ("**" bold or stray single backticks outside LaTeX `` quotes and verbatim).
3. Zero raw straight double quotes (") or raw ASCII arrows (->) in .tex prose (outside \texttt, \url, verbatim, tikzpicture).
4. All image paths referenced in .md (![](...)) and .tex (\includegraphics{...}) exist on disk.
5. Optional user-supplied forbidden regex patterns (e.g., stale numbers like --forbid-regex "1[.,]66").
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from typing import List, Tuple

FORBIDDEN_STAGING_PATTERNS = [
    r"\beureka\b",
    r"momento\s+eureka",
    r"descoberta\s+surpreendente",
    r"insight\s+surpreendente",
]


def strip_braced_command(line: str, cmd: str) -> str:
    """Remove \\cmd{...} handling nested braces and escaped delimiters."""
    out: List[str] = []
    i = 0
    token = f"\\{cmd}{{"
    n = len(line)
    while i < n:
        if line.startswith(token, i):
            i += len(token)
            depth = 1
            while i < n and depth > 0:
                if line[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if line[i] == "{":
                    depth += 1
                elif line[i] == "}":
                    depth -= 1
                i += 1
        else:
            out.append(line[i])
            i += 1
    return "".join(out)


def resolve_figure(ref: str, doc_dir: pathlib.Path, figures_dir: pathlib.Path | None) -> bool:
    if ref.startswith(("http://", "https://")):
        return True
    candidates = [doc_dir / ref]
    if figures_dir is not None:
        candidates.append(figures_dir / ref)
        candidates.append(figures_dir / pathlib.Path(ref).name)
    return any(p.exists() for p in candidates)


def audit_markdown(
    path: pathlib.Path,
    figures_dir: pathlib.Path | None,
    extra_forbid: List[str],
) -> List[str]:
    issues: List[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    in_fence = False
    for lineno, line in enumerate(lines, 1):
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for pat in FORBIDDEN_STAGING_PATTERNS + extra_forbid:
            if re.search(pat, line, re.IGNORECASE):
                issues.append(f"{path.name}:{lineno}: forbidden pattern /{pat}/ matched")
        for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", line):
            img_ref = m.group(1).strip().split()[0]
            if not resolve_figure(img_ref, path.parent, figures_dir):
                issues.append(f"{path.name}:{lineno}: missing figure '{img_ref}'")
    return issues


def audit_latex(
    path: pathlib.Path,
    figures_dir: pathlib.Path | None,
    extra_forbid: List[str],
) -> List[str]:
    issues: List[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    in_verbatim = False
    in_tikz = False

    for lineno, line in enumerate(lines, 1):
        if r"\begin{verbatim}" in line:
            in_verbatim = True
            continue
        if r"\end{verbatim}" in line:
            in_verbatim = False
            continue
        if in_verbatim:
            continue

        if r"\begin{tikzpicture}" in line:
            in_tikz = True
        if r"\end{tikzpicture}" in line:
            in_tikz = False

        # Ignore full-line comments and strip trailing unescaped LaTeX comments
        if line.lstrip().startswith("%"):
            continue
        code_part = re.sub(r"(?<!\\)%.*$", "", line)

        for pat in FORBIDDEN_STAGING_PATTERNS + extra_forbid:
            if re.search(pat, code_part, re.IGNORECASE):
                issues.append(f"{path.name}:{lineno}: forbidden pattern /{pat}/ matched")

        # Markdown bold leak
        if "**" in code_part:
            issues.append(f"{path.name}:{lineno}: possible Markdown bold '**' leak")

        # Stray single backticks (allow valid LaTeX opening double quotes ``)
        no_latex_quotes = code_part.replace("``", "")
        if "`" in no_latex_quotes:
            issues.append(f"{path.name}:{lineno}: stray backtick '`' (use \\texttt{{...}})")

        # Prose checks excluding \texttt{}, \url{}, and tikzpicture blocks
        prose = strip_braced_command(strip_braced_command(code_part, "texttt"), "url")
        if '"' in prose:
            issues.append(f"{path.name}:{lineno}: raw straight quote '\"' in LaTeX prose (use ``...'')")
        if not in_tikz and "->" in prose:
            issues.append(f"{path.name}:{lineno}: raw ASCII '->' in LaTeX prose (use $\\to$)")

        # Figure existence check
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", code_part):
            img_ref = m.group(1).strip()
            if not resolve_figure(img_ref, path.parent, figures_dir):
                issues.append(f"{path.name}:{lineno}: missing LaTeX figure '{img_ref}'")

    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit technical study .md and .tex files.")
    parser.add_argument("files", nargs="+", type=pathlib.Path, help="Paths to .md and/or .tex files")
    parser.add_argument(
        "--figures-dir",
        type=pathlib.Path,
        default=None,
        help="Optional directory containing figures (e.g., docs/figures)",
    )
    parser.add_argument(
        "--forbid-regex",
        action="append",
        default=[],
        help="Extra forbidden regex pattern (repeatable, e.g., stale parameter counts)",
    )
    args = parser.parse_args()

    all_issues: List[str] = []
    checked: List[Tuple[str, int]] = []

    for fpath in args.files:
        if not fpath.exists():
            all_issues.append(f"File not found: {fpath}")
            continue
        suffix = fpath.suffix.lower()
        if suffix == ".md":
            issues = audit_markdown(fpath, args.figures_dir, args.forbid_regex)
        elif suffix == ".tex":
            issues = audit_latex(fpath, args.figures_dir, args.forbid_regex)
        else:
            issues = [f"Unsupported file extension: {fpath}"]
        checked.append((str(fpath), len(issues)))
        all_issues.extend(issues)

    for fname, count in checked:
        status = "OK" if count == 0 else f"FAIL ({count} issues)"
        print(f"[audit] {fname}: {status}")

    if all_issues:
        print("\nFindings:")
        for item in all_issues:
            print(f"  - {item}")
        return 1

    print("\nAll hygiene checks passed with 0 issues.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
