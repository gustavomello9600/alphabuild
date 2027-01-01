#!/usr/bin/env python3
"""Monta lâminas A4 (300 DPI) do estudo visual Gen16 best × BESO 3D Pareto.

Entradas reais:
  qa/studio_prints_tcc/export_4k/<CENARIO>_alphabuild_vs_beso_pareto_4k.png
  qa/studio_prints_tcc/metricas_oficiais.json (compare_beso_v57_gen16_best.json)
Saídas:
  qa/studio_prints_tcc/laminas_A4/{00_visao_geral,01_S1,...,10_G4}.png
  qa/studio_prints_tcc/laminas_A4/laminas_TCC_Gen16_best_vs_BESO_A4.pdf
As imagens 4K são exportações nativas do AlphaBuilder Studio HEAD v4.3.0; não há geometria sintética.
"""
from __future__ import annotations

import json
import pathlib
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parents[2]
ROOT = HERE / "qa" / "studio_prints_tcc"
EXPORTS = ROOT / "export_4k"
OUT = ROOT / "laminas_A4"
OUT.mkdir(parents=True, exist_ok=True)
METRICS = json.loads((ROOT / "metricas_oficiais.json").read_text(encoding="utf-8"))

W, H, DPI = 2480, 3508, 300
INK = (20, 32, 51)
MUTED = (91, 101, 119)
HAIR = (214, 221, 228)
PANEL = (244, 247, 249)
CYAN = (0, 122, 138)
GREEN = (6, 118, 71)
RED = (180, 35, 24)
AMBER = (161, 92, 7)
WHITE = (255, 255, 255)
DARK = (0, 0, 0)
_FONT_CANDIDATES = (
    pathlib.Path("/usr/share/fonts/liberation-sans-fonts"),
    pathlib.Path("/usr/share/fonts/truetype/liberation"),
)
FONT_DIR = next((p for p in _FONT_CANDIDATES if p.is_dir()), _FONT_CANDIDATES[0])


def font(size: int, style: str = "Regular") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / f"LiberationSans-{style}.ttf"), size)


def fmt(x: float, decimals: int = 2, signed: bool = False) -> str:
    text = f"{x:+.{decimals}f}" if signed else f"{x:.{decimals}f}"
    return text.replace(".", ",")


def fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, start: int, minimum: int, style: str = "Bold") -> ImageFont.FreeTypeFont:
    size = start
    while size > minimum:
        f = font(size, style)
        if draw.textbbox((0, 0), text, font=f)[2] <= max_width:
            return f
        size -= 2
    return font(minimum, style)


def wrap(draw: ImageDraw.ImageDraw, text: str, f: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        trial = word if not current else current + " " + word
        if draw.textlength(trial, font=f) <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


NAMES = {
    "S1_cantilever_long_center": ("S1", "Viga em balanço longa · carga central", "CANÔNICA"),
    "S2_cantilever_tip_bottom": ("S2", "Viga em balanço · carga na ponta inferior", "CANÔNICA"),
    "S3_cantilever_midspan_top": ("S3", "Viga em balanço · carga no meio do vão superior", "CANÔNICA"),
    "S4_rail_xy_center": ("S4", "Trilho XY · carga central", "CANÔNICA"),
    "S5_rail_xy_3d_eccentric": ("S5", "Trilho XY · excentricidade 3D", "CANÔNICA"),
    "S6_short_deep_clamp": ("S6", "Viga curta e profunda · engaste total", "CANÔNICA"),
    "G1_dual_pad_angled": ("G1", "Duplo apoio inclinado · DUAL_PAD_CLAMP", "OOD"),
    "G2_bridge_mbb": ("G2", "Ponte MBB · vão com apoio duplo", "OOD"),
    "G3_keepout_window": ("G3", "Janela de exclusão · KEEPOUT_WINDOW", "OOD"),
    "G4_thick_3d_48x24x12": ("G4", "Domínio espesso 3D · 48×24×12", "OOD"),
}

READINGS = {
    "S1": "AlphaBuild vence no score (+0,0480), com menor volume (−3,70 p.p.) e menor vacuidade. O BESO é mais rígido (menor compliance), evidenciando um compromisso de fronteira, não dominância em todas as métricas.",
    "S2": "AlphaBuild vence por +0,0693, reduzindo o volume de 13,02% para 7,50% e a vacuidade em 6,42 p.p. O BESO ainda é mais rígido; o ganho vem do menor custo de material.",
    "S3": "Derrota estreita: −0,0109 no score e compliance 5,1% maior no AlphaBuild. A geometria AlphaBuild é ligeiramente mais pesada (10,99% vs. 10,85% de volume, +0,14 p.p.) e menos vazia; o BESO leva vantagem global neste cenário.",
    "S4": "AlphaBuild vence por +0,0216, com 8,79% de volume contra 11,54% do BESO e menor vacuidade. O BESO é mais rígido (471,52 J vs. 642,70 J); o ganho AlphaBuild é de economia de massa.",
    "S5": "AlphaBuild vence por +0,0283, usando 8,62% de volume contra 9,91% e menor vacuidade. A compliance é praticamente equivalente (374,27 J vs. 364,76 J), com leve vantagem de rigidez para o BESO.",
    "S6": "Ganho pequeno no score (+0,0145), porém com vantagem física clara: AlphaBuild é mais rígido (112,60 J vs. 124,27 J), mantém volume quase idêntico e reduz a vacuidade em 8,04 p.p.",
    "G1": "AlphaBuild vence por +0,0792 e reduz o volume de 16,99% para 8,28% (−8,72 p.p.), com menor vacuidade. O BESO é bem mais rígido (203,00 J vs. 505,56 J); o ganho AlphaBuild decorre do grande alívio de massa.",
    "G2": "Única derrota OOD: −0,0331 no score. O AlphaBuild termina conectado, mas é menos rígido (76,21 J vs. 50,20 J), quase maciço na região central (vacuidade 6,39% vs. 54,35%) e atinge o limite de passos da Fase 2.",
    "G3": "AlphaBuild vence por +0,0850 usando 7,71% de volume contra 12,97% no BESO, com menor vacuidade. Ambos respeitam a janela proibida; o BESO é mais rígido (601,82 J vs. 816,28 J).",
    "G4": "Generalização para domínio não canônico: AlphaBuild vence por +0,0176 e é mais rígido (191,29 J vs. 230,97 J), com volume ligeiramente maior (10,89% vs. 10,45%) e bem menos vacuidade (33,41% vs. 49,03%).",
}


def draw_header(page: Image.Image, d: ImageDraw.ImageDraw, code: str, title: str, suite: str, scenario_id: str) -> None:
    d.text((140, 148), "ALPHABUILD STAGE 6  ·  ESTUDO VISUAL COMPARATIVO  ·  PRÉ-CEGO", font=font(32, "Bold"), fill=CYAN)
    full = f"{code} · {title}"
    title_font = fit_font(d, full, 2200, 88, 58)
    d.text((140, 222), full, font=title_font, fill=INK)
    small = font(36, "Regular")
    sid = scenario_id.replace("_", " ")
    label = f"Gen16 best (v5.7b)  ×  BESO 3D Pareto  ·  {sid}"
    # Limita eventuais IDs longos demais para não invadir o selo.
    while d.textlength(label, font=small) > 1960:
        label = label[:-2]
    d.text((142, 360), label, font=small, fill=MUTED)
    badge_text = suite
    bf = font(30, "Bold")
    tw = d.textlength(badge_text, font=bf)
    bx1, by1, bx0, by0 = 2340, 148, 2340 - int(tw) - 68, 148 + 58
    color = CYAN if suite == "CANÔNICA" else AMBER
    d.rounded_rectangle((bx0, by1, bx1, by0), radius=29, outline=color, width=3)
    d.text(((bx0 + bx1 - tw) / 2, by1 + 10), badge_text, font=bf, fill=color)
    d.line((140, 450, 2340, 450), fill=HAIR, width=3)
    d.line((140, 450, 500, 450), fill=CYAN, width=7)


def pane_crop(src: Image.Image, side: str) -> Image.Image:
    """Recorta o painel esquerdo (AlphaBuild) ou direito (BESO) da exportação 4K com margem."""
    W0, H0 = src.size
    half = W0 // 2
    pane = src.crop((0, 0, half, H0)) if side == "L" else src.crop((half, 0, W0, H0))
    gray = pane.convert("L").point(lambda v: 255 if v > 12 else 0)
    bbox = gray.getbbox()
    if bbox is None:
        raise RuntimeError("painel exportado vazio")
    pad = 78
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(half, bbox[2] + pad)
    y1 = min(H0, bbox[3] + pad)
    return pane.crop((x0, y0, x1, y1))


def add_view_card(page: Image.Image, pane: Image.Image, x: int, y: int, cw: int, ch: int) -> None:
    inner = Image.new("RGB", (cw, ch), DARK)
    max_w, max_h = cw - 56, ch - 56
    scale = min(max_w / pane.width, max_h / pane.height)
    nw, nh = int(pane.width * scale), int(pane.height * scale)
    resized = pane.resize((nw, nh), Image.Resampling.LANCZOS)
    inner.paste(resized, ((cw - nw) // 2, (ch - nh) // 2))
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, cw - 1, ch - 1), radius=34, fill=255)
    page.paste(inner, (x, y), mask)
    ImageDraw.Draw(page).rounded_rectangle((x, y, x + cw - 1, y + ch - 1), radius=34, outline=(43, 58, 76), width=3)


def draw_table(d: ImageDraw.ImageDraw, row: dict, y0: int) -> int:
    x0, x1 = 140, 2340
    widths = [720, 500, 500, 480]
    xs = [x0]
    for w in widths:
        xs.append(xs[-1] + w)
    head_h, row_h = 110, 104
    d.rounded_rectangle((x0, y0, x1, y0 + head_h), radius=20, fill=INK)
    headers = ["Métrica", "AlphaBuild", "BESO 3D Pareto", "Δ (A − B)"]
    for i, text in enumerate(headers):
        f = font(38, "Bold")
        if i == 0:
            d.text((xs[i] + 40, y0 + 32), text, font=f, fill=WHITE)
        else:
            tw = d.textlength(text, font=f)
            d.text((xs[i + 1] - 44 - tw, y0 + 32), text, font=f, fill=WHITE)
    delta_c = row["delta"]
    dcomp = row["ab_compliance"] - row["beso_compliance"]
    dv = row["ab_volume_pct"] - row["beso_volume_pct"]
    dh = row["ab_hollow_pct"] - row["beso_hollow_pct"]
    rows = [
        ("Score · recompensa v3.3 (maior melhor)", fmt(row["ab_score"], 4), fmt(row["beso_score"], 4), fmt(delta_c, 4, True), GREEN if delta_c > 0 else RED),
        ("Compliance · rigidez (menor melhor)", fmt(row["ab_compliance"], 2), fmt(row["beso_compliance"], 2), fmt(dcomp, 2, True), GREEN if dcomp < 0 else RED),
        ("Volume sólido · % do domínio", fmt(row["ab_volume_pct"], 2) + "%", fmt(row["beso_volume_pct"], 2) + "%", fmt(dv, 2, True) + " p.p.", INK),
        ("Vacuidade · % de vazios internos", fmt(row["ab_hollow_pct"], 2) + "%", fmt(row["beso_hollow_pct"], 2) + "%", fmt(dh, 2, True) + " p.p.", MUTED),
        ("Conectividade à carga", "Sim" if row["ab_connected"] else "Não", "Sim", "—", GREEN),
    ]
    y = y0 + head_h
    for idx, (label, a, b, delta, color) in enumerate(rows):
        fill = PANEL if idx % 2 == 0 else (250, 252, 253)
        d.rounded_rectangle((x0, y + 5, x1, y + row_h - 5), radius=14, fill=fill)
        d.text((xs[0] + 40, y + 30), label, font=font(38, "Regular"), fill=INK)
        for i, val in enumerate((a, b, delta)):
            f = font(40, "Bold" if i == 2 and idx in (0, 1) else "Regular")
            tw = d.textlength(val, font=f)
            d.text((xs[i + 2] - 44 - tw, y + 29), val, font=f, fill=color if i == 2 else INK)
        y += row_h
    return y


def build_plate(index: int, row: dict) -> pathlib.Path:
    scenario = row["scenario_id"]
    code, title, suite = NAMES[scenario]
    page = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(page)
    draw_header(page, d, code, title, suite, scenario)
    src_path = EXPORTS / f"{code}_alphabuild_vs_beso_pareto_4k.png"
    src = Image.open(src_path).convert("RGB")
    assert src.size == (3840, 2160), src.size
    left, right = pane_crop(src, "L"), pane_crop(src, "R")
    card_w, card_h, card_y = 1070, 960, 674
    card_x = [140, 1270]
    # Rótulos e score de cada método
    for x, label, sub, value, color in [
        (card_x[0], "AlphaBuild", "Gen16 best · v5.7b", row["ab_score"], CYAN),
        (card_x[1], "BESO 3D Pareto", "baseline de avaliação", row["beso_score"], AMBER),
    ]:
        d.rounded_rectangle((x + 8, 544, x + 20, 600), radius=6, fill=color)
        d.text((x + 38, 538), label, font=font(54, "Bold"), fill=INK)
        d.text((x + 38, 600), sub, font=font(30, "Regular"), fill=MUTED)
        score_text = "score " + fmt(value, 4)
        f = font(40, "Bold")
        tw = d.textlength(score_text, font=f)
        d.text((x + card_w - tw - 4, 550), score_text, font=f, fill=color)
    add_view_card(page, left, card_x[0], card_y, card_w, card_h)
    add_view_card(page, right, card_x[1], card_y, card_w, card_h)

    y = 1704
    d.text((140, y), "Métricas oficiais do cenário", font=font(48, "Bold"), fill=INK)
    d.line((140, y + 64, 2340, y + 64), fill=HAIR, width=2)
    table_end = draw_table(d, row, y + 90)

    # Leitura crítica
    box_y = table_end + 54
    box_h = 330
    win = row["delta"] > 0
    accent = GREEN if win else RED
    d.rounded_rectangle((140, box_y, 2340, box_y + box_h), radius=26, fill=PANEL)
    d.rounded_rectangle((140, box_y, 154, box_y + box_h), radius=7, fill=accent)
    verdict = "VITÓRIA NO SCORE" if win else "DERROTA NO SCORE"
    d.text((204, box_y + 30), f"Leitura do cenário  ·  {verdict}", font=font(40, "Bold"), fill=accent)
    body_font = font(39, "Regular")
    lines = wrap(d, READINGS[code], body_font, 2040)
    ty = box_y + 94
    for line in lines[:4]:
        d.text((204, ty), line, font=body_font, fill=INK)
        ty += 54

    # Nota metodológica e rodapé
    footer_y = max(ty + 60, 3040)
    d.line((140, footer_y, 2340, footer_y), fill=HAIR, width=2)
    nf = font(31, "Regular")
    notes = [
        "Score = recompensa v3.3 (maior melhor). Compliance menor indica maior rigidez; J = unidade registrada no estudo técnico.",
        "Volume e vacuidade em % do domínio; diferenças Δ em pontos percentuais (p.p.). Valores arredondados para exibição.",
        "Fonte das métricas: evaluation JSON oficial de 2027-01-01T15:36:17Z (Gen16 best; 6/6 canônicos e 4/4 OOD conectados).",
        "Imagens: exportação PNG A/B 4K nativa do AlphaBuilder Studio v4.3.0 sobre bancos reais de avaliação × showcase BESO.",
    ]
    ny = footer_y + 30
    for note in notes:
        d.text((140, ny), note, font=nf, fill=MUTED)
        ny += 46
    # Selo pré-cego
    blind = "ESTUDO PRÉ-CEGO · T1–T6 NÃO UTILIZADA NAS FIGURAS"
    bf = font(29, "Bold")
    tw = d.textlength(blind, font=bf)
    d.rounded_rectangle((140, ny + 20, 140 + int(tw) + 56, ny + 86), radius=33, outline=AMBER, width=3)
    d.text((168, ny + 34), blind, font=bf, fill=AMBER)
    d.text((2340 - 640, 3396), f"Lâmina {index:02d} / 10  ·  {code}", font=font(30, "Regular"), fill=MUTED)
    d.text((140, 3396), "QA AlphaBuilder Studio · Caderno de figuras para manuscrito TCC", font=font(30, "Regular"), fill=MUTED)
    out = OUT / f"{index:02d}_{code}_AlphaBuild_vs_BESO_A4_300dpi.png"
    page.save(out, dpi=(DPI, DPI), optimize=True)
    return out


def build_overview() -> pathlib.Path:
    page = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(page)
    d.text((140, 148), "ALPHABUILD STAGE 6  ·  ESTUDO VISUAL COMPARATIVO  ·  PRÉ-CEGO", font=font(32, "Bold"), fill=CYAN)
    d.text((140, 220), "Gen16 best × BESO 3D Pareto", font=font(92, "Bold"), fill=INK)
    d.text((142, 344), "Visão geral dos 10 cenários · AlphaBuild Gen16 best (v5.7b, época 1) · avaliação oficial", font=font(38, "Regular"), fill=MUTED)
    d.line((140, 432, 2340, 432), fill=HAIR, width=3)
    d.line((140, 432, 500, 432), fill=CYAN, width=7)

    # KPIs
    combo_a = METRICS["ab_combo"]
    combo_b = METRICS["beso_combo"]
    cards = [
        ("COMBO 50/50", f"{fmt(combo_a, 4)}  ×  {fmt(combo_b, 4)}", f"Δ {fmt(METRICS['combo_delta'], 4, True)} · 10/10 conectados", GREEN),
        ("CANÔNICA EXT · n=6", f"Δ {fmt(METRICS['ext_bootstrap']['mean_delta'], 4, True)}", f"IC95% [{fmt(METRICS['ext_bootstrap']['ci95_low'], 4, True)}, {fmt(METRICS['ext_bootstrap']['ci95_high'], 4, True)}] · 5W/0T/1L", GREEN),
        ("OOD · n=4", f"Δ {fmt(METRICS['ood_bootstrap']['mean_delta'], 4, True)}", f"IC95% [{fmt(METRICS['ood_bootstrap']['ci95_low'], 4, True)}, {fmt(METRICS['ood_bootstrap']['ci95_high'], 4, True)}] · 3W/0T/1L", AMBER),
        ("TODOS OS 10 · n=10", f"Δ {fmt(METRICS['all10_bootstrap']['mean_delta'], 4, True)}", f"IC95% [{fmt(METRICS['all10_bootstrap']['ci95_low'], 4, True)}, {fmt(METRICS['all10_bootstrap']['ci95_high'], 4, True)}] · 8W/0T/2L", GREEN),
    ]
    cx = [140, 700, 1260, 1820]
    cw = 520
    for x, (label, value, sub, color) in zip(cx, cards):
        d.rounded_rectangle((x, 500, x + cw, 800), radius=24, fill=PANEL, outline=HAIR, width=2)
        d.rounded_rectangle((x, 500, x + 12, 800), radius=6, fill=color)
        d.text((x + 40, 532), label, font=font(31, "Bold"), fill=MUTED)
        vf = fit_font(d, value, cw - 80, 62, 42, "Bold")
        d.text((x + 40, 592), value, font=vf, fill=INK)
        sf = font(28, "Regular")
        for j, line in enumerate(wrap(d, sub, sf, cw - 80)):
            d.text((x + 40, 690 + j * 38), line, font=sf, fill=MUTED)

    # Tabela comparativa dos 10 cenários
    y = 892
    d.text((140, y), "Resultados por cenário", font=font(48, "Bold"), fill=INK)
    y += 88
    cols = [140, 800, 1240, 1660, 2070, 2340]
    headers = ["Cenário", "AlphaBuild", "BESO", "Δ score", "Δ compliance"]
    d.rounded_rectangle((140, y, 2340, y + 96), radius=18, fill=INK)
    for i, h in enumerate(headers):
        f = font(36, "Bold")
        if i == 0:
            d.text((cols[0] + 32, y + 28), h, font=f, fill=WHITE)
        else:
            tw = d.textlength(h, font=f)
            d.text((cols[i + 1] - 32 - tw, y + 28), h, font=f, fill=WHITE)
    y += 96
    rh = 122
    for idx, row in enumerate(METRICS["per_scenario"]):
        code = NAMES[row["scenario_id"]][0]
        fill = PANEL if idx % 2 == 0 else (250, 252, 253)
        d.rounded_rectangle((140, y + 5, 2340, y + rh - 5), radius=14, fill=fill)
        title = f"{code} · {NAMES[row['scenario_id']][2]}"
        d.text((cols[0] + 32, y + 20), title, font=font(36, "Bold"), fill=INK)
        d.text((cols[0] + 32, y + 72), row["scenario_id"], font=font(27, "Regular"), fill=MUTED)
        vals = [fmt(row["ab_score"], 4), fmt(row["beso_score"], 4), fmt(row["delta"], 4, True), fmt(row["ab_compliance"] - row["beso_compliance"], 2, True)]
        for i, val in enumerate(vals):
            color = INK
            if i == 2:
                color = GREEN if row["delta"] > 0 else RED
            if i == 3:
                dcomp = row["ab_compliance"] - row["beso_compliance"]
                color = GREEN if dcomp < 0 else RED
            f = font(40, "Bold" if i == 2 else "Regular")
            tw = d.textlength(val, font=f)
            d.text((cols[i + 2] - 32 - tw, y + 38), val, font=f, fill=color)
        y += rh

    # Legenda e honestidade estatística
    y += 40
    box_y = y
    d.rounded_rectangle((140, box_y, 2340, box_y + 395), radius=26, fill=PANEL)
    d.rounded_rectangle((140, box_y, 154, box_y + 395), radius=7, fill=AMBER)
    d.text((204, box_y + 30), "Leitura honesta do gate robusto", font=font(42, "Bold"), fill=INK)
    notes = [
        "4/4 gates pré-cegos aprovados: 10/10 conectados, G2 conectado com score ≥ 0,40, Combo acima do BESO e liberação para T1–T6.",
        "Oito vitórias e duas derrotas no score (S3 e G2). O IC95% OOD ainda cruza levemente zero; o IC de todos os 10 é positivo.",
        "As imagens mostram as geometrias finais reais; a T1–T6 permanecia selada e não aberta na data deste caderno.",
    ]
    nf = font(36, "Regular")
    ny = box_y + 108
    for line in notes:
        for part in wrap(d, line, nf, 2020)[:2]:
            d.text((204, ny), part, font=nf, fill=INK)
            ny += 52
        ny += 12

    d.line((140, 3300, 2340, 3300), fill=HAIR, width=2)
    d.text((140, 3340), "Métricas: compare_beso_v57_gen16_best.json · 2027-01-01T15:36:17Z. Figuras: exportações nativas AlphaBuilder Studio v4.3.0.", font=font(29, "Regular"), fill=MUTED)
    d.text((140, 3392), "QA AlphaBuilder Studio · Caderno de figuras para manuscrito TCC · visão geral", font=font(30, "Regular"), fill=MUTED)
    out = OUT / "00_visao_geral_Gen16_best_vs_BESO_A4_300dpi.png"
    page.save(out, dpi=(DPI, DPI), optimize=True)
    return out


def main() -> None:
    rows = METRICS["per_scenario"]
    assert len(rows) == 10
    pages = [build_overview()]
    for i, row in enumerate(rows, start=1):
        pages.append(build_plate(i, row))
    # PDF multipágina a partir das lâminas A4 RGB 300 DPI
    imgs = [Image.open(p).convert("RGB") for p in pages]
    pdf = OUT / "laminas_TCC_Gen16_best_vs_BESO_A4.pdf"
    imgs[0].save(pdf, save_all=True, append_images=imgs[1:], resolution=DPI, title="AlphaBuild Gen16 best vs BESO 3D Pareto — Lâminas A4", author="QA AlphaBuilder Studio")
    print(f"{len(pages)} lâminas A4 ({W}×{H}px, {DPI} DPI) + {pdf.name} ({pdf.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
