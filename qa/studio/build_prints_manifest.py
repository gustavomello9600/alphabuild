#!/usr/bin/env python3
"""Gera qa/studio_prints_tcc/manifest.json com dimensões, SHA-256 e margens auditadas dos 4K."""
from __future__ import annotations
import datetime
import hashlib
import json
import pathlib
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1] / "studio_prints_tcc"


def sha(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    out = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sources": {
            "alphaBuild": "eval_v57_gen16_best_canonical.db + eval_v57_gen16_best_ood.db (Gen16 best v5.7b)",
            "beso": "beso3d_pareto_showcase.db convertido de beso3d_geometries.npz + beso3d_benchmark_results.json",
            "metrics": "metricas_oficiais.json = compare_beso_v57_gen16_best.json 2027-01-01T15:36:17Z",
            "app": "AlphaBuilder Studio HEAD v4.3.0 no commit e212bb2 (correções QA c02fedb + e212bb2), binário nativo x86_64 compilado localmente, SQLite/WebGL reais",
        },
        "sets": {},
    }
    for label, pattern in [("capturas_studio", "capturas_studio/*.png"), ("export_4k", "export_4k/*.png"), ("laminas_A4", "laminas_A4/*.png")]:
        items = []
        for path in sorted(ROOT.glob(pattern)):
            im = Image.open(path)
            item = {"file": str(path.relative_to(ROOT)), "width": im.width, "height": im.height, "mode": im.mode, "bytes": path.stat().st_size, "sha256": sha(path)}
            if label == "export_4k":
                rgb = im.convert("RGB")
                assert rgb.size == (3840, 2160), rgb.size
                gray = rgb.convert("L").point(lambda v: 255 if v > 12 else 0)
                W, H = rgb.size
                left = gray.crop((0, 0, W // 2, H)).getbbox()
                right = gray.crop((W // 2, 0, W, H)).getbbox()
                right = (right[0] + W // 2, right[1], right[2] + W // 2, right[3])
                item["margins_px_pane_L"] = [left[0], W // 2 - left[2], left[1], H - left[3]]
                item["margins_px_pane_R"] = [right[0] - W // 2, W - right[2], right[1], H - right[3]]
                assert min(item["margins_px_pane_L"] + item["margins_px_pane_R"]) > 0, item
            if label == "laminas_A4":
                assert im.size == (2480, 3508), im.size
                item["dpi"] = [round(x, 2) for x in im.info.get("dpi", (0, 0))]
            items.append(item)
        out["sets"][label] = items
    pdf = ROOT / "laminas_A4/laminas_TCC_Gen16_best_vs_BESO_A4.pdf"
    out["pdf"] = {"file": str(pdf.relative_to(ROOT)), "bytes": pdf.stat().st_size, "sha256": sha(pdf)}
    (ROOT / "manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Manifest atualizado:", {k: len(v) for k, v in out["sets"].items()}, "PDF", out["pdf"]["bytes"], out["pdf"]["sha256"])


if __name__ == "__main__":
    main()
