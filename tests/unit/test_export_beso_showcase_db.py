"""Unit tests for BESO 3D Pareto -> Studio v4 Self-Play showcase SQLite exporter."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import numpy as np

from alphabuilder.src.logic.storage import deserialize_array
from scripts.export_beso_showcase_db import export_beso_showcase_db


def test_export_beso_showcase_db_generates_valid_studio_selfplay_db(tmp_path: Path):
    out_db = tmp_path / "beso3d_pareto_showcase.db"
    summary = export_beso_showcase_db(out_db=out_db, include_iso_v=False)
    assert summary["n_games"] == 10
    assert out_db.exists() and out_db.stat().st_size > 10_000
    assert not out_db.with_name(out_db.name + "-wal").exists()

    conn = sqlite3.connect(f"file:{out_db}?mode=ro", uri=True)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        rows = conn.execute(
            "SELECT g.game_id, g.bc_type, g.resolution, g.bc_masks_blob, g.forces_blob, "
            "g.domain_mask_blob, g.final_score, s.density_blob, s.phase, s.is_connected "
            "FROM games g JOIN game_steps s ON g.game_id = s.game_id ORDER BY g.game_id"
        ).fetchall()
        assert len(rows) == 10
        by_id = {r[0]: r for r in rows}
        # Verify G3 keepout domain_mask and G4 multi-res 48x24x12 shapes decode cleanly
        g3 = by_id["beso3d_pareto_G3_keepout_window"]
        assert g3[1] == "KEEPOUT_WINDOW"
        assert g3[5] is not None
        dm3 = deserialize_array(g3[5])
        assert dm3.shape == (64, 32, 8) and float((dm3 < 0.5).sum()) > 0

        g4 = by_id["beso3d_pareto_G4_thick_3d_48x24x12"]
        assert json.loads(g4[2]) == [48, 24, 12]
        d4 = deserialize_array(g4[7])
        assert d4.shape == (48, 24, 12) and float(d4.mean()) > 0.05

        for gid, _bc, res_j, bc_b, f_b, _dm_b, sc, d_b, ph, is_c in rows:
            res = tuple(json.loads(res_j))
            assert deserialize_array(bc_b).shape == (3, *res)
            assert deserialize_array(f_b).shape == (3, *res)
            assert deserialize_array(d_b).shape == res
            assert ph == "REFINEMENT" and is_c == 1 and -1.0 < float(sc) < 1.0, gid
    finally:
        conn.close()
