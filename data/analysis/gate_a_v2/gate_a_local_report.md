# Gate A Local — Relatorio A/B/C (AlphaBuilder v4.4 MCTS Desbloqueado)

Gerado em `2026-12-03T00:05:27Z` | Melhor variante: **`noswap`** | Gate A aprovado por alguma variante: **NAO**

## 1. Resumo Agregado — Cenarios Canonicos (`S1–S6`)

| Variante | Conn | Score (fin / best) | C medio (fin / best J) | V (%) | Hollow XY (%) | Iy | Passos P2 | P2 ADD/REM | Rollbacks | Vence BESO (Score / C) | Gate A |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref: v4.3 Gen 8 EXT* | 6/6 | 0.4567 | 964.1 | 11.67 | 1.5 | --- | --- | --- | --- | --- | --- |
| *Ref: BESO 3D Pareto* | 6/6 | 0.6235 | 299.0 | 11.03 | 60.8 | --- | --- | --- | --- | --- | *Alvo* |
| `noswap` | 6/6 | 0.4961 / 0.4961 | 510.0 / 488.5 | 13.63 | 5.8 | 0.1595 | 75.8 | 13664/3312 | 5 | 0 / 1 | **FAIL** |
| `noswap_sed` | 6/6 | 0.4932 / 0.4931 | 478.1 / 440.4 | 13.50 | 4.3 | 0.1326 | 76.0 | 12820/2396 | 13 | 0 / 0 | **FAIL** |

## 2. Resumo Agregado — Generalizacao OOD (`G1–G4`)

| Variante | Conn | Score (fin / best) | C medio (fin / best J) | V (%) | Hollow XY (%) | Iy | Passos P2 | P2 ADD/REM | Vence BESO (Score / C) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref: v4.3 Gen 8 OOD* | --- | 0.3728 | 2354.4 | 12.07 | 9.0 | --- | --- | --- | --- |
| *Ref: BESO 3D OOD* | 4/4 | 0.6128 | 271.5 | 13.41 | 54.4 | --- | --- | --- | *Alvo* |
| `noswap` | 4/4 | 0.3647 / 0.3647 | 2464.3 / 2221.1 | 11.54 | 8.0 | 0.2135 | 47.8 | 6039/1124 | 0 / 0 |
| `noswap_sed` | 4/4 | 0.3997 / 0.3997 | 1168.5 / 976.2 | 12.97 | 6.9 | 0.2107 | 53.0 | 7058/1219 | 1 / 0 |

## 3. Deltas Diretos (SWAP vs NO-SWAP e +SED)

| Comparacao | Suite | dScore | dCompliance (J) | dVolume (%) | dHollow XY (%) | dIy |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `noswap_sed_minus_noswap` | `canonical` | -0.0029 | -31.93 | -0.13 | -1.5 | -0.0269 |
| `noswap_sed_minus_noswap` | `ood` | +0.0350 | -1295.85 | +1.43 | -1.0 | -0.0028 |

## 4. Quebra por Cenario

| Cenario | Ref BESO (Score / C / Hol%) | `noswap` (Score / C / V% / Hol% / P2) | `noswap_sed` (Score / C / V% / Hol% / P2) |
| --- | :---: | :---: | :---: |
| `G1_dual_pad_angled` | 0.5176 / 203.0 / 53.8% | +0.4742 / 521.5 / 13.0% / 24.5% / 48 | +0.5193 / 290.4 / 14.8% / 22.2% / 44 |
| `G2_bridge_mbb` | 0.8192 / 50.2 / 54.3% | +0.4353 / 918.4 / 9.8% / 1.1% / 72 | +0.4432 / 1074.8 / 8.4% / 0.0% / 31 |
| `G3_keepout_window` | 0.4529 / 601.8 / 60.5% | +0.1219 / 7664.4 / 10.7% / 5.8% / 36 | +0.1779 / 2834.7 / 14.6% / 5.5% / 54 |
| `G4_thick_3d_48x24x12` | 0.6616 / 231.0 / 49.0% | +0.4274 / 753.0 / 12.6% / 0.3% / 35 | +0.4586 / 474.1 / 14.2% / 0.0% / 83 |
| `S1_cantilever_long_center` | 0.5676 / 289.6 / 65.2% | +0.3644 / 824.3 / 14.6% / 0.0% / 53 | +0.3913 / 433.3 / 17.4% / 0.8% / 78 |
| `S2_cantilever_tip_bottom` | 0.5210 / 381.1 / 61.3% | +0.4170 / 597.4 / 14.4% / 0.0% / 62 | +0.3920 / 605.2 / 15.4% / 0.1% / 89 |
| `S3_cantilever_midspan_top` | 0.7046 / 162.9 / 54.3% | +0.6516 / 234.9 / 10.7% / 27.6% / 96 | +0.5811 / 385.8 / 10.6% / 1.9% / 96 |
| `S4_rail_xy_center` | 0.5259 / 471.5 / 62.3% | +0.3556 / 887.7 / 14.5% / 0.2% / 52 | +0.3675 / 827.3 / 14.4% / 0.5% / 49 |
| `S5_rail_xy_3d_eccentric` | 0.6056 / 364.8 / 63.5% | +0.4504 / 407.8 / 15.4% / 1.4% / 96 | +0.4631 / 470.3 / 14.1% / 2.1% / 53 |
| `S6_short_deep_clamp` | 0.8160 / 124.3 / 58.1% | +0.7374 / 108.0 / 12.0% / 5.7% / 96 | +0.7641 / 146.7 / 9.1% / 20.5% / 91 |
