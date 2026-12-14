# Auditoria Técnica — AlphaBuilder v4.4 Parte 1 (Gen 1–2)

## 1. Progressão Histórica no Benchmark Canônico `S1–S6` (Estendido)

| Versão | Conectados | Score Médio | Compliance Média | Volume Médio | Hollow XY | Inércia $I_y$ |
|---|---:|---:|---:|---:|---:|---:|
| v4.3 Gen 8 (Ext) | 6/6 | +0.4567 | 964.1 J | 11.67% | 1.5% | — |
| Gate A.2 (noswap) | 6/6 | +0.4961 | 510.0 J | 13.63% | 5.8% | 0.1595 |
| v4.4 Gen 1 (Ext) | 6/6 | +0.4865 | 464.3 J | 14.27% | 6.6% | 0.1535 |
| v4.4 Gen 2 (Ext) | 6/6 | +0.5277 | 351.8 J | 14.42% | 11.3% | 0.2143 |
| **BESO 3D Pareto (alvo)** | **6/6** | **+0.6235** | **299.0 J** | **11.03%** | **60.8%** | **0.3844** |

## 2. Comparação Cenário a Cenário — `v4.4 Gen 2` vs `BESO 3D Pareto`

| Cenário | Suite | Score `v4.4 G2` | Score BESO | `C` `v4.4 G2` | `C` BESO | Vol `v4.4 G2` | Vol BESO | Hollow `v4.4 G2` | $I_y$ `v4.4 G2` | Término |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S1_cantilever_long_center` | canonical_ext | +0.4014 | +0.5676 | 408.8 J | 289.6 J | 17.38% | 12.83% | 4.9% | 0.1596 | `MCTS_STOP` (P1=20, P2=69) |
| `S2_cantilever_tip_bottom` | canonical_ext | +0.4188 | +0.5210 | 715.0 J | 381.1 J | 13.29% | 13.02% | 1.1% | 0.1205 | `REWARD_CONVERGENCE` (P1=22, P2=88) |
| `S3_cantilever_midspan_top` | canonical_ext | +0.6542 | +0.7046 | 193.6 J | 162.9 J | 11.82% | 10.85% | 24.2% | 0.3241 | `MAX_PHASE2_STEPS` (P1=17, P2=96) |
| `S4_rail_xy_center` | canonical_ext | +0.3796 | +0.5259 | 401.9 J ✅ | 471.5 J | 18.36% | 11.54% | 0.9% | 0.1678 | `MCTS_STOP` (P1=19, P2=67) |
| `S5_rail_xy_3d_eccentric` | canonical_ext | +0.5071 | +0.6056 | 306.0 J ✅ | 364.8 J | 14.92% | 9.91% | 12.6% | 0.2109 | `MAX_PHASE2_STEPS` (P1=18, P2=96) |
| `S6_short_deep_clamp` | canonical_ext | +0.8054 | +0.8160 | 85.4 J ✅ | 124.3 J | 10.74% | 8.04% | 24.2% | 0.3029 | `MAX_PHASE2_STEPS` (P1=13, P2=96) |
| `G1_dual_pad_angled` | ood | +0.5160 | +0.5176 | 402.8 J | 203.0 J | 12.89% | 16.99% | 22.7% | 0.2572 | `MCTS_STOP` (P1=27, P2=37) |
| `G2_bridge_mbb` | ood | +0.4855 | +0.8192 | 846.2 J | 50.2 J | 8.79% | 13.23% | 0.7% | 0.3429 | `REWARD_CONVERGENCE` (P1=23, P2=54) |
| `G3_keepout_window` | ood | +0.1975 | +0.4529 | 2382.6 J | 601.8 J | 14.82% | 12.97% | 0.0% | 0.1294 | `MCTS_STOP` (P1=32, P2=75) |
| `G4_thick_3d_48x24x12` | ood | +0.3244 | +0.6616 | 1607.8 J | 231.0 J | 11.33% | 10.45% | 0.3% | 0.1173 | `MCTS_STOP` (P1=18, P2=40) |

## 3. Diagnóstico e Próxima Etapa (Parte 2: Gen 3 → Gen 5)

- **Vitórias já obtidas na Gen 2:** Compliance média caiu **-63,5%** vs `v4.3 Gen 8 EXT` (`964,1 J -> 351,8 J`), vencendo o BESO 3D em compliance em **3/6 cenários (`S4`, `S5`, `S6`)**. O oco médio dobrou de `5,8%` (Gate A.2) para **11.3%** (atingindo `24,2%` em `S3` e `S6`), com $I_y$ subindo para **0.2143**.
- **OOD `G1–G4`:** Conectividade recuperada para **4/4** (`score=+0.3808`, `C=1309.8 J` vs BESO `+0.6128`, `C=271.5 J`). `G1` praticamente empatou com o BESO (`+0,5160` vs `+0,5176`).
- **Gargalo remanescente para bater o BESO no score:** `S1` (`17,38%`, `hollow=4,9%`) e `S4` (`18,36%`, `hollow=0,9%`) ainda acionam `MCTS_STOP` cedo (`P2=67–69`) carregando sobrepeso de massa que penaliza o score v3.3 frente à banda ótima de `10,5%–13,0%`, e `Tier 3` (`48×24×12`, além de reforço em `T2` MBB/keepout) só entra a partir da **Gen 3** (`tier_weights = 0.25, 0.25, 0.25, 0.25`).
- **Figuras 3-vistas e trajetórias:**
  - `docs/figures/fig_v44_p1_01_geometry_3view_s1_s6.png`
  - `docs/figures/fig_v44_p1_02_geometry_3view_ood_g1_g4.png`
  - `docs/figures/fig_v44_p1_03_evolution_and_trajectories.png`
