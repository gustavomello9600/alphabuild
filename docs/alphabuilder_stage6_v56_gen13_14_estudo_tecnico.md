# Estudo Técnico — Stage 6 v5.6 Path A (Gen 13 completa + Gen 14 parcial)

**Data:** 27/12/2026 (20:27 BRT / 23:27 UTC)  
**Kernel Kaggle:** `gustavomello9600/alphabuilder-v5-6-path-a-gen13-14`  
**Artefatos locais (íntegros):** `data/kaggle_stage/stage6_v56_gen13_partial/`  
**Objetivo:** consolidar o que a run v5.6 produziu, explicar por que foi cancelada, diagnosticar criticamente os gargalos da Gen 13 e do parcial da Gen 14 frente à linhagem Gen 9–12 e ao BESO 3D Pareto, e estabelecer um plano realista, 100% BESO-free, até os **testes cegos T1–T6**.

---

## 1. O que a run produziu e por que foi cancelada

### 1.1 Contexto operacional e motivo do cancelamento
A run combinada Gen 13 + Gen 14 foi cancelada manualmente pelo autor na interface web do Kaggle (`CANCEL_ACKNOWLEDGED`) quando restavam apenas **~2h21** de cota semanal de GPU, enquanto a Gen 14 completa demandaria cerca de **~5h** (coleta + treino DDP + avaliação dupla). Como o Kaggle encerra sessões ao atingir 0h restante — sem "cheque especial" sobre a janela semanal seguinte — e o script original daquela versão não fazia upload incremental por geração, cancelar preservou a cota restante.

### 1.2 Recuperação íntegra dos artefatos (`847 MB`)
Apesar do cancelamento em voo, `kaggle kernels output` recuperou **100% da Gen 13** e **parte da Gen 14** em `data/kaggle_stage/stage6_v56_gen13_partial/`, todos validados com `zipfile.testzip() = None` (checkpoints) e `PRAGMA integrity_check = ok` (SQLite):

- **Checkpoints (`.pt`, 18,82 MB cada):** `v56_gen13_best.pt` (época 1), `v56_gen13_last.pt` (época 6), além das cópias em `stage6_v56_work/gen13_train/`.
- **Bancos SQLite (`.db`):**
  - `selfplay_v56_gen13.db` (`666,99 MB`): **36 jogos / 2.737 passos** (completo);
  - `eval_v56_gen13_ext.db` (`95,58 MB`): **6 jogos / 565 passos**;
  - `eval_v56_gen13_ood.db` (`46,26 MB`): **4 jogos / 298 passos**;
  - `stage6_v56_work/gen13_shards/shard_{0,1}.db`: 18 + 18 jogos (1.382 + 1.355 passos);
  - `stage6_v56_work/gen14_shards/shard_{0,1}.db` *(parcial)*: **3 + 4 jogos** (242 + 314 passos).
- **Resumos/logs JSON:** `v56_gen13_summary.json`, `v56_gen13_train_metrics.json`, `eval_v56_gen13_extended.json`, `eval_v56_gen13_ood.json`, `gen13_collection_audit.json`, `gen13_post_neural_bp_diagnostic.json`, `alphabuilder-v5-6-path-a-gen13-14.log`, e `gen14_shards/stats_{0,1}.json`.

### 1.3 Correções já aplicadas no repositório (`commit 4bcccdf`)
Antes da próxima run, três correções estruturais já foram implementadas e testadas (`pytest tests/unit/test_stage6_v56_upgrades.py`: 4 passed, 1 skipped):
1. Flag **`--forbid-p1-remove`** exclusiva de coleta de treino (`SelfPlayConfig.forbid_p1_remove`), mantendo a inferência de avaliação `v4.5` inalterada.
2. Avaliação automática do **`best_ep`** além do `last` ao final da geração.
3. Função **`_auto_upload_generation_snapshot(...)`** para publicar cada geração concluída em dataset privado no Kaggle.

---

## 2. Leitura crítica dos resultados (Gen 13 e parcial da Gen 14)

### 2.1 Coleta da Gen 13 (`182,06 min`)
- **Episódios:** 36 jogos, 2.737 passos, 2.765 sondas FEM.
- **Conectividade:** `77,78%` (28/36).
- **Fonte de blueprint:** `22` neural / `14` physics (`p2_start_low_c_lt10k_rate = 71,43%`).
- **Média dos conectados:** `score = 0,6917`, `V = 9,45%`, `Hollow = 40,32%` (100% com `Hollow ≥ 25%`), `Iy = 0,4596`.
- **Fechamento `v5.5`:** 116 tentativas, 3 vitórias.
- **Handoff de blueprint neural no passo 0:** **`8/10`** prontos no `last` (`7/10` no `best`).
- **Distribuição de famílias:** `cantilever_full_clamp` (9), `cantilever_rail_xy` (9), `bridge_mbb` (6), `dual_pad_angled` (3), `keepout_window` (3), `corner_l_support` (2), `multires_cant_full_clamp` (2), `multires_cant_rail_xy` (1), `two_point_load` (1).

### 2.2 Avaliação da Gen 13 (`v56_gen13_last.pt`, inferência `v4.5` pura)
Tempo total da Gen 13 (coleta + treino + eval dupla): **`286,68 min`**.

- **S1–S6 (EXT):** **`+0,5379`** (`6/6` conectados, `C = 447,8`, `V = 12,55%`, `Hollow = 22,18%`, `Iy = 0,2579`, **`MAE = 0,0571`**).
- **G1–G4 (OOD):** **`+0,1647`** (`3/4` conectados; **excluindo `G2`: `+0,5529`**; `C = 601,9`, `V = 8,60%`, `Hollow = 41,82%`, `Iy = 0,4015`, `MAE = 0,1445`).
- **Combo:** **`+0,3513`**.

| Cenário | Score | C | V (%) | Hollow (%) | Iy | Encerramento |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `S1_cantilever_long_center` | **+0,5836** | 461,4 | 8,42 | 56,2 | 0,412 | `REWARD_CONVERGENCE` |
| `S2_cantilever_tip_bottom` | +0,3778 | 692,4 | 14,29 | 4,1 | 0,114 | `MAX_PHASE2_STEPS` |
| `S3_cantilever_midspan_top` | +0,5859 | 180,3 | 14,98 | 10,9 | 0,227 | `MAX_PHASE2_STEPS` |
| `S4_rail_xy_center` | **+0,5496** | 754,8 | 7,73 | 58,2 | 0,457 | `REWARD_CONVERGENCE` |
| `S5_rail_xy_3d_eccentric` | +0,4154 | 514,1 | 15,43 | 0,4 | 0,097 | `MCTS_STOP` |
| `S6_short_deep_clamp` | +0,7148 | 84,0 | 14,47 | 3,3 | 0,240 | `MCTS_STOP` |
| `G1_dual_pad_angled` | **+0,5830** | 564,6 | 8,15 | 51,2 | 0,434 | `REWARD_CONVERGENCE` |
| `G2_bridge_mbb` | **-1,0000** | — | 7,20 | 16,8 | 0,319 | `PHASE1_STAGNATION` |
| `G3_keepout_window` | **+0,5343** | 753,3 | 8,35 | 57,0 | 0,465 | `MCTS_STOP` |
| `G4_thick_3d_48x24x12` | +0,5415 | 487,7 | 10,71 | 42,3 | 0,388 | `MCTS_STOP` |

**Recordes 100% BESO-free:** `S4` (`+0,550`, `V = 7,73%`), `G1` (`+0,583`, `V = 8,15%`) e `G3` (`+0,534`, `V = 8,35%`) superaram a fronteira de sobrevivência do BESO com `Hollow > 51%`. Também venceu em `S1` (`+0,584`, `V = 8,42%`, `Hollow = 56,2%`).

### 2.3 Treino DDP e overfitting após a época 1

| Época | LR | Tempo (s) | Comb Val Loss | Val MAE | Val Policy | Val BP | Train Loss | Train MAE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (best)** | `1,80e-05` | 495,6 | **0,6349** | **0,0304** | **0,6085** | 0,0187 | 0,7732 | 0,0291 |
| 2 | `1,65e-05` | 495,1 | 0,6611 | 0,0367 | 0,6157 | 0,0185 | 0,7564 | 0,0256 |
| 3 | `1,24e-05` | 493,2 | 0,6795 | 0,0441 | 0,6172 | 0,0189 | 0,7510 | 0,0240 |
| 4 | `7,40e-06` | 495,5 | 0,6870 | 0,0433 | 0,6310 | 0,0188 | 0,7212 | 0,0222 |
| 5 | `3,35e-06` | 494,8 | 0,7035 | 0,0460 | 0,6402 | 0,0188 | 0,7114 | 0,0217 |
| **6 (last)** | `1,80e-06` | 498,9 | 0,6990 | 0,0444 | 0,6418 | 0,0187 | 0,6972 | 0,0206 |

**Diagnóstico:** overfitting inequívoco após a época 1. O `train_loss` caiu de `0,7732 → 0,6972` e o `train_mae` de `0,0291 → 0,0206`, enquanto o `combined_val_loss` subiu **`+0,0641`** (`0,6349 → 0,6990`) e o `val_mae` piorou **`+46%`** (`0,0304 → 0,0444`). Mesmo assim, o pipeline avaliou apenas o `last` (época 6).

### 2.4 Parcial recuperado da Gen 14
Dos 36 episódios previstos, **5 finalizaram** (`stats_{0,1}.json`) e outros **2 estavam em voo** nos bancos SQLite (`shard_0.db`: 3 jogos / 242 passos; `shard_1.db`: 4 jogos / 314 passos):

| Shard | Família | Score | C | V (%) | Conectou? | BP Source | Passos (P1/P2) | Encerramento | Tempo (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| 0 | `cantilever_full_clamp` | +0,4471 | 296,4 | 16,66 | Sim | neural | 31 / 96 | `MAX_PHASE2_STEPS` | 1.301,0 |
| 0 | `bridge_mbb` | **-1,0000** | — | 0,50 | **Não** | physics | — / 0 | `PHASE1_STAGNATION` | 41,7 |
| 1 | `cantilever_full_clamp` | **+0,7392** | 180,2 | 8,85 | Sim | neural | 36 / 39 | `REWARD_CONVERGENCE` | 618,8 |
| 1 | `bridge_mbb` | **-1,0000** | — | 2,21 | **Não** | physics | — / 0 | `PHASE1_STAGNATION` | 119,9 |
| 1 | `cantilever_rail_xy` | +0,5231 | 598,9 | 10,19 | Sim | neural | 41 / 56 | `REWARD_CONVERGENCE` | 888,1 |

Os 3 conectados usaram **100% blueprint neural** (média `+0,5698`, pico `+0,7392`). Já **`bridge_mbb`** repetiu `0/2` (`PHASE1_STAGNATION`) com volume mínimo (`0,50%` e `2,21%`), confirmando o mecanismo de desconexão precoce por `REMOVE` na Fase 1.

### 2.5 Comparação com a linhagem Gen 9–12 e BESO 3D Pareto

| Modelo / Geração | S1–S6 (EXT) | Conn EXT | V EXT (%) | MAE EXT | G1–G4 (OOD) | Conn OOD | Combo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gen 9** (`v54_gen9_last.pt`) | +0,5288 | 6/6 | 13,23 | 0,1171 | +0,4672 | 4/4 | +0,4980 |
| **Gen 11** (`v55_gen11_best.pt`) | +0,5480 | 6/6 | 13,09 | 0,0882 | +0,3983 | 4/4 | +0,4732 |
| **Gen 13** (`v56_gen13_last.pt`) | +0,5379 | 6/6 | **12,55** | **0,0571** | +0,1647 *(+0,5529 s/ G2)* | 3/4 | +0,3513 |
| **BESO 3D Pareto** | **+0,6235** | — | — | — | **+0,6128** | — | **+0,6182** |

- **Gap atual (`last`) vs. BESO 3D Pareto:** `S1–S6 = -0,0856`, `OOD = -0,4481` (ou apenas **`-0,0599`** nos 3 conectados `G1/G3/G4`), `Combo = -0,2669`.
- Em calibração (`MAE`), eficiência de volume (`V`) e três geometrias-chave (`S4`, `G1`, `G3`), a Gen 13 já superou a Gen 11.

---

## 3. Plano priorizado para vencer os gargalos finais (100% BESO-free)

### P0 — Destravar `bridge_mbb` (`G2`) na Fase 1 (já implementado em `4bcccdf`)
- **Hipótese:** ações `REMOVE` precoces na Fase 1 desconectam os apoios antes de formar a ponte.
- **Ação:** coletar a Gen 14 com `--forbid-p1-remove` (apenas no treino; inferência `v4.5` preservada).
- **Critério de sucesso:** `bridge_mbb` atingir `≥ 4/6` conectados na coleta e `G2` sair de `-1,0` para `≥ +0,40` na avaliação.

### P1 — Corrigir seleção de época e overfitting no DDP
- **Hipótese:** 6 épocas com `lr=1,8e-5` sobreajustam rapidamente em cima de pesos já convergidos (`best` na época 1).
- **Ação:** (1) avaliar **`v56_gen13_best.pt`** primeiro (custo baixo, ~30–40 min de GPU); (2) na próxima run completa, usar `early stopping` com paciência 2, `lr` inicial menor (`8e-6` a `1e-5`) e manter avaliação dupla `best` + `last`.
- **Critério de sucesso:** gap `train_mae` vs `val_mae` `< 0,01` e ganho ou empate em `S5/S6`.

### P2 — Reduzir volume maciço e elevar `Hollow` em `S2` e `S5`
- **Hipótese:** `S2` (`Hollow = 4,1%`, `V = 14,29%`) e `S5` (`Hollow = 0,4%`, `V = 15,43%`) ainda convergem para perfis excessivamente maciços por baixa diversidade de remoção excêntrica na Fase 2.
- **Ação (sem vazamento, 100% treino):** reforçar a amostragem de famílias `cantilever_rail_xy` excêntricas e `two_point_load` / `corner_l_support` no currículo de self-play; monitorar `final_hollow_ge25_rate` e `V_pct` em `S2/S5`.
- **Critério de sucesso:** `S2` e `S5` com `V ≤ 11,5%`, `Hollow ≥ 25%` e `score ≥ +0,55`.

### P3 — Consolidar handoff neural (`8/10 → 10/10`)
- **Hipótese:** `G2` e cenários de borda ainda caem no fallback de blueprint físico.
- **Ação:** após `P0`, inspecionar `gen14_post_neural_bp_diagnostic.json` e só expandir dados de `bridge_mbb` caso o handoff não atinja `9/10` ou `10/10`.

### Orçamento de GPU, cronograma e plano B
- **Passo 1 (imediato após renovação de cota):** avaliar `v56_gen13_best.pt` (~0,6h GPU).
- **Passo 2:** rodar **Gen 14 limpa** com `4bcccdf` + `early stopping` (~4,5–5,0h GPU, com upload automático ao final).
- **Passo 3 (se ainda houver gap > 0,03 no combo):** rodar **Gen 15** focada apenas nos cenários perdedores (`S2`, `S5`, `G2`), (~4,5h GPU).
- **Risco residual:** se `S1–S6` estabilizar em `~0,58–0,60` sem ultrapassar `0,6235` com margem, revisar o orçamento de simulações MCTS de avaliação (ex.: teste controlado de 160 → 240 sims **somente** após congelar os pesos) e o `stop_prior_cap` como ablação separada.

---

## 4. Protocolo dos testes cegos T1–T6

### 4.1 O que precisa estar congelado *antes* de abrir T1–T6
1. **Checkpoint único** (`sha256` registrado) — proibido escolher o "melhor entre vários" depois de ver T1–T6.
2. **Parâmetros de inferência** (`v4.5`, `num_simulations`, `max_phase1_steps`, `max_phase2_steps`, `stop_prior_cap`, `forbid_p1_remove = false`).
3. **Semente determinística** (`seed`) e versão exata do solver FEM e da função de recompensa.
4. **Suíte T1–T6** (geometrias, BCs e multi-cargas 3D nunca vistas no treino nem em S1–S6/G1–G4) com hash do JSON de definição.

### 4.2 Métricas e critério estatístico frente ao BESO 3D
Para cada cenário `Ti` (comparando AlphaBuild congelado vs. BESO 3D Pareto no mesmo domínio/BC):
- **Primárias:** `score` (recompensa FEM exata), taxa de conectividade (`6/6` obrigatória para vitória plena), `V_pct`, `C` (compliance) e `Hollow_pct`.
- **Estatística:** diferença pareada `Δ_i = score_AB(Ti) − score_BESO(Ti)`, média, mediana, intervalo de confiança via *bootstrap* pareado (10.000 reamostragens) e contagem de vitórias/empates/derrotas (banda de empate técnica: `|Δ_i| ≤ 0,005`).
- **Critério de veredito:**
  - **Vitória:** `6/6` conectados, `Δ_médio > 0` com limite inferior do IC95% > 0 e `≥ 4/6` vitórias individuais (ou `6/6` sem derrota).
  - **Empate técnico:** `6/6` conectados e `IC95%` contendo `0`.
  - **Derrota:** `< 6/6` conectados ou limite superior do `IC95% < 0`.
