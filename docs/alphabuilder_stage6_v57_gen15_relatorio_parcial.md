# Relatório Técnico Parcial — Campanha AlphaBuild Stage 6 v5.7 (R1b + Coleta/Treino/Proxy Gen 15)

**Data/Hora do snapshot:** 31/12/2026 às **18:05 BRT** (`21:05 UTC`)  
**Status:** **RELATÓRIO PARCIAL — avaliação completa `v4.5` (160 sims) da Geração 15 ainda em andamento; gate de robustez e Suíte Cega `T1–T6` pendentes.**  
**Ambiente:** Google Colab T4 | Branch `feat/stage6-v44-gate-a` | Commit ativo no runtime: `f91deb7` (`16/16` testes aprovados)  
**Baseline campeão preservado:** `v56_gen14_last.pt` (`Combo = +0,6220` vs. BESO 3D Pareto `0,6182`, `10/10` conectados)

---

## Parte I — Resumo executivo e estado operacional

Este estudo consolida os resultados verificados da campanha **Stage 6 v5.7** até o fechamento do treinamento e do proxy interno `P1–P4` da **Geração 15** (100% BESO-free em coleta e treino, inferência de avaliação `v4.5` intacta).

- **Fase 1 (`v5.7-R1b`, ablação sem coleta nova):** concluída. Embora `R1b last` tenha igualado a canônica (`EXT = +0,6305`, `6/6`) e `R1b SWA` tenha conectado `10/10` (`G2 = +0,7052`), nenhum candidato superou o baseline `v56_gen14_last.pt` (`+0,6220`), que permaneceu preservado como `CHAMPION_R1`. A triagem revelou dois pontos corrigidos antes da Gen 15 (`commit d457a18`): blindagem da Fase 1 (`GROWTH`) contra redução de peso por AWR/`episode_len_norm`, treino completo de 5 épocas fixas e `SWA` sobre as 2 últimas épocas (`4+5`).
- **Incidente operacional e recuperação:** um `AttributeError` no novo branch `--v57-inertia-push-tournament` foi corrigido no `commit f91deb7` (helper `_apply_actions_to_density` + smoke test `fast_amg`). Além disso, a primeira VM T4 caiu após `16h31` (`~03:24 BRT / 06:24 UTC` de 31/12), perdendo apenas 6 episódios parciais não sincronizados (nada de `R1b` foi perdido). Uma nova VM T4 foi alocada, atualizada para `f91deb7` (`16 passed`) e completou a coleta Gen 15 do zero.
- **Coleta Gen 15 (`v5.7`):** **36/36 episódios conectados (`100%`)**, `selfplay_v57_gen15.db` (`977.006.592 bytes`, `3.253` passos, `5.281` sondas FEM), sincronizada no Drive. Score médio **`+0,6975`** (mediana `+0,7177`, volume médio `9,84%`, compliance médio `272,4`), com destaque para os **9 episódios multi-resolução Tier 3** (média **`+0,7496`**) e os **6 episódios `bridge_mbb`** (média **`+0,8405`**, `V = 10,39%`, `C = 75,51`).
- **Treino Gen 15 (`f91deb7`):** **5 épocas fixas** concluídas às `16:01 BRT` (`19:01 UTC`). `train_loss` caiu monotonicamente (`1,6132 → 1,3908`), `val_sp_mae` permaneceu calibrado em **`0,0585–0,0612`** e o mínimo de `combined_val_loss` ocorreu exatamente na **Época 5 (`1,0708`)** — portanto `best_model.pt` e `last_model.pt` correspondem à mesma época 5 (mesmos pesos), enquanto `swa_model.pt` faz a média das épocas `4+5`.
- **Proxy interno `P1–P4` (64 sims, concluído `17:28 BRT / 20:28 UTC`):** **`SWA`** superou largamente `BEST/LAST` nos 3 cenários conectados (`+0,5715` vs `+0,3837` em `P1/P3/P4`), mas todos os três checkpoints ainda falharam em `P2_proxy_bridge_mbb` (`-1,0`) sob orçamento reduzido de 64 sims.
- **Avaliação completa `v4.5` (160 sims) em curso:** priorizada na ordem do proxy (`SWA → best → last`) a partir das `17:34 BRT` (`20:34 UTC`). No snapshot das `18:04 BRT` (`21:04 UTC`), `SWA canonical` rodava há `30m43s` (`DB = 49 MB` crescendo). **Ainda não há resultados fechados de 160 sims; portanto, nenhuma vitória ou robustez deve ser declarada neste momento.**

---

## Parte II — Fechamento da Fase 1 (`v5.7-R1b`) e correções aplicadas

| Checkpoint | S1–S6 (EXT) | OOD (G1–G4) | Combo | $\Delta$ vs. BESO (`0,6182`) | Conectados | Status no Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `R1b best` (época 2) | +0,5910 | -0,2311 | +0,1800 | -0,4382 | <10/10 | Reprovado (sub-treinado) |
| `R1b last` (época 4) | **+0,6305** | -0,2365 | +0,1970 | -0,4211 | 8/10 (`G1/G2` falharam P1) | Reprovado |
| `R1b SWA` (ep. 2+3+4) | +0,5901 | +0,5883 | +0,5892 | -0,0289 | **10/10** (`G2 = +0,7052`) | Reprovado (`Combo < baseline`) |
| **Baseline `v56_gen14_last`** | **+0,6320** | **+0,6121** | **+0,6220** | **+0,0039** | **10/10** | **Preservado (`CHAMPION_R1`)** |

**Leitura crítica:** a canônica de `R1b last` (`+0,6305`, `6/6`) confirmou que o AWR + `selfplay_fraction = 1.0` + filtro estrito de `STOP` fortalecem o refinamento da Fase 2, enquanto `R1b SWA` provou que a média de pesos estabiliza a conectividade `10/10`. As regressões em `G1/G2` vieram do down-weighting de Fase 1 por AWR/`episode_len_norm` combinado com parada antecipada na Época 4 — ambos corrigidos em `d457a18` antes da Gen 15.

---

## Parte III — Coleta completa da Geração 15 (`v5.7`, `36/36` conectados)

### 3.1 Estatísticas globais (`selfplay_v57_gen15.db`, `977,0 MB`)
- **Episódios:** `36/36` conectados (`100%`), `3.253` passos totais, `5.281` sondas FEM (`final_score = best_score` em todos).
- **Score:** média **`+0,6975`**, mediana **`+0,7177`**, faixa `[+0,3197; +0,9811]`.
- **Volume final ($V$):** média **`9,84%`**, mediana **`9,43%`**, faixa `[6,45%; 16,64%]`.
- **Compliance ($C$):** média **`272,41`**, mediana **`170,06`**, faixa `[51,37; 917,82]`.
- **Horizonte de passos:** Fase 1 média `31,72` (mediana `30`, faixa `21–55`); Fase 2 média `57,61` (mediana `44,5`, faixa `34–96`).
- **Términos:** `27` por `REWARD_CONVERGENCE`, `8` por `MAX_PHASE2_STEPS` (`6` `bridge_mbb` + `corner_l_support` ep. 12 + `full_clamp` ep. 27) e `1` por `MCTS_STOP` (ep. 36).

### 3.2 Desempenho por shard e por família-alvo

| Bloco / Família | Episódios | Conectados | Score médio | Observações técnicas |
| :--- | :---: | :---: | :---: | :--- |
| Shard 1 (`eps 1–12`) | 12 | 12/12 | +0,7098 | Inclui `bridge_mbb +0,9811` (`V=6,76%`, `C=51,37`) e `corner_l +0,5347`. |
| Shard 2 (`eps 13–24`) | 12 | 12/12 | +0,7193 | Pico Tier 3 multi-res em `+0,9314`; `bridge_mbb +0,8921` e `+0,7209`. |
| Shard 3 (`eps 25–36`) | 12 | 12/12 | +0,6631 | Inclui mínimo da coleta (`+0,3197`), `bridge_mbb +0,8841` e `+0,7633`. |
| **Tier 3 multi-res (`nz=12` e afins)** | **9** | **9/9** | **+0,7496** | Scores: `0,664; 0,755; 0,816; 0,931; 0,816; 0,714; 0,765; 0,833; 0,451`. |
| **`BRIDGE_MBB` (novo guia vazado)** | **6** | **6/6** | **+0,8405** | `V` médio **`10,39%`** (`6,76–12,74%`); `C` médio **`75,51`** (`51,37–125,05`). |
| `T1 dual_pad` + `two_point_load` | 4 | 4/4 | +0,7363 | Scores: `0,6879; 0,7732; 0,7798; 0,7043`. |
| `corner_l_support` | 2 | 2/2 | +0,5285 | `0,5347` e `0,5223` (antes `0/2` na Gen 13). |

*Ressalva metodológica obrigatória:* esses valores são de **coleta de treino** (com `--forbid-p1-remove`, `bridge_core_void` e `--v57-inertia-push-tournament` ativos apenas no treino) e **não** equivalem à avaliação `v4.5` pura.

---

## Parte IV — Treino da Geração 15 e Proxy Interno `P1–P4`

### 4.1 Curva de treinamento (5 épocas fixas, `f91deb7`)

| Época | `train_loss` | `combined_val_loss` | `val_sp_mae` | Tempo (s) | Checkpoints |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 1,6132 | 1,0738 | 0,0607 | 555,6 | `epoch_1.pt` |
| 2 | 1,5249 | 1,0734 | **0,0585** | 540,4 | `epoch_2.pt` |
| 3 | 1,4469 | 1,0859 | 0,0599 | 538,4 | `epoch_3.pt` |
| 4 | 1,4104 | 1,0806 | 0,0612 | 540,6 | `epoch_4.pt` (entra no SWA) |
| **5** | **1,3908** | **1,0708** | 0,0594 | 543,4 | **`best_model.pt` = `last_model.pt`** (entra no SWA) |

*Nota de integridade:* `best_model.pt` (`ab6bd3a6…`) e `last_model.pt` (`1920bce4…`) foram ambos salvos na Época 5 (hashes de arquivo diferem apenas por metadados de serialização, mas os pesos são idênticos — confirmado por resultados idênticos no proxy). `swa_model.pt` (`3c6198f4…`) é a média exata dos pesos das épocas 4 e 5.

### 4.2 Proxy interno `P1–P4` (64 sims, disjunto de `S1–S6`/`G1–G4`/`T1–T6`)

| Checkpoint | `P1` (asym) | `P2` (`bridge_mbb`) | `P3` (`keepout_rail`) | `P4` (`52×24×12`) | Conectados | Média total | Média (`P1/P3/P4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SWA` (ep. 4+5)** | **+0,5692** (85 st, conv) | -1,0000 (58 st, stag) | **+0,5883** (72 st, conv) | **+0,5570** (99 st, conv) | 3/4 | **+0,1786** | **+0,5715** |
| `BEST` / `LAST` (ep. 5) | +0,2701 (125 st, max) | -1,0000 (52 st, stag) | +0,3634 (122 st, conv) | +0,5176 (75 st, conv) | 3/4 | +0,0378 | +0,3837 |

**Leitura honesta e alerta principal:**
1. **`SWA` (ep. 4+5) deu um salto nítido sobre a época 5 isolada** em todos os cenários conectados do proxy (`+0,188` de ganho médio em `P1/P3/P4` e convergência rápida por `REWARD_CONVERGENCE` em vez de estourar `125` passos).
2. **Sinal de alerta em `P2_proxy_bridge_mbb`:** todos os três checkpoints ainda estagnaram na Fase 1 de `P2` (`-1,0`) com 64 sims. Só a avaliação completa de 160 sims em `G2_bridge_mbb` (e `S1–S6` / `G1–G4`) dirá se `SWA` conecta `10/10` com orçamento completo ou se a Gen 16 condicional será necessária para consolidar pontes sem guia de treino.

---

## Parte V — Status ao vivo, cronograma estimado (BRT) e gates pendentes

- **Em execução agora (`18:04 BRT / 21:04 UTC`):** avaliação completa `v4.5` (160 sims) iniciada às `17:34 BRT` na ordem do proxy (`SWA → best → last`), com `SWA canonical` ativo (`DB = 49 MB`).
- **Previsão (horário de Brasília, BRT = UTC-3):**
  - Fechamento de `SWA` (`canonical + ood + compare-dev`): **`~19:05–19:20 BRT`** (`22:05–22:20 UTC`, dentro da janela da VM atual até `~19:24 BRT`).
  - Fechamento de `best` (e `last`, se necessário; como são idênticos na época 5, `best` já representa ambos) em nova VM se a atual expirar: **`~21:00–22:00 BRT`** (`00:00–01:00 UTC` de 01/01).
  - **Caminho A (se `CHAMPION_G15` passar o gate de robustez):** congelamento SHA-256 + execução única da **Suíte Cega `T1–T6`** entre **`~00:00–01:00 BRT` de 01/01** (`03:00–04:00 UTC`).
  - **Caminho B (se o gate falhar, p. ex. por `G2` ou margem `IC95%`):** dispara automaticamente a **Gen 16 condicional (`+16–20 h`)** com janela limpa (`gen14 + gen15 + gen16`, descartando `gen13` antigo com 6/6 pontes falhas) antes de abrir `T1–T6`.
