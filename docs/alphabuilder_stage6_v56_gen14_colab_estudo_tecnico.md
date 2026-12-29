# Estudo Técnico — Run Colab AlphaBuild v5.6 Path A (Geração 14)

**Data:** 28/12/2026 (encerramento às `22:46:15 BRT`)  
**Ambiente:** Google Colab T4 (`gustavomelloenciv@gmail.com`) | Branch `feat/stage6-v44-gate-a` | Commit `1109eb3`  
**Inferência de avaliação:** `v4.5` pura (100% BESO-free, `160` sims, `max P1=80`, `P2=96`, `fast_amg`, `p2-stepped-batch`, sem `--forbid-p1-remove`)  
**Resultado-chave:** **`v56_gen14_last.pt` (CAMPEÃO) superou o BESO 3D Pareto no Combo (`+0,6220` vs `0,6182`, `+0,0039`) e em S1–S6 (`+0,6320` vs `0,6235`, `+0,0085`), atingindo `6/6` em S1–S6 e `4/4` em OOD com `G2 bridge_mbb = +0,7812`.**

---

## 1. Contexto operacional e execução no Colab

A execução utilizou runtime Google Colab **T4** (a sessão anterior caiu por inatividade após concluir as Etapas A e B; um novo T4 subiu às `~19:23 BRT` de `28/12` sem perda de progresso porque todos os artefatos já estavam sincronizados no Google Drive). A coleta e o treino rodaram via terminal/scripts equivalentes ao notebook do commit `1109eb3`.

- **Etapa A** (`v56_gen13_best.pt`): baseline de época 1 antes da coleta da Gen 14.
- **Etapa B** (coleta Gen 14): iniciada `06:05:42 BRT`, sync final `14:59:56 BRT` (**`533,2 min` / `~8h53`**).
- **Etapa C** (treino Gen 14): 5 épocas fixas, `lr=9e-6`, `batch=24`, com `warmup_v3_3_kaggle.db` (`2.557.304.832 bytes`, SHA-256 `f059e425…4381`) e `split_v3_3.json` (`176.619 bytes`, SHA-256 `7ca6b7a0…1db8`).
- **Etapa D** (avaliação dupla `best` e `last`): encerrada às **`22:46:15 BRT`** de `28/12`.

Artefatos salvos no Google Drive (`MyDrive/alphabuild_colab/`):
`outputs/eval_gen13_best`, `outputs/gen14`, `outputs/gen14_train`, `outputs/checkpoints_local`, `outputs/eval_v56_gen14_best`, `outputs/eval_v56_gen14_last`.

---

## 2. Etapa A — Baseline `v56_gen13_best.pt` (`v4.5` pura)

- **S1–S6 (EXT):** `score = 0,5493`, `conn = 6/6`, `V = 11,24%`, `Hollow = 33,63%`, `C = 658,8`, `value_mae = 0,0838`.
- **OOD (G1–G4):** `score = -0,2200`, `conn = 2/4` (`G1` e `G2` em `PHASE1_STAGNATION`), `V = 6,64%`, `Hollow = 38,75%`, `C = 604,1`, `value_mae = 0,0531`.
- **Combo:** `0,1647`.

---

## 3. Etapa B — Coleta da Gen 14 (`--forbid-p1-remove`, só treino)

- **Execução:** **`36/36` episódios**, `RC=0`, `533,2 min`, DB `812 MB` (`integrity_check = ok`, SHA local = Drive).
- **Volume de dados:** `36` jogos, `3.084` passos, `3.619` probes (`3.062` executadas, `766` adotadas).
- **Conectividade:** **`36/36` conectados (100%)**, incluindo **`G2 bridge_mbb 6/6`**.
- **Médias:** `score = +0,717`, `V = 9,86%`, `C = 227,4`.
- **Términos:** `REWARD_CONVERGENCE = 27`, `MAX_PHASE2_STEPS = 5`, `MCTS_STOP = 4`.
- **Configuração:** flags `v5.6` completas, `--forbid-p1-remove` apenas na coleta, `seed = 5614`, `96` simulações, `probe = 0,50`.

---

## 4. Etapa C — Treino da Gen 14 (`lr=9e-6`, `batch=24`, 5 épocas)

| Época | Train Loss | Train MAE | Val Loss | Val MAE | Comb Val Loss | Tempo (s) | Observação |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 1,7093 | 0,0564 | 1,1831 | 0,0956 | 1,0482 | 302,2 | |
| 2 | 1,5742 | 0,0380 | 1,1319 | 0,0829 | 1,0184 | 303,3 | |
| 3 | 1,4760 | 0,0291 | 1,1138 | 0,0806 | 1,0075 | 305,5 | |
| **4 (best)** | 1,4327 | 0,0257 | ~1,111 | **0,0784** | **1,0061** | 306,7 | `best_model` (ep. armazenada `3`) |
| **5 (last)** | 1,4096 | 0,0239 | 1,1139 | 0,0796 | 1,0087 | 308,4 | `last_model` (ep. armazenada `4`) |

O `val_mae` melhorou continuamente até a época 4 (`0,0956 → 0,0784`) e piorou apenas levemente na época 5 (`0,0796`), eliminando o overfitting severo observado na Gen 13 (`lr=1,8e-5`). Ambos os checkpoints (`19 MB` cada, `RC=0`) foram sincronizados com integridade no Drive.

---

## 5. Etapa D — Avaliação dupla e comparação com BESO 3D Pareto

| Modelo / Checkpoint | S1–S6 (EXT) | Conn EXT | V EXT (%) | Hollow (%) | C EXT | OOD (G1–G4) | Conn OOD | Combo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gen 13 `best` (Etapa A) | +0,5493 | 6/6 | 11,24 | 33,63 | 658,8 | -0,2200 | 2/4 | +0,1647 |
| Gen 14 `best` (época 4) | +0,6303 | 6/6 | 9,65 | 46,83 | 390,0 | +0,1597 | 3/4 | +0,3950 |
| **Gen 14 `last` (CAMPEÃO)** | **+0,6320** | **6/6** | **10,28** | **46,42** | **333,2** | **+0,6121** | **4/4** | **+0,6220** |
| **BESO 3D Pareto** | **+0,6235** | — | — | — | — | **+0,6128** | — | **+0,6182** |
| **Delta `last` vs BESO** | **+0,0085** | — | — | — | — | **-0,0007** | — | **+0,0039** |

### Desempenho por cenário — `v56_gen14_last.pt` (CAMPEÃO)

| Cenário | Score | V (%) | C | Hollow (%) | Encerramento |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `S1` | +0,6017 | 9,38 | 408,6 | — | `MCTS_STOP` |
| `S2` | +0,4788 | 17,48 | 241,8 | — | `REWARD_CONVERGENCE` |
| `S3` | **+0,7200** | 7,87 | 240,2 | — | `MCTS_STOP` |
| `S4` | +0,5361 | 8,94 | 676,0 | — | `REWARD_CONVERGENCE` |
| `S5` | **+0,6233** | 9,99 | 320,6 | — | `REWARD_CONVERGENCE` |
| `S6` | **+0,8321** | 8,02 | 112,2 | — | `MCTS_STOP` |
| `G1` | +0,5831 | 8,65 | 519,7 | 51,96 | `MCTS_STOP` |
| `G2` (`bridge_mbb`) | **+0,7812** | 13,42 | 64,5 | 0,00 | `MAX_PHASE2_STEPS` (P1=25, P2=96) |
| `G3` | +0,5181 | 9,88 | 65,2 | 55,67 | `MCTS_STOP` |
| `G4` | +0,5660 | 9,26 | 526,6 | 50,31 | `REWARD_CONVERGENCE` |

### Análise de `G2` (`bridge_mbb`) e robustez
A adição de `--forbid-p1-remove` exclusivamente na coleta resolveu o gargalo histórico de `bridge_mbb`: saiu de `0/6` (Gen 13) e `0/2` (Gen 14 parcial) para **`6/6` conectados na coleta** e **`+0,7812`** na avaliação `v4.5` pura (`P1=25`, `P2=96`, `V=13,42%`, `C=64,5`). No `best` (época 4), `G2` ainda falhou (`-1,0`, `PHASE1_STAGNATION`), enquanto no `last` (época 5) generalizou em `4/4` OOD com `val_mae` médio **`0,0503`**.

---

## 6. Critérios de sucesso, limitações e próximos passos

- **Critérios atingidos (`last`):** `G2` conectado e `≥ +0,40` (**`+0,7812`**), `6/6` em S1–S6, `4/4` em OOD e `Combo ≥ 0,60` superando o BESO 3D Pareto (**`+0,6220` vs `0,6182`**). **Gen 15 não foi iniciada** por não ser necessária.
- **Limitações registradas:** (1) o trainer atual não implementa `early stopping` automático por paciência (a supervisão acompanhou `val_mae` manualmente); (2) a avaliação foi executada em GPU T4 única; (3) `G2` fechou com `Hollow = 0%` (maciço com excelente rigidez `C=64,5`); (4) a **Suíte Cega T1–T6** ainda não foi executada.
- **Próximo passo obrigatório:** congelar `v56_gen14_last.pt` (SHA-256), *seed*, parâmetros `v4.5` e o JSON da **Suíte Cega T1–T6** antes de abrir os resultados finais.
