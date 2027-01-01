# Postmortem Científico Oficial — Suíte Cega Congelada T1–T6 (AlphaBuild v5.7b Gen 16 `best` vs. BESO 3D)

- **Conclusão oficial da execução (UTC):** `2027-01-01T20:00:38Z` (`17:00:38 BRT`)
- **Manifesto de congelamento gravado antes da abertura:** `2027-01-01T18:23:23Z` (`blind_t1_t6_freeze_manifest.json`)
- **Veredito oficial sob a regra congelada (`evaluate_blind_verdict`):** **`DERROTA`** (confirmada pelos **dois** critérios independentes da regra congelada: `connected_count = 5/6 < 6` **e** `IC 95%` estritamente negativo `[-0,9895; -0,0477]`).
- **Status do objetivo da campanha (Ciclo 1):** **O objetivo de validar robustez e superação sobre o BESO 3D na suíte cega `T1–T6` NÃO foi atingido.** O Ciclo 1 está **encerrado em `DERROTA` cientificamente válida**. Qualquer novo ciclo (`v5.8` + nova suíte cega pré-registrada `U1–U6`) **não deve ser iniciado sem decisão e autorização orçamentária explícitas do autor**.
- **Artefatos oficiais versionados (compactos; sem DBs de 85 MB):**
  - `data/analysis/v57_blind_t1_t6/blind_t1_t6_verdict.json`
  - `data/analysis/v57_blind_t1_t6/blind_t1_t6_freeze_manifest.json`
  - `data/analysis/v57_blind_t1_t6/eval_blind_t1_t6_alphabuild.json`
  - `data/analysis/v57_blind_t1_t6/beso3d_blind_t1_t6.json`
  - `data/analysis/v57_blind_t1_t6/beso3d_blind_t1_t6_geometries.npz`
  - `data/analysis/v57_blind_t1_t6/alphabuild_blind_t1_t6_geometries.npz`
  - `data/analysis/v57_blind_t1_t6/blind_t1_t6_trajectories.json`
  - `data/analysis/v57_blind_t1_t6/gen16_final_promotion.json`

---

## 1. Auditoria Integral de Congelamento, Promoção e Ausência de Bugs Invalidantes

A verificação cruzada de `blind_t1_t6_freeze_manifest.json`, `blind_t1_t6_verdict.json`, `eval_blind_t1_t6_alphabuild.json`, `eval_blind_t1_t6_alphabuild.db` e do código-fonte (`evaluate_blind_suite_t1_t6.py`, `evaluate_inference_scenarios.py`, `mcts/engine.py`, `reward.py`, `evaluator.py`) confirma **100% de aderência ao protocolo pré-registrado (Decisão D9)**:

| Invariante congelado | Valor oficial verificado | Status |
| :--- | :--- | :---: |
| Commit congelado | `78bec523f50e40fd1d18d5c1b9d0f3a07e7869d2` | OK |
| Checkpoint campeão | `v57_gen16_train/best_model.pt` (`epoch=0` = Época 1, `19.733.847 B`, `val_loss=0,754677`) | OK |
| SHA-256 do checkpoint | `6c94db726271dd965fd75be40400ff6096e86f575189a982aa0896b6766dcb24` | OK |
| SHA-256 da suíte `T1–T6` | `2f5fad4fc64c090be4d8b0da00643c8380acbcfc12c16148e759e271f682d98e` | OK |
| Motor de inferência | `v45_mcts=True`, `p2_stepped_batch=True`, `fast_amg`, `num_simulations=160`, `max_phase1=80`, `max_phase2=96`, **`forbid_p1_remove=False`** | OK |
| Baseline BESO 3D | Parâmetros idênticos a `benchmark_beso3d.py` (`max_iter=125`, `v_target_min=0,060`, `v_iso_ref=0,135`, `r_min=2,0`, `total_wall_sec=2648,89 s`) | OK |
| Integridade SQLite | `db_integrity=ok`, `db_total_games=6`, `cb3d=0` em todos os 6 cenários | OK |

### Promoção pré-cega completa da Geração 16 (antes da abertura de `T1–T6`)

| Candidato Gen 16 | Proxy `P1–P4` | `EXT (S1–S6)` | `OOD (G1–G4)` | `Combo 50/50` | `ALL 10 Δ` [IC 95%] | `W/T/L` | `robust_ready` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`best` (Época 1)** | **4/4 (+0,5879)** | **0,6519 (6/6)** | **0,6500 (4/4)** | **0,6510 (+0,0328)** | **+0,0320 [+0,0095; +0,0545]** | **8 / 0 / 2** | **Sim (Promovido)** |
| `swa` (Épocas 4+5) | 3/4 (+0,1927) | 0,6236 (6/6) | 0,6448 (4/4) | 0,6342 (+0,0161) | +0,0129 [−0,0198; +0,0426] | 7 / 1 / 2 | Não |
| `last` (Época 5) | 3/4 (+0,1816) | 0,6184 (6/6) | 0,1351 (3/4) | 0,3767 (−0,2414) | −0,1942 [−0,5744; +0,0280] | 7 / 0 / 3 | Não |

A seleção interna (`best > swa > last`) foi integralmente legítima e coerente entre o proxy `P1–P4` e a avaliação completa de desenvolvimento. Não houve **nenhum bug formal de implementação** (conectividade multi-apoio em `reward.py:453-464, 649-652`, PBRS multi-apoio/multi-carga em `reward.py:848-879, 955-980`, FEM 3D multi-carga em `evaluator.py:214-270` e máscara `domain_mask` em `legal_moves.py:77-79` operaram exatamente conforme especificado). Logo, **`DERROTA` é um resultado negativo oficial e cientificamente válido**.

---

## 2. Tabela Oficial Completa — `T1–T6` (AlphaBuild Gen 16 `best` vs. BESO 3D Pareto e Iso-V)

| Cenário | Descrição / Domínio | `R_AB` | `R_BESO` (Pareto) | `R_BESO` (Iso-V) | `Δ` (AB − Pareto) | `V` (%) AB / BESO | `C` (J) AB / BESO | `Hol` (%) AB / BESO | `cc6` / `IoU` | `Val MAE` | Término AB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **T1** | Balanço assim. sup. 3D (`64×32×8`) | +0,5861 | **+0,6391** | +0,6066 | **−0,0530** | 12,30 / 10,17 | 279,64 / 280,02 | 29,57 / 60,67 | 1 / 0,195 | 0,0755 | `REWARD_CONVERGENCE` |
| **T2** | Multi-carga 3D `±Fz` (`64×32×8`) | +0,3646 | **+0,4753** | +0,4648 | **−0,1107** | 16,88 / 12,59 | 565,53 / 552,91 | 42,97 / 40,15 | 1 / 0,189 | **0,1790** | `MCTS_STOP` |
| **T3** | Dupla janela proibida (`64×32×8`) | +0,1769 | **+0,4501** | +0,4501 | **−0,2732** | 12,84 / 13,50 | 2981,79 / 561,92 | 39,06 / 64,19 | **2** / 0,198 | 0,0391 | `MAX_PHASE2_STEPS` |
| **T4** | Resolução inédita **`56×28×8`** (`RAIL_XY`) | **+0,5362** | +0,4785 | +0,4672 | **+0,0577** | **10,24** / 12,20 | **544,71** / 577,62 | 47,71 / 62,11 | 1 / 0,245 | **0,0250** | `REWARD_CONVERGENCE` |
| **T5** | Ponte MBB assim. `x=20` (`64×32×8`) | −1,0000 | **+0,8258** | +0,8258 | **−1,8258** | 6,53 / 12,97 | *N/A* / 32,93 | 0,82 / 55,79 | **3** / 0,071 | — | **`PHASE1_STAGNATION`** |
| **T6** | Suporte em L 3D `Fx+Fy+Fz` (`64×32×8`) | +0,3589 | **+0,5972** | +0,5792 | **−0,2383** | 12,70 / 11,49 | 1169,03 / 297,33 | **1,99** / 30,31 | 1 / 0,118 | **0,1636** | `MCTS_STOP` |
| **Média (n=6)** | **Suíte Cega Oficial T1–T6** | **+0,1704** | **+0,5777** | +0,5656 | **−0,4072** | 11,92 / 12,15 | — | 27,02 / 52,20 | 5/6 conn | — | **1W / 0T / 5L (DERROTA)** |
| **Sensib. (n=5)** | **Apenas conectados (`T1,T2,T3,T4,T6`)** | **+0,4045** | **+0,5280** | +0,5136 | **−0,1235** | 12,99 / 11,99 | 1108,14 / 453,96 | 32,26 / 51,49 | 5/5 conn | 0,0964 | **1W / 0T / 4L** |

### Estatística Bootstrap Pareada (`10.000` reamostragens, semente `2026`, banda `±0,005`)

- **Oficial `T1–T6` ($n=6$):** média AB `+0,1704` vs BESO `+0,5777`; `mean_delta = −0,4072`, `median_delta = −0,1745`, **`IC 95% = [−0,9895; −0,0477]`**, `W/T/L = 1/0/5`, `connected = 5/6` → **`DERROTA`**.
- **Análise de sensibilidade excluindo `T5` ($n=5$ conectados):** média AB `+0,4045` vs BESO `+0,5280`; `mean_delta = −0,1235`, `median_delta = −0,1107`, **`IC 95% = [−0,2268; −0,0203]`**, `W/T/L = 1/0/4`. **Conclusão honesta obrigatória:** a derrota em `T1–T6` **não** é um artefato isolado da desconexão de `T5` — mesmo entre os 5 cenários conectados, o intervalo de confiança de 95% permanece estritamente negativo.
- **Única vitória (com dominância estrita):** em **`T4_unseen_res_56x28x8`**, o AlphaBuild superou o BESO 3D Pareto simultaneamente em rigidez (`544,71 J` vs `577,62 J`, `−5,7%` de compliance) **e** em leveza (`10,24%` vs `12,20%`, `−1,96 p.p.` de volume), alcançando `Δ = +0,0577` (`+0,0690` sobre BESO Iso-V) com calibração neural exemplar (`Val MAE = 0,0250`, `log_c_MAE = 0,0962`).

---

## 3. Análise Forense Mecanística (Confirmada Passo a Passo no Banco SQLite)

### 3.1. O Mecanismo Exato da Autodemolição em `T5_bridge_mbb_asymmetric` (Passos 0–55)

A inspeção direta de todos os 56 estados salvos em `eval_blind_t1_t6_alphabuild.db` revelou um mecanismo muito mais preciso do que uma simples falha de crescimento: **o braço esquerdo realmente cresceu quase até a carga, e foi posteriormente demolido pela própria busca MCTS**.

| Fase / Passos | Estado físico observado no SQLite (`T5`, carga em `x=20, y=30`) | `d_L` / `d_R` | Faixa `x∈[7..13]` | `Φ_PBRS` | `clf` | `v_net` | Ações `+ADD/−REM` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Passos 0 → 25** | Crescimento bilateral normal a partir do pino esquerdo e do rolete direito | `31,4 → 14,0` / `44,7 → 1,4` | `0 → 92` vox | `0,000 → 0,516` | `0,000` | `+0,556` | `+32 / −0` |
| **Passos 26 → 28** | **Braço direito toca a carga primeiro (`d_R = 0,0`)**; braço esquerdo a apenas `13,0` voxels | `13,0` / `0,0` | `92` vox | `0,665 → 0,756` | `0,278 → 0,500` | **`+0,459 → −0,002`** | `+29 / −3` |
| **Passo 29** | **Pico de potencial PBRS (`Φ = 0,7758`)**; `conn_head` dispara falso positivo (`≈ 1,0`) | `13,0` / `0,0` | `92` vox | **`0,7758`** | `0,500` | `+0,025` | `+28 / −4` |
| **Passos 30 → 54** | **Autodemolição ativa do braço esquerdo** (`forbid_p1_remove=False`); `v_net` sobe `+0,351` | `13,0 → 33,6` / `0,0` | **`92 → 0` vox** | `0,776 → 0,670` | `0,500` | **`+0,046 → +0,344`** | `+16/−16` a `+21/−11` |
| **Passo 55 (56º)** | **Exatos 25 passos sem superar `Φ_pico = 0,7758`** (`29 + 25 = 54/55`) → `PHASE1_STAGNATION` | `33,6` / `0,0` | `0` vox | `0,6698` | `0,500` | `+0,349` | `0 / 0` (término) |

**Cadeia causal completa de `T5`:**
1. **Assimetria fora da distribuição de treino (`scenarios_stage6.py:365`):** todo `bridge_mbb` de treino teve `lx ∈ [26, 38]`. Em `T5` (`lx = 20`), os dois braços cresceram com tempos de chegada assimétricos, e o braço direito tocou `(20, 30)` quando o esquerdo ainda estava a `13,0` voxels.
2. **Falso positivo de `conn_head` (`p1_conn_prob_mean = 0,4909`, `final_conn_prob = 0,99999988`):** como a coleta `v5.5–v5.7b` usava `--v55-sync-p1-chords` e `--v56-arrival-sync`, a rede raramente viu "1 apoio na carga + 1 apoio faltando" rotulado como `conn = 0`. No passo 28 (`clf = 0,500`), a rede entrou mentalmente em Modo Fase 2.
3. **Alucinação de "ilha solta" + vitória de `Δv_net` sobre `α·ΔΦ_PBRS`:** em Modo Fase 2, a cabeça de valor interpretou o braço esquerdo inacabado (~340 voxels desconectados da carga) como entulho penalizado (`v_net` desabou de `+0,436` para `−0,002` no passo 28). Com `forbid_p1_remove = False` na inferência pura `v4.5`, o MCTS descobriu que **apagar o braço esquerdo** fazia `v_net` disparar em **`+0,351`** (`−0,002 → +0,349`), um ganho **`7,4×` maior** que a penalidade de recuo do PBRS (`0,45 × (0,6698 − 0,7758) = −0,0477`). O MCTS demoliu o braço esquerdo inteiro (`92 → 0` voxels na faixa `x ∈ [7..13]`, `73 → 14` no pino esquerdo) até estourar `p1_stagnation_patience = 25` passos após o pico do passo 29.

### 3.2. Por Que o AlphaBuild Também Perdeu nos Outros 4 Cenários Conectados (`T1`, `T2`, `T3`, `T6`)

- **`T1` (`−0,0530`):** rigidez praticamente empatada (`C = 279,64` vs `280,02 J`), mas o BESO atingiu a mesma rigidez com menos massa (`10,17%` vs `12,30%`) graças a alma altamente treliçada (`Hollow = 60,67%` vs `29,57%`). O AlphaBuild convergiu cedo com inércia/escavação subótima.
- **`T2` (`−0,1107`):** rigidez próxima (`565,53` vs `552,91 J`), mas volume excessivo (`16,88%` vs `12,59%`). Como `two_point_load` no treino (`0,5/12` dos slots, `scenarios_stage6.py:333-334`) nunca possuiu cargas 3D `±Fz`, a rede sofreu viés otimista severo (`Val MAE = 0,1790`, `log_c_bias = −0,4747`), executou apenas `48 REM` contra `1900 ADD` e disparou `MCTS_STOP` prematuramente crendo em `+0,549`.
- **`T3` (`−0,2732`):** com duas janelas proibidas em série (treino só teve janela única, `1/12` dos slots), a busca deixou uma **ilha solta de 337 voxels** (`cc6 = 2`, penalidade `−0,0360`) e rigidez `5,3×` pior (`2981,79` vs `561,92 J`) em volume similar (`12,84%` vs `13,50%`).
- **`T6` (`−0,2383`):** `corner_l_support` no treino (`0,5/12` dos slots, `scenarios_stage6.py:389-391`) jamais incluiu `Fz ≠ 0`. Repetiu-se o viés otimista (`Val MAE = 0,1636`, `log_c_bias = −0,4765`), produzindo bloco quase maciço (`Hollow = 1,99%` vs `30,31%`) com compliance `3,9×` pior (`1169,03` vs `297,33 J`).

---

## 4. Encerramento do Ciclo 1 e Decisão Necessária do Autor

1. **Declaração formal de status:** O objetivo da campanha de validar superação robusta sobre o BESO 3D na suíte cega congelada `T1–T6` **não foi atingido**. O Ciclo 1 encerra-se oficialmente com **vitória estatística robusta na suíte pré-cega `S1–S6 + G1–G4` (`+0,0328`, `8W/0T/2L`, `IC 95% > 0`)**, **dominância estrita zero-shot na resolução inédita `T4 56×28×8` (`+0,0577`)** e **`DERROTA` válida na suíte cega `T1–T6` (`−0,4072`, `1W/0T/5L`, `IC 95% < 0`)**.
2. **Proibição de reuso de `T1–T6` como suíte cega:** `T1–T6` foi aberta e permanece eternamente registrada como resultado negativo do Ciclo 1.
3. **Duas opções legítimas pendentes de decisão explícita do autor:**
   - **Opção A — Encerrar os experimentos agora e consolidar o TCC:** incorporar integralmente `S1–S6`, `G1–G4` e `T1–T6` na monografia e no `Apêndice D`, defendendo com rigor científico irrefutável tanto a evidência empírica de superação dentro da família treinada / generalização zero-shot de resolução (`T4`) quanto o mapeamento mecanístico inédito das fronteiras OOD (autodemolição multi-apoio em `T5` e viés de calibração sob `Fz ≠ 0`).
   - **Opção B — Autorizar Ciclo 2 (`v5.8`) + nova suíte cega pré-registrada (`U1–U6`):** requer nova aprovação de orçamento de GPU/tempo do autor, preservando `T1–T6` no histórico como Ciclo 1 (`DERROTA`) e atacando as 4 causas raízes antes de congelar `U1–U6`: (i) treinar `conn_head` e `value_head` em estados negativos reais de chegada unilateral sem `arrival-sync` em 50% das pontes; (ii) ampliar `bridge_mbb` para `lx ∈ [12, 52]`, dupla janela em `keepout_window` e `Fz ≠ 0` em `two_point_load`/`corner_l`; (iii) eliminar a divergência `forbid_p1_remove` entre coleta e inferência (treinando também com `forbid_p1_remove=False` ou unificando a regra do jogo); (iv) reforçar escavação/inércia na Fase 2 para eliminar o gap de hollowness em balanços `T1`-like.
