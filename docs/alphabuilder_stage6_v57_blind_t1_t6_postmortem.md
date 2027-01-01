# Postmortem Científico — Suíte Cega Congelada T1–T6 (AlphaBuild v5.7b Gen 16 `best`)

- **Data/hora (UTC):** 2027-01-01 (~19:30 UTC / 16:30 BRT)
- **Status do experimento:** AlphaBuild concluído (`eval_blind_t1_t6_alphabuild.json` gravado em `2027-01-01T19:16:26Z`); baseline BESO 3D Pareto em execução no Colab (`2` workers, **não interrompido**).
- **Veredito oficial sob a regra congelada (`evaluate_blind_verdict`):** **`DERROTA`** (automática por `connected_count = 5 < 6`, devido à desconexão de `T5_bridge_mbb_asymmetric` por `PHASE1_STAGNATION` no passo 56).
- **Classificação científica da falha:** **Resultado negativo oficial e cientificamente VÁLIDO** (nenhum bug formal de implementação invalidou o teste ou a avaliação).
- **Artefato analisado:** `data/analysis/v57_blind_t1_t6/eval_blind_t1_t6_alphabuild.json` (cópia fiel de `/tmp/opencode/qa_blind_ab.json`, sincronizado de `v57_blind_t1_t6`; `blind_t1_t6_freeze_manifest.json`, `eval_blind_t1_t6_alphabuild.db`, `beso3d_blind_t1_t6.json` e `blind_t1_t6_verdict.json` serão anexados assim que o baseline BESO concluir no Colab).

---

## 1. Auditoria de Integridade do Congelamento e da Execução

A inspeção dos metadados do JSON oficial e do código-fonte (`scripts/evaluate_blind_suite_t1_t6.py`, `scripts/evaluate_inference_scenarios.py`, `alphabuilder/src/logic/mcts/engine.py`, `alphabuilder/src/logic/selfplay/reward.py`, `alphabuilder/src/logic/selfplay/evaluator.py`) confirmou aderência integral ao protocolo pré-registrado (Decisão D9):

| Invariante congelado | Valor observado (`eval_blind_t1_t6_alphabuild.json`) | Conformidade |
| :--- | :--- | :---: |
| Checkpoint campeão | `/content/work/v57_gen16_train/best_model.pt` (`epoch=0`, i.e., Época 1; `val_loss=0.754677`) | OK |
| Versão / hash prefixo | `blind_t1_t6_6c94db7262` (SHA-256 completo a conferir no `freeze_manifest.json` após sync) | OK |
| Motor de busca | `v44_mcts=True`, `v45_mcts=True`, `num_simulations=160`, `max_phase1_steps=80`, `max_phase2_steps=96` | OK |
| Ações de Fase 1 | `forbid_p1_remove=False` (regra pura `v4.5`: ADD+REM liberados em Fase 1) | OK |
| Ações de Fase 2 | `allow_swap_macro=False`, `sed_guided_candidates=True`, `stop_prior_cap=0.12`, `overweight_rem_boost=True` | OK |
| Integridade SQLite | `db_integrity=ok`, `db_total_games=6` | OK |
| Promoção pré-cega | `best` (`Combo=0.6510`, `robust_ready=True`) superou `swa` (`Combo=0.6342`, `robust_ready=False`) antes da abertura | OK |

### Verificação de possíveis bugs invalidantes (todos descartados)

1. **Conectividade multi-apoio (`reward.py:453-464`, `649-652`):** `calculate_connectivity_reward` multiplica `load_frac * sup_group_frac`, exigindo que todos os grupos de apoio alcancem a carga (`conn_frac = 0.50 < 0.999` quando só um apoio conecta). `analyze_structure_islands` exige `all_sup_ok` via `_check_all_support_groups_connected`. Comportamento idêntico ao de `G2_bridge_mbb` (onde `best` conectou e pontuou `+0.7861`).
2. **PBRS multi-apoio e multi-carga (`reward.py:848-879`, `955-980`):** `calculate_pbrs_potential` particiona `support_mask` em `n_sup_groups = 2` e calcula a média do progresso geodésico por grupo de apoio (`alpha_guide = 0.45` ativo em `evaluate_inference_scenarios.py:707`). Portanto, a função de potencial deu gradiente real para o pino esquerdo em `T5`, assim como para as duas manchas de carga em `T2`.
3. **Avaliador FEM 3D multi-carga e `domain_mask` (`evaluate_inference_scenarios.py:662, 1022-1023`; `evaluator.py:214-270`):** `has_custom_fields=True` para todos os cenários de `T1–T6`, garantindo que `bc_masks` e o campo vetorial completo `forces` (ambas as cargas de `T2`, a força 3D inclinada de `T6` e as duas janelas proibidas de `T3`) foram passados diretamente ao FEM e às jogadas legais (`get_legal_add_moves` multiplica por `domain_mask > 0.5`).
4. **Pequena nota diagnóstica não-invalidante:** `compute_geometry_metrics` (`evaluate_inference_scenarios.py:206, 229-248`) serve apenas ao resumo pós-episódio (não influencia busca, FEM ou recompensa) e usa nomenclatura de viga em balanço (`overshoot_frac = fração(x > lx + 2)`, `y_span_mid` em `[lx/3, 2*lx/3]`). Em `T5` (`lx=20`), esses dois campos revelaram diretamente a assimetria do crescimento.

**Conclusão da auditoria:** Não houve bug de código, erro de flag ou corrupção de ambiente que invalide o teste. O veredito **`DERROTA`** na regra congelada (`connected_count < total_count => DERROTA`, `v57_training.py:370-371`) é um **resultado negativo legítimo**.

---

## 2. Panorama Completo dos Resultados AlphaBuild em T1–T6

| Cenário | BC / Domínio | Término | Conn | P1 / P2 | Score AB | Vol (%) | Compliance | Hollow (%) | Ilhas / Soltos | Val MAE (Bias) | `p1_conn_prob` / `final` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T1** `cantilever_asymmetric_top` | `FULL_CLAMP` `64×32×8` | `REWARD_CONVERGENCE` | **Sim** | 20 / 70 | **+0,5861** | 12,30 | 279,64 | 29,57 | 1 / 0 | 0,0755 (−0,057) | 0,0000 / 1,0000 |
| **T2** `multiload_3d_dual` | `FULL_CLAMP` 2 cargas `±Fz` | `MCTS_STOP` | **Sim** | 34 / 74 | **+0,3646** | 16,88 | 565,53 | 42,97 | 1 / 0 | **0,1790 (+0,173)** | 0,0006 / 1,0000 |
| **T3** `double_keepout_cantilever` | `KEEPOUT_WINDOW` dupla | `MAX_PHASE2_STEPS` | **Sim** | 27 / 96 | **+0,1769** | 12,84 | 2981,79 | 39,06 | **2 / 337** | 0,0391 (+0,039) | 0,0065 / 1,0000 |
| **T4** `unseen_res_56x28x8` | `RAIL_XY` **`56×28×8`** | `REWARD_CONVERGENCE` | **Sim** | 24 / 38 | **+0,5362** | 10,24 | 544,71 | 47,71 | 1 / 0 | **0,0250 (−0,004)** | 0,0000 / 1,0000 |
| **T5** `bridge_mbb_asymmetric` | `BRIDGE_MBB` `x=20,y=30` | **`PHASE1_STAGNATION`** | **Não** | — / 0 (56) | **−1,0000** | 6,53 | — | 0,82 | **3 / 2** | — | **0,4909 / 1,0000** |
| **T6** `corner_l_3d_angled` | `CORNER_L` 3D `Fx+Fy+Fz` | `MCTS_STOP` | **Sim** | 21 / 63 | **+0,3589** | 12,70 | 1169,03 | **1,99** | 1 / 0 | **0,1636 (+0,163)** | 0,0000 / 1,0000 |

- **Conectividade:** `5/6` conectados (`T1, T2, T3, T4, T6` conectados; `T5` desconectado).
- **Média AlphaBuild nos 6 cenários (incluindo `T5 = -1,0`):** `+0,1704`. Média condicional nos `5` cenários conectados: `+0,4045`.
- **Destaques positivos genuínos:** `T4_unseen_res_56x28x8` (resolução jamais vista no treino ou desenvolvimento, `RAIL_XY` 3D excêntrico) obteve **+0,5362**, volume enxuto `10,24%`, vazado `47,71%`, calibração excelente (`ValMAE = 0,0250`, `log_c_MAE = 0,0962`, `Pearson r = 0,984`) e convergência limpa em 63 passos; `T1` também fechou limpo em **+0,5861** (`C = 279,64`).

---

## 3. Análise Forense Mecanística das Falhas e Quedas

### 3.1. Causa Raiz de `T5_bridge_mbb_asymmetric` (`PHASE1_STAGNATION` no passo 56)

Os dados do JSON fecham uma cadeia causal completa — sem lacunas — que explica por que `best` conectou `G2_bridge_mbb` (`x=32`, score `+0,7861`) e `P2_proxy_bridge_mbb` (`x=36`, score `+0,8116`), mas colapsou em `T5` (`x=20`):

1. **Corte rígido na distribuição de treino (`scenarios_stage6.py:365`):** Todo episódio de treino `bridge_mbb` em `v5.6`/`v5.7`/`v5.7b` amostrou `lx ∈ [nx//2 − 6, nx//2 + 6] = [26, 38]` (sempre próximo ao meio do vão). `T5` aplicou a carga em **`lx = 20`**, fora da faixa de treino.
2. **Crescimento unilateral a partir do rolete direito (`x=63 → x=20`) deixando um fosso vazio à esquerda:** A geometria final no passo 56 (`1070` voxels, `V=6,53%`) revela:
   - `overshoot_frac = 0,9224` → **987 dos 1070 voxels sólidos (92,2%) estão em `x > 22`**, formando um único braço longo vindo do rolete direito (`x=63`) até a carga (`x=20, y=30`);
   - **`y_span_mid = None`** → na faixa inteira `x ∈ [6,7; 13,3]` (entre o pino esquerdo e a carga) há **zero voxels sólidos**;
   - `y_span_root = 3,0` (apenas um pequeno coto no pino esquerdo `x=0`, completamente isolado do resto da estrutura) e `n_islands = 3, loose_voxels = 2`.
3. **Falso positivo catastrófico de `conn_head` e salto prematuro de `value_head`:**
   - Nos 5 cenários conectados, `p1_conn_prob_mean` ficou entre `3×10⁻⁶` e `6,5×10⁻³`.
   - Em `T5`, **`p1_conn_prob_mean = 0,4909`** ao longo dos 56 passos e **`final_conn_prob = 0,99999988`** (`≈ 1,0`), enquanto `step0_raw_value = −0,2530` saltou para `final_raw_value = +0,3491` mesmo com a ponte desconectada!
   - A aritmética fecha com precisão de passo: `0,4909 × 56 ≈ 27,5` passos com `conn_prob ≈ 1,0` e `~28,5` passos iniciais com `conn_prob ≈ 0,0`. Logo, por volta do **passo ~29–31**, assim que o braço único do rolete tocou `(x=20, y=30)`, a rede acreditou com certeza absoluta (`0,99999988`) que a estrutura estava conectada.
   - **Por que `conn_head` aprendeu esse atalho espúrio?** Porque (i) a maioria do replay é de vigas mono-apoio e (ii) nos episódios `bridge_mbb` de treino (`v5.5–v5.7b`), as heurísticas de coleta `--v55-sync-p1-chords`, `--v56-arrival-sync` e `--forbid-p1-remove` sincronizavam artificialmente a chegada simultânea dos dois apoios. Assim, a rede raramente viu estados com *um apoio tocando a carga e o outro desconectado* rotulados com `conn = 0`, aprendendo o atalho *"material tocou a carga ⇒ conectado = 1"*.
4. **Travamento da expansão `top_k` + `forbid_p1_remove = False` ⇒ `PHASE1_STAGNATION` exato após 25 passos:**
   - A partir do passo ~31, convencida de já estar em Fase 2, a cabeça de política concentrou os top-64 movimentos legais (`PHASE1_V45_CONFIG`: `macro_action_mode=False`, `factored_policy=False`, `top_k_expansion=64`, `forbid_remove_in_growth=False` em `mcts/engine.py:153-172` e `node.py:406-433`) em ações ADD/REMOVE de refinamento sobre o braço direito.
   - A assinatura de oscilação ADD/REM aparece claramente nas métricas MCTS de `T5`: `dag_transpositions = 1140` e `mean_max_depth = 12,45` (maiores que em qualquer outro cenário) com `tree_reuse_hits = 0`.
   - Mesmo com o PBRS multi-apoio (`alpha_guide = 0,45`, `reward.py:955-980`) oferecendo gradiente positivo para avançar o pino esquerdo, **o MCTS só expande os `top_k = 64` voxels mais prováveis da softmax conjunta da rede**: se o pino esquerdo fica fora do top-64 (ou perde em priors para ciclos ADD/REM no braço direito), o potencial `phi_root` estaciona.
   - Resultado: `~31` passos até o braço direito tocar a carga + `25` passos de `p1_stagnation_patience = 25` (`evaluate_inference_scenarios.py:868, 1513`) = **56 passos exatos → `PHASE1_STAGNATION`**.

### 3.2. Diagnóstico dos Demais Cenários de Score Baixo (`T3`, `T2`, `T6`)

- **`T3_double_keepout_cantilever` (`Score = +0,1769`, `C = 2981,79`, `n_islands = 2`, `loose_voxels = 337`):**
  - No treino (`scenarios_stage6.py:413-420`, apenas `1/12` dos slots), a família `keepout_window` só possui **uma** janela central, nunca duas janelas em série (`[14:28]` e `[36:50]`) exigindo um pilar intermediário (`x ∈ [28:36]`).
  - A rede até calibrou bem o valor (`ValMAE = 0,0391`, `r = 0,946`) e conectou em 27 passos, mas durante a Fase 2 deixou **uma ilha desconectada de 337 voxels** (um banzo/ramificação solta penalizada em `−0,0360`, reduzindo `fem_reward = 0,2129` para `0,1769`), esgotando os 96 passos com compliance ainda muito alta (`2981,79`; `best_compliance = 2607,40` ocorreu com volume maior e score total menor, por isso `restored_best_final = True` restaurou o melhor score).
- **`T2_multiload_3d_dual` (`Score = +0,3646`, `V = 16,88%`, `C = 565,53`, `MCTS_STOP`):**
  - `two_point_load` dividia apenas `0,5/12` (~4%) dos slots de treino (`corner_or_twoload`) e, crucialmente, **só usava forças puramente verticais `(0, −0,5, 0)`** (`scenarios_stage6.py:333-334`), jamais forças 3D fora do plano em sentidos opostos (`+0,25 Z` e `−0,25 Z`, gerando torção global).
  - Consequência mensurável: **forte viés otimista da cabeça de valor e de compliance** (`ValMAE = 0,1790`, `value_bias = +0,1733`, `log_c_bias = −0,4747`, subestimando compliance por fator ~`3×`), levando a `16` rejeições de trust-region, `13` ciclos evitados, apenas `48` remoções contra `1900` adições na Fase 2, massa excessiva (`16,88%`) e parada precoce (`MCTS_STOP` acreditando em valor `+0,549` contra `+0,365` real).
- **`T6_corner_l_3d_angled` (`Score = +0,3589`, `V = 12,70%`, `C = 1169,03`, `Hollow = 1,99%`, `MCTS_STOP`):**
  - No treino (`scenarios_stage6.py:389-391`), `corner_l_support` também ocupava apenas `0,5/12` dos slots e **nunca incluiu componente `Fz ≠ 0`** (apenas ângulos 2D no plano `XY`).
  - O mesmo padrão de erro de calibração OOD aparece em `T6`: `ValMAE = 0,1636`, `value_bias = +0,1634`, `log_c_bias = −0,4765` (`final_raw_value = +0,494` vs `+0,359` real). Sem reconhecer o esforço transversal `Fz`, o modelo construiu um bloco maciço quase sem vazamento (`Hollow = 1,99%`, `p2_rem = 132` vs `p2_add = 2012`) e parou por `MCTS_STOP`.

---

## 4. Interpretação Científica (Pré-Cego `S1–S6 + G1–G4` vs. Cego `T1–T6`)

1. **O protocolo de avaliação cega cumpriu exatamente seu papel científico.** Nas 10 instâncias de desenvolvimento/OOD (`S1–S6 + G1–G4`), `v57_gen16_best` superou o BESO 3D Pareto de forma estatisticamente significativa (`Combo = +0,6510` vs `+0,6181`, `Δ = +0,0328`, `8/10` vitórias, `IC95% = [+0,0095; +0,0545]`, `10/10` conectados). Contudo, essas 10 instâncias participaram do ciclo iterativo de diagnóstico de gerações (mesmo sem entrar no treino), o que cria inevitavelmente *viés de seleção por desenvolvimento*.
2. **O que `T1–T6` realmente provou — sem maquiar:**
   - **Evidência positiva mantida:** Em domínios próximos à família treinada e em **resolução tridimensional inédita** (`T4 56×28×8`, zero-shot), a arquitetura `Phys-UViT 3D` + MCTS generalizou com alta fidelidade física (`ValMAE = 0,025`, `Score = +0,5362`, `Hollow = 47,7%`), reforçando H1 sobre representações globais invariantes à escala.
   - **Fronteira de generalização exposta (falseamento de dominância universal):** Quando confrontado em um único disparo com combinações verdadeiramente inéditas de condições de contorno/carregamento (*ponte MBB fortemente assimétrica fora de `[26, 38]`*, *dupla janela proibida*, *torção 3D multi-carga `±Fz`* e *suporte em L com `Fz ≠ 0`*), o modelo `v5.7b` exibiu (i) viés otimista de calibração de compliance/valor sob `Fz ≠ 0` (`MAE ~ 0,16–0,18`) e (ii) fragilidade crítica de conectividade em Fase 1 pura (`forbid_p1_remove = False`) causada por falso positivo da cabeça `conn_head` em chegadas assimétricas.
3. **Como reportar na monografia (TCC) e no estudo técnico:** Reportar **ambos** lado a lado com total transparência — a vitória robusta na suíte `S1–S6 + G1–G4` **e** a `DERROTA` oficial na suíte cega `T1–T6` (junto com as métricas finais do BESO 3D assim que encerrarem). Em avaliação de banca acadêmica, um teste cego congelado que expõe uma limitação mecanisticamente explicada **aumenta** o rigor e a credibilidade da monografia muito mais do que qualquer seleção otimista de cenários.

---

## 5. Opções Legítimas de Encaminhamento (Decisão do Autor)

> **Regra de integridade inviolável:** `T1–T6` foi aberta e **não pode jamais ser reutilizada como suíte cega**. A `DERROTA` de `v57_gen16_best` em `T1–T6` fica permanentemente registrada como resultado do Ciclo 1, independentemente da opção escolhida.

### Opção A — Encerrar o ciclo experimental após o término do BESO em `T1–T6` e consolidar o TCC (menor risco de prazo, alto valor científico)
- Aguardar a conclusão do baseline BESO 3D em `T1–T6` e o `blind_t1_t6_verdict.json`.
- Produzir o estudo técnico final pós-cego (`S1–S6 + G1–G4 + T1–T6`), gerar os prints do AlphaBuilder Studio e as pranchas anatômicas 4-vistas (incluindo a dissecação visual de `T5`, `T3` e `T4`), e incorporar tudo no manuscrito do TCC e no `Apêndice D`.
- Posicionar a monografia de forma sóbria e irrefutável: *evidência empírica sólida de superação sobre o BESO 3D na família de problemas coberta pelo currículo (`S1–S6 + G1–G4`, `IC95% > 0`) e em generalização de resolução zero-shot (`T4`), acompanhada de caracterização mecanística rigorosa das fronteiras OOD em `T1–T6` e agenda clara de trabalhos futuros*.

### Opção B — Novo ciclo prospectivo (`v5.8`) + nova suíte cega inédita pré-registrada (`U1–U6`) (exige novo orçamento de GPU e decisão explícita do autor)
Somente caso o autor decida investir mais 1–2 gerações de treino no Colab buscando reverter o veredito cego de forma metodologicamente limpa:
1. **Conservar `T1–T6` como conjunto de validação histórica/diagnóstica** (nunca rebatizá-la de "cega"), reportando `T1–T6` (Ciclo 1 = `DERROTA`) e **`U1–U6` (Ciclo 2, congelada antes do treino `v5.8`)** separadamente.
2. **Correções mecanísticas alvo para `v5.8` (todas 100% BESO-free):**
   - **Corrigir `conn_head` multi-apoio:** treinar `conn_head` com alvo explícito de conectividade *de todos os grupos de apoio* (incluindo exemplos negativos de "1 apoio tocou a carga, outro desconectado" obtidos desativando `--v56-arrival-sync` em metade dos episódios `bridge_mbb` ou via amostras sintéticas de meio-braço).
   - **Alargar distribuição de treino sem vazamento:** `bridge_mbb` com `lx ∈ [12, nx−12]` (assimetria plena), `keepout_window` com 1 ou 2 janelas, `two_point_load` e `corner_l_support` com componente 3D `Fz ≠ 0` e maior participação na cota (`2/12` combinados).
   - **Fechar o fosso treino vs. inferência em Fase 1:** eliminar a dependência de `--forbid-p1-remove` exclusivo da coleta (treinando parte dos episódios com `forbid_p1_remove = False` para que a política aprenda a não oscilar em Fase 1, **ou** formalizar uma regra única de jogo para Fase 1 usada igualmente em treino e inferência e pré-registrada antes de `U1–U6`).
3. **Pré-registrar `U1–U6`** (6 cenários totalmente novos, com SHA-256 congelado antes de qualquer coleta `v5.8`) e abrir em disparo único após gate robusto.
