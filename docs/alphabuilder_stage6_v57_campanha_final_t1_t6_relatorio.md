# Relatório Técnico Final de Campanha — AlphaBuild Stage 6 v5.7b (Geração 16) e Veredito Oficial da Suíte Cega Congelada T1–T6

> **Vínculo com o pós-mortem oficial e declaração formal de encerramento (Ciclo 1).** Este relatório deriva diretamente do pós-mortem oficial [alphabuilder_stage6_v57_blind_t1_t6_postmortem.md](alphabuilder_stage6_v57_blind_t1_t6_postmortem.md) e dos artefatos congelados em `data/analysis/v57_blind_t1_t6/` (`blind_t1_t6_verdict.json`, concluído em `2027-01-01T20:00:38Z`). O objetivo de validar robustez e superação do algoritmo **AlphaBuild** frente ao **BESO 3D Pareto** na suíte cega congelada T1–T6 **não foi atingido**. O Ciclo 1 encerra-se formalmente em **`DERROTA` cientificamente válida** (`5/6` conectados, `1W/0T/5L`, $\bar{\Delta} = -0{,}4072$, IC 95% $[-0{,}9895;\; -0{,}0477]$). Nenhum novo ciclo experimental (`v5.8` + nova suíte cega pré-registrada U1–U6) deve ser iniciado sem decisão estratégica e autorização orçamentária explícitas do autor.

---

## Sumário Executivo

A campanha de autojogo construtivo do **AlphaBuild** (algoritmo de otimização topológica discreta em 3D baseado na arquitetura neural `Phys-UViT 3D` acoplada a Busca em Árvore de Monte Carlo, distinto do aplicativo desktop **AlphaBuilder Studio**) cumpriu integralmente o protocolo de duas etapas pré-registrado na Decisão D9: (i) desenvolvimento iterativo 100% livre de BESO até aprovação em gate estatístico robusto na suíte de 10 cenários S1–S6 + G1–G4 e (ii) avaliação única, cega e congelada na suíte inédita T1–T6 sob inferência pura `v4.5`.

Os resultados finais estabelecem dois fatos complementares e igualmente valiosos do ponto de vista científico:

1. **Na suíte de desenvolvimento e generalização pré-cega (S1–S6 e G1–G4, $n=10$):** o campeão promovido `v57_gen16_best` (Época 1 do ciclo `v5.7b`, selecionado de modo coerente pelo proxy interno P1–P4 sobre `swa` e `last`) atingiu **10/10 cenários conectados**, `Combo 50/50 = 0,6510` contra `0,6181` do BESO 3D Pareto ($\Delta = +0{,}0328$), **8 vitórias e 2 derrotas** (`IC 95% = [+0,0095; +0,0545]`, $P(\Delta > 0) = 99{,}8\%$), passando todos os quatro critérios obrigatórios antes da abertura da suíte cega.
2. **Na suíte cega congelada T1–T6 ($n=6$, disparo único, sem ajustes posteriores):** o mesmo checkpoint congelado (`SHA-256 = 6c94db7262...`) registrou **`DERROTA` oficial** sob ambos os critérios independentes da regra pré-registrada:
   - **Conectividade:** `5/6` conectados (`T5_bridge_mbb_asymmetric` falhou por `PHASE1_STAGNATION` no passo 56).
   - **Desempenho global (`n=6`):** média AlphaBuild `+0,1704` contra `+0,5777` do BESO 3D Pareto ($\bar{\Delta} = -0{,}4072$, mediana $-0{,}1745$, **IC 95% $[-0{,}9895;\; -0{,}0477]$**, **1W / 0T / 5L**).
   - **Análise de sensibilidade excluindo T5 (`n=5` conectados):** média AlphaBuild `+0,4045` contra `+0,5280` do BESO 3D Pareto ($\bar{\Delta} = -0{,}1235$, mediana $-0{,}1107$, **IC 95% $[-0{,}2268;\; -0{,}0203]$**, **1W / 0T / 4L**). A derrota cega não decorre apenas da desconexão de T5.
   - **Única vitória cega — generalização zero-shot de resolução (`T4 56×28×8`):** AlphaBuild obteve `+0,5362` contra `+0,4785` do BESO 3D Pareto ($\Delta = +0{,}0577$, `+0,0690` sobre BESO Iso-V), com dominância simultânea em rigidez (`544,71 J` vs. `577,62 J`, $-5{,}7\%$) e leveza (`10,24%` vs. `12,20%`, $-1{,}96$ p.p.), além de calibração de valor precisa (`Val MAE = 0,0250`).
3. **Descoberta mecanística da falha em T5:** a inspeção passo a passo do banco SQLite oficial (`eval_blind_t1_t6_alphabuild.db`) comprovou que o braço esquerdo da ponte assimétrica **chegou a apenas 13,0 voxels da carga no passo 26**. No instante em que o braço direito tocou a carga primeiro (passo 28, fração conectada `0,500`), a cabeça auxiliar de conectividade disparou falso positivo (`final_conn_prob = 0,99999988`), derrubando a estimativa de valor de `+0,436` para `-0,002` ao classificar o braço esquerdo inacabado como ilha desconectada. Sob `forbid_p1_remove = False`, a busca MCTS demoliu ativamente o próprio braço esquerdo (`92 -> 0` voxels na faixa $x \in [7, 13]$) para elevar o valor alucinado em `+0,351`, superando em `7,4×` a penalidade do potencial geodésico PBRS (`-0,048`) até atingir estagnação no passo 56.

---

## Parte I — Progressão da Campanha, Treinamento da Geração 16 e Integridade do Congelamento

A Figura 1 sintetiza a trajetória completa da linhagem (Geração 0 até Geração 16 `best`), a dinâmica de cinco épocas da Geração 16, o alinhamento entre a triagem interna `P1–P4` e a avaliação completa de desenvolvimento, e a quebra de generalização observada ao abrir T1–T6.

![Progressão da campanha AlphaBuild, dinâmica de treino da Gen 16 e quebra pré-cego vs. cego](figures/blind_t1_t6/fig01_campaign_lineage_and_gen16_selection.png)

### Promoção pré-cega da Geração 16 e auditoria do protocolo congelado

Antes da abertura de T1–T6, os três checkpoints candidatos da Geração 16 (`best`, `swa` e `last`) foram ranqueados integralmente no proxy interno P1–P4 e na avaliação completa `v4.5` sobre S1–S6 e G1–G4:

| Candidato Gen 16 | Proxy P1–P4 | EXT (S1–S6) | OOD (G1–G4) | Combo 50/50 | ALL 10 $\bar{\Delta}$ [IC 95%] | W / T / L | Gate Robusto |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`best` (Época 1)** | **4/4 (+0,5879)** | **0,6519 (6/6)** | **0,6500 (4/4)** | **0,6510 (+0,0328)** | **+0,0320 [+0,0095; +0,0545]** | **8 / 0 / 2** | **Aprovado** |
| `swa` (Épocas 4+5) | 3/4 (+0,1927) | 0,6236 (6/6) | 0,6448 (4/4) | 0,6342 (+0,0161) | +0,0129 [−0,0198; +0,0426] | 7 / 1 / 2 | Reprovado |
| `last` (Época 5) | 3/4 (+0,1816) | 0,6184 (6/6) | 0,1351 (3/4) | 0,3767 (−0,2414) | −0,1942 [−0,5744; +0,0280] | 7 / 0 / 3 | Reprovado |

O manifesto `blind_t1_t6_freeze_manifest.json` foi gravado às `18:23:23Z` (antes de qualquer simulação em T1–T6), fixando o commit `78bec523f50e40fd1d18d5c1b9d0f3a07e7869d2`, o checkpoint `best_model.pt` (`SHA-256 = 6c94db726271dd965fd75be40400ff6096e86f575189a982aa0896b6766dcb24`), o hash da suíte T1–T6 (`2f5fad4fc64c090be4d8b0da00643c8380acbcfc12c16148e759e271f682d98e`), o motor `v4.5` puro (`160` simulações, `max_phase1 = 80`, `max_phase2 = 96`, `forbid_p1_remove = False`) e o baseline BESO 3D idêntico ao de desenvolvimento (`max_iter = 125`, `r_min = 2,0`, `v_target_min = 0,060`, `v_iso_ref = 0,135`). A auditoria de código descartou qualquer defeito de conectividade multi-apoio, potencial geodésico PBRS, avaliação MEF 3D multi-carga ou máscara de janela proibida. O resultado negativo é formalmente íntegro.

---

## Parte II — Resultados Quantitativos e Inferência Estatística na Suíte Cega T1–T6

A Tabela 2 apresenta o comparativo oficial completo entre `v57_gen16_best`, BESO 3D Pareto e BESO 3D Iso-V (fração volumétrica fixa em ~13,5%), lembrando que **menor compliance $C$ indica maior rigidez estrutural**.

| Cenário | Descrição / Domínio | $R_{\text{AB}}$ | $R_{\text{BESO}}$ Pareto | $R_{\text{BESO}}$ Iso-V | $\Delta$ (AB − Pareto) | $V$ (%) AB / BESO | $C$ (J) AB / BESO | Hol (%) AB / BESO | `cc6` / `IoU` | Val MAE | Término AB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **T1** | Balanço assim. sup. 3D (`64×32×8`) | +0,5861 | **+0,6391** | +0,6066 | −0,0530 | 12,30 / 10,17 | 279,64 / 280,02 | 29,57 / 60,67 | 1 / 0,195 | 0,0755 | `REWARD_CONVERGENCE` |
| **T2** | Multi-carga 3D $\pm F_z$ (`64×32×8`) | +0,3646 | **+0,4753** | +0,4648 | −0,1107 | 16,88 / 12,59 | 565,53 / 552,91 | 42,97 / 40,15 | 1 / 0,189 | 0,1790 | `MCTS_STOP` |
| **T3** | Dupla janela proibida (`64×32×8`) | +0,1769 | **+0,4501** | +0,4501 | −0,2732 | 12,84 / 13,50 | 2981,79 / 561,92 | 39,06 / 64,19 | 2 / 0,198 | 0,0391 | `MAX_PHASE2_STEPS` |
| **T4** | Resolução inédita **`56×28×8`** (`RAIL_XY`) | **+0,5362** | +0,4785 | +0,4672 | **+0,0577** | **10,24** / 12,20 | **544,71** / 577,62 | 47,71 / 62,11 | 1 / 0,245 | 0,0250 | `REWARD_CONVERGENCE` |
| **T5** | Ponte MBB assim. $x=20$ (`64×32×8`) | −1,0000 | **+0,8258** | +0,8258 | −1,8258 | 6,53 / 12,97 | *N/A* / 32,93 | 0,82 / 55,79 | 3 / 0,071 | — | `PHASE1_STAGNATION` |
| **T6** | Suporte em L 3D $F_x+F_y+F_z$ (`64×32×8`) | +0,3589 | **+0,5972** | +0,5792 | −0,2383 | 12,70 / 11,49 | 1169,03 / 297,33 | 1,99 / 30,31 | 1 / 0,118 | 0,1636 | `MCTS_STOP` |
| **Oficial (n=6)** | **Suíte Cega T1–T6** | **+0,1704** | **+0,5777** | +0,5656 | **−0,4072** | 11,92 / 12,15 | — | 27,02 / 52,20 | 5/6 conn | — | **1W / 0T / 5L (DERROTA)** |
| **Sensib. (n=5)** | **Conectados (T1, T2, T3, T4, T6)** | **+0,4045** | **+0,5280** | +0,5136 | **−0,1235** | 12,99 / 11,99 | 1108,14 / 453,96 | 32,26 / 51,49 | 5/5 conn | 0,0964 | **1W / 0T / 4L** |

A Figura 2 contrasta diretamente o comportamento estatístico entre as suítes pré-cegas (separação positiva robusta) e a suíte cega congelada T1–T6 (separação negativa mesmo na análise de sensibilidade sem T5).

![Scores pareados, deltas individuais e Forest Plot pré-cego vs. cego em T1–T6](figures/blind_t1_t6/fig02_dev_vs_blind_forest_and_deltas.png)

---

## Parte III — Dissecação Forense Mecanística e Fronteira de Generalização

A Figura 3 reúne as duas assinaturas físicas que governaram a queda de desempenho fora da distribuição treinada: (i) a autodemolição do braço esquerdo em T5 e (ii) a explosão do erro de calibração da cabeça de valor e de compliance sob esforços transversais fora do plano ($F_z \neq 0$) em T2 e T6.

![Dissecação forense da autodemolição em T5, calibração neural sob Fz e mapa de Pareto T1–T6](figures/blind_t1_t6/fig03_t5_self_demolition_and_ood_calibration.png)

### Síntese causal por modo de falha

1. **Autodemolição multi-apoio em T5 (`PHASE1_STAGNATION`, passo 56):** o currículo de treino amostrou pontes MBB somente em $x \in [26, 38]$ e aplicou heurísticas de sincronização de chegada (`--v55-sync-p1-chords`, `--v56-arrival-sync`, `--forbid-p1-remove`) durante a coleta. Em T5 ($x = 20$), os dois braços cresceram simultaneamente até o passo 26 ($d_R = 0{,}0$ e $d_L = 13{,}0$ voxels). No passo 28, quando o braço direito preencheu a carga (`clf = 0,500`), a cabeça `conn_head` disparou falso positivo próximo de `1,0`, levando a cabeça de valor a interpretar o braço esquerdo inacabado como entulho de Fase 2 ($v_{\text{net}}$ despencou de `+0,436` para `-0,002`). Como `forbid_p1_remove = False` na inferência pura `v4.5`, apagar o braço esquerdo produziu um ganho alucinado de valor ($\Delta v = +0{,}351$) `7,4×` superior à penalidade do potencial PBRS ($\alpha \Delta \Phi = -0{,}048$), zerando a faixa $x \in [7, 13]$ (`92 -> 0` voxels) e travando $\Phi$ abaixo do pico do passo 29 (`0,7758`) por 25 passos consecutivos.
2. **Descalibração severa sob carregamentos fora do plano ($F_z \neq 0$) em T2 e T6:** no currículo `v5.7b`, `two_point_load` e `corner_l_support` dividiram apenas `0,5/12` dos slots cada e nunca incluíram componente $F_z \neq 0$. Em T2 ($\pm 0{,}25\,Z$) e T6 ($F_z = -0{,}316$), a rede subestimou $\log_{10}(C)$ em `-0,475` (fator `~3×` na compliance real), superestimando a recompensa em `+0,16` a `+0,17`, o que inibiu a escavação (`48 REM` em T2; `Hollow = 1,99%` em T6) e acionou `MCTS_STOP` precocemente.
3. **Obstáculo múltiplo em série em T3 (`cc6 = 2`, 337 voxels soltos):** treinado apenas com janela proibida única (`1/12` dos slots), o modelo conectou ao redor das duas janelas em 27 passos, mas manteve uma ramificação desconectada de 337 voxels ao longo dos 96 passos de Fase 2, elevando a compliance para `2981,79 J` (contra `561,92 J` do BESO).
4. **Déficit remanescente de vacuidade em T1 (`-0,0530`):** com rigidez empatada (`279,64 J` vs. `280,02 J`), o BESO venceu por alcançar maior vacuidade lateral (`60,67%` vs. `29,57%`), poupando `2,13 p.p.` de volume.
5. **Generalização zero-shot de escala tridimensional em T4 (`+0,0577`):** a arquitetura `Phys-UViT 3D` transferiu-se sem reajuste para a malha inédita `56×28×8`, com erro de valor de apenas `0,0250` e vitória simultânea em compliance (`-5,7%`) e massa (`-1,96 p.p.`).

---

## Parte IV — Atlas Anatômico Canônico da Suíte Cega T1–T6 e Encaminhamento

Seguindo o padrão permanente do projeto, as Figuras 4 e 5 apresentam os seis cenários cegos na gramática visual canônica **3D isométrica primeiro $\to$ `XY` / `YZ (-X)` / `Corte A–A'`**, com o AlphaBuild na faixa superior e o BESO 3D Pareto na faixa inferior sob escala e projeção idênticas. Todos os seis pares exibem `cb3d = 0` (ausência total de padrão xadrez 3D) e baixa sobreposição volumétrica (`IoU` entre `0,071` e `0,245`), confirmando geração topológica independente.

![Prancha anatômica canônica cega T1–T3 (3D isométrica e vistas ortográficas)](figures/blind_t1_t6/fig04_blind_T1_T3_anatomical_plate.png)

![Prancha anatômica canônica cega T4–T6 (3D isométrica e vistas ortográficas)](figures/blind_t1_t6/fig05_blind_T4_T6_anatomical_plate.png)

### Encerramento do Ciclo 1 e decisão necessária do autor

- **Estado oficial:** o Ciclo 1 está **encerrado em `DERROTA` válida na suíte cega T1–T6**. O objetivo de validar robustez e superação sobre o BESO 3D em T1–T6 não foi atingido.
- **Imutabilidade científica:** T1–T6 foi aberta e não pode ser reutilizada como suíte cega. Seu resultado permanece registrado como fronteira empírica do Ciclo 1.
- **Decisão pendente do autor:**
  - **Opção A (Consolidar TCC com o Ciclo 1):** incorporar S1–S6, G1–G4 e T1–T6 com transparência integral na monografia e no Apêndice D, defendendo a vitória estatística na distribuição de currículo, a dominância zero-shot em resolução inédita (`T4`) e a explicação mecanística completa das fronteiras OOD em `T1–T6`.
  - **Opção B (Autorizar Ciclo 2 `v5.8` + nova suíte cega `U1–U6`):** somente sob aprovação explícita de novo orçamento de GPU, corrigindo as quatro causas raízes (treino negativo multi-apoio da `conn_head` sem `arrival-sync` em metade das pontes; `bridge_mbb` assimétrica $x \in [12, 52]$, janela dupla e cargas $F_z \neq 0$; alinhamento de `forbid_p1_remove` entre coleta e inferência; e reforço de escavação em Fase 2) antes de congelar uma nova suíte inédita `U1–U6`.

### Rastreabilidade e reprodutibilidade dos artefatos

- Pós-mortem oficial: `docs/alphabuilder_stage6_v57_blind_t1_t6_postmortem.md`
- Artefatos congelados oficiais: `data/analysis/v57_blind_t1_t6/blind_t1_t6_freeze_manifest.json`, `data/analysis/v57_blind_t1_t6/blind_t1_t6_verdict.json`, `data/analysis/v57_blind_t1_t6/eval_blind_t1_t6_alphabuild.json`, `data/analysis/v57_blind_t1_t6/beso3d_blind_t1_t6.json`, `data/analysis/v57_blind_t1_t6/beso3d_blind_t1_t6_geometries.npz`
- Snapshots compactos reproduzíveis (sem DB de 85 MB no Git): `data/analysis/v57_blind_t1_t6/alphabuild_blind_t1_t6_geometries.npz`, `data/analysis/v57_blind_t1_t6/blind_t1_t6_trajectories.json`, `data/analysis/v57_blind_t1_t6/gen16_final_promotion.json`
- Script gerador de figuras (300 DPI): `scripts/generate_v57_blind_t1_t6_figures.py`
- Diretório de figuras: `docs/figures/blind_t1_t6/` (`fig01` a `fig05`)
- SHA-256 do checkpoint congelado (`best_model.pt`): `6c94db726271dd965fd75be40400ff6096e86f575189a982aa0896b6766dcb24`
- SHA-256 da suíte T1–T6 congelada: `2f5fad4fc64c090be4d8b0da00643c8380acbcfc12c16148e759e271f682d98e`
