# Estudo Técnico — AlphaBuilder `v4.4` Parte 2 (`Gen 3` a `Gen 5`): Salto de Generalização `OOD`, Diagnóstico Causal da Parada Prematura (`MCTS_STOP`) e Projeto Cirúrgico da `v4.5` (`Gen 6–7`)

*Auditoria empírica completa das cinco gerações da campanha `v4.4 Full`, inspeção ortográfica em 3 vistas frente ao `BESO 3D Pareto`, dissecação mecanicista do platô em `S1–S6` e especificação falsificável do pacote `v4.5`*

**Metadados:** Branch `feat/stage6-v44-gate-a` · Custo acumulado `Gen 1–5`: `44,14 GPU-h` (`2 x Tesla T4`, Parte 2 concluída em `11h 22m`, `status=COMPLETE`) · Cota gratuita restante: `9,63 h` · Data: `2026-12-24`

> **Separação explícita entre medições empíricas e projeções operacionais:** Todos os números reportados nas Partes I a IV para `v4.3 Gen 8`, `Gate A.2`, `SIMP` contínuo, `BESO 3D Pareto` e as cinco gerações de `v4.4 Full` (`Gen 1` a `Gen 5`) são medições empíricas diretas extraídas dos bancos SQLite (`selfplay_gen1..5.db`, `eval_gen1..5_{can,ext,ood}.db`) e relatórios JSON versionados em `data/analysis/v44_part1/` e `data/analysis/v44_part2/`. As metas e cadências assinaladas com asterisco (`*`) na Parte V para a etapa `v4.5` (`Gen 5 Zero-Shot Gate` e `Gen 6–7`) constituem projeções operacionais condicionadas à validação empírica sob critérios falsificáveis.

---

## Parte I — Resultados Consolidados da Parte 2 (`Gen 3` a `Gen 5`) e Evolução Completa da Campanha

### 1.1 Execução Contínua, Portão de Promoção e Curva de Calibração

Ao término da Parte 1 (`Gen 1–2`), o checkpoint promovido `v4.4 Gen 2` havia ultrapassado o otimizador contínuo clássico `SIMP` na suíte canônica estendida `S1–S6` (`+0,5277` contra `+0,5092`, cortando a *compliance* média de `964,1 J` em `v4.3 Gen 8` para `351,8 J`) e restabelecido conectividade integral (`4/4`, `+0,3808`) nos cenários fora da distribuição (`OOD`, *Out-of-Distribution*, configurações estruturais inéditas de apoios, cargas inclinadas, janela proibida e resolução tridimensional espessa nunca vistas no aquecimento supervisionado). A Parte 2 retomou a campanha exatamente a partir dos pesos promovidos de `Gen 2`, preservando o histórico de evolução e o banco de memória de experiências anteriores (*Replay Buffer*, acervo deslizante das últimas cinco gerações de partidas geradas por autogeração), com entrada plena do currículo multi-resolução `Tier 3` (`48×24×12`) e reforço de `Tier 2` (ponte MBB e janelas proibidas).

As três gerações planejadas (`Gen 3`, `Gen 4` e `Gen 5`) concluíram dentro de uma única sessão em segundo plano (`11h 22m`, `22,70 GPU-h` adicionais sobre `2 × Tesla T4`), preservando rigorosamente as quatro regras fixas de produção: crescimento exclusivamente no sentido apoios → cargas (`bidirectional_p1=False`), espectro completo de adição (`ADD`) e remoção (`REM`) sempre liberado, remoção interna desbloqueada (`surface_only_remove=False`) e ausência total de ações compostas de troca (`allow_swap_macro=False`), sementes estáticas de *blueprint* ou análise preliminar por elementos finitos (`FEM`) antes da ligação mecânica.

| Geração / Referência | Promovida? | Custo (`GPU-h`) | Conectividade Coleta | `ValSP MAE` / `logC` / `Dice` | `30×8` Canônico | `S1–S6` Ext (`P2≤96`) | `OOD G1–G4` | Combo (`Ext+OOD`/2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4.3 Gen 8` (base anterior) | — | — | — | — | — | `+0,4567` (`964,1 J`) | `+0,3728` (`2354,4 J`) | `+0,4148` |
| `Gate A.2 noswap` (congelado) | — | `0,00` | — | — | — | `+0,4961` (`510,0 J`) | `+0,3647` (`2464,3 J`) | `+0,4304` |
| `v4.4 Gen 1` | Não (`ood_conn=3`) | `10,12` | `82,5%` (`33/40`) | `0,104` / `0,123` / `0,906` | `+0,4320` (`1235,7 J`) | `+0,4865` (`464,3 J`) | `-0,0097` (`3/4`) | `+0,2384` |
| `v4.4 Gen 2` | **Sim** | `11,32` | `92,5%` (`37/40`) | `0,104` / `0,190` / `0,907` | `+0,4475` (`1229,9 J`) | **`+0,5277`** (`351,8 J`) | `+0,3808` (`4/4`) | `+0,4543` |
| `v4.4 Gen 3` | Não (`combo<0,374`) | `7,98` | **`100,0%`** (`32/32`) | `0,096` / `0,147` / **`0,909`** | **`+0,4690`** (`856,6 J`) | `+0,5105` (`386,0 J`) | `+0,1008` (`4/4`) | `+0,3057` |
| `v4.4 Gen 4` | **Sim** | `7,82` | **`100,0%`** (`32/32`) | `0,057` / `0,132` / `0,906` | `+0,3782` (`4812,8 J`) | `+0,4555` (`4234,3 J`) | `+0,3950` (`4/4`) | `+0,4253` |
| **`v4.4 Gen 5`** | **Sim** | `6,90` | `90,6%` (`29/32`) | **`0,039`** / **`0,095`** / `0,907` | `+0,4441` (`1062,7 J`) | `+0,5001` (`370,6 J`) | **`+0,4293`** (`4/4`) | **`+0,4647`** |
| *SIMP Contínuo* (`S1–S6`) | — | — | — | — | — | `+0,5092` (`459,7 J`) | — | — |
| *BESO 3D Pareto* (alvo) | — | — | — | — | — | **`+0,6235`** (`299,0 J`) | **`+0,6128`** (`271,5 J`) | **`+0,6182`** |

O comportamento conjunto da rede ao longo das cinco gerações evidencia duas tendências divergentes que precisam ser examinadas separadamente:

1. **Convergência estatística e física dos pesos neurais:** a perda combinada de validação caiu de `0,7490` (`Gen 1`) e `0,7687` (`Gen 3`) para **`0,6609` (`Gen 5`)**. O erro médio absoluto da cabeça de valor (*Value Head*, que estima o escore físico final antes de executar o solucionador de elementos finitos) na validação de autogeração (`ValSP MAE`) caiu quase três vezes (`0,104 → 0,039`), enquanto o erro em escala logarítmica da energia de deformação (`logC MAE`) reduziu pela metade (`0,190 → 0,095`), mantendo a memória estrutural do aquecimento intacta (`Blueprint Dice = 0,9073`).
2. **Estabilidade de coleta com currículo completo (`T0..T3`):** após a ativação de `Tier 3` na `Gen 3`, o sistema enfileirou **64 episódios conectados consecutivos** (`32/32` em `Gen 3` e `32/32` em `Gen 4`, seguidos por `29/32 = 90,6%` em `Gen 5`), com o portão automático de reversão (*rollback*) contendo o colapso pontual de `G2` na `Gen 3` (mantendo `gen2.pt` como gerador da `Gen 4` enquanto aproveitava os 32 episódios novos no banco de treino).
3. **Paradoxo aparente entre qualidade neural e escore em `S1–S6`:** apesar de `Gen 5` possuir a melhor calibração física da campanha (correlação de Pearson `r = 0,971` em `S1–S6 Ext` e `r = 0,964` em `OOD G1–G4`) e estabelecer o maior escore combinado (`+0,4647`), seu escore médio em `S1–S6 Ext` recuou de `+0,5277` (`Gen 2`) para `+0,5001` (`Gen 5`). A Parte IV demonstra que esse recuo não provém de perda de qualidade da rede, mas da interação mecânica entre busca `MCTS` e parada precoce (`MCTS_STOP`).

---

## Parte II — Salto de Generalização Fora da Distribuição (`OOD G1–G4`) e Superação do `BESO 3D` em `G1`

A evolução na suíte `OOD` (`G1` a `G4`) mede diretamente se a rede neural apreendeu princípios gerais de fluxo de tensões ou se apenas memorizou vigas em balanço padrão. Ao contrário de `S1–S6`, os quatro cenários `OOD` exigem adaptação simultânea a dupla aba engastada com carga inclinada a `30°` (`G1`), ponte biapoiada tipo *MBB* com apoio deslizante na borda oposta (`G2`), contorno obrigatório ao redor de janela proibida interna (`G3`) e mudança de malha tridimensional de `64×32×8` para um bloco espesso `48×24×12` (`G4`).

| Cenário `OOD` | `Gen 1` | `Gen 2` | `Gen 3` | `Gen 4` | **`Gen 5`** | `BESO 3D Pareto` | `C` (`Gen 5` vs. `BESO`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `G1_dual_pad_angled` | `+0,5237` | `+0,5160` | `+0,5232` | `+0,5192` | **`+0,5326`** | `+0,5176` | `355,2 J` vs. `203,0 J` |
| `G2_bridge_mbb` | `-1,0000` | `+0,4860` | `-0,7894` | `+0,4733` | **`+0,5448`** | `+0,8192` | `633,4 J` vs. `50,2 J` |
| `G3_keepout_window` | `-0,0328` | `+0,1979` | `+0,1868` | `+0,1419` | **`+0,2229`** | `+0,4529` | `2024,5 J` vs. `601,8 J` |
| `G4_thick_3d_48x24x12` | `+0,4703` | `+0,3235` | **`+0,4827`** | `+0,4456` | `+0,4169` | `+0,6616` | `794,3 J` vs. `231,0 J` |
| **Média `OOD G1–G4`** | `-0,0097` (`3/4`) | `+0,3808` (`4/4`) | `+0,1008` (`4/4`) | `+0,3950` (`4/4`) | **`+0,4293`** (`4/4`) | **`+0,6128`** (`4/4`) | **`951,9 J`** vs. `271,5 J` |

Quatro fatos objetivos emergem dessa progressão:

1. **Superação efetiva do `BESO 3D Pareto` em `G1`:** na `Gen 5`, `G1_dual_pad_angled` alcançou **`+0,5326`** (`C = 355,2 J`, `V = 12,99%`, `oco = 21,6%`, `I_y = 0,2865`), superando o ótimo de Pareto do `BESO 3D` (`+0,5176`, `C = 203,0 J`, `V = 16,99%`) por **`+0,0150`** no escore composto v3.3. A solução neural trocou `4,00 p.p.` de economia de massa (ganho líquido de `+0,100` na parcela volumétrica) por uma rigidez suficientemente alta para liderar a função objetivo global — e o fez utilizando apenas `39` passos de Fase 2 (`ADD = 39`, `REM = 0`), encerrando precocemente antes mesmo de iniciar escavação interna.
2. **Recuperação plena e recorde em `G2` (`Ponte MBB`):** após o estrangulamento excessivo na `Gen 3` (`V = 4,63%`, `3,19 MJ`), a `Gen 5` consolidou `G2` em **`+0,5448`** (`633,4 J`, `V = 8,98%`, `I_y = 0,3530`), superando em `+0,0588` a marca anterior da `Gen 2` (`+0,4860`, `846,0 J`).
3. **Redução de `-27,3%` na *compliance* média `OOD`:** a rigidez média fora da distribuição melhorou de `1309,8 J` (`Gen 2`) para **`951,9 J` (`Gen 5`)**, com `G4` caindo pela metade (`1608,4 J → 794,3 J`) após a introdução do currículo `Tier 3` e `G3` registrando novo teto (`+0,2229`, `2024,5 J`).
4. **Capacidade de generalização preservada:** o ganho monotônico de `OOD` entre gerações promovidas (`+0,3808 → +0,3950 → +0,4293`) confirma que o protocolo de crescimento unidirecional (apoios → cargas) sem semente de *blueprint* constrói uma representação física genuinamente transferível entre geometrias e resoluções.

---

## Parte III — Inspeção Ortográfica 3-Vistas (`S1–S6` e `OOD G1–G4`): Rigidez, Inércia $I_y$ e Oco Interno frente ao `BESO 3D`

Seguindo o padrão ortográfico adotado para o projeto, cada geometria final foi auditada em três projeções simultâneas: fachada lateral `XY` (média em `Z`, com indicação da seção média `A–A'` em `x_mid = round((x_min + x_max)/2)`), vista frontal `YZ` olhando no sentido `-X` (do ponto de aplicação da carga, em primeiro plano, para os apoios) e corte transversal `A–A'` na mesma orientação `-X`.

![Benchmark Canônico S1-S6: AlphaBuilder v4.4 Gen 5 Ext vs. BESO 3D Pareto](figures/fig_v44_p2_01_geometry_3view_s1_s6.png)

| Cenário | Suite | Score `G5` | Score `BESO` | `C` `G5` | `C` `BESO` | Vol `G5` | Vol `BESO` | Oco `G5` / `BESO` | $I_y$ `G5` / `BESO` | Passos P2 (`ADD`/`REM`) | Término |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `S1_cantilever_long_center` | Can. Ext | `+0,4099` | `+0,5676` | `499,8 J` | `289,6 J` | `15,82%` | `12,83%` | `1,0%` / `65,2%` | `0,1295` / `0,4620` | `60` (`53`/`7`) | `MCTS_STOP` |
| `S2_cantilever_tip_bottom` | Can. Ext | `+0,3917` | `+0,5210` | `449,8 J` | `381,1 J` | `17,19%` | `13,02%` | `1,8%` / `61,3%` | `0,1635` / `0,3866` | `56` (`52`/`4`) | `MCTS_STOP` |
| `S3_cantilever_midspan_top` | Can. Ext | `+0,6397` | `+0,7046` | `196,6 J` | `162,9 J` | `12,30%` | `10,85%` | `14,9%` / `54,3%` | `0,2191` / `0,3745` | `70` (`55`/`15`) | `MCTS_STOP` |
| `S4_rail_xy_center` | Can. Ext | `+0,3638` | `+0,5259` | `585,1 J` | `471,5 J` | `16,71%` | `11,54%` | `0,9%` / `62,3%` | `0,1616` / `0,4069` | `56` (`52`/`4`) | `MCTS_STOP` |
| `S5_rail_xy_3d_eccentric` | Can. Ext | `+0,4394` | `+0,6056` | `405,2 J` | `364,8 J` | `15,92%` | `9,91%` | `3,7%` / `63,5%` | `0,1372` / `0,4019` | `66` (`55`/`11`) | `MCTS_STOP` |
| `S6_short_deep_clamp` | Can. Ext | `+0,7558` | `+0,8160` | **`86,9 J`** | `124,3 J` | `11,82%` | `8,04%` | `16,8%` / `58,1%` | **`0,3196`** / `0,2748` | `78` (`57`/`21`) | `MCTS_STOP` |
| `G1_dual_pad_angled` | OOD | **`+0,5326`** | `+0,5176` | `355,2 J` | `203,0 J` | `12,99%` | `16,99%` | `21,6%` / `53,8%` | `0,2865` / `0,4014` | `39` (`39`/`0`) | `MCTS_STOP` |
| `G2_bridge_mbb` | OOD | `+0,5448` | `+0,8192` | `633,4 J` | `50,2 J` | `8,98%` | `13,23%` | `4,1%` / `54,3%` | `0,3530` / `0,4812` | `35` (`27`/`8`) | `MCTS_STOP` |
| `G3_keepout_window` | OOD | `+0,2229` | `+0,4529` | `2024,5 J` | `601,8 J` | `14,79%` | `12,97%` | `1,7%` / `60,5%` | `0,1233` / `0,3456` | `74` (`53`/`21`) | `REWARD_CONV` |
| `G4_thick_3d_48x24x12` | OOD | `+0,4169` | `+0,6616` | `794,3 J` | `231,0 J` | `12,72%` | `10,45%` | `0,0%` / `49,0%` | `0,1028` / `0,4123` | `54` (`47`/`7`) | `REWARD_CONV` |

A comparação visual dos cortes `A–A'` na Figura 1 e na Figura 2 revela o contraste mecânico fundamental entre as geometrias atuais e o `BESO 3D Pareto`:

- **Regime de separação de banzos atingido parcialmente (`S3`, `S6`, `G1`):** nos cenários em que a estrutura conseguiu distanciar a massa da linha neutra (`S6` alcançou `I_y = 0,3196 > 0,2748` do BESO e `C = 86,9 J < 124,3 J`, `-30,1%` de *compliance*; `S3` atingiu `oco = 14,9%`, `C = 196,6 J`; `G1` formou um pórtico aberto em dois ramos com `oco = 21,6%`), o corte `A–A'` já evidencia a divisão em banzos superior e inferior. Mesmo nesses casos, contudo, a fração oca ainda permanece entre `15%` e `22%` contra `54%` a `65%` no `BESO 3D`.
- **Regime de alma cheia por parada antecipada (`S1`, `S2`, `S4`, `S5`, `G3`, `G4`):** o corte `A–A'` mostra uma única barra vertical contínua em torno do eixo neutro (`oco = 0%–4%`, `I_y = 0,10–0,16`), enquanto o `BESO 3D` separa totalmente banzos superior e inferior (`I_y = 0,39–0,46`) e esvazia o miolo com diagonais de treliça. Na mecânica das vigas à flexão, manter massa próxima à linha neutra gera duplo prejuízo na recompensa v3.3: contribui pouco para a rigidez à flexão (`I_y`) e ainda adiciona penalidade volumétrica direta de `-0,025` por ponto percentual acima de `10%` (`S2` termina em `17,19%`, pagando `-0,180` de penalidade de massa frente a `-0,076` do BESO).

![Suite OOD G1-G4: AlphaBuilder v4.4 Gen 5 OOD vs. BESO 3D Pareto](figures/fig_v44_p2_02_geometry_3view_ood_g1_g4.png)

---

## Parte IV — Diagnóstico Causal do Platô em `S1–S6`: Realimentação de `MCTS_STOP`, Assimetria `ADD`/`REM` e Ausência de Candidatos `SED`

A Figura 3 sintetiza a anomalia que explica simultaneamente por que `Gen 5` obteve a melhor calibração neural da campanha e, ao mesmo tempo, caiu de `+0,5277` (`Gen 2`) para `+0,5001` (`Gen 5`) em `S1–S6 Ext`.

![Evolução Gen 1-5 e Diagnóstico de Paradas Prematuras MCTS_STOP](figures/fig_v44_p2_03_gen1_to_gen5_and_stop_diagnosis.png)

### 4.1 Evidência Empírica do Ciclo de Realimentação de `MCTS_STOP`

Inspecionando conjuntamente as estatísticas de autogeração (`selfplay_gen1..5.db`), os relatórios de avaliação (`eval_gen1..5_extended.json`) e o código-fonte do motor de busca (`alphabuilder/src/logic/mcts/node.py`, `engine.py`, `runner.py` e `evaluate_inference_scenarios.py`), quatro mecanismos acoplados explicam integralmente o platô:

| Geração | `MCTS_STOP` Coleta | `REM%` Coleta | Sondas Adotadas | `MCTS_STOP` (`S1–S6 Ext`) | Passos P2 Médios (`Ext`) | `REM%` (`Ext`) | Oco Médio (`Ext`) | Score `Ext` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Gen 1` | `25,0%` | `21,1%` | `716/1680` (`42,6%`) | `2/6` | `75,5` | `19,8%` | `6,6%` | `+0,4865` |
| `Gen 2` | `40,0%` | `23,2%` | `791/1803` (`43,9%`) | `2/6` | **`85,3`** | **`23,3%`** | **`11,3%`** | **`+0,5277`** |
| `Gen 3` | `31,2%` | `21,0%` | `529/1045` (`50,6%`) | `4/6` | `67,7` | `15,0%` | `6,4%` | `+0,5105` |
| `Gen 4` | `37,5%` | `18,8%` | `477/984` (`48,5%`) | `4/6` | `65,3` | `22,3%` | `10,3%` | `+0,4555` |
| **`Gen 5`** | **`53,1%`** | **`14,0%`** | `298/832` (`35,8%`) | **`6/6`** | **`64,3`** | **`15,6%`** | **`6,5%`** | `+0,5001` |

1. **Dominância desproporcional do *prior* de `STOP_ACTION` no `PUCT`:** na fórmula de seleção da árvore Monte Carlo (`PUCT`, critério que soma o valor médio estimado de uma ação a um bônus de exploração proporcional à sua probabilidade inicial *prior* dividida pelo número de visitas), a ação de parada (`STOP_ACTION`) pode receber até **`45%` de toda a massa de probabilidade inicial da raiz** (`stop_w = max(0.05, min(0.45, op_probs[2]))`, em `node.py` e `engine.py`), enquanto os `55%` restantes se pulverizam entre cerca de `14` macro-ações candidatas de `ADD` e `REM` (`~3,9%` por ação). Quando cada macro-ação altera apenas `16` a `32` voxels (`ΔV ≈ 0,1%–0,2%`), o ganho de valor por passo (`+0,002` a `+0,006`) não consegue superar uma vantagem de *prior* até `10×` maior em `160` simulações. Assim que o portão libera `allow_stop` (`p2_no_improve_streak >= 10` e `p2_steps_in_band >= 24`), `STOP_ACTION` domina as visitas e encerra o episódio.
2. **Realimentação positiva durante o treino (`op_head`):** na autogeração da Parte 2, o orçamento de Fase 2 foi limitado a `72` passos e cada episódio encerrado por `MCTS_STOP` gravou o alvo operacional `op_target = [0, 0, 1]` (*STOP*) no banco de treinamento (`selfplay_dataset.py`). Conforme `op_probs[2]` cresceu de `Gen 2` para `Gen 5`, a fração de episódios de autogeração encerrados por `MCTS_STOP` saltou de `25,0%` (`Gen 1`) para **`53,1%` (`Gen 5`)**, derrubando `REM%` de coleta de `23,2%` para `14,0%` e fazendo **todos os `6/6` cenários de `S1–S6 Ext`** pararem precocemente (média de apenas `64,3` passos contra `96` disponíveis).
3. **Assimetria estrutural de candidatos e desativação de `SED` na árvore `MCTS`:** ao retirar `SWAP` na `v4.4`, `expand_macro` manteve três candidatos geométricos explícitos de reforço de banzos para `ADD` (`top_bias`, `bot_bias` e `outer_bias`), mas o único candidato geométrico de escavação de núcleo (`inner_r`) encontrava-se dentro do bloco condicional de `allow_swap`, desaparecendo completamente para `REM` puro. Em paralelo, o cálculo de densidade de energia de deformação (`SED`, energia elástica local por elemento) já era pago em cada passo de Fase 2 pelo solucionador `FEM`, mas a flag `sed_guided_candidates` permaneceu `False` na `v4.4`. Resultado direto nos registros passo a passo de `eval_gen5_ext.db`: `S1` executou `53` passos de `ADD` contra apenas `7` de `REM`; `S2` e `S4` executaram **`52` passos de `ADD` contra apenas `4` de `REM`**, empilhando massa até `V = 17,2%–17,9%` com orçamento fixo de `remove_prior_floor = 0,30` mesmo em claro sobrepeso.
4. **Subexposição da *Value Head* a trajetórias profundas de escavação:** nos bancos `selfplay_gen3..5.db`, as sondas contrafactuais de adição (`sed_flange_add_pure`: `575`, `535` e `452`) superaram consistentemente as de escavação interna (`sed_core_carve_pure`: `470`, `449` e `380`), porque os episódios paravam antes de descer de `15%–17%` de volta para `10,5%–12,5%`. Em consequência, no passo `80` de `S1` (`V = 17,29%`), quando a busca finalmente aplicou `REM = 32` e a recompensa física real *subiu* (`+0,3992 → +0,4011`), a *Value Head* previu erroneamente uma queda abrupta (`+0,1938 → +0,0935`, viés `-0,3076`), acionando o retorno ao pico anterior (`excursion_steps >= 4`) seguido imediatamente por `MCTS_STOP`.

```
  [Teto stop_w=0,45 + streak>=10] ──► Parada precoce (6/6 Ext em P2=56..78; 53,1% coleta)
                 ▲                                            │
                 │                                            ▼
     op_target=[0,0,1] eleva op_probs[2]          Menos passos em V>14% ──► menos escavação REM
                 ▲                                            │
                 │                                            ▼
     Value Head subexposta a REM interno ◄── Alma cheia (oco 1–4%, V=16–17%, ADD/REM ≈ 10:1)
```

---

## Parte V — Projeto Cirúrgico da Próxima Etapa (`v4.5`, `Gen 6–7`) e Protocolo Falsificável

### 5.1 Intervenções Cirúrgicas (`--v45-mcts`) sob 100% das Regras Fixas de Produção

Nenhuma das quatro causas acima exige relaxar as regras do problema: permanecem inalterados o crescimento unidirecional apoios → cargas (`bidirectional_p1=False`), o espectro completo `ADD+REM` sempre liberado (`forbid_remove_in_growth=False`), a remoção interna desbloqueada (`surface_only_remove=False`), a ausência de `SWAP` (`allow_swap_macro=False`), zero semente de *blueprint* e zero `FEM` preliminar na Fase 1. O pacote **`v4.5`** atua cirurgicamente em quatro pontos mensuráveis do motor de busca e do gerador de experiências:

1. **Paridade de *prior* e portão físico para `MCTS_STOP` (`stop_prior_cap = 0,12`):** limita-se o peso inicial de `STOP_ACTION` na raiz a `12%` (em vez de `45%`), equiparando-o a uma única macro-ação `ADD`/`REM` na fórmula `PUCT`. Simultaneamente, o helper unificado `should_allow_p2_stop` (compartilhado entre coleta e avaliação) exige maturação real antes de habilitar `STOP`: pelo menos `40` passos na banda estrutural (`p2_min_stop_steps_after_vol = 40`, ante `24`), `16` passos consecutivos sem melhora (`p2_min_stop_no_improve = 16`, ante `10`), paciência de convergência elevada para `28` passos e bloqueio de parada em sobrepeso (`V > 15,5%`) salvo estagnação prolongada (`streak >= 22`).
2. **Simetria estrutural `ADD`/`REM` e candidatos puros guiados por `SED` (`sed_guided_candidates = True`, `allow_swap_macro = False`):** restaura-se na expansão `expand_macro` o candidato puro de escavação interna (`inner_bias`, simétrico ao `outer_bias` de `ADD`) e ativa-se a injeção na raiz dos candidatos puros já implementados com o mapa `SED` do passo atual (`acts_low`, `acts_br`, `acts_core` para `REM` puro de núcleo de baixa energia e `acts_ha` para `ADD` puro de banzos externos de alta energia vizinha). Como o campo `SED` já é calculado pelo `FEM` a cada passo da Fase 2, o custo computacional extra é praticamente nulo.
3. **Orçamento adaptativo de *prior* para `REM` em sobrepeso (`overweight_rem_boost = True`):** sem jamais bloquear `ADD` nem `REM` em qualquer fração volumétrica, quando `V > 13,5%` o piso de probabilidade da categoria `REM` sobe linearmente de `0,30` até `0,55` em `V ≥ 16,5%`, garantindo que o `MCTS` explore escavação de núcleo em vez de acumular `52` adições consecutivas sobre vigas maciças de `17%`.
4. **Calibração das sondas contrafactuais e horizonte de Fase 2 no treino (`select_v45_pure_probe_mode`):** eleva-se o horizonte de autogeração de `72` para `84` passos de Fase 2 (`probe_prob = 0,50`) e antecipa-se o viés de sondagem para escavação interna a partir de `V ≥ 12,5%` (`70%` em `12,5%–14,5%`, `85%` em `14,5%–16,0%` e `92%` acima de `16,0%`), abastecendo a *Value Head* e a política de `REM` com trajetórias completas de emagrecimento e abertura de cavidades.

### 5.2 Plano de Execução (`9,63 h` de Cota GPU Gratuita Disponíveis) e Critérios Falsificáveis (`*`)

Com `34.654 s` (`9,63 h`) ainda disponíveis na cota semanal gratuita de `gustavomello9600` (antes do reinício em `2026-12-26`), a sessão **`alphabuilder-v4-5-stage-6-gen6-7`** executa em duas etapas encadeadas a partir do dataset privado `alphabuilder-v4-4-part2-resume` (`gen5.pt`, histórico `Gen 1–5` e bancos `selfplay_gen1..5.db`):

1. **Etapa A — Portão *Zero-Shot* (`gen5.pt` congelado com `--v45-mcts`, ~`0,45 h`):** avalia `v44_full_phys_uvit_selfplay_gen5.pt` nas suítes `S1–S6 Ext` e `OOD G1–G4` antes de qualquer atualização de peso, isolando exatamente o ganho causal trazido pelas correções de busca `v4.5`.
2. **Etapa B — Retreinamento contínuo `Gen 6 → Gen 7` (`32 eps/gen`, `max_phase2_steps = 84`, `eval_p2_steps = 96`, `--max-wall-hours 8,6`, ~`7,5–8,2 h`):** consolida as trajetórias de escavação interna nos pesos da `Phys-UViT 3D`, com guarda automática de parede garantindo término limpo dentro da cota gratuita.

| Indicador Objetivo | Base `v4.4 Gen 5` | Meta *Zero-Shot* `G5 + v4.5`* | Meta `v4.5 Gen 6–7`* | Ação de Contorno se Não Atingida |
| :--- | :---: | :---: | :---: | :--- |
| Conectividade (`S1–S6` / `OOD G1–G4`) | `6/6` / `4/4` | `6/6` e `4/4` | **`6/6` e `4/4`** contínuos | *Rollback* automático para o melhor incumbente (`combo ≥ 0,4647`) |
| Paradas `MCTS_STOP` em `S1–S6 Ext` | `6/6` (`P2 = 64,3`) | `≤ 2/6` (`P2 ≥ 82`) | `≤ 2/6` (`P2 ≥ 85`) | Auditar `stop_prior_cap` e limiar `streak` nos logs |
| Score Canônico `S1–S6 Ext` (`P2=96`) | `+0,5001` (`370,6 J`) | `≥ +0,545` (`≤ 330 J`) | **`≥ +0,590` (alvo `> +0,6235`)** | Avaliar ampliação de orçamento P2 para `128` passos ou ajuste de `K` |
| Volume, Fração Oca e $I_y$ (`S1–S6 Ext`) | `14,96%` / `6,5%` / `0,188` | `V ≤ 13,5%`, oco `≥ 18%` | `V ∈ [10,5%, 12,8%]`, oco `≥ 30%`, $I_y \ge 0,28$ | Inspecionar razão `ADD/REM` e erro da *Value Head* pós-passo 60 |
| Generalização `OOD G1–G4` (`P2=96`) | `+0,4293` (`951,9 J`) | `≥ +0,450` | **`≥ +0,500`** (`C ≤ 650 J`) | Auditar `G3`/`G4` em 3 vistas e reforçar `T2/T3` na `Gen 8` pós-reset |
| Preservação *Warmup* (`Blueprint Dice`) | `0,9073` | `0,9073` (congelado) | Mantido **`≥ 0,890`** | Rejeição automática no portão de promoção |

---

### Referências

- AlphaBuilder Project Repository (`alphabuild`, branch `feat/stage6-v44-gate-a`), bancos e relatórios `data/analysis/v44_part1/` e `data/analysis/v44_part2/`.
- Bendsøe, M. P.; Sigmund, O. (2003). *Topology Optimization: Theory, Methods, and Applications*. Springer.
- Huang, X.; Xie, Y. M. (2007). *Convergent and mesh-independent solutions for the bi-directional evolutionary structural optimization method*. Finite Elements in Analysis and Design, 43(14), 1039–1049.
- Huang, X.; Xie, Y. M. (2010). *Evolutionary Topology Optimization of Continuum Structures: Methods and Applications*. Wiley.
- Hatamizadeh, A. et al. (2022). *Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images*.
- Silver, D. et al. (2017/2018). *Mastering the game of Go without human knowledge* / *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*.
- Jacob, A. P. et al. (2022). *Modeling strong and human-like gameplay with KL-regularized search*.
- Nakamoto, M. et al. (2023). *Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online Fine-Tuning*.
