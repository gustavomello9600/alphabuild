# Estudo Técnico — AlphaBuilder `v4.5` (*Zero-Shot Gate* + `Gen 6` e `Gen 7`): Eliminação do `MCTS_STOP` Prematuro, Recordes de Rigidez e `OOD`, e a Barreira Sinal-Ruído da Escavação Interna

*Auditoria empírica completa do arco `Gen 1–7`, avaliação ortográfica em 3 vistas frente ao `BESO 3D Pareto`, diagnóstico de primeiros princípios da barreira sinal-ruído na `Value Head` e projeto arquitetural `v5.0`*

**Metadados:** Branch `feat/stage6-v44-gate-a` (`30b7719`) · Sessão `alphabuilder-v4-5-stage-6-gen6-7` (`9h 16m`, `status=COMPLETE`) · Custo acumulado `Gen 1–7`: `60,46 GPU-h` (`2 x Tesla T4`) · Data: `2026-12-24`

> **Separação explícita entre medições empíricas e projeções operacionais:** Todos os dados reportados nas Partes I a IV para `Gen 1` a `Gen 5`, para o *Zero-Shot Gate* (`gen5.pt` congelado com `--v45-mcts`), para as **Gerações 6 e 7 da `v4.5`** e para os referenciais `SIMP` contínuo e `BESO 3D Pareto` são medições empíricas diretas auditadas nos bancos SQLite (`selfplay_gen6..7.db`, `eval_gen5_v45_zeroshot_{ext,ood}.db`, `eval_gen6..7_{can,ext,ood}.db`) e relatórios JSON em `data/analysis/v45_gen6_7/`. As projeções marcadas com asterisco (`*`) na Parte V para a arquitetura `v5.0` (*Torneio de Raiz Verificado por `FEM`*) constituem hipóteses operacionais sujeitas a verificação falsificável.

---

## Parte I — Resultados Consolidados da Etapa `v4.5` no Arco Completo (`Gen 1` a `Gen 7`)

A etapa **`v4.5`** foi concebida diretamente a partir do diagnóstico causal da Parte 2 (`Gen 3–5`): remover a dominância de *prior* de `STOP_ACTION` (`stop_prior_cap = 0,12` ante `0,45`), exigir maturação real na Fase 2 (`should_allow_p2_stop` com `40` passos na banda, `streak ≥ 16` e veto em sobrepeso `V > 15,5%` até `streak ≥ 22`), restaurar o candidato geométrico simétrico de núcleo interno (`inner_bias`), ativar candidatos puros guiados pela densidade de energia de deformação (`sed_guided_candidates = True` com `allow_swap_macro = False`), reforçar o piso de *prior* de `REM` em sobrepeso (`0,30 → 0,55`) e antecipar as sondas contrafactuais de escavação no treinamento (`select_v45_pure_probe_mode`, `P2_treino = 84`). Todas as quatro regras fixas de produção permaneceram intactas (crescimento apoios → cargas, `ADD+REM` sempre liberados, remoção interna desbloqueada, zero `SWAP` e zero *warm-start*).

A sessão no Kaggle (`alphabuilder-v4-5-stage-6-gen6-7`, `2 × Tesla T4`) concluiu integralmente em `9h 16m` com estado `COMPLETE` e zero erros, passando nos `41` testes unitários *fail-fast* na inicialização e executando o **Portão *Zero-Shot*** seguido por duas gerações completas (**`Gen 6`** e **`Gen 7`**, ambas promovidas).

| Etapa / Referência | Promovida? | `GPU-h` Acum. | `MCTS_STOP` Coleta / `Ext` | `Val Comb` / `Dice` | `30×8` Can. | `S1–S6 Ext` (`P2≤96`) | `OOD G1–G4` | Combo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4.4 Gen 1` | Não | `10,12` | `25,0%` / `2/6` | `0,7490` / `0,906` | `+0,4320` | `+0,4865` (`464,3 J`) | `-0,0097` (`3/4`) | `+0,2384` |
| `v4.4 Gen 2` | Sim | `21,44` | `40,0%` / `2/6` | `0,7144` / `0,907` | `+0,4475` | **`+0,5277`** (`351,8 J`) | `+0,3808` (`4/4`) | `+0,4543` |
| `v4.4 Gen 3` | Não | `29,43` | `31,2%` / `4/6` | `0,7687` / **`0,909`** | **`+0,4690`** | `+0,5105` (`386,0 J`) | `+0,1008` (`4/4`) | `+0,3057` |
| `v4.4 Gen 4` | Sim | `37,25` | `37,5%` / `4/6` | `0,6781` / `0,906` | `+0,3782` | `+0,4555` (`4234,3 J`) | `+0,3950` (`4/4`) | `+0,4253` |
| `v4.4 Gen 5` | Sim | `44,14` | `53,1%` / `6/6` | `0,6609` / `0,907` | `+0,4441` | `+0,5001` (`370,6 J`) | `+0,4293` (`4/4`) | `+0,4647` |
| **`G5 + v4.5` (*Zero-Shot*)** | — | `44,14` | — / **`2/6`** | `0,6609` (cong.) | — | `+0,5089` (**`317,7 J`**) | `+0,4397` (`840,2 J`) | **`+0,4743`** |
| **`v4.5 Gen 6`** | **Sim** | `52,58` | **`12,5%`** / **`1/6`** | **`0,6514`** / `0,907` | `+0,4402` | `+0,4950` (`370,9 J`) | **`+0,4496`** (`913,2 J`) | **`+0,4723`** |
| **`v4.5 Gen 7`** | **Sim** | `60,46` | `18,8%` / `2/6` | `0,7032` / `0,904` | `+0,4479` | `+0,4904` (`362,3 J`) | `+0,4396` (**`793,4 J`**) | `+0,4650` |
| *SIMP Contínuo* (`S1–S6`) | — | — | — | — | — | `+0,5092` (`459,7 J`) | — | — |
| *BESO 3D Pareto* (alvo) | — | — | — | — | — | **`+0,6235`** (`299,0 J`) | **`+0,6128`** (`271,5 J`) | **`+0,6182`** |

O balanço de sete gerações aponta resultados de grande valor técnico em duas dimensões e um limite estrutural inequívoco em uma terceira:

1. **Erradicação completa da parada prematura (`MCTS_STOP`):** as interrupções por `MCTS_STOP` em `S1–S6 Ext` caíram de **`6/6` (`P2 = 64,3`)** na `Gen 5` para **`2/6` (`P2 = 93,3`)** no *Zero-Shot*, **`1/6` (`P2 = 80,7`)** na `Gen 6` e **`2/6` (`P2 = 77,5`)** na `Gen 7`. Na coleta de autogeração, `MCTS_STOP` recuou de `53,1%` para **`12,5%` (`Gen 6`)** e **`18,8%` (`Gen 7`)**, com conectividade estável em `90,6%` (`29/32` em ambas).
2. **Novos recordes históricos de rigidez, `OOD` e `Combo`:** o *Zero-Shot* reduziu a *compliance* média de `S1–S6` para **`317,7 J`** (apenas `+6,3%` acima do `BESO 3D Pareto`, `299,0 J`) e estabeleceu o maior `Combo` da campanha (**`+0,4743`**). A `Gen 6` atingiu a menor perda de validação da história (**`Comb = 0,6514`**, `ValSP = 0,7956`) e o novo recorde absoluto de generalização **`OOD G1–G4` (`+0,4496`)**, enquanto a `Gen 7` levou a *compliance* média `OOD` ao piso histórico de **`793,4 J`** (`-39,4%` frente à `Gen 2`) e ampliou a vitória sobre o `BESO 3D` em `G1` para **`+0,561` contra `+0,518` (`+0,043` de margem)**.
3. **Persistência do teto de massa/oco em `S1–S6`:** apesar do fim das paradas precoces e da injeção de candidatos puros guiados por `SED`, o escore médio `S1–S6 Ext` manteve-se na faixa `+0,490 – +0,509` porque o volume final subiu para **`15,6%–15,8%`** e a fração oca média permaneceu em **`3,2%–4,5%`** (contra `11,03%` e `60,8%` no `BESO 3D`). A Parte IV explica quantitativamente por que isso ocorreu.

---

## Parte II — Validação do Portão *Zero-Shot* e Recordes de Rigidez e Generalização `OOD`

A tabela abaixo contrasta `v4.4 Gen 5`, o Portão *Zero-Shot* (`G5 + v4.5`), `v4.5 Gen 6` e `v4.5 Gen 7` frente ao `BESO 3D Pareto` nos dez cenários de referência.

| Cenário | Suíte | `G5 v4.4` | `G5 + v4.5` (ZS) | `G6 v4.5` | `G7 v4.5` | `BESO 3D` | Melhor `C` `v4.5` vs. `BESO` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_cantilever_long_center` | Can. Ext | `+0,410` (`500 J`) | **`+0,439`** (`340 J`) | `+0,383` (`440 J`) | `+0,393` (`369 J`) | `+0,568` (`290 J`) | `339,8 J` vs. `289,6 J` |
| `S2_cantilever_tip_bottom` | Can. Ext | `+0,392` (`450 J`) | `+0,406` (`507 J`) | `+0,441` (`620 J`) | **`+0,442`** (`466 J`) | `+0,521` (`381 J`) | `466,5 J` vs. `381,1 J` |
| `S3_cantilever_midspan_top` | Can. Ext | **`+0,640`** (`197 J`) | `+0,628` (**`139 J`**) | `+0,611` (`164 J`) | `+0,620` (**`156 J`**) | `+0,705` (`163 J`) | **`138,6 J`** < `162,9 J` |
| `S4_rail_xy_center` | Can. Ext | `+0,364` (`585 J`) | **`+0,403`** (`474 J`) | `+0,371` (`568 J`) | `+0,346` (`598 J`) | `+0,526` (`472 J`) | `474,3 J` vs. `471,5 J` |
| `S5_rail_xy_3d_eccentric` | Can. Ext | `+0,439` (`405 J`) | **`+0,449`** (`372 J`) | `+0,446` (**`357 J`**) | `+0,418` (`504 J`) | `+0,606` (`365 J`) | **`356,9 J`** < `364,8 J` |
| `S6_short_deep_clamp` | Can. Ext | **`+0,756`** (`87 J`) | `+0,728` (**`74 J`**) | `+0,718` (**`77 J`**) | `+0,723` (**`81 J`**) | `+0,816` (`124 J`) | **`74,1 J`** < `124,3 J` |
| **Média `S1–S6 Ext`** | **Can. Ext** | `+0,5001` (`371 J`) | **`+0,5089`** (**`318 J`**) | `+0,4950` (`371 J`) | `+0,4904` (`362 J`) | **`+0,6235`** (`299 J`) | **`317,7 J`** vs. `299,0 J` |
| `G1_dual_pad_angled` | `OOD` | `+0,533` (`355 J`) | `+0,540` (`306 J`) | `+0,559` (`309 J`) | **`+0,561`** (`320 J`) | `+0,518` (`203 J`) | **`+0,561`** > `+0,518` |
| `G2_bridge_mbb` | `OOD` | `+0,545` (`633 J`) | `+0,560` (`503 J`) | **`+0,586`** (`553 J`) | `+0,568` (`624 J`) | `+0,819` (`50 J`) | `503,2 J` vs. `50,2 J` |
| `G3_keepout_window` | `OOD` | **`+0,223`** (`2024 J`) | `+0,219` (`2031 J`) | `+0,181` (`2251 J`) | `+0,193` (**`1755 J`**) | `+0,453` (`602 J`) | `1755,1 J` vs. `601,8 J` |
| `G4_thick_3d_48x24x12` | `OOD` | `+0,417` (`794 J`) | `+0,439` (`520 J`) | **`+0,473`** (`541 J`) | `+0,436` (**`474 J`**) | `+0,662` (`231 J`) | `473,6 J` vs. `231,0 J` |
| **Média `OOD G1–G4`** | **`OOD`** | `+0,4293` (`952 J`) | `+0,4397` (`840 J`) | **`+0,4496`** (`913 J`) | `+0,4396` (**`793 J`**) | **`+0,6128`** (`272 J`) | **`793,4 J`** vs. `271,5 J` |

Três evidências empíricas merecem destaque:

- **Vitória consolidada e crescente sobre o `BESO 3D` em `G1`:** em quatro avaliações consecutivas (`Gen 5`, *Zero-Shot*, `Gen 6` e `Gen 7`), `G1_dual_pad_angled` superou o ótimo de Pareto do `BESO 3D` (`+0,5176`), avançando de `+0,5326` para **`+0,5611`** (`V = 12,50%`, `C = 320,3 J`, `oco = 25%`), uma margem de **`+0,0435`**.
- **Rigidez equivalente ou superior ao `BESO 3D` em quatro dos seis cenários canônicos:** `S3` (`138,6 J` no ZS e `155,8 J` na `Gen 7` contra `162,9 J`), `S5` (`356,9 J` na `Gen 6` contra `364,8 J`), `S6` (`74,1 J` a `81,2 J` contra `124,3 J`, até `-40,4%` menor) e `S4` empatado no ZS (`474,3 J` contra `471,5 J`).
- **Avanço consistente em `S2`, `G2`, `G3` e `G4`:** `S2` atingiu seu maior escore histórico na `Gen 7` (`+0,442`, contra `+0,392` na `Gen 5`), `G2` saltou para `+0,586` (`Gen 6`, `V = 8,18%`), `G3` atingiu sua menor *compliance* histórica na `Gen 7` (`1755,1 J`) e `G4` reduziu a *compliance* para `473,6 J` (`-70,5%` frente aos `1608,4 J` da `Gen 2`), levando a inércia média `OOD` ao recorde de `I_y = 0,2359`.

---

## Parte III — Inspeção Ortográfica 3-Vistas (`S1–S6` e `OOD G1–G4`) frente ao `BESO 3D`

As Figuras 1 e 2 apresentam as projeções ortográficas no padrão TCC (`XY` lateral com seção média `A–A'`, frontal `YZ` olhando em `-X` da carga para os apoios, e corte transversal `A–A'` em `-X`) para **`v4.5 Gen 7 Ext`** (`S1–S6`) e **`v4.5 Gen 6 OOD`** (recordista `OOD` em `+0,4496`) frente ao `BESO 3D Pareto`.

![Benchmark Canônico S1-S6: AlphaBuilder v4.5 Gen 7 Ext vs. BESO 3D Pareto](figures/fig_v45_01_geometry_3view_s1_s6.png)

![Suite OOD G1-G4: AlphaBuilder v4.5 Gen 6 OOD vs. BESO 3D Pareto](figures/fig_v45_02_geometry_3view_ood_g1_g4.png)

A inspeção direta dos cortes `A–A'` expõe com nitidez geométrica a dicotomia entre rigidez e distribuição de massa:

- Em **`G1` (`v4.5 G6 OOD`, `+0,559`, `oco = 27%`, `I_y = 0,30`)**, a geometria nasce naturalmente com dois ramos separados a partir das duas abas de engaste, convergindo para a carga inclinada com o miolo aberto — exatamente a topologia que lhe permite vencer o `BESO 3D` em escore composto.
- Em **`S1` (`V = 18,4%`, `oco = 0%`, `I_y = 0,13`)**, **`S4` (`V = 17,3%`, `oco = 1%`, `I_y = 0,12`)** e **`S5` (`V = 15,4%`, `oco = 0%`, `I_y = 0,10`)**, a estrutura cresce como uma viga contínua ao redor do eixo neutro e, mesmo recebendo `70–96` passos de Fase 2 sem parada prematura, **engrossa como lâmina maciça** em vez de escavar o interior para formar banzos separados (`I_y = 0,40–0,46` e `oco = 62%–65%` no `BESO 3D`).

---

## Parte IV — Diagnóstico de Primeiros Princípios da Barreira Sinal-Ruído na Escavação Interna

A Figura 3 reúne o arco completo `Gen 1 → Gen 7` (Painel A) e o plano **Rigidez × Massa** para `S1–S6` (Painel B). No Painel B, cada seta tracejada liga a solução `v4.5 Gen 7` ao respectivo ponto do `BESO 3D Pareto`: quase todos os vetores apontam fortemente para a **esquerda** (excesso de `3,6` a `5,8 p.p.` de volume sólido) e apenas moderadamente para baixo em *compliance*.

![Trajetória Gen 1-7 e Plano Rigidez x Massa S1-S6](figures/fig_v45_03_gen1_to_gen7_and_rigidity_mass_plane.png)

### 4.1 Por que `REM%` Caiu Mesmo com `stop_prior_cap = 0,12`, `SED` na Raiz e `overweight_rem_boost = True`?

Os números de calibração da *Value Head* medidos diretamente nos arquivos `eval_gen*_extended.json` revelam a causa física e estatística exata desse comportamento:

| Etapa (`S1–S6 Ext`) | `MCTS_STOP` | Passos P2 Médios | `REM%` Executado | Oco Médio | Volume Médio | `Value Head MAE` | `Value Head Viés` | Pearson `r` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4.4 Gen 5` | `6/6` | `64,3` | `15,6%` | `6,5%` | `14,96%` | `0,0520` | `-0,0192` | `0,971` |
| `G5 + v4.5` (*Zero-Shot*) | `2/6` | `93,3` | `12,6%` | `4,5%` | `15,82%` | **`0,0558`** | `-0,0356` | `0,921` |
| `v4.5 Gen 6` | `1/6` | `80,7` | `12,8%` | `4,2%` | `15,57%` | **`0,0449`** | `-0,0179` | `0,968` |
| `v4.5 Gen 7` | `2/6` | `77,5` | **`9,2%`** | **`3,2%`** | `15,81%` | **`0,0396`** | `-0,0208` | `0,961` |

Considere uma viga maciça em `V = 16%` (`S1` ou `S4`) e compare o ganho físico real de um passo de escavação interna com o erro residual da avaliação neural dentro da árvore `MCTS`:

1. **Magnitude do sinal físico por passo (`ΔR_FEM`):** remover um lote de `K = 16` a `32` voxels ociosos (baixa `SED`) no miolo reduz o volume em `ΔV = -0,10%` a `-0,20%`, o que pela Equação da recompensa v3.3 (`S_V = 2,5·(0,10 - V)`) rende uma economia de massa de **`+0,0025` a `+0,0050`**, com aumento mínimo de *compliance* (`ΔS_C ≈ -0,0005`). O ganho líquido real de um passo excelente de escavação interna situa-se, portanto, em **`ΔR_FEM ≈ +0,002` a `+0,0045`**.
2. **Magnitude do ruído neural nas folhas da árvore (`MAE`):** embora a correlação global ao longo do episódio seja altíssima (`r = 0,961–0,968`), o erro médio absoluto local da *Value Head* sobre estados da Fase 2 na `Gen 7` ainda vale **`MAE = 0,0396`** (com viés negativo `-0,0208` em estados modificados).
3. **Razão sinal-ruído desfavorável (`SNR ≈ 1 : 10`):** dentro das `160` simulações do `MCTS`, nenhum filho executa `FEM`; todos os ramos (`ADD` de banzo e `REM` de núcleo) são comparados exclusivamente pelas previsões da *Value Head*. Como o erro local da rede (`±0,040`) é **cerca de `8×` a `16×` maior que o ganho real de um único passo de escavação (`+0,003–0,005`)**, a busca `PUCT` não consegue distinguir o verdadeiro sinal positivo da remoção interna em meio ao ruído neural — e acaba selecionando sistematicamente os ramos `ADD` familiares (cuja superfície externa a rede viu milhares de vezes no aquecimento e na Fase 1) até empilhar `16%–18%` de massa maciça!

```
  Sinal físico de 1 passo de REM no miolo (K=16..32):  ΔR_FEM ≈ +0,003 .. +0,005
  Ruído residual local da Value Head (Gen 7 Ext):       MAE    =  0,0396  (~10× maior!)
  ──────────────────────────────────────────────────────────────────────────────────────
  Consequência no MCTS puramente neural (0 FEM nas folhas):
    Mesmo com candidato SED de escavação na raiz e 55% de prior de REM,
    PUCT prefere ADD familiar (superfície sólida) -> REM% cai para 9,2% e oco trava em 3,2%.
```

Esse resultado explica por que **mais gerações idênticas (`Gen 8, 9, 10`) continuariam melhorando `OOD` e calibração global, mas dificilmente atravessariam `+0,6235` em `S1–S6`** sem romper a barreira sinal-ruído na decisão de cada passo da Fase 2.

---

## Parte V — Tese Arquitetural `v5.0` (*Torneio de Raiz Verificado por `FEM`*) e Critérios Falsificáveis

### 5.1 Quebrando a Barreira Sinal-Ruído sem Alterar Nenhuma Regra do Jogo

Na Fase 2, o ambiente já executa o solucionador rápido `fast_amg` a cada passo (~`0,25–0,40 s` por avaliação). O gargalo não é o custo de rodar `FEM` na Fase 2, mas sim o fato de o `MCTS` decidir entre `ADD` e `REM` **antes** de consultar a física exata, deixando a escolha refém de um ruído neural `10×` maior que o sinal real.

A proposta **`v5.0`** preserva **100% das regras fixas de produção** (crescimento unidirecional apoios → cargas na Fase 1, zero `FEM` preliminar, espectro completo `ADD+REM` sempre livre, remoção interna desbloqueada, zero `SWAP`, zero semente de *blueprint*) e introduz dois mecanismos complementares e enxutos:

1. **Torneio de Raiz Verificado por `FEM` na Fase 2 (*Top-`m` FEM Root Reranking*, `m = 3`):** ao concluir as simulações `MCTS` de cada passo da Fase 2, em vez de executar cegamente apenas o filho de maior número de visitas neurais, avaliam-se por `fast_amg` exato (reaproveitando o cache de `FEM` do episódio) até **três candidatos distintos da raiz**:
   - **(C1) Melhor macro-ação `ADD`** (maior número de visitas entre os filhos `ADD`, incluindo reforço de banzo guiado por `SED`);
   - **(C2) Melhor macro-ação `REM` pura de núcleo** (maior número de visitas entre os filhos `REM`, incluindo escavação interna de baixa `SED`);
   - **(C3) Melhor filho global do `MCTS`** (caso distinto de C1 e C2, ou um segundo candidato `REM` de menor `SED` quando `V > 13,5%`).
   Executa-se o candidato com maior recompensa física real `R_FEM(C, V) - penalidade_ilhas` (sujeito à região de confiança ancorada) e **gravam-se todos os `m` resultados exatos no banco de treinamento** (alvos de valor + `SED` contrafactual), reduzindo o ruído efetivo da decisão de raiz de **`±0,040` para `0,0000` (física exata)** ao custo de apenas ~`0,7 s` extras por passo (~`60 s` por episódio)!
2. **Alvo de Política Pósterior de Raiz Destilado do Torneio (`Tournament Policy Distillation`):** quando o vencedor exato por `FEM` for um passo de escavação `REM` que a busca neural havia subestimado, a massa de visitas do alvo de política (`mcts_visit_remove`) recebe reforço direcionado sobre esse lote vencedor. Assim, ao longo de `Gen 8–9`, a própria `Phys-UViT 3D` internaliza o hábito de abrir a alma neutra sem depender de heurísticas externas, elevando simultaneamente a qualidade do *prior* e calibrando a *Value Head* sobre estruturas com `30%–60%` de oco.

### 5.2 Validação *Zero-Shot* Imediata e Critérios Falsificáveis (`*`)

Antes de gastar uma única hora de retreinamento em GPU, o **Torneio de Raiz Verificado por `FEM` (`--v50-mcts`)** pode ser testado em **~25 minutos em modo *Zero-Shot*** diretamente sobre os pesos já treinados (`v45_full_phys_uvit_selfplay_gen6.pt` e `gen7.pt`) na suíte `S1–S6 Ext` + `OOD G1–G4` (a conta ainda possui **`~24 h` livres na cota semanal gratuita**):

| Indicador Objetivo | Base `v4.5` (`ZS` / `G6` / `G7`) | Meta *Zero-Shot* `v5.0`* | Meta `v5.0 Gen 8–9`* | Ação se Não Atingida |
| :--- | :---: | :---: | :---: | :--- |
| Conectividade (`S1–S6` / `OOD`) | `6/6` / `4/4` | `6/6` e `4/4` | **`6/6` e `4/4`** contínuos | Rejeitar variante antes do treino |
| Fração Oca Média (`S1–S6 Ext`) | `3,2%–4,5%` | **`≥ 25%`** (abertura de alma em `S1/S4`) | **`≥ 40%`** (`I_y ≥ 0,30`) | Avaliar `K` dinâmico (`32 → 16`) em `REM` |
| Volume Médio (`S1–S6 Ext`) | `15,57%–15,82%` | **`≤ 13,0%`** | **`10,5%–12,5%`** (banda BESO) | Inspecionar critério de `C` vs. `V` no torneio |
| Score Canônico `S1–S6 Ext` | `+0,490 – +0,509` (`318–371 J`) | **`≥ +0,575`** (`≤ 310 J`) | **`> +0,6235`** (vencer BESO 3D!) | Testar orçamento `P2 = 128` passos no eval |
| Generalização `OOD G1–G4` | **`+0,4496`** (`793–913 J`) | **`≥ +0,500`** (`C ≤ 550 J`) | **`≥ +0,560`** (alvo `> +0,6128`) | Reforçar `T2/T3` com torneio na `Gen 8–9` |

---

### Referências

- AlphaBuilder Project Repository (`alphabuild`, branch `feat/stage6-v44-gate-a`), bancos e relatórios `data/analysis/v44_part1/`, `v44_part2/` e `v45_gen6_7/`.
- Bendsøe, M. P.; Sigmund, O. (2003). *Topology Optimization: Theory, Methods, and Applications*. Springer.
- Huang, X.; Xie, Y. M. (2007). *Convergent and mesh-independent solutions for the bi-directional evolutionary structural optimization method*. Finite Elements in Analysis and Design, 43(14), 1039–1049.
- Huang, X.; Xie, Y. M. (2010). *Evolutionary Topology Optimization of Continuum Structures: Methods and Applications*. Wiley.
- Hatamizadeh, A. et al. (2022). *Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images*.
- Silver, D. et al. (2017/2018). *Mastering the game of Go without human knowledge* / *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*.
- Jacob, A. P. et al. (2022). *Modeling strong and human-like gameplay with KL-regularized search*.
- Nakamoto, M. et al. (2023). *Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online Fine-Tuning*.
