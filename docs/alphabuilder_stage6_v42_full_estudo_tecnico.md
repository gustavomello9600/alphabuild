# AlphaBuilder Stage 6 (`v4.2 Full`): Estudo Técnico Empírico da Campanha Completa em Banda de Pareto (`Gen 3` $\to$ `Gen 7`) e Diagnóstico das Anomalias de Parada e Fase 1

**Escopo:** Análise empírica integral exclusiva da campanha **`Stage 6 v4.2 Full`** (`Gate 0C` + gerações `Gen 3` $\to$ `Gen 7` retomadas do *checkpoint* `v42_phys_uvit_selfplay_gen2.pt`, `27,15` horas-GPU acumuladas em `2 × Tesla T4`, `200` jogos completos de auto-jogo, `10.099` passos e `2.357` sondagens FEM), contraposta ao *smoke* (`Gen 1–2`), à campanha anterior `v4.1` (`Gen 5`) e aos otimizadores clássicos `SIMP` e `BESO 3D`.  
**Arquitetura e Revisão:** `Phys-UViT 3D` (`4.913.838` parâmetros) | Branch `feat/stage6-v42-expansion` (`5cb5735`) | Padrão editorial: `classic_study_preamble.tex`

---

## Sumário

1. [Parte I — Protocolo da Campanha `v4.2 Full`, Integridade dos Dados e Evolução em 7 Gerações (`Gate 0C → Gen 7`)](#parte-i--protocolo-da-campanha-v42-full-integridade-dos-dados-e-evolução-em-7-gerações-gate-0c--gen-7)
2. [Parte II — Análise Cenário a Cenário (`S1–S6` e `G1–G4` OOD) e Evolução Geométrica 3D](#parte-ii--análise-cenário-a-cenário-s1s6-e-g1g4-ood-e-evolução-geométrica-3d)
3. [Parte III — Autópsia Mecanística das Duas Anomalias da `v4.2 Full`](#parte-iii--autópsia-mecanística-das-duas-anomalias-da-v42-full)
4. [Parte IV — Engenharia Corretiva (`v4.3`), Seleção de *Checkpoint* e Critérios Falsificáveis](#parte-iv--engenharia-corretiva-v43-seleção-de-checkpoint-e-critérios-falsificáveis)

---

## Parte I — Protocolo da Campanha `v4.2 Full`, Integridade dos Dados e Evolução em 7 Gerações (`Gate 0C → Gen 7`)

Em projetos reais de engenharia estrutural, o desempenho de uma peça sob carregamento depende simultaneamente de quanto material sólido é utilizado (massa) e de quão eficientemente esse material é afastado da linha neutra para resistir à flexão e ao cisalhamento (rigidez global, medida inversamente pela energia de deformação total, a *compliance* $C$). Quando uma rede neural tridimensional aprende a desenhar estruturas passo a passo por auto-jogo físico, o controlador de busca precisa evitar dois extremos destrutivos: afinar a barra até colapsar a seção (*v4.1*, estacionada em `V ≈ 3,84%` e `C = 59.033,1 J`) ou interromper o espessamento cedo demais antes de abrir almas treliçadas eficientes.

A campanha **`Stage 6 v4.2 Full`** testou a hipótese central sugerida ao fim do experimento exploratório (`v4.2 Smoke Gen 1–2`): deslocar a zona de proteção volumétrica da Fase 2 diretamente para o corredor ótimo do método evolutivo discreto `BESO 3D Pareto` (`V = 10,5%–13,5%`). Para isolar o efeito dessa calibração sem perder o aprendizado prévio em treliças, a execução no ambiente Kaggle (`gustavomello9600/alphabuilder-v4-2-stage-6-full`, duas GPUs `NVIDIA Tesla T4`, ramo `feat/stage6-v42-expansion`, revisão `5cb5735`) aplicou quatro decisões experimentais verificadas antes do lançamento:

1. **Retomada contínua do estado aprendido (*checkpoint* e banco de experiência):** em vez de reiniciar a partir da `v4.1`, os pesos neurais (`checkpoint`, retrato salvo dos parâmetros aprendidos) partiram diretamente de `v42_phys_uvit_selfplay_gen2.pt`, preservando uma janela deslizante (*replay buffer*, memória circular que impede a rede de esquecer lições passadas ao misturar `60%` de auto-jogo recente com `40%` de casos supervisionados de aquecimento `warmup`) composta inicialmente pelos bancos `selfplay_gen1.db` e `selfplay_gen2.db` (`5,863` GPU-h acumuladas).
2. **Alinhamento da banda protetora (`10,5% / 13,0%`) e guarda anti-parada (`10,0%`):** na Fase 2 (`REFINEMENT`), remoções puras de material (`REM`) ficaram bloqueadas abaixo de `remove_min_vol_frac = 0,105` (`10,5%`), escalonadas linearmente até `remove_floor_vol_frac = 0,130` (`13,0%`), e a ação voluntária de término (`MCTS_STOP`) foi bloqueada abaixo de `p2_min_stop_vol = 0,100` (`10,0%`). As sondagens contrafactuais por densidade de energia de deformação (`SED`, *strain energy density*, mapa local que revela quais regiões da estrutura trabalham pouco e quais concentram esforço) foram ajustadas para `0,105 / 0,130 / 0,165`.
3. **Orçamento pleno em 4 anéis curriculares (`Gen 3` $\to$ `Gen 7`):** cada geração gerou `40` jogos completos de auto-jogo com `160` simulações na árvore de busca em grafo acíclico (`MCTS-DAG`, algoritmo que explora sequências futuras de corte/adição reaproveitando estados equivalentes) e orçamento de até `64` passos de refinamento em Fase 2, seguido por `5` voltas completas pelos dados (*epochs*) com paralelismo de dados entre as duas placas gráficas (`DDP`, *Distributed Data Parallel*) e precisão mista automática (`AMP`, *Automatic Mixed Precision*: contas matriciais em 16 bits e cálculo de gradiente protegido em 32 bits).
4. **Avaliação determinística paralela em duas GPUs sem sondagens:** ao fim de cada geração, a rede foi congelada e avaliada em paralelo nos `6` cenários canônicos de referência retidos fora do treino (`S1–S6`, tanto no orçamento curto `30×8` quanto no estendido até `64` passos com redução progressiva do tamanho do lote, *stepped batch*) e na suíte fora da distribuição (`OOD`, *out-of-distribution*, `G1–G4`, envolvendo apoios e obstáculos inéditos).

Antes de liberar a coleta da `Gen 3`, o ambiente validou `15 passed in 12.93s` na suíte unitária (`test_stage6_v41_upgrades.py` + `test_stage6_v42_upgrades.py`) sobre o solucionador elástico linear de elementos finitos hexaédricos acelerado por multigrid algébrico (`fast_amg`). Após o encerramento limpo da campanha em `27,15` GPU-h acumuladas, todos os **`20` bancos SQLite auditados em modo somente leitura (`selfplay_gen3..7.db` e `15` bancos `eval_gen*.db`) retornaram `PRAGMA quick_check = ok`**, totalizando na fase `Full` exatamente **`200` episódios de auto-jogo, `10.099` passos e `2.357` sondagens FEM**.

### 1.1 Trajetória Completa (`v4.1` $\to$ `Smoke` $\to$ `Gate 0C` $\to$ `v4.2 Full Gen 7`)

A Tabela 1 consolida o histórico integral das duas gerações *smoke*, da ablação sem retreino `Gate 0C` e das cinco gerações da campanha `v4.2 Full` frente aos métodos clássicos baseados em gradiente contínuo (`SIMP`, *Solid Isotropic Material with Penalization*) e discreto evolutivo (`BESO 3D`). Para medir a aderência da rede às respostas físicas reais, duas métricas auxiliares são acompanhadas em `S1–S6`: o erro médio absoluto na predição do logaritmo da *compliance* ($\log_{10}(C)\;\text{MAE}$, *Mean Absolute Error*) e o coeficiente de sobreposição espacial da cabeça auxiliar geométrica (`Val Warmup Blueprint Dice`, índice `Dice` entre `0` e `1` sobre o conjunto de validação de aquecimento que vigia se o modelo sofreu esquecimento).

| Etapa / Geração | GPU-h (Acum.) | `S1–S6` Padrão (`30×8`) | `S1–S6` Estendida (`48/64`) [Melhor] | `OOD G1–G4` | $\bar{V}_{\text{Ext}}$ (%) | $\bar{C}_{\text{Ext}}$ [J] | $\bar{I}_y$ Ext | *Hollow* Ext (%) | $\log_{10}(C)$ MAE (Ext) | Value MAE (Ext) | `ValWU Dice` | Conexão Coleta [T0 / T1 / T2 / T3] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Gen 5 v4.1` (ref. `30×8`) | `25,37` | `+0,0107` | `+0,0107` [`+0,0296`] | `+0,0914` | `3,84` | `59.033,1` | `0,0233` | `1,5` | `0,1660` | `0,0666` | `0,9071` | `89,1%` [100 / 72,2 / 92,3 / 95,2] |
| `v4.2 Smoke Gen 1` | `2,74` | `+0,2191` | `+0,2100` [`+0,2525`] | `+0,1714` | `7,91` | `8.344,3` | `0,0785` | `5,7` | `0,2537` | `0,1062` | `0,9061` | `79,2%` [100 / 37,5 / — / —] |
| `v4.2 Smoke Gen 2` | `5,86` | `+0,3569` | `+0,3846` [`+0,3876`] | `+0,2196` | `8,13` | `3.316,9` | `0,0872` | `13,3` | `0,1649` | `0,0576` | `0,9073` | `95,8%` [100 / 85,7 / 100 / —] |
| **`Gate 0C`** (`Gen 2 + 10,5%`) | `5,86` | — | `+0,3882` [`+0,3942`] | — | `10,42` | `1.880,1` | `0,0882` | `5,9` | `0,2304` | `0,0700` | `0,9073` | — (0 retreino) |
| `v4.2 Full Gen 3` | `10,11` | `+0,4091` | `+0,4375` [`+0,4457`] | `+0,2379` | `10,59` | `1.711,5` | `0,1228` | `8,7` | `0,2035` | `0,0665` | **`0,9088`** | `95,0%` [100 / 87,5 / 100 / 88,9] |
| `v4.2 Full Gen 4` | `14,51` | `+0,3659` | `+0,3791` [`+0,4040`] | `+0,3150` | `10,61` | `2.714,9` | **`0,1440`** | `6,7` | `0,1760` | `0,0668` | `0,9061` | **`100,0%`** [100 / 100 / 100 / 100] |
| `v4.2 Full Gen 5` | `18,81` | `+0,3725` | `+0,3779` [`+0,4035`] | **`+0,3687`** | `10,65` | `3.389,9` | `0,1066` | `4,5` | `0,1748` | `0,0641` | `0,9069` | `92,5%` [100 / 76,9 / 100 / 100] |
| `v4.2 Full Gen 6` | `23,19` | `+0,4191` | `+0,4288` [`+0,4402`] | `+0,3021` | `10,61` | `1.680,2` | `0,1013` | `6,3` | **`0,1558`** | **`0,0502`** | `0,9068` | `92,5%` [100 / 77,8 / 100 / 90,0] |
| **`v4.2 Full Gen 7`** | `27,15` | **`+0,4286`** | **`+0,4381`** [**`+0,4479`**] | `-0,1010` | `10,60` | **`1.568,6`** | `0,1250` | `7,7` | `0,1961` | `0,0688` | `0,9036` | `80,0%` [100 / **46,2** / 91,7 / 100] |
| `SIMP contínuo` | — | `+0,5092` | `+0,5092` | — | `13,51` | `459,7` | — | — | — | — | — | — |
| `SIMP binário` ($>0{,}5$) | — | `-0,8253` | `-0,8253` | — | `11,98` | `71.083,8` | `0,4453` | `50,2` | — | — | — | `1/6` |
| `BESO 3D iso-V` | — | `+0,6074` | `+0,6074` | `+0,5845` | `13,45` | `241,8` | `0,3967` | `54,7` | — | — | — | `6/6` e `4/4` |
| `BESO 3D Pareto` | — | **`+0,6235`** | **`+0,6235`** | **`+0,6128`** | `11,03` | **`299,0`** | **`0,3844`** | **`60,8`** | — | — | — | `6/6` e `4/4` |

A Figura 1 sintetiza os quatro eixos evolutivos ao longo das sete gerações acumuladas.

![Evolução Global da Campanha Stage 6 v4.2 Full](figures/fig_v42f_01_evolution_gen1_to_gen7.png)

Observando a Tabela 1 e os painéis da Figura 1 em conjunto, quatro fatos quantitativos estruturam toda a leitura do experimento:

1. **Desbloqueio instantâneo de rigidez em `Gate 0C` $\to$ `Gen 3` $\to$ `Gen 7`:** apenas elevando a banda de volume de `8,0%` para `10,5%`, a ablação sem retreino (`Gate 0C`) cortou a *compliance* média estendida de `3.316,9 J` para **`1.880,1 J`** (`1,76×` mais rígida). Após o retreino nos novos dados, a `Gen 3` avançou para **`+0,4375`** (`1.711,5 J`), e a **`Gen 7` atingiu `+0,4286` (`30×8`) / `+0,4381` (`Ext`, pico `+0,4479`)**, reduzindo a *compliance* média canônica para **`1.568,6 J`** — um ganho de **`37,6×` frente à `Gen 5 v4.1`** (`59.033,1 J`) e **`2,11×` frente ao `Smoke Gen 2`**.
2. **Estabilidade anti-esquecimento e calibração em `S1–S6`:** durante todo o ciclo, o `Val Warmup Blueprint Dice` manteve-se entre `0,9036` (`Gen 7`) e `0,9088` (`Gen 3`), provando preservação sólida da base supervisionada. Em `Gen 6`, a predição de rigidez em `S1–S6` atingiu sua melhor precisão (`log10(C) MAE = 0,1558`, `Value OOD MAE = 0,0502`), apesar de um pico localizado de erro na validação interna de auto-jogo (`ValSP value_loss = 0,1540`, `8,5×` acima da `Gen 5`).
3. **Avanço até o corredor volumétrico sem transição para almas ocas médias:** na Figura 1C, o volume médio final estabilizou exatamente na linha de entrada do corredor do `BESO 3D Pareto` (`V = 10,42%–10,65%`). Contudo, enquanto o volume subiu de `8,13%` (`Smoke Gen 2`) para `10,60%` (`Gen 7`), o índice médio de seção oca (`hollow_ratio_xy`) recuou de `13,3%` para `4,5%–8,7%`, mantendo a inércia normalizada $I_y$ entre `0,1013` e `0,1440` (cerca de `3×` abaixo dos `0,3844` do `BESO 3D`).
4. **Divergência tardia entre desempenho canônico e robustez `OOD`:** a generalização `OOD (G1–G4)` cresceu de forma firme do `Smoke Gen 2` (`+0,2196`) até atingir seu máximo na **`Gen 5` (`+0,3687`)**, iniciou leve retração na `Gen 6` (`+0,3021`) e despencou para **`-0,1010` na `Gen 7`**, exatamente em sincronia com o tombo da conectividade em `Tier 1` na coleta (`100%` na `Gen 4` $\to$ `46,2%` na `Gen 7`).

Essa dupla assimetria — melhora progressiva em `S1–S6` acoplada a um teto geométrico em `V ≈ 10,6%` e à regressão específica em `OOD/Tier 1` após a `Gen 5` — exige decompor os resultados cenário por cenário antes de diagnosticar os mecanismos subjacentes.

---

## Parte II — Análise Cenário a Cenário (`S1–S6` e `G1–G4` OOD) e Evolução Geométrica 3D

A Tabela 2 reúne os dez cenários avaliados (`S1–S6` em versão estendida e `G1–G4` na suíte `OOD`), comparando o ponto de partida (`Smoke Gen 2`), o pico `OOD` (`Gen 5`), o pico canônico (`Gen 7`, além da `Gen 3` onde relevante), o `SIMP contínuo` (`S1–S6`) e o `BESO 3D Pareto`.

| Cenário | Suíte | `Smoke Gen 2` Score ($C$ [J]) | `Gen 5 Full` Score ($C$ [J]) | `Gen 7 Full` Score ($C$ [J]) | `Gen 7` $V$ / $I_y$ / *Hollow* | `Gen 7` Encerramento | `SIMP cont.` Score ($C$ [J]) | `BESO Pareto` Score ($C$ [J]) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `S1_cantilever_long_center` | Can. | `+0,2442` (`5.204,1`) | `+0,2669` (`2.999,3`) | **`+0,3392`** (`1.849,6`) | `10,69%` / `0,0549` / `0,0%` | `MCTS_STOP` | `+0,4579` (`596,4`) | `+0,5676` (`289,6`) |
| `S2_cantilever_tip_bottom` | Can. | `+0,2741` (`4.343,7`) | `+0,0336` (`12.483,1`) | **`+0,3086`** (`2.316,7`) | `10,55%` / `0,0956` / `0,1%` | `MCTS_STOP` | `+0,4515` (`600,4`) | `+0,5210` (`381,1`) |
| `S3_cantilever_midspan_top` | Can. | `+0,5408` (`751,3`) | `+0,5490` (`461,5`) | **`+0,5885`** (`324,7`)* | `10,50%` / `0,1987` / `23,0%` | `REWARD_CONV.` | `+0,5651` (`249,6`) | `+0,7046` (`162,9`) |
| `S4_rail_xy_center` | Can. | `+0,2209` (`6.263,7`) | `+0,2828` (`2.658,2`) | `+0,2569` (`3.255,8`)* | `10,55%` / `0,0548` / `0,0%` | `MCTS_STOP` | `+0,4076` (`789,1`) | `+0,5259` (`471,5`) |
| `S5_rail_xy_3d_eccentric` | Can. | `+0,3250` (`3.083,3`) | `+0,3619` (`1.631,8`) | **`+0,3679`** (`1.568,8`) | `10,55%` / `0,0509` / `1,0%` | `MCTS_STOP` | `+0,4891` (`420,5`) | `+0,6056` (`364,8`) |
| `S6_short_deep_clamp` | Can. | `+0,7026` (`255,0`) | `+0,7731` (`105,7`) | `+0,7676` (`96,0`)* | `10,74%` / `0,2951` / `21,9%` | `MAX_P2_STEPS` | `+0,6839` (`102,0`) | `+0,8160` (`124,3`) |
| `G1_dual_pad_angled` | OOD | `+0,4194` (`1.716,4`) | **`+0,5310`** (`536,4`) | `+0,4406` (`972,3`) | `10,55%` / `0,2872` / `24,0%` | `MCTS_STOP` | — | `+0,5176` (`203,0`) |
| `G2_bridge_mbb` | OOD | `+0,4913` (`1.040,5`) | **`+0,5609`** (`430,3`) | **`-1,0000`** (`—`) | `9,85%` / `0,3140` / `1,6%` | `P1_STAGNATION` | — | `+0,8192` (`50,2`) |
| `G3_keepout_window` | OOD | `-0,1590` (`76.562,5`) | **`+0,0040`** (`17.398,0`) | `-0,1572` (`50.046,1`) | `10,50%` / `0,1132` / `22,4%` | `REWARD_CONV.` | — | `+0,4529` (`601,8`) |
| `G4_thick_3d_48x24x12` | OOD | `+0,1266` (`10.244,4`) | **`+0,3789`** (`1.406,5`) | `+0,3127` (`2.242,7`) | `10,58%` / `0,1155` / `0,0%` | `MCTS_STOP` | — | `+0,6616` (`231,0`) |

*\*Nota sobre picos intergeracionais:* em `S3` e `S6`, a **`Gen 3 Ext`** alcançou **`+0,6347`** (`265,2 J`, `hol = 24,4%`) e **`+0,7909`** (`97,0 J`, `hol = 26,6%`), enquanto na **`Gen 7 Ext`** `S6` atingiu pico intra-episódio de **`+0,7911`** e `C = 96,0 J`. Em `S4`, o máximo ocorreu na `Gen 3` (`+0,2864`, `2.618,1 J`); em `G1–G4`, os máximos ocorreram em **`Gen 5 OOD`**.

![Desempenho Cenário a Cenário vs SIMP e BESO 3D Pareto](figures/fig_v42f_02_per_scenario_vs_simp_beso.png)

Três contrastes centrais destacam-se na Figura 2 e nas projeções geométricas tridimensionais da Figura 3:

1. **Vitórias discretas sobre `SIMP contínuo` e superação de `BESO` em cenários selecionados:** em **`S6_short_deep_clamp`**, a `v4.2 Full` não apenas derrotou o `SIMP contínuo` em escore (`+0,7909` na `Gen 3` e `+0,7676` / pico `+0,7911` na `Gen 7`, contra `+0,6839` do `SIMP`) e em `BESO 3D iso-V` (`+0,7708`), mas atingiu **compliance absoluta inferior à do próprio `BESO 3D Pareto` (`96,0 J` e `97,0 J` contra `124,3 J`)**, usando apenas `10,55%–10,74%` de volume contra `14,52%` no `SIMP`. Em **`S3_cantilever_midspan_top`**, ambas as marcas (`+0,6347` na `Gen 3` e `+0,5885` na `Gen 7`) superaram igualmente o `SIMP contínuo` (`+0,5651`). Fora da distribuição, **`G1_dual_pad_angled`** na **`Gen 5` atingiu `+0,5310`** (`536,4 J`, `V = 10,55%`, `hol = 31,3%`), superando em escore composto o **`BESO 3D Pareto` (`+0,5176`, que precisou de `V = 16,99%` de massa)** e superando o **`BESO 3D iso-V` (`+0,4152`, `708,9 J`)** em rigidez e escore simultaneamente.
2. **Bifurcação nítida nas cantilevers longas vs. cargas de vão curto/médio:** observando a Figura 3, `S3`, `S6`, `G1` e `G2` (`Gen 5`) formaram braços inclinados, arcos ou almas abertas (`hol = 21,9%–31,3%`), aproximando-se visualmente da silhueta do `BESO 3D`. Já **`S1`, `S2`, `S4` e `S5` permaneceram como vigas espessadas quase maciças (`hol = 0,0%–1,0%`, `I_y = 0,0509–0,0956`)**, ainda cerca de `4×` a `8×` distantes da inércia do `BESO 3D Pareto` (`I_y = 0,3866–0,4620`), explicando por que a `compliance` nessas quatro vigas permaneceu entre `1.569 J` e `3.256 J` (frente a `289,6–471,5 J` do `BESO 3D`).
3. **Fragilidade na ponte MBB (`G2`) e janela proibida (`G3`):** até a `Gen 5`, a ponte bi-apoiada `G2_bridge_mbb` evoluía de forma consistente (`+0,491` no Smoke $\to$ `+0,561` e `430,3 J` na `Gen 5`), formando um arco nítido (Figura 3, última coluna); contudo, na `Gen 7`, o episódio não completou a travessia inicial da Fase 1 (`PHASE1_STAGNATION`, `-1,000`). Já `G3_keepout_window` permaneceu abaixo de `+0,03` em todas as gerações (`14.166–50.046 J`), pois contornar a janela central sem perder altura estrutural exige múltiplos passos coordenados sob baixa rigidez inicial.

![Figura 3 — Comparação Geométrica 3D: Smoke Gen 2 vs v4.2 Full vs BESO 3D Pareto](figures/fig_v42f_05_geometry_3d_v42_full_vs_beso.png)

Por que `S1`, `S2`, `S4` e `S5` encerraram invariavelmente em `V ≈ 10,6%` quase maciças enquanto `S3` e `S6` escavaram suas almas, e por que um episódio de ponte (`G2`) que já alcançava `+0,561` na `Gen 5` falhou ainda na Fase 1 na `Gen 7`? Os registros passo a passo nos bancos SQLite permitem isolar exatamente os dois mecanismos causais.

---

## Parte III — Autópsia Mecanística das Duas Anomalias da `v4.2 Full`

### 3.1 Anomalia A — O Novo Patamar `V ≈ 10,6%`, a Assimetria `FEM vs. Value Head` no `MCTS_STOP` e a Ausência de `sed_carve_topk`

Na campanha anterior (`v4.1`), as vigas estacionavam entre `3,6%` e `4,5%`; no `Smoke`, subiram para a antiga linha de corte (`7,8%–8,2%`). Na `v4.2 Full`, o mesmo padrão repetiu-se exatamente no novo limiar (`V = 10,50%–10,74%`), mas a auditoria completa de todas as `4.792` transições de Fase 2 nos cinco bancos de auto-jogo (`selfplay_gen3..7.db`) e das trajetórias de avaliação revela que a causa mudou: **a trava não foi mais a remoção prematura, e sim a parada prematura via `MCTS_STOP` alimentada por assimetria de avaliação na raiz**.

A Tabela 3 expõe o estado exato no passo final de cada cenário na `Gen 3 Ext` e na `Gen 7 Ext`.

| Cenário (`Ext`) | `Gen 3` Encerramento | `P2` | $V_{\text{final}}$ (%) | $R_{\text{FEM}}$ Final | $V_{\text{net}}$ Final | Viés ($V_{\text{net}} - R_{\text{FEM}}$) | `Gen 7` Encerramento | `P2` | $V_{\text{final}}$ (%) | $R_{\text{FEM}}$ Final | $V_{\text{net}}$ Final | Viés ($V_{\text{net}} - R_{\text{FEM}}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `S1_cantilever_long` | `MCTS_STOP` | `28` | `10,35` | `+0,2797` | `+0,0473` | **`-0,2323`** | `MCTS_STOP` | `23` | `10,69` | `+0,3392` | `+0,1034` | **`-0,2358`** |
| `S2_cantilever_tip` | `MCTS_STOP` | `24` | `10,74` | `+0,2869` | `+0,2071` | `-0,0798` | `MCTS_STOP` | `22` | `10,55` | `+0,3086` | `+0,2018` | `-0,1068` |
| `S3_cantilever_mid` | `MAX_P2_STEPS` | `64` | `10,68` | `+0,6347` | `+0,6160` | `-0,0187` | `REWARD_CONV.` | `56` | `10,50` | `+0,6085` | `+0,6017` | `-0,0068` |
| `S4_rail_xy_center` | `MCTS_STOP` | `29` | `10,69` | `+0,2864` | `+0,2438` | `-0,0426` | `MCTS_STOP` | `32` | `10,55` | `+0,2569` | `+0,2452` | `-0,0117` |
| `S5_rail_xy_3d_ecc` | `MCTS_STOP` | `26` | `10,55` | `+0,3464` | `+0,2470` | `-0,0994` | `MCTS_STOP` | `26` | `10,55` | `+0,3679` | `+0,4179` | `+0,0501` |
| `S6_short_deep` | `MAX_P2_STEPS` | `64` | `10,55` | `+0,7909` | `+0,7389` | `-0,0520` | `MAX_P2_STEPS` | `64` | `10,74` | `+0,7877` | `+0,7020` | `-0,0857` |

Três peças de evidência acoplam-se nessa tabela (ilustradas diretamente na Figura 4):

1. **Assimetria matemática na escolha de `STOP_ACTION` (`evaluate_inference_scenarios.py` / `runner.py`):** no nó raiz da Fase 2, o retorno associado à aresta terminal `STOP_ACTION` usa o **valor físico exato recém-calculado pelo solucionador de elementos finitos ($Q_{\text{STOP}} = R_{\text{FEM}}(s_t)$)**. Em contrapartida, toda aresta de mutação (`ADD`, `SWAP`, `REM`) avalia os estados filhos com a **cabeça de valor neural ($V_{\text{net}}(s_{t+1})$)**. Sempre que a `Value Head` está subestimada (viés negativo, como em `S1` onde $R_{\text{FEM}} = +0{,}3392$ contra $V_{\text{net}} = +0{,}1034$, diferença de `-0,2358`), o melhor lote `+48` parece valer $\sim +0{,}10$ aos olhos da árvore, ao passo que `STOP` oferece $+0{,}339$ garantidos. Assim que o volume ultrapassa `p2_min_stop_vol = 0,100` (em torno de `22–32` passos após lotes `+48`), `MCTS_STOP` vence imediatamente.
2. **Confinamento abaixo de `remove_floor_vol_frac = 0,130` e bloqueio de `sed_carve_topk`:** como o episódio estaciona em `10,5%–10,7%`, a rampa de remoção (`[10,5%, 13,0%]`) jamais chega perto de liberar o piso completo de corte ou o regime `sed_carve_topk` (`V > 16,5%`). Auditando os **`2.357` *probes* FEM das cinco gerações `Full`**, além de `58` candidatos barrados pela trava *trust-region* (`rejected_throttle`), os **`2.299` *probes* SED normais** dividiram-se em **`1.887` `sed_expand_topk` (`82,1%`, 0% corte)**, **`383` `sed_grow_swap_topk` (`16,7%`, 25% corte)**, apenas **`29` `sed_hybrid_topk` (`1,3%`, 50% corte)** e exatamente **`0` `sed_carve_topk` (`0,0%` em todos os `200` jogos)**. Consequentemente, dos `4.792` passos de Fase 2 em auto-jogo, **`76,0%` (`3.644`) foram adições puras (`pure_add`)**, contra apenas `11,4%` (`548`) de trocas (`SWAP`) e `5,5%` (`262`) de remoções puras.
3. **Prova positiva da troca sustentada (`SWAP`) na abertura oca:** sempre que `MCTS_STOP` não dispara precocemente (`S3` e `S6`, que rodam `56–64` passos na Figura 4C), a busca permanece ativa tempo suficiente em `V ≈ 10,6%` para executar `624–896` remoções pareadas em movimentos `SWAP`, abrindo cavidades treliçadas de **`21,9%–26,6%`** e dobrando ou triplicando a inércia ($I_y = 0{,}187\text{--}0{,}295$). Ou seja, o algoritmo sabe esculpir almas ocas via `SWAP` na própria faixa `10,5%–11,0%`, mas a parada assimétrica em `S1`, `S2`, `S4` e `S5` corta o episódio antes que esse segundo estágio ocorra.

![Figura 4 — Anomalia A: Assimetria STOP-Action, Probes SED e Duração da Fase 2](figures/fig_v42f_03_anomaly_a_stop_shelf_and_probes.png)

### 3.2 Anomalia B — Vazamento de `REMOVE` na Fase 1 (`GROWTH`), Gargalo `T1:two_point_load` e Colapso OOD na `Gen 7`

Enquanto as vigas canônicas mantiveram conectividade `6/6` até o fim, o desempenho fora da distribuição caiu de `+0,3687` (`Gen 5`) para `-0,1010` (`Gen 7`), simultaneamente à queda de conectividade em `selfplay_gen7.db` para `80,0%` (`Tier 1 = 46,2%`). O cruzamento entre código-fonte, bancos SQLite e registros de treino aponta três fatores encadeados (Figura 5):

1. **Remoção não bloqueada na Fase 1 (`GROWTH`):** o objetivo da Fase 1 é exclusivamente construir uma ponte contínua da carga até o apoio (`ADD`). Entretanto, `PHASE1_V41_CONFIG` (reutilizada como `PHASE1_V42_CONFIG` em `engine.py`) mantém `factored_policy=False`. Em `node.py`, quando `factored_policy` está desativado, o `softmax` da árvore normaliza juntos todos os *logits* (pontuações brutas da rede antes da conversão em probabilidades) de `ADD` e `REMOVE` — e a geração de jogadas legais (`legal_moves.py`) não zera `valid_remove` durante a Fase 1. À medida que a `policy_remove` ganhou força relativa após várias gerações de retreino e a `Value Head` passou a retornar valores muito negativos para estados ainda desconectados em pontes longas, a busca de Fase 1 começou a selecionar remoções: nos `1.018–1.213` passos de `GROWTH` por geração em auto-jogo, a fração de passos com `REM > 0` saltou de `1,0%` (`Gen 4`) e `1,5%` (`Gen 6`) para **`6,6%` (`80/1.213` passos) na `Gen 7`**.
2. **Estudo de caso direto em `G2_bridge_mbb` (`Gen 5` vs. `Gen 7`):** na `Gen 5`, a ponte bi-apoiada avançou monotonicamente `+32/-0` durante `30` passos conectando em `V = 5,66%` (`C_final = 430,3 J`). Na `Gen 7` (Figura 5C), o mesmo cenário cresceu normalmente até o passo `47` (`+32/-0`, `V = 9,18%`), mas no passo `48` executou `+28/-4` ($V_{\text{net}} = -0{,}7898$) e entrou em um **ciclo oscilatório de `+11..+21 ADD` simultâneos a `-11..-21 REM` entre os passos `49` e `74`**, estacionando em `V = 9,85%` com `4` a `8` ilhas soltas até disparar `PHASE1_STAGNATION` (`-1,0000`) no passo `75`. Curiosamente, a cabeça de conectividade previu média de apenas `0,6327` nesse longo platô enquanto os *voxels* ficavam se trocando de lugar sem unir os dois lados do vão.
3. **Gargalo sistêmico em `T1:two_point_load` e pico de instabilidade `Gen 6 ValSP`:** inspecionando todas as famílias de auto-jogo nos `200` episódios `Full`, a família **`two_point_load` (duas cargas separadas no domínio) falhou em `13` de `13` sorteios (`100%` de `PHASE1_STAGNATION` nos `Gen 3`, `5`, `6` e `7/7` na `Gen 7`)**, puxando toda a queda de `Tier 1` para `46,2%` quando somada à instabilidade da Fase 1. Como `bidirectional_p1` permanece `False`, o crescimento a partir de uma única extremidade esgota a paciência de estagnação (`20` passos) antes de fechar os dois ramos. Somou-se a isso o salto de erro na validação do auto-jogo durante o retreino da `Gen 6` (`ValSP value_loss` de `0,0180` para `0,1540` e `sed_loss` de `0,0303` para `0,2592`), cujo efeito imediato apareceu na piora subsequente de conectividade e generalização da `Gen 7`.

![Figura 5 — Anomalia B: Vazamento REM na Fase 1, Gargalo Tier 1 e Queda OOD](figures/fig_v42f_04_anomaly_b_phase1_rem_and_ood_collapse.png)

Em síntese causal (ver Figuras 4 e 5; diagrama esquemático completo na edição PDF), dois ciclos fechados limitaram o alcance final da `v4.2 Full` — e definem os pontos exatos de ruptura para a `v4.3`:

- **Ciclo da Anomalia A (Parada Precoce em `S1`, `S2`, `S4`, `S5`):** `p2_min_stop_vol = 0,100` combinado a `Q_STOP = R_FEM > V_net` encerra episódios em `V ≈ 10,6%`, bloqueando `remove_floor = 0,130`, zerando `sed_carve_topk` (`0/2.299`) e impedindo que trocas `SWAP` sustentadas escavem a alma — ponto de ruptura `v4.3`: simetria em `STOP_ACTION` + orçamento mínimo obrigatório de escavação pós-banda (`>= 16` passos) + canal `SED` na entrada da Fase 2.
- **Ciclo da Anomalia B (Colapso OOD `Gen 7` e `T1`):** `factored_policy=False` + `valid_remove` ativo na Fase 1 (`GROWTH`) gera oscilações `+ADD/-REM` sob `V_net` negativo (`6,6%` dos passos `P1` na `Gen 7`, caso `G2`), enquanto `bidirectional_p1=False` falha em `13/13` jogos `two_point_load` e o pico `ValSP Gen 6` (`0,1540`) degrada a política — ponto de ruptura `v4.3`: `valid_remove = 0` em Fase 1 + `bidirectional_p1 = True` + trava de aceitação em validação (`rollback`).

---

## Parte IV — Engenharia Corretiva (`v4.3`), Seleção de *Checkpoint* e Critérios Falsificáveis

> **Nota metodológica (evidência empírica vs. projeção corretiva):** Todos os resultados das Partes I–III provêm de medições diretas nos `20` bancos SQLite auditados, arquivos JSON e registros da campanha Kaggle (`27,15` GPU-h). As especificações da atualização `v4.3` apresentadas abaixo são **projeções de engenharia causal**, sujeitas à confirmação empírica em execução dedicada antes de nova conclusão.

### 4.1 Seleção Objetiva do *Checkpoint* de Partida (`Gen 5` vs. `Gen 6` vs. `Gen 7`)

Embora o `Gen 7` tenha registrado a maior média pontual em `S1–S6 Ext` (`+0,4381`, `1.568,6 J`), ele carrega a degradação de conectividade em Fase 1 (`80,0%` na coleta, `T1 = 46,2%`, `G2 OOD = -1,000` e pior `ValWU Dice = 0,9036`). Comparando os candidatos gerados pela campanha:

| *Checkpoint* Candidato | `S1–S6` (`30×8` / `Ext`) | `OOD G1–G4` | $\log_{10}(C)$ MAE (`30×8` / `Ext`) | Value MAE (`30×8` / `Ext`) | `ValWU Dice` | Saúde Fase 1 (`p1_REM%` / `conn%`) | Indicação para Retomada `v4.3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v42_full_..._gen5.pt`** | `+0,3725` / `+0,3779` | **`+0,3687`** (`4/4`) | **`0,1516`** / `0,1748` | `0,0553` / `0,0641` | **`0,9069`** | `3,4%` / `92,5%` (OOD perfeito) | **Primário (Generalização + Física)** |
| **`v42_full_..._gen6.pt`** | `+0,4191` / **`+0,4288`** | `+0,3021` (`4/4`) | `0,1574` / **`0,1558`** | **`0,0517`** / **`0,0502`** | `0,9068` | **`1,5%`** / `92,5%` (antes queda `Gen 7`) | **Alternativo (Menor Viés `Value` em `S1–S6`)** |
| `v42_full_..._gen7.pt` | **`+0,4286`** / **`+0,4381`** | `-0,1010` (`3/4`) | `0,1995` / `0,1961` | `0,0717` / `0,0688` | `0,9036` | `6,6%` / `80,0%` (`G2` falhou) | Descartado como base principal |

**Escolha recomendada:** iniciar a próxima campanha **`v4.3`** a partir do **`v42_full_phys_uvit_selfplay_gen5.pt`** (ou rodar uma checagem paralela rápida `Gate 0D` comparando `Gen 5` vs. `Gen 6` com as correções da `v4.3` ligadas sem retreino), aproveitando a calibragem física de pico `OOD (+0,3687)` antes do desvio de política ocorrido entre `Gen 6` e `Gen 7`.

### 4.2 Especificação das Intervenções `v4.3`

Quatro modificações diretas no controlador e no protocolo de treino atacam exatamente os gargalos medidos na Parte III, sem exigir aumento do tamanho da rede (`4,91M` parâmetros permanecem suficientes frente a `Dice = 0,907` e `log10(C) MAE = 0,152`):

1. **Bloqueio rígido de remoção em `GROWTH` e crescimento bidirecional (`Anomalia B`):** forçar `valid_remove = 0` durante toda a Fase 1 (`GROWTH`), zerando por construção `p1_steps_with_REM` (impedindo oscilações `+ADD/-REM` como a observada em `G2`) e ativar crescimento bidirecional a partir de todas as regiões de carga (`bidirectional_p1 = True`, já implementado e testado em `v4.1`) para destravar `two_point_load` em `Tier 1`.
2. **Alinhamento simétrico de `STOP_ACTION` + orçamento obrigatório pós-expansão (`Anomalia A`):** eliminar o viés pessimista de parada exigindo simultaneamente um número mínimo de passos de escavação/troca após atingir o volume-alvo (`V >= 10,5%`), por exemplo suprimir `MCTS_STOP` por pelo menos `16` passos após `V` cruzar `0,105`, e/ou condicionar `STOP_ACTION` apenas quando os candidatos filhos `SWAP` tiverem falhado em melhorar $R_{\text{FEM}}$ por `6` passos consecutivos (usando um ganho de valor calibrado ou bloqueio guiado pela queda marginal de *compliance*).
3. **Injeção de canais físicos locais na entrada da Fase 2 (ou `SED` normalizado na raiz):** como o solucionador `fast_amg` já produz o campo exato de `SED` na avaliação da raiz em todo passo conectado da Fase 2, incluí-lo como canal adicional (ou via *refine adapter* leve) remove a desvantagem informacional frente ao `BESO 3D` em vigas longas (`S1`, `S2`, `S4`, `S5`) e contornos complexos (`G3`).
4. **Trava de aceitação de *checkpoint* na validação (`rollback` automático):** se `val_selfplay.value_loss` dobrar entre gerações ou se um `Smoke/Gate OOD` rápido degradar a conectividade em Fase 1 abaixo de `90%`, rejeitar a promoção dos pesos da época instável (evitando a propagação observada entre `Gen 6` $\to$ `Gen 7`).

### 4.3 Critérios Falsificáveis para Promoção (`v4.3` vs. `SIMP` e `BESO 3D`)

A próxima etapa (`v4.3`) só será promovida como superação sólida sobre o estado da arte clássico caso atenda conjuntamente a quatro metas mensuráveis nos mesmos bancos e scripts auditados:

1. **Eliminação integral do colapso em Fase 1:** `p1_steps_with_REM = 0,0%` em todas as gerações, conectividade global de coleta `≥ 95%` com `T1 ≥ 85%` (destravando `two_point_load`) e `4/4` cenários `OOD (G1–G4)` conectados.
2. **Ruptura do patamar maciço nas vigas longas (`S1`, `S2`, `S4`, `S5`):** fração oca média `hollow_ratio_xy` em `S1–S6 Ext` subindo de `7,7%` para **`≥ 18%`**, com $I_y$ médio atingindo **`≥ 0,22`**.
3. **Superação consistente do `SIMP contínuo` na média canônica:** `Score(S1–S6 Ext) ≥ +0,51` (acima de `+0,5092` do `SIMP contínuo`), com `C_mean ≤ 800 J` (`S1–S6`).
4. **Aproximação direta ao `BESO 3D Pareto` fora da distribuição:** `Score OOD (G1–G4) ≥ +0,42` sem queda no `Val Warmup Blueprint Dice ≥ 0,900`.

---

## Referências

Os referenciais bibliográficos completos de otimização topológica clássica (`SIMP` e `BESO 3D`), elementos finitos (`FEniCSx` / `FEniTop`), busca em árvore (`MCTS` / `AlphaZero`), arquiteturas `UViT` e aprendizagem por reforço offline calibrada encontram-se catalogados em [`docs/tcc/referencias.bib`](tcc/referencias.bib), compilados na edição LaTeX/PDF pareada deste estudo.
