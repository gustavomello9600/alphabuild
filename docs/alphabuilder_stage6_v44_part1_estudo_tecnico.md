# Estudo Técnico — AlphaBuilder v4.4 Parte 1 (Gen 1 e Gen 2): Desbloqueio de Cavidades Internas, Superação do SIMP Contínuo e Projeto da Retomada (Gen 3–5)

**Projeto:** AlphaBuilder (Otimização Topológica Estrutural 3D via Redes Neurais Informadas por Física + Busca em Árvore)  
**Branch / Código de Referência:** `feat/stage6-v44-gate-a` (`8dc2b96`)  
**Modelo Base:** `Phys-UViT 3D` (`4.913.838` parâmetros base) a partir de `v4.3 Gen 8` (`21,44` GPU-h acumuladas na Parte 1 em `2 × Tesla T4`)  
**Domínios Avaliados:** Suíte Canônica `S1–S6` (`64×32×8`) e Suíte Fora da Distribuição `OOD G1–G4` (`G4` em `48×24×12`)  
**Artefatos Auditados:** `data/analysis/v44_part1/v44_part1_audit_summary.json`, `v44_full_selfplay_evolution_history.json`, `eval_gen{1,2}_{canonical,extended,ood}.json`, `eval_gen2_{ext,ood}.db`  
**Data:** 2026-12-14  

---

## Nota Metodológica: Separação entre Evidências Medidas e Projeções Operacionais

> **Escopo factual deste documento:** Todos os números atribuídos a `Stage 5C` (`Gen 0`), `v4.3 Gen 8`, aos experimentos locais pré-GPU (`Gate A.1` e `Gate A.2`), ao `SIMP` (contínuo e binarizado), ao `BESO 3D Pareto` e às **Gerações 1 e 2 da `v4.4 Full`** provêm de medições empíricas diretas extraídas dos bancos de dados SQLite (formato relacional em disco que armazena cada passo das trajetórias estruturais), históricos JSON de evolução e saídas do solucionador de elementos finitos (`fast_amg` e `DOLFINx`). As metas e estimativas de cadência apresentadas na Parte V para as **Gerações 3 a 5 (`Parte 2`)** constituem projeções operacionais condicionadas à verificação empírica sob critérios falsificáveis.

---

## Parte I — Do Diagnóstico ao Desenho Experimental da `v4.4` (Validação Pré-GPU no Gate A.1 e Gate A.2)

### 1.1 Regras Estruturais Fixadas e a Pergunta Central da Campanha `v4.4`

Ao final da campanha `v4.3 Gen 8`, o sistema atingira um platô de score médio canônico estendido em `+0,4567` (`C = 964,1 J`, `V = 11,67%`), estacionado sobre a fronteira de vigas maciças (fração oca média `hollow_xy = 1,5%`, momento de inércia normalizado $I_y = 0,0863$), distante tanto do `SIMP contínuo` (`+0,5092`, `459,7 J`) quanto do `BESO 3D Pareto` (`+0,6235`, `299,0 J`, `hollow_xy = 60,8%`). A auditoria causal apontou que o bloqueio não vinha de imprecisão da rede neural `Phys-UViT 3D`, mas de restrições operacionais do algoritmo de busca em árvore Monte Carlo (`MCTS`, *Monte Carlo Tree Search*, mecanismo que simula sequências futuras de adição e remoção de voxels para escolher a jogada de maior retorno físico esperado).

Para investigar o destravamento topológico mantendo integralmente a física do problema sem atalhos de treinamento, fixaram-se regras imutáveis de operação em produção e em treino:

1. **Crescimento unidirecional (apoios $\to$ cargas):** na Fase 1 (`GROWTH`), a estrutura sempre cresce a partir das faces engastadas em direção às zonas de aplicação de carga (`bidirectional_p1 = False`), sem semente prévia de *blueprint* (previsão estática direta em uma passada da rede) nem análise FEM preliminar antes da ligação mecânica.
2. **Espectro completo de ações liberado (`ADD` + `REM`):** tanto na Fase 1 quanto na Fase 2 (`REFINEMENT`), ações de adição e remoção de material permanecem legalmente disponíveis (`forbid_remove_in_growth = False`).
3. **Desbloqueio do interior sólido na remoção (`surface_only_remove = False`):** a remoção deixa de ficar restrita à casca externa exposta, permitindo abrir cavidades diretamente na alma neutra pouco solicitada enquanto houver conectividade mecânica em uma única ilha (`n_islands = 1`).
4. **Reuso real da árvore de busca (`MCTS`) na Fase 2:** em vez de descartar toda a árvore após cada passo escolhido (`clear_tree`), a subárvore sob o estado selecionado é preservada para acumular profundidade efetiva de planejamento ao longo dos passos consecutivos.

### 1.2 Gate A.1: Comparação Controlada entre Troca Simultânea (`SWAP`) e Ações Puras (`ADD` / `REM`)

Antes de alocar horas de GPU no Kaggle, executou-se o experimento local pré-GPU `Gate A.1` (sem nenhum retreinamento da rede neural, mantendo os pesos congelados de `v4.3 Gen 8`) contrastando três variantes na Fase 2 (`P2 = 96` passos): macro-ações puras sem troca (`noswap`, apenas blocos puros de `ADD` ou puros de `REM`), macro-ações com troca simultânea no mesmo passo (`swap`) e troca simultânea guiada por densidade de energia de deformação (`swap_sed`). Para um engenheiro estrutural, a **densidade de energia de deformação** (`SED`, *Strain Energy Density*) mede quanta energia elástica interna cada voxel absorve sob o carregamento atual; voxels internos com `SED` quase nula contribuem com massa morta sem aumentar rigidez.

Os resultados medidos no `Gate A.1` encerraram a dúvida arquitetural sobre `SWAP`:

- **`noswap` atingiu o maior pico físico de toda a bancada (`best_score = +0,505` em `S1–S6` e `+0,3821` em `OOD G1–G4` com `C = 962,2 J`)**, elevando a fração oca média canônica de `1,5%` para `13,7%`, enquanto `swap` estacionou em `3,6%` (`best = +0,463`, `OOD = +0,3033`, `C = 3.070,0 J`) e `swap_sed` em `0,7%` (`best = +0,446`, `OOD = +0,3857`, `C = 1.117,6 J`).
- **Efeito de acoplamento rígido em lotes:** exigir retirada e colocação no mesmo passo misto acoplou duas decisões ruidosas na mesma aresta de busca, diluindo tanto o avanço de rigidez quanto a escavação do miolo.
- **Deriva pós-pico observada em `noswap`:** embora `noswap` tenha alcançado `+0,505` durante o episódio, seu score *final* caiu para `+0,3108` (`C = 2.701,8 J`), porque a guarda física de aceitação comparava cada candidato apenas ao passo imediatamente anterior (`cur_score`), permitindo que pequenas degradações sucessivas erodissem a melhor geometria já encontrada ao longo de `96` passos.

### 1.3 Gate A.2: Região de Confiança Ancorada no Pico e Aposentadoria do `SWAP`

Para eliminar a deriva acumulada pós-pico sem reintroduzir `SWAP`, implementou-se no `Gate A.2` a **Região de Confiança ancorada no melhor estado** (*anchored Trust Region*, critério que compara cada jogada candidata tanto ao passo atual quanto ao melhor estado físico já verificado por FEM no episódio), somada ao **retorno automático ao melhor pico** (*rollback* de excursão após 4 passos consecutivos abaixo do pico) e restauração garantida do melhor estado ao final do episódio. A Tabela 1 resume a progressão pré-treino medida localmente sobre os pesos congelados de `v4.3 Gen 8`.

| Variante (pesos congelados `v4.3 Gen 8`) | Canônica Final (`S1–S6`) | Pico (`best`) | Compliance `S1–S6` | Volume / Hollow XY / $I_y$ | OOD (`G1–G4`) Final / `C` | Achado Decisivo |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v4.3 Gen 8 EXT` (linha de base) | `+0,4567` | — | `964,1 J` | `11,67%` / `1,5%` / `0,0863` | `+0,3728` / `2.354,4 J` | Presa na fronteira de viga maciça |
| `Gate A.1 noswap` (sem âncora) | `+0,3108` | `+0,505` | `2.701,8 J` | `—` / `13,7%` / `—` | `+0,3821` / `962,2 J` | Maior pico e maior escavação, porém com deriva pós-pico |
| `Gate A.1 swap` (misto) | `+0,4362` | `+0,463` | `1.005,4 J` | `—` / `3,6%` / `—` | `+0,3033` / `3.070,0 J` | `SWAP` degrada `OOD` e trava cavidades internas |
| `Gate A.2 noswap` (ancorada + *rollback*) | **`+0,4961`** | **`+0,4961`** | `510,0 J` | `13,63%` / **`5,8%`** / **`0,1595`** | `+0,3647` / `2.464,3 J` | Zero deriva (`20/20`), `-47,1%` em $C$; vence BESO em `S6` (`108,0 J`) |
| `Gate A.2 noswap_sed` (ancorada + candid. SED) | `+0,4932` | `+0,4931` | **`478,1 J`** | `13,50%` / `4,3%` / `0,1326` | **`+0,3997`** / **`1.168,5 J`** | Melhor `C` canônica pré-treino e `G1` acima do BESO (`+0,5193`) |

Com zero retreinamento da rede neural, `Gate A.2 noswap` reduziu a compliance média canônica de `964,1 J` para `510,0 J` (`-47,1%`), manteve `100%` dos episódios (`20/20`) com `final_score == best_score` e venceu o `BESO 3D Pareto` em compliance em `S6` (`108,0 J` contra `124,3 J`). Diante da superioridade limpa de `noswap` e do ganho de simplicidade no espaço de busca, a ação mista `SWAP` foi definitivamente aposentada e lançou-se a campanha de retreinamento por autogeração (`Self-Play`) **`v4.4 Full`**.

---

## Parte II — Anatomia Empírica do *Self-Play* na `v4.4` Parte 1 (Gen 1 e Gen 2)

### 2.1 Sondas Contrafactuais `SED` Puras e Retreino com Paralelismo em Duas GPUs

Para ensinar a `Phys-UViT 3D` (em particular a cabeça que estima o valor futuro da estrutura, *Value Head*, a cabeça auxiliar que prevê $\log_{10} C$ e a cabeça de política que pontua quais voxels remover) a reconhecer geometrias com cavidades internas sem introduzir `SWAP` na árvore de busca, implementaram-se **sondas contrafactuais puras guiadas por `SED`** (*pure counterfactual probes*, experimentos paralelos executados apenas durante a coleta de dados de treinamento, onde pares de movimentos alternativos são resolvidos exatamente no solver FEM `fast_amg` para gravar supervisão física direta sem interferir na busca em produção). Em cada estado elegível da Fase 2 (com probabilidade `probe_prob = 0,65`), o coletor seleciona um modo 100% `ADD` (reforço externo nas regiões de maior `SED`, `sed_flange_add_pure`, predominante em `V < 11,0%`) ou 100% `REM` (desbaste interno nos voxels de menor `SED` mantendo conectividade, `sed_core_carve_pure`, predominante sob saturação KKT $C \le 51,7947\,\text{J}$ ou volumes altos).

Os dados coletados nas duas placas `Tesla T4` são fundidos em bancos relacionais `SQLite` e usados em retreinamento distribuído com paralelismo de dados (`DDP`, *Distributed Data Parallel*, técnica em que duas réplicas da rede processam metades diferentes do lote e sincronizam gradientes a cada passo) combinando `60%` de amostras recentes de *self-play* e `40%` da âncora supervisionada original (`warmup_v3_3_kaggle.db`, garantindo que a rede não esqueça a física e o *blueprint* iniciais). Um **portão de promoção na validação** (*validation promotion gate* / *rollback* de geração) impede a adoção de um novo *checkpoint* (arquivo salvo com os pesos da rede após o treinamento) caso haja perda de conectividade na suíte de generalização `OOD`, perda de conectividade canônica ou queda acentuada do *Dice* do *blueprint* (coeficiente de sobreposição geométrica entre a predição estática inicial e a estrutura ótima de referência, exigido $\ge 0,890$).

### 2.2 Cadeia Causal entre Gen 1 (Rollback) e Gen 2 (Primeira Promoção)

A execução `gustavomello9600/alphabuilder-v4-4-stage-6-full` consumiu `21,44` GPU-h em `~10,7` horas de parede até o encerramento da sessão no início da Gen 3, exportando integralmente as **Gerações 1 e 2**. A Figura 1 esquematiza a dinâmica real ocorrida entre as duas gerações iniciais.

```
[v4.3 Gen 8 ckpt] ──(Coleta Gen 1: T0 60% / T1 40%, 40 eps)──> [selfplay_gen1.db: conn 82,5%, T1 53,3%]
         │                                                                 │
         │ (Rollback Gen 1: OOD G2 desconectou -> ood_conn = 3 < 4)        ▼
         │<────────────────────────────────────────────────────── [Treino + Eval Gen 1: Ext +0,4865, OOD 3/4]
         │
         ├──> Curriculo Adaptativo redireciona peso para T1: (0,425 / 0,425 / 0,150 / 0,000)
         │
         └──(Coleta Gen 2: 40 eps, 92,5% conn, T2=100%)────────> [selfplay_gen2.db: REM 23,2%, probes 43,9%]
                                                                           │
                                                                           ▼
                 [Janela Replay gen1 + gen2 + warmup] ──> [Treino Gen 2 (ep 1 best)] ──> [Eval Ext +0,5277 | OOD 4/4 +0,3808]
                                                                                                   │
                                                                                                   ▼ (PROMOVIDO!)
                                                                                       [v44_..._gen2.pt ativo para Gen 3]
```

Uma leitura cuidadosa do histórico revela um ponto metodológico fundamental para interpretar o desempenho já medido na Gen 2 e o potencial restante a partir da Gen 3:

1. **Gen 1 sofreu *rollback* por conectividade `OOD`, mas salvou todo o banco de experiência:** na geração 1, com `tier_weights = [0,60; 0,40; 0,0; 0,0]`, a coleta obteve `100%` de conectividade no `Tier 0` (cantilevers básicos), mas apenas `53,3%` no `Tier 1` (cargas duplas e inclinadas 3D), e o modelo treinado (`phys_uvit_selfplay_gen1.pt`) desconectou a ponte `G2_bridge_mbb` (`PHASE1_TIMEOUT`) durante a avaliação `OOD` (`3/4 < 4`). O mecanismo automático de *rollback* rejeitou a promoção de `gen1.pt` e manteve `v4.3 Gen 8` como gerador ativo da rodada seguinte, ao mesmo tempo em que o currículo adaptativo reduziu a expansão apressada para o `Tier 2` (MBB e janelas proibidas) para `15%`, concentrando `42,5%` em `Tier 0` e `42,5%` em `Tier 1`.
2. **Tanto `selfplay_gen1.db` quanto `selfplay_gen2.db` foram gerados pelos pesos de `v4.3 Gen 8` sob a física da `v4.4`:** com o reforço adaptativo em `Tier 1`, a coleta da Gen 2 saltou de `82,5%` para `92,5%` de conectividade global (`T0 = 100%`, `T1 = 80,0%`, `T2 = 100%`), elevando a participação de `REM` na Fase 2 para `23,2%` (`24.592` voxels removidos) e a adoção de sondas SED para `43,9%` (`791/1.803`). Quando a `Phys-UViT 3D` foi retreinada na janela deslizante completa (`80` episódios de *self-play* + `warmup`), `phys_uvit_selfplay_gen2.pt` recuperou `4/4` de conectividade `OOD`, saltou para `+0,5277` em `S1–S6 Ext` e tornou-se o **primeiro *checkpoint* oficialmente promovido da geração `v4.4`**. Em outras palavras, o salto medido na Gen 2 veio de treinar sobre trajetórias ainda geradas pelo buscador com pesos antigos (`v4.3 Gen 8`); a **Geração 3** será a primeira a gerar trajetórias usando já os novos pesos `v4.4 Gen 2`.

A Tabela 2 consolida todas as métricas de coleta, treinamento e validação medidas nas Gerações 1 e 2.

| Bloco de Métricas | `v4.4 Gen 1` | `v4.4 Gen 2` | Variação `G1 -> G2` |
| :--- | :---: | :---: | :---: |
| Currículo (`T0 / T1 / T2 / T3`) | `0,60 / 0,40 / 0,00 / 0,00` | `0,425 / 0,425 / 0,150 / 0,000` | Entrada adaptativa de `T2` (`15%`) |
| Tempo de parede / GPU-h (`acumulado`) | `18.215 s` / `10,12 GPU-h` (`10,12`) | `20.384 s` / `11,33 GPU-h` (`21,44`) | `~10,7 h` totais de sessão |
| Conectividade na coleta (global / por Tier) | `82,5%` (`T0: 100%`, `T1: 53,3%`) | **`92,5%`** (`T0: 100%`, `T1: 80%`, `T2: 100%`) | `+10,0 p.p.` global (`+26,7 p.p.` em `T1`) |
| Coleta Fase 2 (`ADD / REM / frac. REM`) | `74.584` / `19.976` / `21,1%` | `81.472` / `24.592` / **`23,2%`** | `+2,1 p.p.` de remoção ativa |
| Sondas SED adotadas / executadas (`%`) | `716 / 1.680` (`42,6%`) | `791 / 1.803` (`43,9%`) | Alta taxa de descoberta contrafactual |
| Reuso de árvore / transposições DAG | `41,15 hits/ep` / `15.337` | `44,08 hits/ep` / `14.501` | Subárvore preservada ao longo de P2 |
| Treino DDP (`best epoch` / `combined_val_loss`) | Época `2` / `0,7490` | Época `1` / **`0,7144`** | `-0,0346` na perda combinada |
| `val_selfplay` (`Policy` / `Value MAE` / `logC MAE`) | `0,7661` / `0,1039` / `0,1225` | `0,6914` / `0,1043` / `0,1896` | Queda forte na perda de política (`-9,7%`) |
| `val_warmup` (`Blueprint Dice` / `Value MAE`) | `0,9055` / `0,0158` | **`0,9073`** / `0,0158` | Sem esquecimento catastrófico |
| Promoção no portão de validação | **Não (`Rollback: ood_conn=3<4`)** | **Sim (`Promovido`)** | `gen2.pt` assumiu como incumbente |

---

## Parte III — Resultados no Benchmark Canônico `S1–S6` e Superação do `SIMP` Contínuo

### 3.1 Salto sobre o Platô Histórico de Vigas Maciças

A Tabela 3 posiciona a `v4.4 Parte 1` contra toda a linha histórica do projeto até aqui no conjunto canônico `S1–S6` (avaliação estendida de `P2 = 96` passos com busca determinística pura, **sem** sondas contrafactuais SED em tempo de inferência).

| Versão / Referência (`S1–S6` Estendido) | Conectados | Score Médio | Compliance Média | Volume Médio | Hollow XY | Inércia $I_y$ | Vence BESO em $C$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stage 5C (Gen 0)` (pós-warmup) | `6/6` | `+0,0762` | `23.645,8 J` | `—` | `—` | `—` | `0/6` |
| `v4.3 Gen 8 EXT` (última pré-v4.4) | `6/6` | `+0,4567` | `964,1 J` | `11,67%` | `1,5%` | `0,0863` | `0/6` |
| `Gate A.2 noswap` (local, 0 retreinamento) | `6/6` | `+0,4961` | `510,0 J` | `13,63%` | `5,8%` | `0,1595` | `1/6` (`S6`) |
| `v4.4 Gen 1 EXT` (pré-promoção) | `6/6` | `+0,4865` | `464,3 J` | `14,27%` | `6,6%` | `0,1535` | `0/6` |
| `SIMP contínuo` (`S1–S6`) | `6/6` | `+0,5092` | `459,7 J` | `13,51%` | `—` | `—` | `—` |
| **`v4.4 Gen 2 EXT` (promovido)** | **`6/6`** | **`+0,5277`** | **`351,8 J`** | `14,42%` | **`11,3%`** | **`0,2143`** | **`3/6` (`S4, S5, S6`)** |
| *Referência: `BESO 3D iso-V`* | `6/6` | `+0,6074` | `241,8 J` | `13,45%` | `54,7%` | `0,3967` | — |
| *Alvo principal: `BESO 3D Pareto`* | `6/6` | `+0,6235` | `299,0 J` | `11,03%` | `60,8%` | `0,3844` | — |

Dois marcos objetivos foram ultrapassados já na segunda geração da `v4.4`:

1. **Superação do `SIMP contínuo` em estrutura binária discreta:** `v4.4 Gen 2 EXT` marcou **`+0,5277`** de score médio e **`351,8 J`** de compliance média, superando o `SIMP contínuo` (`+0,5092` e `459,7 J`) com estrutura `100%` binária $\{0, 1\}$ e conectada em `6/6` cenários (o `SIMP` binarizado em $0,5$ colapsa para `-0,8253` e `71.083,8 J`). Em comparação direta à linha de base `v4.3 Gen 8`, a compliance média despencou **`-63,5%`** (`964,1 J -> 351,8 J`) com fração oca multiplicada por `7,5×` (`1,5% -> 11,3%`) e inércia $I_y$ ampliada em `2,48×` (`0,0863 -> 0,2143`).
2. **Vitória direta em rigidez contra o `BESO 3D Pareto` em metade da suíte canônica:** `S4` (`401,9 J` vs. `471,5 J`), `S5` (`306,0 J` vs. `364,8 J`) e `S6` (`85,4 J` vs. `124,3 J`) atingiram *compliance* estritamente menor do que o otimizador clássico adjunto `BESO 3D`.

Na avaliação canônica curta (`30×8`, que limita a Fase 2 a apenas 30 passos), `v4.4 Gen 2` alcançou `+0,4475` (`1.229,9 J`, `V = 9,94%`) contra `+0,4320` (`1.235,7 J`) na Gen 1, confirmando que a expansão para estruturas rígidas com escavação interna depende essencialmente do horizonte estendido da Fase 2 (`P2 = 96`).

![Evolução histórica de Score e Compliance em S1–S6 e trajetórias de fração volumétrica ao longo da Fase 2 na v4.4 Gen 2.](figures/fig_v44_p1_03_evolution_and_trajectories.png)

O Painel B da Figura 2 explica a disparidade entre cenários. Em `S3` (`V = 11,8%`, `194 J`), `S5` (`14,9%`, `306 J`) e `S6` (`10,7%`, `85 J`), o ciclo serrilhado de adições e remoções continua ativo até o passo `96` (`MAX_PHASE2_STEPS`), ajustando a massa dentro ou próximo da banda ótima do `BESO 3D Pareto` (`10,5%–13,0%`). Em contraste, `S1` e `S4` crescem continuamente até ~`18%–19,5%` de volume e encerram prematuramente nos passos `67` e `69` via `MCTS_STOP`, mantendo uma crosta pesada antes de conseguir escavar o miolo neutro.

### 3.2 Auditoria Cenário a Cenário e Análise Ortográfica em 3 Vistas (`S1–S6`)

A Tabela 4 detalha cada cenário canônico comparando `v4.4 Gen 1`, `v4.4 Gen 2` e `BESO 3D Pareto`.

| Cenário (`S1–S6` Ext) | Score `G1` $\to$ `G2` | Score BESO | $C$ `G1` $\to$ `G2` [J] | $C$ BESO [J] | Vol `G2` / BESO | Hollow `G2` / BESO | $I_y$ `G2` / BESO | `ADD / REM` `G2` (`Término`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `S1_cantilever_long_center` | `+0,3632` $\to$ `+0,4014` | `+0,5676` | `679,8` $\to$ `408,8` | `289,6` | `17,38%` / `12,83%` | `4,9%` / `65,2%` | `0,160` / `0,462` | `2704 / 368` (`MCTS_STOP`, `P2=69`) |
| `S2_cantilever_tip_bottom` | `+0,3791` $\to$ `+0,4188` | `+0,5210` | `642,5` $\to$ `715,0` | `381,1` | `13,29%` / `13,02%` | `1,1%` / `60,8%` | `0,120` / `0,393` | `2468 / 456` (`REWARD_CONV`, `P2=88`) |
| `S3_cantilever_midspan_top` | `+0,6550` $\to$ `+0,6542` | `+0,7046` | `177,8` $\to$ `193,6` | `162,9` | `11,82%` / `10,85%` | **`24,2%`** / `53,9%` | `0,324` / `0,367` | `2976 / 1552` (`MAX_P2=96`) |
| `S4_rail_xy_center` | `+0,3611` $\to$ `+0,3796` | `+0,5259` | `734,8` $\to$ **`401,9` ✅** | `471,5` | `18,36%` / `11,54%` | `0,9%` / `62,2%` | `0,168` / `0,414` | `2912 / 224` (`MCTS_STOP`, `P2=67`) |
| `S5_rail_xy_3d_eccentric` | `+0,4285` $\to$ `+0,5071` | `+0,6056` | `395,3` $\to$ **`306,0` ✅** | `364,8` | `14,92%` / `9,91%` | **`12,6%`** / `63,1%` | `0,211` / `0,404` | `3068 / 1060` (`MAX_P2=96`) |
| `S6_short_deep_clamp` | `+0,7320` $\to$ **`+0,8054`** | `+0,8160` | `155,4` $\to$ **`85,4` ✅** | `124,3` | `10,74%` / `8,04%` | **`24,2%`** / `58,0%` | `0,303` / `0,267` | `2784 / 1464` (`MAX_P2=96`) |

Para inspecionar a morfologia tridimensional real sob o padrão ortográfico oficial adotado para os estudos técnicos e texto final do TCC — fachada lateral `XY` com plano de corte `A–A'` na seção média do vão ocupado, vista frontal `YZ` olhando no sentido `-X` (da carga para o apoio, com `Z` correndo de `7 -> 0` da esquerda para a direita) e seção transversal `Corte A–A'` em `x_mid` —, a Figura 3 coloca as 6 soluções da `v4.4 Gen 2` lado a lado com o `BESO 3D Pareto`.

![Comparação morfológica em 3 vistas ortográficas (XY + Frontal YZ [-X] + Corte A-A') de AlphaBuilder v4.4 Gen 2 Ext frente ao BESO 3D Pareto em S1–S6.](figures/fig_v44_p1_01_geometry_3view_s1_s6.png)

A inspeção direta das seções transversais `A–A'` confirma exatamente onde a mudança arquitetural já funcionou e onde ainda encontra resistência:

- **Formação genuína de treliças e banzos afastados (`S3`, `S5` e `S6`):** em `S3` (`x_mid=22`) e `S6` (`x_mid=18`), os blocos escuros de material seccionado no `Corte A–A'` concentram-se nas regiões superior e inferior deixando um núcleo central aberto (`hollow = 24,2%`), reproduzindo o mecanismo de seção em I que explica a queda de compliance em `S6` para `85,4 J` (`-31,3%` menor que o `BESO 3D`, com inércia $I_y = 0,303 > 0,267$ do BESO!) e deixando o score de `S6` a apenas `0,0106` do BESO (`+0,8054` vs. `+0,8160`). Em `S5` (carga excêntrica em `Z`), a estrutura desloca seus banzos lateralmente acompanhando a torção (`C = 306,0 J < 364,8 J` do BESO), ainda mantendo uma alma parcialmente espessa (`V = 14,92%`).
- **Bloqueio por excesso de massa central (`S1` e `S4`):** nas seções `A–A'` de `S1` (`x_mid=32`) e `S4` (`x_mid=30`), a rede alargou com sucesso a altura estrutural em `Y` (elevando $I_y$ para `0,160` e `0,168` e baixando `C` para `408,8 J` e `401,9 J` — já `14,8%` abaixo do BESO em `S4`), mas manteve paredes centrais maciças preenchendo o miolo (`REM` total de apenas `368` e `224` voxels antes do `MCTS_STOP`), custando `4,5` a `6,8` pontos percentuais extras de penalidade volumétrica.
- **Assimetria em `S2` (ponta inferior):** a `v4.4 Gen 2` concentra material na corda comprimida inferior acompanhando a carga em `y = 6`, sem abrir o tirante superior ancorado em `y = 31` que caracteriza a treliça triangular do `BESO 3D` (`C = 715,0 J` vs. `381,1 J`).

---

## Parte IV — Generalização Fora de Distribuição (`G1–G4`) e Decomposição do Gap até o `BESO 3D`

### 4.1 Recuperação Integral da Conectividade OOD (`4/4`) e Desempenho por Cenário

A suíte `OOD` (*Out-of-Distribution*) testa cenários estruturais inéditos jamais vistos no treino supervisionado original (`Stage 3/5`): apoio em dupla aba com força inclinada a `30°` (`G1`), ponte bi-apoiada tipo `MBB` com pino e rolete (`G2`), viga com janela interna proibida (`keep-out`, `G3`) e bloco espesso multi-resolução `48×24×12` (`G4`). A Tabela 5 compara `Gen 1`, `Gen 2` e `BESO 3D Pareto`.

| Cenário `OOD` | `Gen 1` Score / `C` (`conn`) | `Gen 2` Score / `C` / `V` (`conn`) | BESO Score / `C` / `V` | Hollow `G2` / BESO | `ADD / REM` `G2` (`Término`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `G1_dual_pad_angled` | `+0,5238` / `364,5 J` (`Sim`) | **`+0,5160`** / `402,8 J` / `12,89%` (`Sim`) | `+0,5176` / `203,0 J` / `16,99%` | `22,7%` / `54,4%` | `1672 / 0` (`MCTS_STOP`, `P2=37`) |
| `G2_bridge_mbb` | `-1,0000` / `---` (`Não`) | **`+0,4855`** / `846,2 J` / `8,79%` (`Sim`) | `+0,8192` / `50,2 J` / `13,23%` | `0,7%` / `54,3%` | `1368 / 400` (`REWARD_CONV`, `P2=54`) |
| `G3_keepout_window` | `-0,0329` / `17.043,1 J` (`Sim`) | `+0,1975` / `2.382,6 J` / `14,82%` (`Sim`) | `+0,4529` / `601,8 J` / `12,97%` | `0,0%` / `60,3%` | `2360 / 832` (`MCTS_STOP`, `P2=75`) |
| `G4_thick_3d_48x24x12` | `+0,4702` / `472,5 J` (`Sim`) | `+0,3244` / `1.607,8 J` / `11,33%` (`Sim`) | `+0,6616` / `231,0 J` / `10,45%` | `0,3%` / `48,6%` | `1665 / 45` (`MCTS_STOP`, `P2=40`) |
| **Média `OOD G1–G4`** | **`3/4` \| `-0,0097` \| `5.960,0 J`** | **`4/4` \| `+0,3808` \| `1.309,8 J` \| `11,96%`** | **`4/4` \| `+0,6128` \| `271,5 J` \| `13,41%`** | **`5,9%` / `54,4%`** | **`7065 / 1277` (`15,3%` REM)** |

A Figura 4 apresenta as 3 vistas ortográficas da suíte `OOD` frente ao `BESO 3D Pareto`.

![Comparação ortográfica em 3 vistas (XY + Frontal YZ [-X] + Corte A-A') de AlphaBuilder v4.4 Gen 2 OOD frente ao BESO 3D Pareto em G1–G4.](figures/fig_v44_p1_02_geometry_3view_ood_g1_g4.png)

A inspeção conjunta da Tabela 5 e da Figura 4 evidencia três comportamentos claros fora da distribuição:

1. **Paridade imediata em `G1` (carregamento inclinado) e reestruturação do arco `MBB` em `G2`:** em `G1`, a `v4.4 Gen 2` marca `+0,5160` contra `+0,5176` do `BESO 3D` (diferença de `0,0016`!), abrindo dois braços bem afastados (`hollow = 22,7%`, `V = 12,89%`, `4,10 p.p.` mais leve que o BESO). Em `G2` (ponte `MBB`, que exige ligar dois apoios opostos ao centro superior sem nunca ter visto essa condição de contorno antes do `Tier 2`), o retorno do *checkpoint* e a entrada dos `15%` de currículo `T2` elevaram o score de `-1,0000` (colapso na Gen 1) para `+0,4855` com formação clara das duas diagonais triangulares e mesa inferior em tensão (`P1 = 23`), porém parando magra demais (`V = 8,79%`, `C = 846,2 J`) enquanto o BESO usa `13,23%` atingindo o regime de saturação (`50,2 J`).
2. **Desvio estrito da janela proibida em `G3`:** com zero violações da região hachurada em vermelho (`keepout`), `G3` conectou por baixo e avançou `+0,2304` em relação à Gen 1 (`-0,0329 -> +0,1975`, derrubando a compliance de `17.043 J` para `2.382,6 J`), mas ainda sem formar o contorno superior bilateral do `BESO 3D` (`601,8 J`).
3. **Efeito de ausência do `Tier 3` em `G4` (`48×24×12`):** o domínio espesso não possui amostragem alguma nas Gerações 1 e 2 (`tier_weights[3] = 0,0` por desenho do currículo progressivo), explicando por que `G4` interrompeu cedo no passo `P2=40` (`MCTS_STOP`) com `REM = 45` e massa concentrada junto ao engaste (`1.607,8 J`), regredindo frente ao acerto pontual observado sob os pesos antigos em `G1`. Na **Gen 3**, `Tier 3` passa pela primeira vez a receber **`25%`** dos episódios de coleta.

### 4.2 Decomposição Quantitativa do Gap Restante (`+0,0957` em `S1–S6`)

A distância entre a média canônica atual (`+0,5277`) e o `BESO 3D Pareto` (`+0,6235`) é de **`+0,0957`** pontos compostos em `S1–S6` (`+0,2320` em `OOD`). Aplicando a equação exata da recompensa v3.3 ($R_{\text{FEM}} = \operatorname{clip}(S_C + S_V, -1, +1)$ com sensibilidade de volume de `-0,025` pontos por cada `+1,0 p.p.` acima de `10%` e sensibilidade logarítmica de compliance de $-0,35\,\Delta\log_{10} C$), decompõe-se o *gap* canônico em dois componentes acionáveis:

- **Sobrepeso puro em cenários que já igualam ou vencem o BESO em rigidez (`S4`, `S5`, `S6`, além de `S1`):**
  - Em **`S4`**, a `v4.4 Gen 2` já entrega *compliance* melhor que o BESO (`401,9 J` vs. `471,5 J`), mas paga `-0,1706` de penalidade de massa pelo excesso entre `18,36%` e `11,54%` (`+6,82 p.p.`); mantendo `C = 401,9 J` e enxugando apenas a alma não solicitada até `V = 11,54%`, o score de `S4` subiria sozinho de **`+0,3796` para `+0,5502`** (ultrapassando o BESO `+0,5259`).
  - Em **`S5`** (`306,0 J < 364,8 J` do BESO) e **`S6`** (`85,4 J < 124,3 J`), enxugar até o volume do BESO a `C` constante adicionaria `+0,1251` (`+0,5071 -> +0,6322`) e `+0,0674` (`+0,8054 -> +0,8728`).
  - Em **`S1`**, mesmo mantendo `C = 408,8 J` sem melhora adicional de rigidez, baixar `V` de `17,38%` para `12,83%` somaria `+0,1138` (`+0,4014 -> +0,5152`).
  - **Consequência numérica direta:** o simples enxugamento de massa em sobrepeso apenas em **`S1` + `S4`** (a compliance constante!) já eleva a média canônica em **`+0,0474`**, saltando para **`+0,5751`** — praticamente metade do caminho restante até o `BESO 3D Pareto`.
- **Calibração da `Value Head` e `logC Head` sobre geometrias ocas reais (a estrear na Gen 3):** durante as Gerações 1 e 2, as cabeças de avaliação aprenderam a partir de episódios gerados por `v4.3 Gen 8` (`REM` ainda parcial e apenas `80` episódios totais de `v4.4`). Na avaliação `S1–S6 Ext` da Gen 2, `log_c_ood_mae` ainda foi `0,1462` com viés positivo `+0,0502` e `value_ood_mae` foi `0,0525` (`bias = -0,0219`), indicando que a rede ainda subestima levemente o valor de estados em transformação após `P2 = 60` (`S1` e `S4` disparando `MCTS_STOP`), exatamente o que será recalibrado quando `gen2.pt` gerar os episódios da Gen 3 e os pesos das sondas de desbaste em sobrepeso entrarem no *Replay Buffer* (banco deslizante das últimas gerações usado no treino).

---

## Parte V — Projeto Operacional da Parte 2 (`Gen 3 → Gen 5`) e Critérios Falsificáveis

### 5.1 Integridade de Retomada entre Sessões no Kaggle

Como a cota gratuita semanal de `gustavomello9600` foi integralmente restabelecida (`21,00 h` disponíveis) e a sessão anterior foi cancelada (`CANCEL_ACKNOWLEDGED`), o Kaggle não permite montar os arquivos diretamente como saída de *kernel* (`kernel_sources`) de forma confiável. Para garantir continuidade determinística sem perda do histórico de evolução nem do incumbente de *rollback*, estruturou-se a retomada em quatro peças integradas no código (`feat/stage6-v44-gate-a @ 8dc2b96`):

1. **Dataset privado de retomada (`gustavomello9600/alphabuilder-v4-4-part1-resume`):** contém `v44_full_phys_uvit_selfplay_gen2.pt` (`19,73 MB`), `v44_full_selfplay_evolution_history.json`, `selfplay_gen1.db` (`40` jogos, `866,56 MB`) e `selfplay_gen2.db` (`40` jogos, `908,13 MB`), todos validados por leitura de integridade `SQLite` antes do envio.
2. **Semeamento explícito do incumbente e do histórico (`extract_resume_incumbent` em `p2_control.py` + `--prior-history` em `run_selfplay_pipeline.py`):** ao iniciar a Gen 3, o orquestrador carrega o histórico de Gen 1–2, reconstrói automaticamente as taxas de conectividade por *Tier* (`{0: 1,0, 1: 0,8, 2: 1,0}`), acumula o contador de GPU-h (`21,44 h`) e extrai do último *checkpoint* promovido (Gen 2) as guardas exatas de *rollback*: **`incumbent_ood_conn = 4`** e **`incumbent_combo_score = +0,4543`** (média igualmente ponderada entre `Ext +0,5277` e `OOD +0,3808`). Qualquer geração futura (Gen 3, 4 ou 5) só é promovida se preservar `4/4` em `OOD`, `6/6` em `S1–S6`, `blueprint_dice >= 0,890` e não regredir mais de `0,08` abaixo do melhor combo incumbente.
3. **Viés exclusivo de sonda contrafactual em sobrepeso extremo (somente treino):** em `select_v44_pure_probe_mode`, manteve-se a arquitetura e a busca de produção **100% intocadas** (sem qualquer trava de volume no MCTS), adicionando apenas uma banda de amostragem contrafactual para `V > 16,5%` em que as sondas de treinamento escolhem `sed_core_carve_pure` com probabilidade `88%` (contra `12%` `sed_flange_add_pure`). Isso fornece à `Policy Head`, `Value Head` e `logC Head` exemplos diretos de escavação interna justamente nos regimes de sobrepeso observados em `S1` (`17,4%`) e `S4` (`18,4%`).
4. **Calibragem de cadência para fechar 3 gerações em uma única sessão (`~9,5–10,0 h`):** com `--episodes-per-gen 32`, `--probe-prob 0,45` e `--max-phase2-steps 72` na coleta (mantendo a avaliação estendida e `OOD` rigorosamente em **`--eval-p2-steps 96`** para comparabilidade exata), estima-se cada geração em `~3,1–3,3 h` de parede, acomodando **Gen 3, Gen 4 e Gen 5** dentro de uma única sessão de `2 × T4` (abaixo da guarda `--max-wall-hours 10,6` e dentro das `21 h` gratuitas da semana).

### 5.2 Critérios Falsificáveis de Sucesso para a Parte 2 (`Gen 3 → Gen 5`)

| Métrica / Eixo de Avaliação | Medido na `v4.4 Gen 2` (Base) | Critério de Promoção / Meta `Gen 3–5`* | Ação se Falhar |
| :--- | :---: | :---: | :--- |
| Conectividade (`S1–S6` / `OOD G1–G4`) | `6/6` / `4/4` | **`6/6`** e **`4/4`** em todas as gerações promovidas | *Rollback* automático para `gen2.pt` (ou último promovido) |
| Coleta `Tier 0–3` (entrada de `T3` em `G3`) | `92,5%` (`T2=100%`, `T3` inativo) | `conn_rate >= 88%` com `T2 >= 80%` e `T3 >= 75%` | Ajuste adaptativo automático recua `T3` e reforça `T2` |
| Score Canônico Estendido `S1–S6` (`P2=96`) | `+0,5277` (`C = 351,8 J`) | **`>= +0,580`** intermediário e meta **`> +0,6235`** (vencer BESO em score) | Diagnosticar `log_c_ood_mae` e `MCTS_STOP` em `S1`/`S2`/`S4` antes da Gen 6 |
| Volume e Oco Médios (`S1–S6 Ext`) | `14,42%` / `11,3%` | Redução de `V_mean` para **`11,0%–13,0%`** e `hollow_xy >= 22%`, `Iy >= 0,28` | Investigar calibração de `value_head` após passo 60 em cantilevers longos |
| Generalização `OOD G1–G4` (`P2=96`) | `+0,3808` (`C = 1.309,8 J`) | **`>= +0,480`** com avanços claros em `G2`, `G3` e `G4` (`T3` ativo) | Inspecionar trajetórias de `G3`/`G4` e comparar ao `BESO 3D` em 3 vistas |
| Fidelidade `Warmup` (`ValWU Dice`) | `0,9073` | Mantida **`>= 0,890`** | Bloqueio automático no portão de promoção |

---

## Referências Principais

1. Bendsøe, M. P.; Sigmund, O. *Topology Optimization: Theory, Methods, and Applications*. Springer, 2003.
2. Huang, X.; Xie, Y. M. *Convergent and mesh-independent solutions for the bi-directional evolutionary structural optimization method*. Finite Elements in Analysis and Design, 43(14):1039–1049, 2007; *Evolutionary Topology Optimization of Continuum Structures*, Wiley, 2010.
3. Baratta, I. A. et al. *DOLFINx: the next generation FEniCS problem solving environment*, 2023.
4. Hatamizadeh, A. et al. *Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images*, 2022.
5. Silver, D. et al. *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm* (AlphaZero), 2017/2018.
6. Jacob, A. P. et al. *Modeling Strong and Human-Like Gameplay with KL-Regularized Search*, 2022; Nakamoto, M. et al. *Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online Fine-Tuning*, 2023.
7. Projeto AlphaBuilder (`alphabuild` v4.4): `alphabuilder/src/logic/selfplay/{p2_control,runner,reward,scenarios_stage6}.py`, `scripts/{audit_v44_part1,run_selfplay_pipeline,build_v44_part2_kaggle_notebook}.py`, `data/analysis/v44_part1/v44_part1_audit_summary.json`.
