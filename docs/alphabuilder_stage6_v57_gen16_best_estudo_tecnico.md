# Relatório Técnico Pré-Cego — AlphaBuild Stage 6 `v5.7b` (Geração 16 `best`): Superação Estatística na Suíte de Desenvolvimento e Atlas Morfológico 3D frente ao BESO 3D Pareto

**Escopo:** Estudo técnico aprofundado em padrão de capítulo de TCC (avaliação pré-cega `S1–S6` e `G1–G4`)  
**Repositório:** `alphabuild` (branch `feat/stage6-v44-gate-a`, pacote cirúrgico `v5.7b` commit `78bec52`)  
**Artefatos auditados:** `compare_beso_gen16_best.json` (`2027-01-01T15:36:17Z`), `eval_v57_gen16_best_canonical.db`, `eval_v57_gen16_best_ood.db`, `beso3d_benchmark_results.json`, `beso3d_geometries.npz`  
**Data:** 01 de janeiro de 2027

---

> **Aviso metodológico de estágio pré-cego.** O checkpoint `v57_gen16_best` (Época 1 do ciclo `v5.7b`) cumpriu todos os critérios pré-registrados de robustez sobre o conjunto de desenvolvimento e generalização (`S1–S6` + `G1–G4`). Contudo, duas etapas obrigatórias ainda permanecem pendentes no momento deste relatório: (i) o fechamento oficial dos candidatos restantes da Geração 16 (`swa` e `last`) para consolidação do manifesto de promoção e (ii) a execução única da **Suíte Cega Congelada `T1–T6`**, que permanece fechada. Os resultados aqui relatados constituem, portanto, **evidência pré-cega de superação na suíte `S1–S6 / G1–G4`**, não podendo ainda ser apresentados como veredito definitivo do trabalho.

---

## Sumário Executivo

O ciclo `v5.7b` (Geração 16) encerrou o empate técnico observado na Geração 14 (`Combo = 0,6220` contra `0,6181` do BESO 3D Pareto, com intervalo de confiança de 95% cruzando zero) e elevou o desempenho do algoritmo construtivo **AlphaBuild** a um patamar de separação estatística no conjunto completo de 10 cenários (`S1–S6` canônicos e `G1–G4` fora de distribuição, ou *OOD*):

- **Média combinada 50/50 (`Combo`):** **`0,6510`** contra `0,6181` do BESO 3D Pareto (**`Δ = +0,0328`**, margem `8,4×` maior que a da Geração 14).
- **Conectividade e sanidade topológica:** **`10/10` estruturas conectadas** (`6/6` em `S1–S6` e `4/4` em `G1–G4`), todas formando **componente sólido único em conectividade-6 (`cc6 = 1`)** e apresentando **zero células de padrão xadrez 3D (`cb3d = 0`)**.
- **Inferência estatística (bootstrap pareado com 10.000 reamostragens e banda de empate `±0,005`):**
  - **Canônica `S1–S6` (`n = 6`):** média `0,6519` vs. `0,6235` (`Δ = +0,0285`, **IC 95% `[+0,0090, +0,0488]`**, `P(Δ > 0) = 99,81%`, **`5W / 0T / 1L`**).
  - **Generalização OOD `G1–G4` (`n = 4`):** média `0,6500` vs. `0,6128` (`Δ = +0,0372`, IC 95% `[-0,0077, +0,0821]`, `P(Δ > 0) = 91,99%`, **`3W / 0T / 1L`**).
  - **Conjunto completo `ALL 10` (`n = 10`):** média `0,6512` vs. `0,6192` (`Δ = +0,0320`, **IC 95% `[+0,0095, +0,0545]`**, `P(Δ > 0) = 99,77%`, **`8W / 0T / 2L`**).
- **Critérios de prontidão pré-cega (`gates`):** todos os quatro critérios foram aprovados (`all_connected_10_10 = True`, `g2_connected_ge_040 = True` com `G2 = 0,7861`, `combo_beats_beso = True`, **`robust_ready_for_blind_t1_t6 = True`**).
- **Resolução dos três gargalos históricos da Geração 14:** `S2` saltou de `0,4788` para **`0,5903`** (`+0,0693` sobre o BESO); `G4` (`48×24×12`) obteve a primeira vitória da linhagem (**`0,6792`** contra `0,6616`, `+0,0176`, com rigidez superior: `C = 191,29 J` vs. `230,97 J`); e `G2` (ponte MBB) reconectou em inferência pura com **`0,7861`** (`P1 = 27` passos), permanecendo porém atrás do BESO (`0,8192`, `Δ = -0,0331`) devido à maior rigidez e vacuidade do arco-tirante do método evolucionário (`C = 50,20 J` vs. `76,21 J`).

---

## Parte I — Contexto Experimental, Invariantes e Pacote Cirúrgico `v5.7b`

### 1.1 Formulação física, função objetivo e separação de nomenclatura

Neste projeto distingue-se o algoritmo construtivo de otimização topológica discreta (**AlphaBuild**) do aplicativo desktop de inspeção e simulação interativa (**AlphaBuilder Studio**). O problema tratado pelo AlphaBuild consiste em sintetizar estruturas elásticas lineares tridimensionais sobre uma malha cartesiana regular de voxels binários $\rho \in \{0, 1\}^{n_x \times n_y \times n_z}$, sob condições de contorno de apoio e carregamentos nodais prescritos, operando em duas fases sequenciais:

1. **Fase 1 (`GROWTH`):** crescimento construtivo a partir das regiões de apoio até estabelecer um caminho contínuo de carga entre todos os apoios ativos e as faces carregadas, sem avaliações pelo Método dos Elementos Finitos (MEF).
2. **Fase 2 (`REFINEMENT`):** refinamento bidirecional (adição de material nas fibras externas mais solicitadas e remoção seletiva de regiões interiores de baixa energia de deformação), avaliando cada estado real por MEF linear-elástico (`fast_amg`, solucionador algébrico multigrid) segundo a recompensa composta da versão `v3.3`:

$$
R_{\text{v3.3}}(C, V, u_{\max}) =
\begin{cases}
-1{,}0, & \text{se desconectado ou } u_{\max} > 400{,}0, \\
\mathrm{clip}_{[-1, 1]}\!\left(0{,}90 \cdot \dfrac{1}{1 + \left(C / 25{,}0\right)^{0{,}65}} + 0{,}55 \cdot \left(1 - 1{,}50\,V\right) - P_{\text{ilhas}}\right), & \text{caso contrário,}
\end{cases}
$$

em que $C = \mathbf{f}^\top \mathbf{u}$ é a energia potencial de deformação externa (*compliance*, medida em joules adimensionais da escala do problema; **quanto menor o valor de $C$, mais rígida é a estrutura**), $V \in [0, 1]$ é a fração volumétrica sólida, $u_{\max}$ é o deslocamento nodal máximo e $P_{\text{ilhas}}$ penaliza fragmentos desconexos. A política construtiva e a função de valor são estimadas por uma rede neural tridimensional híbrida convolucional-transformadora (`Phys-UViT 3D`, com codificação posicional rotativa 3D e atenção cruzada de cargas), acoplada a uma Busca em Árvore de Monte Carlo (`MCTS`, técnica de planejamento que combina as probabilidades iniciais da rede com simulações em árvore para selecionar movimentos consistentes).

### 1.2 Invariantes metodológicas invioláveis

Toda a linhagem avaliada entre a Geração 0 e a Geração 16 respeita duas restrições estritas que sustentam a validade científica da comparação frente ao **BESO 3D** (*Bi-directional Evolutionary Structural Optimization*, método clássico discreto baseado em gradientes de energia de deformação e filtragem espacial):

- **Treinamento 100% livre de BESO (*BESO-free*):** nenhuma geometria, trajetória ou rótulo produzido pelo BESO 3D entrou na coleta de autojogo (*self-play*) nem no retreinamento supervisionado da rede. O algoritmo BESO 3D é executado exclusivamente como referência externa de avaliação.
- **Inferência de avaliação `v4.5` inalterada:** todas as comparações reportadas na Tabela 1 e nas Partes II–IV utilizam o motor de avaliação determinístico `v4.5` puro (`160` simulações MCTS por passo, orçamento `max_phase1 = 80`, `max_phase2 = 96`, lotes escalonados na Fase 2, solucionador `fast_amg` e **sem** máscaras artificiais de treino como `--forbid-p1-remove`).

### 1.3 Diagnóstico causal da Geração 14 à Geração 15 e o pacote cirúrgico `v5.7b`

A Geração 14 (`v5.6`, executada em Google Colab Tesla T4) atingiu `10/10` cenários conectados e superou numericamente a média combinada do BESO 3D Pareto (`0,6220` contra `0,6181`), mas permaneceu em empate técnico (`Δ = +0,0039`, IC 95% cruzando zero) por causa de três déficits localizados: a viga em balanço assimétrica inferior `S2` (`0,4788`, `-0,0422`), a ponte bi-apoiada `G2` (`0,7812`, `-0,0380`) e o domínio espesso multirresolução `G4` em `48×24×12` (`0,5660`, `-0,0956`).

Na Geração 15 (`v5.7`), a introdução de ponderação por vantagem normalizada por família (*Advantage-Weighted Regression*, `AWR`), filtro estrito do alvo `STOP`, torneio contrafactual de dois passos para elevação de inércia transversal e ampliação de cenários espessos (`nz = 12`) produziu dois sinais complementares decisivos: o candidato `v57_gen15_best` (Época 5) quebrou o recorde canônico com `0,6392` (`6/6` cenários acima do BESO, incluindo a reversão inédita de `S2` para `0,5242`), enquanto a média de pesos das últimas épocas (*Stochastic Weight Averaging*, `SWA`, épocas 4 e 5) elevou `G4` para `0,6068` e bateu recordes em `G1` (`0,5962`) e `G3` (`0,5422`). Contudo, ambos desconectaram em `G2_bridge_mbb` (`-1,0`, estagnação na Fase 1) e `v57_gen15_best` sofreu colapso de desempenho em `G4` (`0,2322`).

A auditoria direta dos bancos de repetição (*replay buffer*, acervo SQLite de partidas anteriores usado para estabilizar o retreinamento) isolou três causas raízes, corrigidas cirurgicamente no pacote **`v5.7b`** (commit `78bec523`):

1. **Descarte da janela contaminada da Geração 13:** o banco `selfplay_v56_gen13.db` continha 6 partidas falhas de `BRIDGE_MBB` com recompensa terminal `-1,0`. Mesmo excluídas da perda de política, essas partidas permaneciam na cabeça de valor, induzindo previsões negativas prematuras em pontes. A janela limpa da Geração 16 (`gen14 + gen15 + gen16`, pesos de recência `0,7 / 1,1 / 1,6`) reúne `21/21` pontes `BRIDGE_MBB` integralmente conectadas.
2. **Cota `v57b` (`3/12` `BRIDGE_MBB`) e suavização do guia analítico da ponte (`3,5 → 1,0`):** ampliou-se a participação de pontes para `9/36` episódios (`25%` da coleta da Gen 16, mantendo `6/36` episódios espessos `nz = 12` e `6/36` balanços assimétricos longos), suavizando a repulsão de núcleo no guia analítico de Euler-Bernoulli para manter o arco vazado sem alongar artificialmente a Fase 1.
3. **Reforço exclusivo da Fase 1 em apoios múltiplos (`--multisup-p1-weight 2,0`):** dobrou-se o peso de gradiente da política espacial e de operação estritamente nos passos de crescimento (`GROWTH`) de `BRIDGE_MBB` e `DUAL_PAD_CLAMP`, blindando a conectividade multi-suporte contra diluição.
4. **Moderação do reamostrador multirresolução (`--res-balance-alpha 0,25`, `--res-max-repeat 4`):** reduziu-se a repetição excessiva de domínios `nz = 12` (antes `0,40` e `6×`), eliminando o sobreajuste que havia colapsado `G4` na Época 5 da Geração 15.
5. **Inicialização em `v57_gen15_swa` com taxa de aprendizado conservadora (`7×10⁻⁶`):** partiu-se da bacia suave que já preservava `G1`, `G3`, `G4` e `5/6` cenários canônicos, exigindo pequeno deslocamento de pesos para restaurar a transferência em `G2`.

### 1.4 Evolução histórica da linhagem e convergência da Geração 16 `v5.7b`

| Marco da Linhagem | Versão | `S1–S6` (Can.) | `G1–G4` (OOD) | Combo (50/50) | `V` Can. (%) | Vacuidade Can. (%) | Conectados |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Gen 0 (Warmup) | Stage 5 | `0,0762` | — | — | `7,67` | `3,41` | `6/6` (can.) |
| Gen 5 | `v4.4` | `0,5001` | `0,4293` | `0,4647` | `14,96` | `6,52` | `10/10` |
| Gen 7 | `v4.5` | `0,4904` | `0,4396` | `0,4650` | `15,81` | `3,16` | `10/10` |
| Gen 8 | `v5.0` | `0,5093` | `0,4442` | `0,4768` | `16,27` | `2,60` | `10/10` |
| Gen 9 | `v5.4` | `0,5288` | `0,4672` | `0,4980` | `13,23` | `18,88` | `10/10` |
| Gen 11 | `v5.5` | `0,5480` | `0,3983` | `0,4731` | `13,09` | `24,41` | `10/10` |
| Gen 12 (`best`) | `v5.5` | `0,5469` | `0,5336` | `0,5403` | `12,04` | `26,03` | `10/10` |
| Gen 14 (`last`, Colab) | `v5.6` | `0,6320` | `0,6121` | `0,6220` | `10,28` | `46,42` | `10/10` |
| Gen 15 (`swa`) | `v5.7` | `0,6227` | `0,1863` | `0,4045` | `9,56` | `43,60` | `9/10` (`G2` falhou) |
| Gen 15 (`best == last`) | `v5.7` | `0,6392` | `0,0871` | `0,3632` | — | — | `9/10` (`G2` falhou) |
| **Gen 16 (`best`, Ép. 1)** | **`v5.7b`** | **`0,6519`** | **`0,6500`** | **`0,6510`** | **`8,85`** | **`52,25`** | **`10/10`** |
| *BESO 3D Pareto (ref.)* | *Huang & Xie* | *`0,6235`* | *`0,6128`* | *`0,6181`* | *`11,03`* | *`60,78`* | *`10/10`* |

*Tabela 1 — Evolução histórica da linhagem 100% BESO-free em inferência pura `v4.5` (160 simulações) frente ao BESO 3D Pareto.*

A coleta da Geração 16 (`36/36` episódios conectados, `9/9` pontes `BRIDGE_MBB` conectadas com média de coleta `+0,786`, `3.204` passos e `5.074` sondas MEF) alimentou 5 épocas de retreinamento em Tesla T4. A remoção da Geração 13 derrubou o erro absoluto médio da cabeça de valor na validação (`val_sp_mae`) de `0,0594` (Gen 15) para a faixa `0,0268–0,0297` (redução superior a 50%), com perda combinada mínima logo na Época 1 (`0,7547`), selecionada como `best_model.pt`. Na suíte interna de triagem `P1–P4` (`64` simulações, disjunta de `S1–S6`, `G1–G4` e `T1–T6`), `best_model.pt` conectou `4/4` cenários (`+0,5879`, incluindo `P2_proxy_bridge_mbb = +0,8116` e `P4_proxy_thick_3d = +0,5868`), superando amplamente `swa` (`3/4`, `+0,1927`) e `last` (`3/4`, `+0,1816`).

| Época (Gen 16 `v5.7b`) | Perda Treino | Perda Val. Combinada | `val_sp_mae` | Tempo (s) | Papel / Proxy `P1–P4` (64 sims) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **1 (`best_model.pt`)** | `1,4662` | **`0,7547`** | `0,0272` | `566,2` | **`best` — `4/4` conn., proxy `+0,5879` (`P2 +0,8116`)** |
| 2 | `1,4274` | `0,7669` | `0,0297` | `557,6` | Checkpoint intermediário salvo |
| 3 | `1,3807` | `0,7548` | **`0,0268`** | `560,7` | Checkpoint intermediário salvo |
| 4 | `1,3659` | `0,7577` | `0,0270` | `568,3` | Compõe `swa_model.pt` (Ép. 4+5) |
| 5 (`last_model.pt`) | `1,3477` | `0,7588` | `0,0270` | `566,6` | `last` (`3/4`, `+0,1816`); `swa` (`3/4`, `+0,1927`) |

*Tabela 2 — Convergência das 5 épocas do retreinamento `v5.7b` (Gen 16) em janela limpa (`gen14 + gen15 + gen16`) e triagem no proxy interno `P1–P4`.*

![Evolução da linhagem Gen 0 a Gen 16 best e convergência de treino](figures/gen16_best/fig01_lineage_evolution.png)

---

## Parte II — Protocolo de Avaliação, Critérios de Robustez e Inferência Estatística

### 2.1 Suítes de benchmark e protocolo estatístico

A avaliação pré-cega compreende dez problemas tridimensionais determinísticos organizados em dois blocos:

- **Suíte Canônica (`S1–S6`, `64×32×8`):** seis vigas em balanço cobrindo engaste total (`FULL_CLAMP`) centrado (`S1`), carga assimétrica inferior (`S2`), vão intermediário superior (`S3`), balanço curto profundo (`S6`) e apoio em trilho (`RAIL_XY`) centrado (`S4`) e excêntrico em profundidade `Z` (`S5`).
- **Suíte de Generalização Geométrica e Multirresolução (`G1–G4`, OOD):** dupla aba de engaste com carga inclinada a `30°` (`G1`, `DUAL_PAD_CLAMP`), ponte bi-apoiada MBB com pino à esquerda e rolete `Uy` à direita (`G2`, `BRIDGE_MBB`), viga em balanço com janela proibida interna (`G3`, `KEEPOUT_WINDOW` com `domain_mask_blob`) e bloco tridimensional espesso em resolução distinta `48×24×12` com carga excêntrica em `Z` (`G4`, três tokens de profundidade no gargalo do transformador).

O baseline físico de referência é o ponto **BESO 3D Pareto** de cada cenário, obtido pela trajetória evolucionária discreta completa de Huang & Xie (2010) com filtro cônico espacial $r_{\min} = 2{,}0$, razão evolutiva $ER \in [0{,}02, 0{,}03]$, até `125` iterações de MEF, escolhendo o iterando conectado de maior recompensa $R_{\text{v3.3}}$ ao longo de toda a curva $V \in [6\%, 100\%]$. A comparação estatística emprega **bootstrap pareado não-paramétrico** sobre as diferenças cenário a cenário $\Delta_i = R_{\text{AB}, i} - R_{\text{BESO}, i}$ (`10.000` reamostragens com reposição, sementes determinísticas `2026/2027/2028`), contabilizando vitórias (`Δ > +0,005`), empates técnicos (`|Δ| ≤ 0,005`) e derrotas (`Δ < -0,005`).

### 2.2 Auditoria dos critérios de prontidão pré-cega (`gates`)

| Subconjunto / Critério | AlphaBuild Gen 16 `best` | BESO 3D Pareto | Diferença Média (`Δ`) | Mediana (`Δ`) | IC 95% Bootstrap | `P(Δ > 0)` | `W / T / L` (`±0,005`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Canônica `S1–S6` (`n = 6`)** | `0,651932` | `0,623457` | **`+0,028475`** | `+0,024935` | **`[+0,009018, +0,048837]`** | `99,81%` | `5 / 0 / 1` | **IC > 0** |
| **OOD `G1–G4` (`n = 4`)** | `0,650026` | `0,612828` | **`+0,037198`** | `+0,048410` | `[-0,007730, +0,082125]` | `91,99%` | `3 / 0 / 1` | *n = 4* |
| **ALL 10 (`n = 10`, equipeso)** | `0,651170` | `0,619205` | **`+0,031964`** | `+0,024935` | **`[+0,009523, +0,054497]`** | `99,77%` | **`8 / 0 / 2`** | **IC > 0** |
| **Combo 50/50 (`0,5 EXT + 0,5 OOD`)** | **`0,650979`** | `0,618143` | **`+0,032837`** | — | — | — | — | **APROVADO** |
| Gate `all_connected_10_10` | `6/6 + 4/4` (`10/10`) | `10/10` | — | — | — | — | — | **TRUE** |
| Gate `g2_connected_ge_040` | `G2 = +0,7861` (`conn`) | `0,8192` | `-0,033078` | — | — | — | — | **TRUE** |
| Gate `combo_beats_beso` | `0,650979 > 0,618143` | — | `+0,032837` | — | — | — | — | **TRUE** |
| **Gate `robust_ready_for_blind_t1_t6`** | **Ambas as cláusulas OK** | — | — | — | `CI_low=+0,0095 > 0` e `Δ≥+0,015, 8W` | — | — | **TRUE** |

*Tabela 3 — Resumo estatístico e auditoria integral dos critérios de robustez pré-cega (`compare_beso_gen16_best.json`, 2027-01-01T15:36:17Z).*

Conforme mostra a Figura 2, oito dos dez cenários situam-se claramente acima da faixa de empate técnico (`+0,0145` a `+0,0850`), sem nenhum empate marginal e com apenas duas derrotas estreitas (`S3` com `-0,0109` e `G2` com `-0,0331`). A Figura 3 evidencia o salto estatístico entre a Geração 14 e a Geração 16 `best`: no conjunto completo (`n = 10`), a probabilidade empírica de média positiva atinge `99,77%` (`99,08%` acima de `+0,005`), deslocando integralmente o intervalo de confiança de 95% para o semieixo positivo (`[+0,0095, +0,0545]`).

![Barras pareadas de score e margens divergentes vs BESO 3D](figures/gen16_best/fig02_paired_scores_and_deltas.png)

![Histogramas de bootstrap e Forest Plot EXT, OOD e ALL 10](figures/gen16_best/fig03_bootstrap_distributions_forest.png)

---

## Parte III — Resultados Detalhados por Cenário, Trade-offs Físicos e Dinâmica de Inferência

### 3.1 Tabela principal completa dos 10 cenários (`S1–S6` e `G1–G4`)

| Cenário | Suíte | `R_AB` | `R_BESO` | `Δ` (`AB−BESO`) | `V_AB` (%) | `V_BESO` (%) | `C_AB` (J) | `C_BESO` (J) | `Hol_AB` (%) | `Hol_BESO` (%) | Término (`AB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `S1_cantilever_long_center` | Can. | `0,6157` | `0,5676` | **`+0,0480`** | `9,13` | `12,83` | `387,93` | `289,59` | `53,13` | `65,17` | `MCTS_STOP` |
| `S2_cantilever_tip_bottom` | Can. | `0,5903` | `0,5210` | **`+0,0693`** | `7,50` | `13,02` | `600,01` | `381,14` | `54,90` | `61,32` | `REWARD_CONV.` |
| `S3_cantilever_midspan_top` | Can. | `0,6937` | `0,7046` | `-0,0109` | `10,99` | `10,85` | `171,09` | `162,86` | `44,58` | `54,29` | `REWARD_CONV.` |
| `S4_rail_xy_center` | Can. | `0,5475` | `0,5259` | **`+0,0216`** | `8,79` | `11,54` | `642,70` | `471,52` | `56,67` | `62,33` | `MCTS_STOP` |
| `S5_rail_xy_3d_eccentric` | Can. | `0,6339` | `0,6056` | **`+0,0283`** | `8,62` | `9,91` | `374,27` | `364,76` | `54,17` | `63,46` | `MCTS_STOP` |
| `S6_short_deep_clamp` | Can. | `0,8305` | `0,8160` | **`+0,0145`** | `8,06` | `8,04` | **`112,60`** | `124,27` | `50,06` | `58,10` | `MCTS_STOP` |
| **Média Canônica (`S1–S6`)** | — | **`0,6519`** | `0,6235` | **`+0,0285`** | **`8,85`** | `11,03` | `381,43` | `299,02` | `52,25` | `60,78` | `4 STOP / 2 CONV` |
| `G1_dual_pad_angled` | OOD | `0,5968` | `0,5176` | **`+0,0792`** | `8,28` | `16,99` | `505,56` | `203,00` | `52,94` | `53,81` | `MCTS_STOP` |
| `G2_bridge_mbb` | OOD | `0,7861` | `0,8192` | `-0,0331` | `12,21` | `13,23` | `76,21` | **`50,20`** | `6,39` | `54,35` | `MAX_P2_STEPS` |
| `G3_keepout_window` | OOD | `0,5380` | `0,4529` | **`+0,0850`** | `7,71` | `12,97` | `816,28` | `601,82` | `59,69` | `60,46` | `REWARD_CONV.` |
| `G4_thick_3d_48x24x12` | OOD | `0,6792` | `0,6616` | **`+0,0176`** | `10,89` | `10,45` | **`191,29`** | `230,97` | `33,41` | `49,03` | `REWARD_CONV.` |
| **Média OOD (`G1–G4`)** | — | **`0,6500`** | `0,6128` | **`+0,0372`** | **`9,77`** | `13,41` | `397,34` | `271,50` | `38,11` | `54,41` | `1 STOP / 2 CONV / 1 MAX` |
| **Média Geral (`ALL 10`)** | — | **`0,6512`** | `0,6192` | **`+0,0320`** | **`9,22`** | `11,98` | `387,79` | `288,01` | `46,59` | `58,23` | `10/10 Conectados` |

*Tabela 4 — Valores exatos cenário a cenário de AlphaBuild Gen 16 `best` e BESO 3D Pareto. Nota física: em compliance $C$ (J), valores menores indicam estrutura mais rígida.*

### 3.2 Dinâmica de passos, deslocamento máximo, sanidade topológica e independência morfológica

| Cenário | Resolução | `P1` | `P2` (MEF) | Iter. BESO | $u_{\max}$ AB | $u_{\max}$ BESO | `cc6` | `cb3d` | `IoU` 3D | `Dice` 3D | $I_y$ AB / BESO | `Value MAE` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1` | `64×32×8` | `25` | `53` | `79` | **`49,94`** | `206,42` | `1` | `0` | `0,198` | `0,330` | `0,452 / 0,536` | `0,0603` |
| `S2` | `64×32×8` | `25` | `53` | `80` | **`221,68`** | `311,63` | `1` | `0` | `0,236` | `0,383` | `0,539 / 0,668` | `0,0957` |
| `S3` | `64×32×8` | `26` | `78` | `93` | `41,55` | `6,45` | `1` | `0` | `0,430` | `0,601` | `0,484 / 0,575` | `0,0153` |
| `S4` | `64×32×8` | `27` | `54` | `83` | **`216,60`** | `345,84` | `1` | `0` | `0,180` | `0,305` | `0,488 / 0,641` | `0,0375` |
| `S5` | `64×32×8` | `25` | `46` | `90` | `78,67` | `12,17` | `1` | `0` | `0,245` | `0,394` | `0,444 / 0,599` | `0,0150` |
| `S6` | `64×32×8` | `21` | `49` | `108` | `39,94` | `4,92` | `1` | `0` | `0,507` | `0,673` | `0,403 / 0,506` | `0,0305` |
| `G1` | `64×32×8` | `27` | `91` | `63` | `211,42` | `7,79` | `1` | `0` | `0,202` | `0,336` | `0,483 / 0,570` | `0,0222` |
| `G2` | `64×32×8` | `27` | `97` | `84` | `37,27` | `1,75` | `1` | `0` | `0,245` | `0,393` | `0,384 / 0,541` | `0,0625` |
| `G3` | `64×32×8` | `26` | `39` | `80` | **`229,52`** | `360,12` | `1` | `0` | `0,399` | `0,570` | `0,483 / 0,567` | `0,0457` |
| `G4` | `48×24×12` | `24` | `63` | `88` | **`7,50`** | `211,72` | `1` | `0` | `0,229` | `0,372` | `0,473 / 0,569` | `0,1415` |
| **Média** | — | **`25,3`** | **`62,3`** | `84,8` | `113,41` | `146,88` | **`1,0`** | **`0,0`** | **`0,287`** | **`0,436`** | `0,463 / 0,577` | `0,0526` |

*Tabela 5 — Métricas de processo e geometria tridimensional extraídas diretamente dos bancos SQLite oficiais (`eval_v57_gen16_best_{canonical,ood}.db`) e de `beso3d_geometries.npz`.*

As Figuras 4, 5 e 6 sintetizam a leitura física dessas duas tabelas. Sobre as isolinhas exatas da função objetivo $R_{\text{v3.3}}(C, V)$ (Figura 4A), cada seta parte do ponto BESO 3D Pareto e aponta para a solução AlphaBuild Gen 16 `best`, revelando de imediato que os ganhos de recompensa resultam de dois regimes físicos distintos: dominância direta em rigidez a massa equivalente (`S6` e `G4`, setas verticais para baixo) e deslocamento expressivo para o regime de baixa massa (`S1, S2, S4, S5, G1, G3`, setas para a esquerda cruzando isolinhas de maior recompensa). A Figura 6 confirma ainda três propriedades operacionais: a Fase 1 conecta de forma altamente regular em `21` a `27` passos (média `25,3`) em todos os cenários; o orçamento médio de chamadas de MEF na Fase 2 (`62,3`) é `26,5%` menor que a média de iterações do BESO 3D até o ótimo de Pareto (`84,8`); e a baixa sobreposição volumétrica 3D (`IoU` médio `0,287`, `Dice` `0,436`) comprova que a rede não reproduz soluções do BESO, sintetizando topologias próprias livres de padrão xadrez (`cb3d = 0`).

![Fronteira de Pareto Compliance x Volume com isolinhas v3.3 e Score x Volume](figures/gen16_best/fig04_tradeoff_pareto_compliance_volume.png)

![Decomposição física: dumbbells de volume e compliance e barras de vacuidade](figures/gen16_best/fig05_dumbbell_metrics_and_structural_bars.png)

![Dinâmica da Fase 2, orçamento de passos, IoU 3D e calibração neural](figures/gen16_best/fig06_phase_dynamics_and_calibration.png)

---

## Parte IV — Atlas Morfológico 3D Completo (`S1–S6` e `G1–G4`)

Todas as renderizações apresentadas nesta parte foram geradas diretamente a partir dos tensores binários finais persistidos em `eval_v57_gen16_best_canonical.db`, `eval_v57_gen16_best_ood.db` e `beso3d_geometries.npz`, sem suavização cosmética nem interpolação artificial. Nas vistas isométricas 3D, a orientação preserva a gravidade vertical (eixo $Y$ para cima, vão $X$ da esquerda para a direita, espessura $Z$ em profundidade) sob o mesmo ângulo (`elev = 19°`, `azim = −62°`) e proporção métrica fiel (incluindo o aumento de `50%` na espessura $Z$ de `G4` em `48×24×12` e a caixa vermelha tracejada da zona proibida de `G3`). Nas pranchas detalhadas (Figuras 8 a 11), a convenção fixa **AlphaBuild Gen 16 `best` na linha superior** e **BESO 3D Pareto na linha inferior**, combinando renderização 3D isométrica com a tríade ortográfica padronizada (`XY`, `YZ (-X)` e `Corte A–A'` na metade do vão ocupado).

### 4.1 Galeria panorâmica 5×2 de todos os 10 pares 3D

![Galeria 3D 5x2 completa dos 10 cenários: AlphaBuild Gen 16 best vs BESO 3D Pareto](figures/gen16_best/fig07_3d_gallery_5x2_overview.png)

### 4.2 Prancha canônica `S1–S3` (engaste total `FULL_CLAMP`)

- **`S1` (balanço longo centrado, `Δ = +0,0480`):** AlphaBuild constrói uma treliça espacial esbelta (`V = 9,13%` vs. `12,83%`, vacuidade `53,13%`) com banzos superior e inferior bem separados no corte `A–A'` e deslocamento máximo `4×` inferior ao do BESO (`49,94` vs. `206,42`), compensando o compliance bruto superior (`387,93` vs. `289,59 J`) pela economia de `3,70` pontos percentuais de material.
- **`S2` (balanço assimétrico inferior, `Δ = +0,0693`):** principal salto sobre a Geração 14 (`0,4788 → 0,5903`). Em vez do bloco maciço que caracterizava gerações anteriores, o AlphaBuild forma um arco-tirante assimétrico delgado (`V = 7,50%` contra `13,02%` do BESO; vacuidade `54,90%`; $I_y = 0,539$) que ancora a tração no topo da parede `x = 0` e transfere compressão inclinada ao ponto de carga inferior (`y = 6`), reduzindo também o deslocamento máximo (`221,68` vs. `311,63`).
- **`S3` (balanço médio superior, `Δ = -0,0109`):** derrota estreita a volumes praticamente idênticos (`10,99%` vs. `10,85%`). O BESO obtém compliance `5,1%` menor (`162,86` vs. `171,09 J`) e maior vacuidade (`54,29%` vs. `44,58%`), com maior sobreposição geométrica entre os métodos (`IoU = 0,430`).

![Prancha anatômica canônica S1–S3: vistas 3D e ortográficas](figures/gen16_best/fig08_3d_canonical_S1_S3_detail.png)

### 4.3 Prancha canônica `S4–S6` (`RAIL_XY` e balanço curto profundo)

- **`S4` (`RAIL_XY` centrado, `Δ = +0,0216`) e `S5` (`RAIL_XY` excêntrico em `Z = [1, 3]`, `Δ = +0,0283`):** em ambos os apoios articulados em trilho, o AlphaBuild organiza banzos divergentes com alta vacuidade lateral (`56,67%` e `54,17%`) e menor massa (`8,79%` e `8,62%`). Em `S5`, a vista frontal `YZ (-X)` e o corte `A–A'` mostram a migração tridimensional limpa da treliça para a face carregada excêntrica em `Z`, mantendo compliance quase empatado com o BESO (`374,27` vs. `364,76 J`) com `1,29` p.p. menos material.
- **`S6` (balanço curto profundo, `Δ = +0,0145`):** caso emblemático de **dominância estrita em rigidez**. Com exatamente a mesma fração volumétrica do BESO (`8,06%` vs. `8,04%`), o AlphaBuild alcança compliance `9,4%` menor (`112,60` contra `124,27 J`), utilizando apenas `49` passos de Fase 2 frente a `108` iterações do BESO (`IoU = 0,507`, o maior entre os 10 cenários).

![Prancha anatômica canônica S4–S6: vistas 3D e ortográficas](figures/gen16_best/fig09_3d_canonical_S4_S6_detail.png)

### 4.4 Prancha OOD multi-suporte `G1–G2` (`DUAL_PAD_CLAMP` e `BRIDGE_MBB`)

- **`G1` (dupla aba de engaste com carga a `30°`, `Δ = +0,0792`):** segunda maior margem da suíte. Enquanto o BESO 3D Pareto estacionou em um perfil robusto de `16,99%` de volume (`C = 203,00 J`), o AlphaBuild conectou ambas as abas de engaste (`y ∈ [0, 8]` e `y ∈ [24, 32]`) com uma treliça espacial esbelta de `8,28%` de volume (menos da metade da massa, economia de `8,71` p.p.) e vacuidade equivalente (`52,94%` vs. `53,81%`), capturando a direção inclinada da resultante sem colapso de deslocamento (`u_max = 211,42 < 400`).
- **`G2` (ponte bi-apoiada MBB pino + rolete, `Δ = -0,0331`):** o pacote `v5.7b` restaurou a conectividade em inferência pura (`P1 = 27` passos, contra falha `-1,0` na Gen 15) e alcançou `+0,7861` (`+0,0049` acima da Gen 14). Contudo, a prancha revela com clareza a limitação geométrica remanescente: enquanto o BESO esculpiu um arco superior separado do tirante inferior por uma ampla cavidade central (`Hol = 54,35%`, `C = 50,20 J`, `u_max = 1,75`), o AlphaBuild fechou uma viga-arco baixa e pouco escavada (`Hol = 6,39%`, `C = 76,21 J`, esgotando `MAX_PHASE2_STEPS = 97`). A derrota de `-0,0331` decorre, portanto, da rigidez sensivelmente inferior (`+51,8%` de compliance), mesmo com volume `1,02` p.p. menor (`12,21%` vs. `13,23%`).

![Prancha anatômica OOD G1–G2: vistas 3D e ortográficas](figures/gen16_best/fig10_3d_ood_G1_G2_detail.png)

### 4.5 Prancha OOD obstáculo e multirresolução `G3–G4` (`KEEPOUT_WINDOW` e `48×24×12`)

- **`G3` (janela proibida central, `Δ = +0,0850`):** maior vitória individual do experimento. A rede respeita rigorosamente a máscara de domínio `domain_mask_blob` (`x ∈ [18, 38]`, `y ∈ [10, 22]`), desviando o banzo tracionado por cima e o banzo comprimido por baixo da abertura, convergindo em apenas `39` passos de Fase 2 com `V = 7,71%` (contra `12,97%` do BESO), vacuidade praticamente idêntica (`59,69%` vs. `60,46%`) e menor deslocamento máximo (`229,52` vs. `360,12`).
- **`G4` (bloco espesso 3D `48×24×12` com carga excêntrica em `Z`, `Δ = +0,0176`):** primeira vitória histórica da linhagem em resolução multirresolução com `nz = 12` (reversão de `+0,1132` frente à Gen 14 `0,5660`). Trata-se do segundo caso de **dominância estrita em rigidez**: a volume próximo (`10,89%` vs. `10,45%`), o AlphaBuild reduz o compliance em `17,2%` (`191,29` vs. `230,97 J`) e o deslocamento máximo em `28×` (`7,50` vs. `211,72`), explorando toda a largura `Z = 12` na vista `YZ (-X)` e no corte `A–A'` para criar uma seção espacial torsionamente travada em direção à carga excêntrica.

![Prancha anatômica OOD G3–G4: vistas 3D e ortográficas](figures/gen16_best/fig11_3d_ood_G3_G4_detail.png)

---

## Parte V — Discussão Crítica de Engenharia Estrutural

### 5.1 Dois mecanismos de ganho e leitura rigorosa do trade-off rigidez–massa

Uma leitura superficial baseada apenas no score agregado ocultaria uma distinção mecânica essencial para a Engenharia Civil. Dos 8 cenários vencidos pelo AlphaBuild Gen 16 `best`:

1. **Dominância estrita em rigidez (2 cenários: `S6` e `G4`):** o AlphaBuild entrega compliance significativamente **menor** (`-9,4%` em `S6` e `-17,2%` em `G4`) mantendo fração volumétrica praticamente igual à do BESO (`+0,02` p.p. em `S6` e `+0,44` p.p. em `G4`). Nesses casos, a vantagem é inquestionável mesmo sob um critério puramente de mínima flexibilidade.
2. **Operação em regime de baixa massa (6 cenários: `S1, S2, S4, S5, G1, G3`):** o AlphaBuild opta sistematicamente por estruturas mais esbeltas (`V = 7,50%–9,13%` contra `9,91%–16,99%` do BESO), trocando aumento moderado de compliance bruto por forte redução de massa — o que eleva a recompensa composta $R_{\text{v3.3}}$ e, em quatro desses seis casos (`S1, S2, S4, G3`), mantém ainda deslocamento nodal máximo $u_{\max}$ **inferior** ao do BESO.

Essa dualidade não invalida a comparação, pois ambos os métodos são otimizados e selecionados sob a mesma função $R_{\text{v3.3}}$ (no BESO 3D Pareto, escolhe-se exatamente o iterando que maximiza $R_{\text{v3.3}}$). Todavia, em projetos estruturais reais com restrição rígida de flecha ou frequência natural, a escolha dos pesos entre rigidez e massa ($0{,}90$ vs. $0{,}55$) deve ser ajustada ao requisito normativo do elemento projetado.

### 5.2 Diagnóstico das derrotas residuais (`S3` e `G2`)

- **Por que `G2` ainda perde apesar da reconexão:** em problemas de flexão simplesmente apoiada (ponte MBB), o momento fletor máximo ocorre no meio do vão superior/inferior e a rigidez cresce aproximadamente com o quadrado da distância entre o arco comprimido e o tirante tracionado. Como o BESO 3D remove material do núcleo de baixa energia de deformação a partir do bloco cheio inicial, ele converge naturalmente para um arco-tirante amplamente vazado (`Hol = 54,35%`, `C = 50,20 J`). No AlphaBuild, a Fase 1 constrói primeiro um caminho compacto de conexão entre os dois apoios (`P1 = 27`) e a Fase 2, limitada a `96` passos sem macro-ações de troca, não dispõe de tempo suficiente para abrir toda a cavidade central (`Hol = 6,39%`, `C = 76,21 J`, terminando em `MAX_PHASE2_STEPS`). Em outras palavras, **compliance menor é melhor**, logo o AlphaBuild ainda paga penalidade física real em `G2` por menor braço de alavanca interno.
- **Por que `S3` perde por margem estreita (`-0,0109`):** trata-se de uma perda puramente fina de eficiência (`C = 171,09` vs. `162,86 J` a `V = 10,99%` vs. `10,85%`), coerente com a menor vacuidade (`44,58%` vs. `54,29%`) e sem falha topológica.

### 5.3 Generalização `G4`, calibração neural e por que a Época 1 superou Épocas 4–5

Um achado informativo da Tabela 5 é que `G4` alcançou vitória expressiva (`+0,0176`, `C = 191,29 J`) mesmo registrando o maior erro da cabeça de valor na Fase 2 (`Value MAE = 0,1415`, ante média geral `0,0526`). Isso decorre do acoplamento entre política espacial e MCTS: a busca em árvore na Fase 2 ancora o estado raiz na avaliação real de MEF e usa a cabeça de valor principalmente para ordenamento relativo entre filhos, tolerando erro absoluto moderado de escala em resoluções menos frequentes (`48×24×12`).

Quanto à seleção de checkpoint na Gen 16, o fato de a **Época 1 (`best`)** ter superado `swa` (Ép. 4+5) e `last` (Ép. 5) no proxy `P1–P4` — e atingido `10/10` com `Combo = 0,6510` na avaliação completa — ilustra um ponto recorrente de ajuste fino em autojogo: partindo de uma inicialização já equilibrada (`v57_gen15_swa`) sobre uma janela limpa, 1 época com `--multisup-p1-weight 2,0` bastou para reparar o gradiente de conexão de `BRIDGE_MBB`, ao passo que épocas subsequentes (`train_loss 1,466 → 1,348`, `comb_val 0,7547 → 0,7588`) reintroduziram leve sobreajuste em cantilevers `64×32×8`.

---

## Parte VI — Limitações Metodológicas, Riscos e Escopo Pré-Cego

1. **Caráter estritamente pré-cego:** os resultados da Gen 16 ainda não estão fechados para os candidatos `swa` e `last`, e a **Suíte Cega `T1–T6`** ainda não foi executada. Até que o veredito único em `T1–T6` seja publicado, o resultado aqui apresentado comprova superação robusta na suíte de desenvolvimento/OOD, mas **não autoriza proclamar vitória definitiva do trabalho**.
2. **Risco de sobreajuste iterativo ao conjunto `S1–S6 + G1–G4`:** embora nenhum cenário de avaliação participe do treinamento, a sequência de decisões de engenharia de treino entre a Geração 9 e a Geração 16 foi orientada pelo diagnóstico agregado de `S1–S6` e `G1–G4`. Apenas o teste único em `T1–T6` (que inclui resolução inédita `56×28×8`, carga dupla 3D, janela dupla proibida, ponte assimétrica e apoio em L 3D) elimina esse risco de viés de seleção.
3. **Limitação amostral estatística (`n = 10`, especialmente `OOD n = 4`):** com apenas quatro cenários OOD, uma única derrota moderada (`G2 = -0,0331`) faz com que `8%` das reamostragens de bootstrap sorteiem múltiplas cópias de `G2` e cruzem zero (`IC 95% = [-0,0077, +0,0821]`), apesar da média elevada (`+0,0372`). O mesmo cuidado de interpretação de amostra pequena valerá para `T1–T6` (`n = 6`).
4. **Limitações físicas do ambiente simulado:** o modelo assume elasticidade linear isotrópica, pequenas deformações, malha cartesiana regular e critério de rigidez global + volume, sem restrições explícitas de tensão local (von Mises), flambagem, auto-peso ou manufatura aditiva/construtiva.
5. **Heurísticas de treinamento e caminho futuro:** a trajetória de `v5.4` a `v5.7b` dependeu de heurísticas auxiliares restritas à fase de coleta e retreinamento (guias analíticos de Fase 1, bloqueio de remoção na Fase 1 em coleta, torneios contrafactuais e ponderação AWR) para vencer mínimos locais. Embora totalmente ausentes na inferência `v4.5` pura, o desenvolvimento de um esquema de aprendizado inteiramente livre de heurísticas de coleta — aliado à evolução arquitetural da `Phys-UViT 3D` — constitui a principal frente de pesquisa futura.

---

## Parte VII — Protocolo de Congelamento e Próximo Marco (`T1–T6`)

Após o encerramento das avaliações oficiais de `v57_gen16_swa` e `v57_gen16_last`, o manifesto `v57_final_promotion.json` consolidará o campeão único da campanha. Somente então será disparada a **Fase 4 (`scripts/evaluate_blind_suite_t1_t6.py --mode run-blind`)**, em execução única e irreversível:

1. Gravação prévia de `blind_t1_t6_freeze_manifest.json` com hash criptográfico `SHA-256` do checkpoint campeão, commit Git, semente (`2026`), parâmetros `v4.5` (`forbid_p1_remove = False`) e impressão digital `SHA-256` dos 6 cenários `T1–T6`.
2. Execução única do campeão AlphaBuild e do baseline BESO 3D Pareto sobre os 6 cenários cegos abaixo:

| ID Cego | Família / Desafio Estrutural Inédito | Resolução | Condição de Contorno |
| :--- | :--- | :---: | :--- |
| `T1_cantilever_asymmetric_top` | Balanço assimétrico superior longo | `64×32×8` | `FULL_CLAMP` |
| `T2_multiload_3d_dual` | Duas cargas simultâneas 3D assimétricas | `64×32×8` | `FULL_CLAMP` |
| `T3_double_keepout_cantilever` | Balanço com duas janelas proibidas (`domain_mask`) | `64×32×8` | `KEEPOUT_WINDOW` |
| `T4_unseen_res_56x28x8` | Resolução tridimensional nunca vista no treino | `56×28×8` | `RAIL_XY` |
| `T5_bridge_mbb_asymmetric` | Ponte MBB com carga assimétrica (`x = 20`) | `64×32×8` | `BRIDGE_MBB` |
| `T6_corner_l_3d_angled` | Apoio de canto em L com carga 3D inclinada | `64×32×8` | `CORNER_L` |

*Tabela 6 — Composição da Suíte Cega Congelada `T1–T6` (Decisão D9), ainda não executada.*

3. Emissão automática do veredito oficial em `blind_t1_t6_verdict.json`: **`VITORIA`** (se `6/6` conectados, `Δ_médio > 0`, `IC95_low > 0` e `>= 4/6` vitórias ou `0` derrotas), **`EMPATE_TECNICO`** (se `6/6` conectados e `IC95` cruzar zero) ou **`DERROTA`** (se desconectar qualquer cenário ou `IC95_high < 0`). Concluída essa etapa, este estudo e o manuscrito final do TCC serão atualizados com os resultados cegos definitivos e as capturas oficiais do AlphaBuilder Studio.

### 7.1 Rastreabilidade e reprodutibilidade dos artefatos

Todos os números, testes de hipótese, curvas de dinâmica e renderizações volumétricas 3D deste relatório foram extraídos diretamente dos bancos SQLite oficiais de avaliação (`eval_v57_gen16_best_canonical.db` e `eval_v57_gen16_best_ood.db`), do comparativo oficial `compare_beso_gen16_best.json` (gerado em `2027-01-01T15:36:17Z`) e da base de referência `data/analysis/beso3d_geometries.npz`. Para reprodutibilidade integral sem versionar bancos SQLite pesados ou pesos `.pt`, os artefatos compactos e o gerador gráfico encontram-se versionados na branch `feat/stage6-v44-gate-a`:

- **Snapshots compactos de auditoria (`data/analysis/v57_gen16_best/`):** `compare_beso_v57_gen16_best.json`, `alphabuild_gen16_best_geometries.npz` (10 grades binárias 3D finais) e `gen16_best_trajectories.json` (curvas passo a passo de Fase 2, `cc6`, `cb3d`, `IoU`/`Dice` e `Value MAE`).
- **Gerador reproduzível das 11 figuras (300 DPI):** `scripts/generate_v57_gen16_best_study_figures.py`, gravando todas as pranchas em `docs/figures/gen16_best/`.
- **Fontes pareadas do manuscrito técnico:** `docs/alphabuilder_stage6_v57_gen16_best_estudo_tecnico.md` e `.tex`, compiláveis com `xelatex` em duas passagens sem avisos de formatação.

