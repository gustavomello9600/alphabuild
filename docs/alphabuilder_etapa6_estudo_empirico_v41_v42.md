# AlphaBuilder Stage 6 (v4.1 $\to$ v4.2): Campanha Completa de Auto-Jogo Físico, Autópsia Mecanística em Vigas Esbeltas e Controle de Inércia com Trust-Region

**Escopo:** Consolidação empírica integral da campanha `Stage 6 v4.1` (`Gate 0` $\to$ `Gen 5`, 320 jogos, 25,37 GPU-h em `2 × Tesla T4`), autópsia mecanística em quatro níveis do platô geométrico em `S1–S6`, engenharia algorítmica da arquitetura corretiva `Stage 6 v4.2` e validação experimental completa (`Gate 0A/0B` + `v4.2 Smoke Gen 1–2`, 5,86 GPU-h) frente aos *baselines* `SIMP` e `BESO 3D`.  
**Arquitetura:** `Phys-UViT 3D` (`4.913.838` parâmetros com cabeça `op_head`) \quad|\quad **Branch `v4.2`:** `feat/stage6-v42-expansion` \quad|\quad **Referência de rigor:** [`classic_study_preamble.tex`](../.gemini/config/skills/technical-study-author/resources/classic_study_preamble.tex)

---

## Sumário

1. [Parte I — Campanha Completa `Stage 6 v4.1` (`Gate 0 → Gen 5`)](#parte-i--campanha-completa-stage-6-v41-gate-0--gen-5)
2. [Parte II — Autópsia Mecanística em Quatro Níveis do Platô Geométrico](#parte-ii--autópsia-mecanística-em-quatro-níveis-do-platô-geométrico)
3. [Parte III — Engenharia Algorítmica da `Stage 6 v4.2`](#parte-iii--engenharia-algorítmica-da-stage-6-v42)
4. [Parte IV — Validação Empírica (`v4.2 Smoke`) e Critérios Falsificáveis rumo ao `BESO 3D Pareto`](#parte-iv--validação-empírica-v42-smoke-e-critérios-falsificáveis-rumo-ao-beso-3d-pareto)

---

## Parte I — Campanha Completa `Stage 6 v4.1` (`Gate 0 → Gen 5`)

### 1.1 Protocolo Experimental, Física FEM e SOTA de Referência

O objetivo da Etapa 6 do AlphaBuilder é superar métodos evolutivos clássicos de otimização topológica 3D puramente iterativos usando busca em árvore de Monte Carlo (MCTS) guiada por uma rede neural tridimensional multi-cabeça (`Phys-UViT 3D`) treinada via auto-jogo físico (*self-play*). Ao longo da campanha `Stage 6 v4.1`, toda avaliação física empregou o motor esparso `fast_amg` baseado em elementos finitos hexaédricos trilineares (`Hex8`) de aresta unitária $h = 1$, módulo de Young $E_0 = 100$ e coeficiente de Poisson $\nu = 0{,}25$, verificado diretamente contra o *solver* de referência `DOLFINx`/`FEniCSx` com erro relativo de $\varepsilon_{\text{rel}} = 5{,}94 \times 10^{-11}$ em `S1_cantilever_long_center` ($C = 289{,}594\,\text{J}$) e $\varepsilon_{\text{rel}} = 1{,}95 \times 10^{-8}$ em `G2_bridge_mbb` ($C = 50{,}200\,\text{J}$).

A função de recompensa física calibrada (`reward.py` `v3.3`) combina rigidez global (medida pela energia de deformação elástica, *compliance* $C$ em Joules) e economia de massa (fração volumétrica sólida $V \in [0, 1]$), acrescida de penalizações suaves pré-colapso e de fragmentação estrutural:

$$
S_C(C) = \operatorname{clip}\!\Big(1{,}15 - 0{,}35\big(\log_{10}\max(C, 1) - 1\big),\; -0{,}60,\; +0{,}90\Big)
$$

$$
B_V(V) = \operatorname{clip}\!\Big((0{,}10 - V)\cdot 2{,}5,\; -0{,}60,\; +0{,}30\Big),
\qquad
R_{\text{FEM}}(C, V) = \operatorname{clip}\!\big(S_C(C) + B_V(V),\; -1{,}0,\; +1{,}0\big)
$$

Acima de $70\%$ do deslocamento limite $u_{\lim} = 128{,}000$, aplica-se penalização linear $P_{\text{disp}}(u_{\max}) = 0{,}50\,\operatorname{clip}((u_{\max}/u_{\lim} - 0{,}70)/0{,}30,\, 0,\, 1)$, culminando em colapso ($R = -1{,}0$) quando $u_{\max} > u_{\lim}$ fora do período de graça inicial na Fase 2 (`p2_grace_steps = 5`). Para evitar ilhas desconexas, desconta-se a penalidade topológica de fragmentação antes do *clipping* final $R_{\text{total}} = \operatorname{clip}(R_{\text{FEM}} - P_{\text{ilha}}, -1, +1)$.

Para um leitor oriundo da engenharia estrutural, o acoplamento entre $S_C(C)$ e $B_V(V)$ define uma **taxa de câmbio física exata**: cada redução de uma década ($10\times$) na *compliance* $C$ eleva o escore em $+0{,}350$, enquanto enxugar o volume de $V = 10\%$ para $V = 4\%$ rende apenas $+0{,}150$. Como em flexão de vigas esbeltas $C$ cai com o cubo da altura efetiva ($I_y \propto h^3$), qualquer geometria que troque inércia vertical por economia extrema de massa perde dezenas de milhares de Joules para ganhar décimos de bônus volumétrico.

A arquitetura neural `Phys-UViT 3D` parte do *checkpoint* de *warmup* do Estágio 5 (`phys_uvit_v4_stage5_best.pt`, época 19, `4.912.683` pesos incluindo `sed_head`) acrescido da cabeça de operação `op_head` (`+1.155` parâmetros, totalizando `4.913.838` parâmetros). Durante as 5 gerações da campanha `Stage 6 v4.1`, a coleta executou `64` jogos por geração (`320` jogos acumulados, `14.958` passos gravados) sobre um currículo em 4 *Tiers* crescentes:
- **Tier 0 (`Cantilevers`):** domínios `64×32×8` com engaste total (`FULL_CLAMP`) ou trilho deslizante (`RAIL_XY`) e cargas fora dos cenários canônicos.
- **Tier 1 (`Dupla Aba / 2 Cargas`):** engastes parciais em dupla aba superior/inferior com carga inclinada (`±25°`, `±35°`), apoios centrais com carga oblíqua em `Z` e duas cargas pontuais simultâneas.
- **Tier 2 (`MBB / L / Keepout`):** vigas bi-apoiadas *Messerschmitt–Bölkow–Blohm* (pino + rolete), suportes em `L` e vigas com janela interna proibida (`domain_mask`).
- **Tier 3 (`Multi-Resolução`):** geometrias dos *Tiers 0–2* amostradas nas grades `48×32×8`, `64×24×8` e `48×24×12`.

Os pesos curriculares evoluíram conforme a conectividade superava o portão de `65%`: `[0,60; 0,40; 0; 0]` (`Gen 1`), `[0,425; 0,425; 0,15; 0]` (`Gen 2`), `[0,4375; 0,4375; 0,125; 0]` (`Gen 3`), `[0,20; 0,25; 0,30; 0,25]` (`Gen 4`) e `[0,15; 0,25; 0,30; 0,30]` (`Gen 5`). A cada geração, a rede foi otimizada em 6 épocas por DDP com lote de mistura fixa `60% Self-Play / 40% Warmup Replay` (`lr = 5e-5` $\to$ `5e-6`), preservando integralmente o domínio supervisado original.

### 1.2 Trajetória Completa das 5 Gerações (`Gate 0 → Gen 5`)

| Geração | Horas GPU (Acum.) | S1–S6 Final | S1–S6 Best | OOD G1–G4 Final (Best) | $\bar{V}_{\text{S1–S6}}$ (%) | $\bar{C}_{\text{final}}$ (J) | $\bar{I}_y$ Norm. | *Hollow* XY (%) | $\log_{10}(C)$ MAE (S1–S6) | Value MAE [Viés] (S1–S6) | ValWU Dice | Conexão Coleta [T0 / T1 / T2 / T3] | Probes Adot./Exec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Gen 0 v4.0` (legado) | — | `+0,0762` | `+0,0762` | — | `7,67` | `23.645,8` | `0,0370` | `3,41` | `1,103` | `0,463` | `0,9081` | — | — |
| `Gate 0 (Gen0+v4.1)` | `0,00` | `+0,0147` | `+0,0318` | — | `5,62` | `48.512,0` | `0,0243` | `1,96` | `1,3272` | `0,5211 [+0,5211]` | `0,9081` | — | — |
| `Gen 1 v4.1` | `5,97` | `-0,0317` | `-0,0098` | `+0,0023 (+0,0114)` | `4,10` | `67.445,2` | `0,0235` | `0,60` | `0,4255` | `0,0985 [+0,0985]` | `0,9068` | `76,6%` [92,3 / 52,0 / — / —] | `270 / 359` |
| `Gen 2 v4.1` | `10,41` | `-0,0684` | `+0,0372` | `+0,1062 (+0,1471)` | `3,69` | `126.381,8` | `0,0207` | `1,16` | `0,3719` | `0,0983 [+0,0963]` | `0,9082` | `81,2%` [100 / 50,0 / 100 / —] | `67 / 85` |
| `Gen 3 v4.1` | `15,61` | `-0,0178` | `+0,0050` | `+0,0839 (+0,1222)` | `3,62` | `69.544,1` | `0,0213` | `0,50` | `0,1741` | `0,0566 [+0,0091]` | `0,9092` | `84,4%` [100 / 70,6 / 100 / —] | `148 / 209` |
| `Gen 4 v4.1` | `20,39` | `-0,0363` | `+0,0372` | `+0,0590 (+0,0656)` | `3,86` | `129.124,3` | `0,0237` | `1,14` | `0,2071` | `0,0617 [+0,0188]` | `0,9062` | `92,2%` [100 / 76,9 / 95,7 / 93,3] | `172 / 196` |
| `Gen 5 v4.1` | `25,37` | `+0,0107` | `+0,0296` | `+0,0914 (+0,1337)` | `3,84` | `59.033,1` | `0,0233` | `1,50` | **`0,1660`** | **`0,0666 [-0,0193]`** | **`0,9071`** | `89,1%` [100 / 72,2 / 92,3 / 95,2] | `174 / 237` |
| `SIMP_cont` (*baseline*) | — | `+0,5092` | `+0,5092` | — | `13,51` | `459,7` | — | — | — | — | — | — | — |
| `SIMP_bin` ($>0{,}5$) | — | `-0,8253` | `-0,8253` | — | `11,98` | `71.083,8` | `0,4453` | `50,19` | — | — | — | `1/6` | — |
| `BESO 3D iso-V` | — | `+0,6074` | — | `+0,5845` | `13,45` | `241,8` | `0,3967` | `54,67` | — | — | — | — | — |
| `BESO 3D Pareto` | — | **`+0,6235`** | — | **`+0,6128`** | `11,03` | `299,0` | **`0,3844`** | **`60,78`** | — | — | — | — | — |

Os resultados exibem uma dissociação nítida entre o **aprendizado físico/curricular** e o **desempenho geométrico canônico**:

1. **Calibração física bem-sucedida (`8,0×`):** Em `S1–S6`, cenários mantidos rigorosamente fora da distribuição de auto-jogo (*held-out* OOD), o erro médio absoluto na predição de rigidez logarítmica $\log_{10}(C)$ despencou de `1,3272` (`Gate 0`) para `0,1660` (`Gen 5`), redução de **`8,00×`**. Simultaneamente, o `Value Head MAE` caiu de `0,5211` (viés otimista extremo $+0{,}5211$) para `0,0666` (viés $-0{,}0193$, praticamente calibrado a zero), sem esquecimento catastrófico (`Val Warmup Blueprint Dice` permaneceu entre `0,9062` e `0,9092`, contra `0,9081` inicial).
2. **Generalização curricular em 4 Tiers (`76,6% → 92,2%`):** A taxa global de conexão na Fase 1 subiu continuamente até `92,2%` na `Gen 4`, atingindo `100%` no `Tier 0`, `92,3%–95,7%` no `Tier 2` e `93,3%–95,2%` em resoluções inéditas (`Tier 3`). Na suíte OOD `G1–G4`, a rede conectou `4/4` cenários em todas as gerações (`Gen 2` atingiu `+0,1062` final e `+0,1471` pico; `Gen 5` fechou com `+0,0914` final e `+0,1337` pico).
3. **Estagnação estrutural em `S1–S6`:** Apesar da rede neural calibrada, o escore canônico médio estagnou abaixo de `+0,02` (`Gen 5 Final +0,0107`, `Best +0,0296`) — ainda distante de `SIMP_cont` (`+0,5092`) e `BESO 3D Pareto` (`+0,6235`). Além disso, em todas as 5 gerações, a avaliação estendida (`60 × 4` ações na Fase 2) produziu **números idênticos** aos da avaliação padrão (`30 × 8`).

![Evolução em 5 Gerações do Stage 6 v4.1](figures/fig_st6_01_evolution_5gens.png)

### 1.3 Desagregação por Cenário na `Gen 5 v4.1` vs. `SIMP` e `BESO 3D`

| Cenário | Suíte | Encerramento `Gen 5` | `Gen 5` V (%) | `Gen 5` C (J) | `Gen 5` $I_y$ | `Gen 5` Oco (%) | `Gen 5` Score (Best) | `Gen 5` ADD / REM | `BESO Pareto` V (%) | `BESO Pareto` C (J) | `BESO Pareto` $I_y$ | `BESO Pareto` Oco (%) | `BESO Pareto` Score |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_cantilever_long_center` | Canônica | `CYCLE_DETECTED` | `4,35` | `73.798,2` | `0,0069` | `4,5` | `-0,0625 (-0,0585)` | `32 / 52` | `12,83` | `289,6` | `0,4620` | `65,2` | `+0,5676` |
| `S2_cantilever_tip_bottom` | Canônica | `CYCLE_DETECTED` | `5,26` | `27.426,8` | `0,0610` | `0,6` | `+0,0651 (+0,0668)` | `36 / 32` | `13,02` | `381,1` | `0,3866` | `61,3` | `+0,5210` |
| `S3_cantilever_midspan_top` | Canônica | `REWARD_CONVERGENCE` | `3,72` | `21.813,8` | `0,0410` | `0,0` | `+0,1182 (+0,1563)` | `49 / 47` | `10,85` | `162,9` | `0,3745` | `54,3` | `+0,7046` |
| `S4_rail_xy_center` | Canônica | `CYCLE_DETECTED` | `3,68` | `127.339,8` | `0,0057` | `1,8` | `-0,1287 (-0,1272)` | `60 / 48` | `11,54` | `471,5` | `0,4069` | `62,3` | `+0,5259` |
| `S5_rail_xy_3d_eccentric` | Canônica | `REWARD_CONVERGENCE` | `3,47` | `77.862,1` | `0,0178` | `0,0` | `-0,0486 (-0,0309)` | `34 / 46` | `9,91` | `364,8` | `0,4019` | `63,5` | `+0,6056` |
| `S6_short_deep_clamp` | Canônica | `CYCLE_DETECTED` | `2,56` | `25.958,0` | `0,0072` | `2,0` | `+0,1208 (+0,1712)` | `36 / 24` | `8,04` | `124,3` | `0,2748` | `58,1` | `+0,8160` |
| `G1_dual_pad_angled` | OOD | `REWARD_CONVERGENCE` | `5,89` | `8.699,8` | `0,1704` | `51,5` | `+0,2239 (+0,3873)` | `60 / 36` | `16,99` | `203,0` | `0,4014` | `53,8` | `+0,5176` |
| `G2_bridge_mbb` | OOD | `CYCLE_DETECTED` | `6,26` | `2.133,6` | `0,2600` | `7,4` | `+0,4283 (+0,4320)` | `22 / 114` | `13,23` | `50,2` | `0,4812` | `54,3` | `+0,8192` |
| `G3_keepout_window` | OOD | `MCTS_STOP` | `10,96` | `81.694,9` | `0,0805` | `23,4` | `-0,2433 (-0,2427)` | `72 / 36` | `12,97` | `601,8` | `0,3456` | `60,5` | `+0,4529` |
| `G4_thick_3d_48x24x12` | OOD | `CYCLE_DETECTED` | `3,76` | `57.771,6` | `0,0140` | `0,0` | `-0,0433 (-0,0416)` | `50 / 40` | `10,45` | `231,0` | `0,4123` | `49,0` | `+0,6616` |

> *Observação:* Embora o `BESO 3D Pareto` atinja `C = 299,0 J` em `S1–S6` usando $V = 11{,}03\%$ e `SIMP_bin` colapse por desconexão em `5/6` cenários (`S1–S5`), a `Gen 5` só produziu geometrias trianguladas ou ocas quando as próprias condições de contorno forçaram afastamento vertical (`G1` com dupla aba e `G2` ponte bi-apoiada em arco). Quando o engaste é contínuo na face esquerda (`S1`, `S4`, `S6`, `G4`), a rede estabiliza barras horizontais coladas ao eixo neutro com $I_y$ entre `0,0057` e `0,0072`.

![Comparação Geométrica 3D: Stage 6 v4.1 Gen 5 vs. BESO 3D Pareto](figures/fig_st6_03_geometry_beso_vs_gen5.png)

---

## Parte II — Autópsia Mecanística em Quatro Níveis do Platô Geométrico

A investigação sobre os arquivos `stage6_audit_summary.json` (14.958 passos em auto-jogo) e `stage6_p2_transitions.json` (618 transições únicas de Fase 2 em avaliação) demonstra que o teto canônico da `v4.1` não decorre de falta de capacidade neural, mas de quatro travas algorítmicas acopladas que confinam a busca abaixo da zona eficiente de inércia.

### 2.1 Física de Primeira Ordem: Colapso Cúbico de Inércia ($I_y \propto h^3$)

Pela teoria elementar de flexão de vigas (Euler–Bernoulli / Timoshenko), a energia de deformação de uma viga engastada de vão $L$ sob carga transversal $P$ escala inversamente com a rigidez flexional $E I_y$:

$$
C = \mathbf{f}^\top \mathbf{u} \;\approx\; \frac{P^2 L^3}{3 E I_y} + \frac{P^2 L}{\kappa G A_{\text{cis}}}
\qquad \text{com} \qquad
I_y \;\propto\; \frac{b h^3}{12} \;\text{ (seção maciça)} \quad \text{ou} \quad A_{\text{banzo}}\left(\frac{H}{2}\right)^2 \;\text{ (treliça / caixa oca)}
$$

Em uma grade `64×32×8` com `BESO 3D Pareto`, duas barras diagonais afastadas até $y \in \{0, 31\}$ com vazio central de `65,2%` elevam a inércia normalizada para $I_y = 0{,}4620$ (`S1`), mantendo a *compliance* em `289,6 J`. Já na `Gen 5 v4.1`, a Fase 1 conecta apoio à carga ao longo da linha mais curta ($y \approx 16$, em apenas `13–27` passos), entregando à entrada da Fase 2 uma tira fina e maciça ($V \approx 2{,}54\%\text{–}4{,}49\%$, $h \approx 3\text{–}5$ *voxels*, `hollow = 0–4,5%`, $I_y = 0{,}0069$ em `S1`). Como $(0{,}4620 / 0{,}0069) \approx 67\times$ somado à menor área de cisalhamento, a *compliance* dispara para `73.798,2 J` — um fator de **`255×`**, correspondente a $\Delta\log_{10} C = +2{,}41$, que subtrai `-0,842` pontos do componente $S_C(C)$.

### 2.2 Poda Forçada (`remove_prior_floor = 0,25`) e Estrangulamento de Pescoço

Na `Stage 6 v4.1`, `PHASE2_V41_CONFIG` fixa `remove_prior_floor = 0.25` e `action_batch_size = 8..16` independentemente do volume atual. Por consequência, a função `expand_macro` sempre injeta macro-ações puras `REM` (`-16` ou `-8` *voxels*) com pelo menos `25%` de massa de probabilidade na raiz — até mesmo quando a peça já possui seção subcrítica!

Três trajetórias reais extraídas do banco `eval_gen1..5.db` expõem o mecanismo exato desse colapso local:

1. **Estrangulamento de Pescoço (`Gen 4 S1`, `V = 4,49%`):** No passo `23`, a cantilever tinha $C = 52.537{,}8\,\text{J}$ e $R_{\text{FEM}} = -0{,}0145$. Após dois cortes `+0/-16` e um `+0/-8` (`p26 → p27`, $V = 4{,}39\% \to 4{,}30\%$), apenas `8` *voxels* removidos estrangularam a alma próxima ao apoio: a *compliance* saltou **`12,1×` em um único passo** ($68.626{,}1 \to 637.628{,}3\,\text{J}$) e a recompensa caiu `ΔR = -0,3364` (`-0,0526 → -0,3890`), enquanto a predição $V_{\text{net}}$ estagnou em `-0,0745`.
2. **Agressão em Volume Ultra-Baixo (`Gen 5 S6`, `V = 2,54%`):** Na entrada da Fase 2 (passo `13`), com apenas `2,54%` de massa sólida e $R_{\text{FEM}} = +0{,}1712$, a primeira decisão selecionada pelo MCTS foi `+0/-16` (`V = 2,44%`, $C: 21.349{,}0 \to 25.463{,}1\,\text{J}$), seguido de um corte `-8` no passo `15` que levou $C$ para `35.963,2 J` ($R_{\text{FEM}} = +0{,}0932$).
3. **Degradação Pós-Pico em OOD (`Gen 5 G1`, `V = 5,87% → 5,89%`):** A rede construiu corretamente duas abas anguladas em `G1`, realizando `3× ADD/SWAP` nos passos `32–35` até atingir o pico **`R_FEM = +0,3873`** (`C = 2.979,5 J`). No passo seguinte (`p35 → p36`), um único corte `-8` elevou $C$ em `+19,7%` (`2.979,5 → 3.565,3 J`), desencadeando uma cascata que degradou a rigidez em **`2,92×`** (`2.979,5 → 8.699,8 J`, final `+0,2239`).

Por outro lado, a trajetória de `Gen 5 G2_bridge_mbb` fornece uma **prova empírica positiva** de que a política espacial aprendeu o movimento estrutural correto quando não é sabotada por remoção pura: nos passos `35` e `36`, dois movimentos consecutivos `SWAP (+8/-8)` **com volume estritamente constante (`V = 6,84%`)** reduziram a *compliance* em **`-16,7%`** (`2.275,0 → 1.894,3 J`, subindo $R_{\text{FEM}}$ para `+0,4320`). Logo em seguida (passos `37–40`), quatro cortes `-16` sucessivos cortaram massa crítica de volta para `6,45%` e elevaram $C$ novamente acima de `2.100 J`.

### 2.3 Ponto Cego dos Probes SED (`V < 5,5%`) e Unidirecionalidade

Para ensinar a Fase 2 por imitação contrafactual, `runner.py` dispara *probes* FEM baseados na densidade de energia de deformação (`SED`, *strain energy density*). Na `v4.1`, porém, duas restrições anulavam esse sinal justamente na região crítica:
- A trava `p2_remove_probe_min_vol = 0.055` impedia qualquer *probe* quando $V < 5{,}5\%$. Auditar todos os `4.635` passos conectados de Fase 2 coletados entre a `Gen 1` e a `Gen 5` revela que **`2.226` passos (`48,0%` do total)** — com pico de `74,3%` na `Gen 2` — e **`100%` dos episódios `S1–S6`** ocorreram abaixo de `V = 5,5%` (menor volume já sondado em 320 jogos: `5,505%`).
- Mesmo quando disparados ($V \ge 5{,}5\%$), o modo aleatório escolhia entre remoção pura (100% `REM`) ou troca `50/50`, sem jamais existir um modo **`100% ADD`** orientado pelas fibras externas de alta densidade de energia para espessar banzos e abrir almas oco-treliçadas.

### 2.4 Limite de Lote e Ciclos `ADD/REM` de Ordem 2 (`CYCLE_DETECTED`)

Na transição de saída da Fase 1 em `S1–S6` ($V_0 \approx 2{,}5\%\text{–}5{,}3\%$), o teto de lote `max_k = 16` e o decaimento rápido para `8 → 4 → 2` impedem fisicamente alcançar a faixa Pareto do BESO (`10,5%–13,5%`): mesmo se 100% dos `30` passos canônicos fossem adições puras `+16`, o volume final máximo seria $4{,}0\% + 30 \times (16/16.384) = 6{,}93\%$. Em paralelo, como a seleção na raiz escolhia a aresta mais visitada sem vetar estados já visitados no histórico recente, o MCTS alternava ciclos `+16/-16` ou `+8/-8`, encerrando **`4/6` cenários canônicos por `CYCLE_DETECTED`** entre 7 e 13 passos de Fase 2 (razão exata pela qual `Eval Extended 60×4` foi numericamente idêntica a `30×8` em todas as 5 gerações).

![Autópsia Mecanística em Trajetórias Reais do Stage 6 v4.1](figures/fig_st6_02_mechanistic_autopsy_trajectories.png)

---

## Parte III — Engenharia Algorítmica da `Stage 6 v4.2`

Com a causa-raiz isolada nos dados e no código-fonte, a arquitetura `Stage 6 v4.2` (branch `feat/stage6-v42-expansion`, *commit* `1f26ff5`) preserva integralmente os pesos treinados (`Phys-UViT 3D`) e o núcleo científico (`alphabuilder/src/`), corrigindo o algoritmo de controle da Fase 2 em quatro módulos ortogonais.

### 3.1 Expansão Macro Sensível ao Volume (`node.py` e `engine.py`)

O conceito oriundo de otimização discreta e busca em árvore é simples: em vez de aplicar uma taxa constante de remoção em qualquer esbeltez (*blind pruning*), a expansão de macro-ações passa a ser condicionada à fração volumétrica corrente $V$:

$$
\text{Modo Fase 2}(V) =
\begin{cases}
\text{Expansão Direcionada }(V < 8{,}0\%): & \texttt{REM pura bloqueada},\; w_{\text{ADD}} = 0{,}78,\; w_{\text{GROW\_SWAP}} = 0{,}22 \\
\text{Rampa de Transição }(8{,}0\% \le V < 10{,}5\%): & \text{piso}_{\text{REM}}(V) = 0{,}25 \cdot \dfrac{V - 0{,}080}{0{,}025},\; \texttt{ADD/REM/SWAP ativos} \\
\text{Regime Pareto }(V \ge 10{,}5\%): & \text{piso}_{\text{REM}} = 0{,}25,\; \text{escultura bidirecional padrão}
\end{cases}
$$

No regime de baixa inércia ($V < 8{,}0\%$), o algoritmo bloqueia completamente cortes puros (`allow_pure_rem = False`) e converte os candidatos de troca em **`GROW_SWAP` com saldo positivo de massa** ($k_{\text{rem}} = \max(1, \lfloor K/4 \rfloor)$, $k_{\text{add}} = K - k_{\text{rem}}$), combinados a vieses geométricos explícitos para fibras superiores, inferiores e externas em `expand_macro` (`+1,6` e `+1,4` em log-prioridade). A agenda em lote (`PHASE2_V42_CONFIG`) escala com o volume do domínio pela lei cúbica $(|\Omega| / 16.384)^{1/3}$, assumindo `(48, 32, 16, 8, 4)` na malha `64×32×8`. Ao contrário do teto de `+16` da `v4.1` (`6,93%`), o degrau `+48 → +36 (GROW_SWAP)` ultrapassa a fronteira `V ≥ 10,5%` no passo `25` dentro do orçamento padrão de `30` passos.

### 3.2 Probes SED Adaptativos e Bidirecionais (`p2_control.py` e `runner.py`)

Na mecânica computacional, a densidade de energia de deformação local $e(\mathbf{x}) = \frac{1}{2}\boldsymbol{\sigma}(\mathbf{x}):\boldsymbol{\varepsilon}(\mathbf{x})$ atua como gradiente topológico contínuo de primeira ordem: adicionar material adjacente às zonas de maior $e(\mathbf{x})$ (via dilatação morfológica 3D `ndimage.maximum_filter(sed_map, size=3)`) reforça diretamente os caminhos de carga mais solicitados. A função `select_sed_probe_mode` reduz o limite inferior de sondagem para `eff_probe_min_vol = 0.015` (`1,5%`, eliminando o ponto cego de `48,0%`) e adapta o equilíbrio remoção/adição em quatro faixas:

- **$V < 8{,}0\%$ (`sed_expand_topk`):** `0% REM / 100% ADD` nos *voxels* vizinhos ao máximo de SED.
- **$8{,}0\% \le V < 10{,}5\%$ (`sed_grow_swap_topk`):** `25% REM` (mínimo SED) / `75% ADD` (máximo SED).
- **$10{,}5\% \le V \le 14{,}5\%$ (`sed_hybrid_topk`):** `50% REM / 50% ADD` para troca isovolumétrica.
- **$V > 14{,}5\%$ (`sed_carve_topk`):** `66,7% REM / 33,3% ADD` para escultura de alívio estrutural.

### 3.3 Seleção Não-Cíclica na Raiz e Trava *Trust-Region* Anti-Estrangulamento

Para eliminar repetições cíclicas e impedir colapsos de seção antes que a mutação de estado seja confirmada, duas guardas fecham o ciclo da Fase 2:

1. **Seleção Não-Cíclica (`select_non_cycling_root_action`):** ordena os filhos da raiz por `(visit_count, mean_value)` e escolhe a primeira ação não-terminal cujo *hash* MD5 pós-ação não conste em `seen_p2_hashes`, evitando ciclos sem zerar desnecessariamente toda a árvore de busca.
2. **Guarda Física *Trust-Region* (`is_trust_region_accepted`):** avalia o candidato no solucionador FEM (`FastAMG`) **antes** de avançar o estado (reutilizando integralmente o resultado FEM no passo seguinte, com sobrecusto quase nulo quando aceito). Uma transição só é aceita se permanecer conectada, válida, sem colapso e satisfizer:

$$
R_{\text{cand}} \ge R_{\text{cur}} - 0{,}08
\qquad \text{e} \qquad
C_{\text{cand}} \le 1{,}80 \cdot C_{\text{cur}}
$$

(durante a janela de graça inicial com deslocamento acima de $u_{\lim}$, exige-se $R_{\text{cand}} \ge R_{\text{cur}} - 0{,}02$). Em `runner.py`, candidatos barrados pela *trust-region* têm seu estado descartado sem alterar a trajetória, mas são gravados em `fem_probes` com `probe_type = "rejected_throttle"`, alimentando a calibração da `Value Head` sobre precipícios de rigidez. No conjunto completo de `618` transições reais da `v4.1`, apenas `3` violaram esse critério — exatamente os três estrangulamentos puros `REM` abaixo de `4,5%` (`Gen 2 S6`: `2,19×`; `Gen 2 S1`: `5,25×`; `Gen 4 S1`: `9,29×`).

![Engenharia Algorítmica da Stage 6 v4.2 e Validação na Trava Trust-Region](figures/fig_st6_04_v42_control_and_trust_region.png)

### 3.4 Verificação Unitária Local (`pytest` e `ruff`)

Antes do envio ao ambiente Kaggle, a implementação `v4.2` foi validada localmente (branch `feat/stage6-v42-expansion`, `commit` `1f26ff5`):
- `pytest tests/unit/test_stage6_v42_upgrades.py -v`: **`5 passed in 0.64s`** (supressão de `REM` abaixo de `8%`, rampa linear `[8%, 10,5%]`, compatibilidade `v4.1`, `select_non_cycling_root_action`, quatro modos de *probe* SED bidirecional, predicado *trust-region* e busca MCTS em lote/sequencial sob `PHASE2_V42_CONFIG`).
- `ruff check` nos 7 arquivos alterados (`node.py`, `engine.py`, `p2_control.py`, `runner.py`, `evaluate_inference_scenarios.py`, `run_selfplay_pipeline.py`, `test_stage6_v42_upgrades.py`): zero violações.

---

## Parte IV — Validação Empírica (`v4.2 Smoke`) e Critérios Falsificáveis rumo ao `BESO 3D Pareto`

O kernel paralelo `gustavomello9600/alphabuilder-v4-2-stage-6-smoke` executou integralmente no ambiente Kaggle (`2 × Tesla T4`, branch `feat/stage6-v42-expansion @ 1f26ff5`), abrindo com `14 passed in 11.78s` na suíte unitária (`test_stage6_v41_upgrades.py` + `test_stage6_v42_upgrades.py`) sob `fast_amg` e completando `Gate 0A`, `Gate 0B` e duas gerações completas de auto-jogo (`5,863` GPU-h acumuladas, `48` jogos de auto-jogo, `2.294` passos e `471` *probes* FEM). Todos os bancos SQLite (`eval_gen1.db`, `eval_gen2.db`, `selfplay_gen1.db`, `selfplay_gen2.db`) passaram em `PRAGMA quick_check = ok`.

### 4.1 Desbloqueio Sem Retreino (`Gate 0A/0B`) e Saltos em `v4.2 Smoke Gen 1–2`

A Tabela 4 consolida a trajetória quantitativa completa da transição `v4.1 → Gate 0A/0B → v4.2 Smoke`:

| Etapa / Checkpoint | Config / Orçamento | Score `S1–S6` | Best `S1–S6` | `C_mean` [J] | `V` [%] | `I_y` | `hol` [%] | `log10(C)` MAE | `ValWU Dice` | Ciclos |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Gen 0 v4.0` (Stage 5) | `v4.0` (`30×8`) | `+0,0761` | `+0,0761` | `—` | `6,34%` | `0,0535` | `3,35%` | `—` | `0,9081` | `—` |
| `Gate 0 v4.1` | `v4.1` (`30×8`) | `+0,0146` | `+0,0314` | `—` | `4,21%` | `0,0243` | `1,30%` | `1,3300` | `0,9081` | `—` |
| `Gen 5 v4.1` (320 jogos) | `v4.1` (`30×8`) | `+0,0111` | `+0,0199` | `59.033,0` | `3,88%` | `0,0233` | `1,53%` | `0,1643` | `0,9071` | `5/6` |
| **`Gate 0A`** (`Gen 0 + v4.2`) | `v4.2` (`30×8`, 0 retreino) | `+0,0257` | `+0,0613` | `24.547,6` | `7,86%` | `0,0769` | `6,87%` | `1,0657` | `0,9081` | **`0/6`** |
| **`Gate 0B`** (`Gen 4 + v4.2`) | `v4.2` (`30×8`, 0 retreino) | **`+0,1752`** | `+0,1973` | `10.258,9` | `7,54%` | **`0,1094`** | `6,08%` | `0,2018` | `0,9062` | **`0/6`** |
| **`v4.2 Smoke Gen 1`** | `2,74 GPU-h` (`30×8`) | `+0,2191` | `+0,2518` | `7.865,9` | `7,88%` | `0,0749` | `5,13%` | `0,2312` | `0,9061` | **`0/6`** |
| **`v4.2 Smoke Gen 1`** | `2,74 GPU-h` (`Ext 48×4`) | `+0,2100` | `+0,2525` | `8.344,3` | `7,91%` | `0,0785` | `5,65%` | `—` | `0,9061` | **`0/6`** |
| **`v4.2 Smoke Gen 2`** | `5,86 GPU-h` (`30×8`) | **`+0,3569`** | `+0,3713` | **`3.833,6`** | `8,03%` | `0,0720` | `10,05%` | **`0,1614`** | **`0,9073`** | **`0/6`** |
| **`v4.2 Smoke Gen 2`** | `5,86 GPU-h` (`Ext 48×4`) | **`+0,3846`** | `+0,3876` | **`3.316,9`** | `8,13%` | `0,0872` | **`13,31%`** | `0,1649` | **`0,9073`** | **`0/6`** |
| `v4.2 Smoke Gen 2 (OOD)` | `G1–G4` (`30×8`) | **`+0,2196`** | `+0,2368` | `22.390,9` | `8,00%` | `0,1517` | `15,66%` | `0,1958` | `0,9073` | `—` |
| `SIMP continuo` | Otimizador clássico | `+0,5092` | `+0,5092` | `1.124,0` | `12,18%` | `—` | `—` | `—` | `—` | `—` |
| `BESO 3D Pareto` | Otimizador clássico | `+0,6235` | `+0,6235` | `279,3` | `11,76%` | `—` | `—` | `—` | `—` | `—` |

Quatro evidências mecanísticas emergem diretamente dessa tabela:

1. **Validação causal pura antes do retreino (`Gate 0B`):** aplicando apenas o controlador `v4.2` sobre os pesos congelados da `Gen 4 v4.1`, a média `S1–S6` saltou `+0,2115` (de `-0,0363` para `+0,1752`), as paradas por `CYCLE_DETECTED` caíram de `4/6` para **`0/6`**, e a inércia vertical normalizada $I_y$ multiplicou por **`4,70×`** frente à `Gen 5 v4.1` (`0,0233 → 0,1094`). Isso confirma empiricamente que o colapso da `v4.1` era majoritariamente estrutural-algorítmico, não degradação irreversível dos pesos.
2. **Aceleração contínua no auto-jogo (`Gen 1 → Gen 2`):** a conectividade dos episódios de auto-jogo subiu de `79,17%` na `Gen 1` (`T0=100%`, `T1=37,5%`) para **`95,83%`** na `Gen 2` (`T0=100%`, `T1=85,71%`, `T2=100%`), com taxa de adoção de *probes* SED de `93,1%` (`202/217`) na `Gen 1` e `79,0%` (`192/243`) na `Gen 2`, e `10` ativações da trava *trust-region* (`rejected_throttle`). A *compliance* média canônica caiu **`17,8×`** em relação à `Gen 5 v4.1` (`59.033,0 J → 3.316,9 J` em `Ext 48×4`).
3. **Preservação anti-esquecimento e calibração OOD intactas:** o `Val Warmup Blueprint Dice` permaneceu em **`0,9073`** (acima da própria `Gen 5 v4.1`), enquanto `log10(C) MAE` em `S1–S6` caiu para **`0,1614`** e `Value Head MAE` caiu para **`0,0563`** (com `OOD G1–G4` atingindo `Score = +0,2196`, frente a `+0,093` na `Gen 5 v4.1`).
4. **Abertura oca emergente:** a fração oca média `hollow_ratio_xy` saltou de `1,53%` (`Gen 5 v4.1`) para **`13,31%`** (`Gen 2 Ext`), superando `23%` em `S3` e `S6` e `44,0%` em `G1 OOD`.

![Validação Empírica Stage 6 v4.2 Smoke](figures/fig_st6_05_v42_smoke_validation.png)

### 4.2 Desempenho por Cenário Canônico e OOD Frente ao `BESO 3D Pareto`

A Tabela 5 detalha a evolução cenário a cenário entre `Gen 5 v4.1`, `v4.2 Smoke Gen 2 (Ext 48×4 / OOD)` e `BESO 3D Pareto`:

| Cenário | `Gen 5 v4.1` Score (`C` [J]) | `v4.2 Gen 2` Score (`C` [J]) | Ganho em `C` | `v4.2` `V` [%] / `I_y` / `hol` | `BESO 3D Pareto` Score (`C` [J]) |
|---|---:|---:|---:|---|---:|
| `S1_cantilever_long_center` | `-0,0618` (`73.798,0`) | **`+0,2442`** (`5.204,1`) | **`14×`** | `8,20%` / `0,0346` / `0,6%` | `+0,5682` (`290,3`) |
| `S2_cantilever_tip_bottom` | `-0,0655` (`27.513,2`) | **`+0,2741`** (`4.343,7`) | **`6×`** | `8,11%` / `0,1099` / `17,6%` | `+0,5458` (`376,7`) |
| `S3_cantilever_midspan_top` | `+0,1179` (`21.814,2`) | **`+0,5408`** (`751,3`) | **`29×`** | `8,11%` / `0,1196` / `23,0%` | `+0,7054` (`163,4`) |
| `S4_rail_xy_center` | `-0,0573` (`125.134,5`) | **`+0,2209`** (`6.263,7`) | **`20×`** | `8,01%` / `0,0600` / `9,0%` | `+0,4920` (`468,9`) |
| `S5_rail_xy_3d_eccentric` | `+0,0126` (`76.980,7`) | **`+0,3250`** (`3.083,3`) | **`25×`** | `8,15%` / `0,0402` / `6,4%` | `+0,6136` (`359,0`) |
| `S6_short_deep_clamp` | `+0,1208` (`25.957,7`) | **`+0,7026`** (`255,0`) | **`102×`** | `8,20%` / `0,1588` / `23,3%` | `+0,8162` (`124,0`) |
| `G1_dual_pad_angled` (OOD) | `+0,224` (`8.700,4`) | **`+0,4194`** (`1.716,4`) | **`5×`** | `7,94%` / `0,2028` / `44,0%` | `+0,518` (`203,3`) |
| `G2_off_center_load_z` (OOD) | `+0,247` (`5.469,4`) | **`+0,4913`** (`1.040,5`) | **`5×`** | `8,11%` / `0,2524` / `0,0%` | `+0,664` (`124,2`) |
| `G3_torsion_couple_y` (OOD) | `-0,116` (`66.774,0`) | `-0,1590` (`76.562,5`) | `0,9×` | `7,98%` / `0,0917` / `18,3%` | `+0,491` (`374,9`) |
| `G4_double_load_arch` (OOD) | `+0,015` (`34.725,4`) | **`+0,1266`** (`10.244,4`) | **`3,4×`** | `7,99%` / `0,0598` / `0,3%` | `+0,331` (`781,1`) |

Destaca-se `S6_short_deep_clamp`, onde a `v4.2 Smoke Gen 2` atingiu **`+0,7026`** (`255,0 J`, redução de **`102×`** em *compliance*), superando o próprio `SIMP continuo` (`+0,6839`) já na segunda geração do *smoke*. A Figura 6 compara visualmente as projeções `XY` e seções `YZ` entre `Gen 5 v4.1`, `v4.2 Smoke Gen 2` e `BESO 3D Pareto`, evidenciando a transição de vigas esbeltas maciças (`V ≈ 2,6%–4,4%`) para seções expandidas e abertas em treliça (`V ≈ 8,0%–8,2%`).

![Evolução Geométrica 3D: Gen 5 v4.1 vs. v4.2 Smoke Gen 2 vs. BESO 3D Pareto](figures/fig_st6_06_geometry_v42_vs_beso.png)

### 4.3 Veredito Falsificável (`GO`) e Diagnóstico da Nova Fronteira `V ≈ 8,0%`

Todos os critérios objetivos de decisão definidos a priori foram superados com ampla margem:

1. **Verificação mecanística sem retreino (`Gate 0B`):** ciclos reduzidos de `4/6` para `0/6`, `trust_rejects` ativo (`rej=1` em `S6`), volume médio elevado para `7,54% > 6,5%` e $I_y = 0,1094$ (`4,70×` vs `Gen 5 v4.1`). → **APROVADO.**
2. **Critério de promoção para `v4.2 Full`:** `Score(S1–S6) = +0,3569` (`30×8`) / `+0,3846` (`Ext`) vs. meta `≥ +0,20`; queda de `15,4×` / `17,8×` em `C_mean` vs. meta `≥ 5×`; `log10(C) OOD MAE = 0,1614` (e `0,1958` em `G1–G4`) vs. meta `≤ 0,25`; `Val Warmup Blueprint Dice = 0,9073` vs. meta `≥ 0,895`. → **VEREDITO: `GO` PARA `v4.2 FULL`.**

**Diagnóstico de segunda ordem para o `v4.2 Full`:** a análise conjunta da Figura 5C e da Tabela 5 revela por que a `v4.2 Smoke Gen 2` ainda ficou aquém do `BESO 3D Pareto` em vigas longas (`S1`, `S4`, `S5`) e em torção (`G3`): todas as trajetórias de `Gen 1`, `Gen 2` e `OOD` estacionaram precisamente na faixa **`V = 7,81%–8,20%`** (média `Ext = 8,13%`). O motivo é geométrico-algorítmico: ao cruzar `remove_min_vol_frac = 0,080` vindo de cima, o controlador reabilita cortes `REM` puros, e o critério legado de parada `MCTS_STOP` encerra o episódio antes que a busca atravesse até a banda ótima do `BESO 3D Pareto` (`V = 10,5%–13,5%`, onde `I_y` salta para `0,37–0,46`).

**Protocolo de Retomada Definido (`v4.2 Full`):** em vez de reiniciar a partir da `v4.1`, a campanha completa `v4.2 Full` **retomará diretamente do checkpoint `v42_phys_uvit_selfplay_gen2.pt`** (preservando os pesos já calibrados nos *probes* SED e na geometria `V ≈ 8%`), elevando a banda protetora de volume em Fase 2 para **`remove_min_vol_frac: 0,080 → 0,105`** e **`remove_floor_vol_frac: 0,105 → 0,130`**, além de suprimir `MCTS_STOP` precoce abaixo de `V = 10%`. Essa calibração direta alinha a zona de transição do controlador exatamente ao corredor de Pareto do `BESO 3D`.
