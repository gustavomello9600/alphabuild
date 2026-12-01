# Diagnóstico Causal e Tese de Superação do BESO 3D: Análise Mecanística do Platô v4.1–v4.3, Prova Construtiva de Existência em DOLFINx e Arquitetura v4.4/v5.0 para Aprovação

**Projeto:** AlphaBuilder (Otimização Topológica Estrutural 3D via Deep Learning + MCTS)  
**Redes e Solvers Auditados:** `Phys-UViT 3D` (`4.913.838` parâmetros base), `BESO 3D` Soft-Kill, `SIMP` Contínuo/Binário, `DOLFINx 0.10.0` (`FEniCSx`)  
**Domínios:** Suíte Canônica `S1–S6` (`64×32×8`) e Suíte Fora da Distribuição `OOD G1–G4` (`G4` em `48×24×12`)  
**Artefatos de Referência:** `data/analysis/beso_optimality_gap_audit.json`, `data/analysis/v43_campaign_metrics.json`, `data/kaggle_stage/stage6_v42_full_audit.json`, `scripts/study_viz_standard.py`  
**Data:** 2026-12-01  

---

## Nota Metodológica: Separação entre Evidências Medidas e Projeções Modeladas

> **Escopo factual deste documento:** Todos os desempenhos de `Stage 5C` (`Gen 0`), `v4.1`, `v4.2` (`Smoke Gen 1–2`, `Gate 0C`, `Full Gen 3–7`), `v4.3 SED` (`Gate 0D`, `Gen 6–8` completas com encerramento limpo pelo `WALL GUARD` antes da `Gen 9`), `SIMP`, `BESO 3D` (`iso-V` e `Pareto`) e a prova construtiva de existência em `DOLFINx 0.10.0` (10/10 cenários em `data/analysis/beso_optimality_gap_audit.json`) são **medições empíricas diretas** obtidas a partir dos bancos SQLite, logs de execução e solucionador de elementos finitos do repositório. As faixas propostas para `v4.4 / v5.0` (`Gate A*`, `Gate B*` e orçamento de ~26 chamadas FEM) são **projeções de engenharia condicionadas** à validação sem retreinamento no `Gate A` local antes de qualquer alocação de GPU no Kaggle.

---

## Parte I — Diagnóstico Causal do Platô (`v4.1 → v4.2 → v4.3`) Frente ao BESO 3D

### 1.1 Trajetória Empírica Global e Estagnação em Banda de Viga Maciça

Ao longo de três gerações arquiteturais do controlador de auto-jogo (*self-play* no estilo *AlphaZero*, conforme Silver et al., 2017; 2018) acoplado à rede tridimensional `Phys-UViT 3D` (Hatamizadeh et al., 2022; Project MONAI, 2025), o sistema saiu de um regime geometricamente desconexo ou hiper-esbelto (`Stage 5C Gen 0` com escore médio `+0,0762` em `S1–S6` e `v4.1 Gen 5` com `+0,0107` e volume médio $V = 3{,}84\%$) para atingir rapidamente estruturas contínuas e conectadas em torno de $V \approx 10{,}6\%$–$14{,}0\%$ e recompensa composta $R \in [+0{,}385,\; +0{,}457]$. Contudo, após cruzar $+0{,}4381$ na `v4.2 Full Gen 7`, três gerações completas com injeção de densidade de energia de deformação (`v4.3 SED Gen 6–8`, culminando em `39,91 GPU-h`) mantiveram o desempenho estritamente confinado na mesma banda de equilíbrio ($+0{,}4240$ a $+0{,}4568$).

| Etapa / Checkpoint | Suíte Canônica `S1–S6` ($R$) | `OOD G1–G4` ($R$) | $\bar{V}$ Canônico (%) | $\bar{C}$ Canônico [J] | Fração Oca `hol` (%) | Conectividade OOD | Observação Mecânica Central |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Stage 5C` (`Gen 0`) | `+0,0762` | — | `7,67` | `23.645,8` | — | — | Fios delgados da Fase 1; alta compliance |
| `v4.1 Gen 5` (`30×8`) | `+0,0107` | `+0,0914` | `3,84` | `59.033,1` | `1,5` | — | Banda volumétrica subdimensionada ($V < 4\%$) |
| `v4.2 Smoke Gen 2` | `+0,3846` | `+0,2196` | `8,13` | `3.316,9` | `13,3` | — | Início de redução em compliance via expansão |
| `Gate 0C` (`Gen 2 + 10,5%`) | `+0,3882` | — | `10,42` | `1.880,1` | `5,9` | — | Ganho imediato de $1{,}76\times$ sem retreino |
| `v4.2 Full Gen 5` | `+0,3779` | **`+0,3687`** | `10,65` | `3.389,9` | `4,5` | `4/4` | Melhor marca `OOD` em `v4.2`; pico em `G1` (`+0,5310`) e `G2` (`+0,5609`) |
| `v4.2 Full Gen 7` | **`+0,4381`** | `-0,1010` | `10,60` | `1.568,6` | `7,7` | `3/4` | Colapso em `G2` na Fase 1 (`-1,0000`); `S1/S2/S4/S5` com `hol <= 1%` |
| `v4.3 Gate 0D` (`SED`, 0 retreino) | `+0,4358` | `+0,3618` | `12,80` | `945,8` | `1,0` | **`4/4`** | Recupera `4/4` em `OOD`; queda de `hol` em `S1–S6` |
| `v4.3 SED Gen 6` | `+0,4450` | `+0,3458` | `14,01` | `816,1` | `0,3` | **`4/4`** | Maior $V$ médio (`14,01%`) empurra $C$ para `816,1 J`, mas `S1–S5` fecham `0%` ocos |
| `v4.3 SED Gen 7` | `+0,4240` | `+0,3588` | `12,17` | `1.097,9` | `0,3` | **`4/4`** | `S1–S5` todos com `hol = 0,0%`; `G3 = +0,077` trava em `21` passos P2 |
| `v4.3 SED Gen 8` (`WALL GUARD`) | **`+0,4568`** | **`+0,3729`** | `11,67` | `964,1` | `1,5` | **`4/4`** | `logC_MAE=0,0911`, `Dice=0,908`, `Iy=0,0863`; encerrou limpo antes da `Gen 9` (`~5,16h` GPU salvas) |
| `SIMP contínuo` (`S1–S6`) | `+0,5092` | — | `13,51` | `459,7` | — | `6/6` | Solução contínua (degrada para `-0,8253` ao binarizar $>0{,}5$) |
| `BESO 3D iso-V` | `+0,6074` | `+0,5845` | `13,45` | `241,8` | `54,7` | `6/6` e `4/4` | Treliças ocas com $I_y = 0{,}3967$ (`S1–S6`) e `0,3709` (`OOD`) |
| `BESO 3D Pareto` | **`+0,6235`** | **`+0,6128`** | `11,03` | `299,0` | **`60,8`** | `6/6` e `4/4` | Referência discreta principal; $I_y = 0{,}3844$ (`S1–S6`) e `0,4101` (`OOD`) |
| `Super-BESO DOLFINx` (Track A/B) | **`+0,6486`** | **`+0,6524`** | `11,01` | `245,1` | `58,5` | `6/6` e `4/4` | Prova construtiva em malha idêntica; $-15{,}73\%$ global em $C$ a iso-V |

![Diagnóstico global da campanha e paisagem exata da recompensa v3.3 frente às fronteiras de viga maciça e treliça oca.](figures/fig_beso_atk_01_campaign_plateau_and_reward_kkt.png)

A Figura 1 sintetiza o fenômeno central: **o platô em $+0{,}41$ a $+0{,}457$ não decorre de falta de precisão da rede neural**, mas sim do aprisionamento da busca em uma bacia topológica distinta da ótima. Na `v4.3 Gen 8`, a rede atingiu excelente calibração física (`logC_MAE = 0,0911` em `30×8` e `ValWU Dice = 0,908`) com `95,0%` de conectividade na coleta e `4/4` conectados em `OOD` (`+0,3729`), porém `S1–S6 Ext` encerrou todos os `6/6` cenários por `REWARD_CONVERGENCE` com média de `+0,4568`, momento de inércia flexional $I_y = 0{,}0863$ e apenas `1,5%` de fração oca (`S1`, `S2` e `S4` com `0,0%`). Quando observados no plano $(V, C)$ sobre as isolinhas exatas de $R_{\text{FEM}}(C, V)$ (Painel B), `v4.2 Gen 7` ($10{,}60\%$, $1{.}568{,}6\,\text{J}$), `v4.3 Gen 8` ($11{,}67\%$, $964{,}1\,\text{J}$) e `v4.3 Gen 6` ($14{,}01\%$, $816{,}1\,\text{J}$) permanecem sobre a **mesma fronteira empírica de vigas maciças** (`hol <= 8%`). Superar `+0,50` e alcançar `+0,62–+0,65` exige um **salto transversal entre fronteiras topológicas**: reduzir $C$ de `5×` a `6×` no *mesmo* volume $V \approx 11\%$–$13\%$ migrando para treliças ocas ($I_y = 0{,}38$–$0{,}46$).

### 1.2 Análise KKT Exata da Função Objetivo v3.3 e Saturação de Compliance

Para engenheiros estruturais acostumados à minimização clássica de *compliance* sujeita a uma restrição fixa de volume ($V \le V_{\text{lim}}$) (Bendsøe & Sigmund, 2003), e para projetistas de Aprendizado por Reforço acostumados a funções de recompensa escalares, a formulação exata de `alphabuilder/src/logic/selfplay/reward.py` impõe uma geometria analítica decisiva. Sejam $C$ a *compliance* (energia de deformação externa em Joules) e $V \in (0, 1]$ a fração volumétrica sólida. No domínio ativo conectado e com deslocamento admissível ($u_{\max} \le 128{.}000{,}0$ e $n_{\text{ilhas}} = 1$), a recompensa física é a soma exata de dois termos saturáveis:

$$S_C(C) = \operatorname{clip}\!\Bigl(1{,}15 - 0{,}35\,(\log_{10} C - 1),\; -0{,}60,\; +0{,}90\Bigr)$$

$$S_V(V) = \operatorname{clip}\!\Bigl(2{,}5\,(0{,}10 - V),\; -0{,}60,\; +0{,}30\Bigr)$$

$$R_{\text{FEM}}(C, V) = \operatorname{clip}\!\Bigl(S_C(C) + S_V(V),\; -1{,}0,\; +1{,}0\Bigr)$$

Duas propriedades matemáticas governam o limite alcançável por qualquer otimizador:

1. **Piso de saturação de *compliance* ($c_{\text{sat}}$):** a parcela $S_C(C)$ atinge seu teto máximo $+0{,}90$ quando $1{,}15 - 0{,}35(\log_{10} C - 1) = 0{,}90$, isto é, $\log_{10} C = 12/7$:
   $$c_{\text{sat}} = 10^{12/7} \approx 51{,}7947\,\text{J}$$
   Para qualquer estrutura com $C \le c_{\text{sat}}$, ganhos adicionais de rigidez geram **retorno nulo na recompensa** ($\partial R_{\text{FEM}} / \partial C = 0$). É precisamente o que ocorre na ponte `G2_bridge_mbb`: o `BESO 3D Pareto` obtém $C = 50{,}2\,\text{J} < c_{\text{sat}}$ com $V = 13{,}23\%$ ($R = +0{,}8192$). Ao esculpir massa supérflua até $V = 10{,}53\%$ mantendo $C = 51{,}4\,\text{J} < c_{\text{sat}}$, a recompensa salta imediatamente para $+0{,}8868$ ($\Delta R = +0{,}0676$).

2. **Balanço marginal de Karush–Kuhn–Tucker (KKT) para $V \ge 0{,}10$ e $C > c_{\text{sat}}$:** escrevendo $\log_{10} C = \ln C / \ln 10$, a constante logarítmica marginal vale $k_c = 0{,}35 / \ln 10 \approx 0{,}152003$. Definindo a elasticidade local de rigidez estrutural da topologia como $p \equiv -\frac{V}{C}\frac{\partial C}{\partial V} > 0$ (quantos por cento $C$ cai para cada $1\%$ de acréscimo de massa na forma corrente), a condição estacionária $\partial R_{\text{FEM}} / \partial V = 0$ reduz-se a:
   $$\frac{\partial R_{\text{FEM}}}{\partial V} = -k_c \frac{1}{C}\frac{\partial C}{\partial V} - 2{,}5 = k_c \frac{p}{V} - 2{,}5 = 0 \implies V^*(p) = \frac{k_c}{2{,}5}\,p = 0{,}060801\,p$$

Esta equação explica simultaneamente por que `v4.3 Gen 6` estancou em $V = 14{,}01\%$ ($p \approx 2{,}3$, regime de viga retangular espessada na alma) e por que uma treliça de banzos finos apresenta ótimo próximo de $V^* \approx 10{,}5\%$–$13{,}0\%$ ($p \approx 1{,}7$–$2{,}1$): em uma treliça oca, remover um voxel do banzo gera $p$ alto (encoraja preservação), enquanto remover um voxel da alma neutra quase não eleva $C$ ($p \ll 1{,}8$, exigindo remoção imediata por $\partial R / \partial V < 0$).

### 1.3 Autópsia Mecanística dos Cinco Gargalos Acoplados

Uma inspeção conjunta dos bancos de avaliação (`eval_gen7_ext.db` e `eval_gen5_ood.db`), das configurações de busca em `alphabuilder/src/logic/mcts/` e do controlador em `alphabuilder/src/logic/selfplay/runner.py` e `scripts/evaluate_inference_scenarios.py` demonstra que cinco mecanismos acoplados impedem a transição da bacia maciça para a bacia oca:

#### 1. Assimetria de Bacia Topológica (`Bottom-Up` vs. `Top-Down`) e Desperdício do `blueprint_head`
O `BESO 3D` inicia do domínio cheio ($V = 100\%$, inércia flexional máxima desde a iteração zero) e corrói exclusivamente as zonas de baixa densidade de energia de deformação (`SED`) próximas ao eixo neutro, preservando naturalmente as faces superior ($y \approx 31$) e inferior ($y \approx 0$) de maior braço de alavanca (Huang & Xie, 2007; 2010). Em contraste, o protocolo atual do `AlphaBuilder` força a Fase 1 a construir **de baixo para cima** (`Bottom-Up`) um fio mínimo conectando carga e apoios pelo caminho geodésico mais curto ($V \approx 2{,}5\%$–$5{,}0\%$, frequentemente concentrado no terço central de $y$). Esse esqueleto inicial nasce com momento de inércia de flexão mínimo ($I_y \approx 0{,}02$–$0{,}05$) e **nenhum vão interno oco** (`hol = 0%`). Paradoxalmente, a rede `Phys-UViT 3D` já possui uma cabeça auxiliar de reconstrução densa (`blueprint_head` em `alphabuilder/src/neural/phys_uvit.py`) treinada no passo $t = 0$ com **Dice médio de validação `0,9071` na etapa `v4.2` e `0,903` na `v4.3 Gen 7`** (`eval` em ~20 ms por passo *forward*), predizendo diretamente a distribuição final de banzos e diagonais, porém o MCTS ignora completamente essa saída como semente inicial.

#### 2. Estrangulamento de Execução da `Policy Head`: O Funil da Alma Neutra (`100% -> 10% -> 1%`)
A hipótese de que a rede neural não reconhece o eixo neutro foi refutada duplamente pela visualização do `Lens 2: Policy Head` no Studio (caso `v42_gen6_prod__S1_`, passo 76/77, $R = +0{,}3786$, exibindo banzos externos em verde `ADD` e o miolo inteiro da alma em vermelho `REM`) e pela auditoria direta das colunas `policy_remove_blob`, `mcts_visit_remove_blob` e `selected_actions_json` em `eval_gen7_ext.db` e `eval_gen5_ood.db` (Painel A da Figura 2):

- Em `S1_cantilever_long_center` e `S4_rail_xy_center`, **`100,0%` dos 24 maiores logits de remoção (`policy_remove`) da rede já apontam para a faixa da alma neutra** (`S6 = 97,8%`, `G1 = 99,4%`, `G4 = 100,0%`).
- No filtro de seleção da busca em árvore (`MCTS`), entretanto, a fração média de visitas alocadas ao canal `REM` cai para apenas **`9,7%` em `S1` (`11,2%` em `S4`, `8,7%` em `G1`, `9,0%` em `G4`)**.
- Na execução efetiva de ações ao longo da Fase 2, o canal `REM` despenca para **`1,1%` em `S1` (`12` voxels removidos contra `1.092` adicionados!), `5,0%` em `S4`, `0,0%` em `G1` e `0,0%` em `G4`**. No agregado `S1–S6` de `v4.2 Gen 7`, executaram-se `8.524` adições contra apenas `1.660` remoções (`16,3%`, concentradas em `S3` e `S6`).

Quatro travas de código explicam esse estrangulamento sistemático entre a intenção correta da `Policy Head` e a inércia física do sólido resultante:

1. **Blindagem de interior por `surface_only_remove=True` (`alphabuilder/src/logic/mcts/legal_moves.py` e `engine.py`):** a operação `binary_erosion` 6-conectada bloqueia como ilegais entre **`13,8%` e `21,9%` dos voxels sólidos internos** ($z = 1..6$ e núcleo interno $XY$). Como quatro gerações de *self-play* treinaram `policy_remove` contra visitas de MCTS já mascaradas pela legalidade de superfície, a massa *softmax* atualmente residual no miolo erodido caiu para apenas `0,20%`–`2,19%` (`S1 = 0,84%`, `S5 = 0,20%`, `G4 = 2,19%`). Ou seja: o mascaramento ilegal (Huang & Ontañón, 2022) impediu historicamente a abertura direta de janelas centrais e obrigou o MCTS a tentar cavar túnel por fora a partir das faces externas ($z = 0$ e $z = 7$).
2. **Assimetria de expansão em `expand_macro` (`alphabuilder/src/logic/mcts/node.py`):** em estágios iniciais e intermediários de massa, a expansão gera majoritariamente ramos `ADD` com viés geométrico para banzos, limitando `SWAP` a no máximo `K//2` e exigindo rampa de volume para `REM` puro (`remove_min_vol_frac`), de modo que a maioria dos filhos avaliados pela PUCT são expansões sólidas.
3. **Colapso progressivo do tamanho de lote (`p2_batch_schedule = [48, 32, 16, 8, 4]`):** assim que a estrutura passa de $V = 12,5\%$ (exatamente quando deveria ocorrer a grande escavação da alma!), o lote cai para `8` e depois para **`4` voxels por passo**. Como um passo `SWAP` consome metade do orçamento para adicionar e metade para remover, a taxa máxima de escavação reduz-se a **`2–4 voxels` por passo FEM** — insuficiente para abrir uma janela em um domínio de $64 \times 32 \times 8 = 16{.}384$ voxels antes do limite de passos ou da estagnação.
4. **Critérios precoces de parada em Fase 2 (`scripts/evaluate_inference_scenarios.py`):** em `S1`, `S2`, `S4` e `S5` de `v4.2 Gen 7`, os episódios terminam por `MCTS_STOP` após apenas `23–32` passos de Fase 2 (e em `S3` por `REWARD_CONVERGENCE`, tolerância de estagnação de `12/16` passos consecutivos sem ganho substancial), interrompendo o refinamento com `I_y = 0,0509`–`0,0956` e `hol = 0,0%`–`1,0%`.

![Autópsia mecanística em três painéis: funil de bloqueio do canal REM, déficit de inércia flexional Iy nos 10 cenários e desequilíbrio acumulado ADD vs REM.](figures/fig_beso_atk_02_why_current_fails_autopsy.png)

#### 3. Defeitos Introduzidos na Campanha `v4.3 SED` (`runner.py` e `evaluate_inference_scenarios.py`)
Os logs auditados de `v4.3` (`Gate 0D` e `Gen 6–8` completas em `data/analysis/v43_campaign_metrics.json`) mostram que, embora a injeção de `SED` tenha recuperado a conectividade `4/4` em `OOD` (resgatando `G2_bridge_mbb` para `+0,523` na `Gen 7` e `+0,434` na `Gen 8`) e levado `ExtScore` em `Gen 8` a `+0,4568` (`logC_MAE = 0,0911`, `Dice = 0,908`), a fração oca média canônica **desabou de `7,7%` (`v4.2 Gen 7`) para `0,3%–1,5%` (`v4.3 Gen 6–8`)**, com `S3` caindo de `hol = 23,0%` (`v4.2`) para `0,0%–4,0%` (`v4.3`) e `S1/S2/S4` zerados em `0,0%`. Ao cruzar `10,55h >= 10,54h` ao fim da `Gen 8`, o `WALL GUARD` encerrou a execução antes da `Gen 9`, preservando `~5,16h` de GPU e confirmando que o ganho adicional em calibração (`logC_MAE = 0,0911`) não rompe a bacia maciça sem mudança arquitetural. Quatro falhas específicas no código explicam essa regressão morfológica:

- **Descarte total da árvore MCTS a cada passo (`mcts.clear_tree()`):** tanto `alphabuilder/src/logic/selfplay/runner.py` (linha 853) quanto `scripts/evaluate_inference_scenarios.py` (linha 1052) executam `mcts.clear_tree()` em **100% dos passos de Fase 2** sempre que há `sed_input`, destruindo toda a busca acumulada para remover um único bloco de poucos voxels e impedindo planejamento multi-passo de perfuração (`reuse` caiu a zero na avaliação com árvore limpa a cada passo).
- **Condicionamento `sed_map` restrito à raiz (`d = 0`):** nos nós filhos simulados internamente pela busca (`d >= 1`), o mapa `sed_input` passado à rede não é atualizado dinamicamente conforme o canal `ADD/REM` hipotético redistribui tensões, criando descasamento entre os valores de raiz e os nós profundos.
- **Inércia do buffer de repetição (`recent_dbs = sp_dbs_window[-5:]`):** em `scripts/run_selfplay_pipeline.py`, as gerações iniciais de retomada `v4.3` treinam sobre uma janela móvel das últimas 5 gerações, mantendo **`60%–75%` de exemplos provenientes das vigas maciças de `v4.2`**, diluição que ancora a `Policy` e o `Value` na bacia antiga.
- **Fase 1 ainda unidirecional em `PHASE1_V43_CONFIG` (`engine.py` linha 143):** `PHASE1_V43_CONFIG` herdou `bidirectional_p1=False`, deixando o esqueleto inicial sujeito às mesmas limitações de crescimento unidirecional.

#### 4. Miopia da `Value Head` e Rigidez da `Trust Region` (`drop_tol = 0,08`, `comp_mult = 1,80`)
Em problemas não convexos de otimização topológica discreta, perfurar o núcleo de uma viga maciça exige remover temporariamente massa em regiões de tensão não nula para depois redistribuir o esforço aos banzos superior e inferior. Durante essas 2 a 4 etapas intermediárias, a *compliance* pode crescer provisoriamente antes de despencar após a consolidação das barras diagonais. A `Value Head` treinada por alvo TD ($\lambda$-*return* + *best future* sobre trajetórias predominantemente `ADD`) subestima o retorno de longo prazo dessa transição, ao passo que o critério `is_trust_region_accepted` em `p2_control.py` rejeita imediatamente qualquer passo que caia mais que `0,08` em recompensa ou eleve $C$ além de `1,80×`, abortando o episódio após 3 rejeições (`TRUST_REGION_CONVERGENCE`, observado em `S6` na `v4.3 Gen 7`).

#### 5. Síntese Causal do Bloqueio
Mesmo sob centenas de episódios adicionais no pipeline atual, a rede recebe supervisão apenas na vizinhança de estruturas sólidas (`I_y <= 0,15`), enxerga o miolo neutro na `Policy` sem permissão de escavação livre, perde a árvore MCTS a cada passo em `v4.3`, e é abortada pelos limites de convergência e lote `[48..4]` antes de alterar sua topologia. O bloqueio não é de aprendizado neural: **é arquitetural na interface entre a busca MCTS, o conjunto de ações legais e a função de valor KKT**.

---

## Parte II — Auditoria do BESO 3D e Prova Construtiva de Existência em DOLFINx

### 2.1 Mecânica do BESO 3D Soft-Kill e Ponte Disciplinar

O método *Bi-directional Evolutionary Structural Optimization* (`BESO 3D`) convergente (Huang & Xie, 2007; 2010), implementado em `alphabuilder/src/logic/benchmarks/beso3d.py` com suporte ao solver `fast_amg` e paridade validada contra `DOLFINx 0.10.0` (erro relativo $< 2 \times 10^{-8}$ em `S1` e `G2`), parte do sólido integral ($V_0 = 100\%$). Em cada iteração $k$:

1. Resolve o equilíbrio elástico linear tridimensional $\mathbf{K}\mathbf{u} = \mathbf{f}$ em elementos finitos hexaédricos lineares de 8 nós e extrai a densidade elementar de energia de deformação (`SED`), $\alpha_e^{(0)} = \tfrac{1}{2}\mathbf{u}_e^T \mathbf{K}_e \mathbf{u}_e$ (sensibilidade de rigidez para elementos sólidos; para elementos moles $x_{\min}=10^{-3}$, atenua-se por penalidade $p=3$).
2. Aplica um **filtro de convolução nodal espacial** de raio $r_{\min} = 2{,}0$ voxels para evitar instabilidades de tabuleiro de xadrez (*checkerboard*) e dependência de malha, seguido de média temporal $\tilde{\alpha}_e^{(k)} = \tfrac{1}{2}(\hat{\alpha}_e^{(k)} + \hat{\alpha}_e^{(k-1)})$ para estabilizar oscilações.
3. Atualiza a meta volumétrica por passo evolutivo $\mathrm{ER} = 0{,}03 \to 0{,}02$ até o patamar alvo e fixa um limiar $\alpha_{\text{th}}$ ordenando as sensibilidades, com limite de reinserção $\mathrm{AR}_{\max} = 0{,}02$, proteção explícita de halo ao redor das condições de contorno e carga (`protect_cg1_halo=True`) e poda de ilhas flutuantes (`_prune_detached_floaters`).

No jargão de aprendizado por reforço, o BESO 3D equivale a uma **busca gulosa local baseada em gradiente discreto exato do modelo físico**, partindo da bacia superior ($V = 100\%$), mas destituída de memória de longo prazo, de noção global de recompensa KKT composta e de operadores combinatórios multi-elemento. Ao longo dos 10 cenários (`S1–S6` e `G1–G4`), o BESO 3D exige uma média de **`97,8` iterações FEM completas** por estrutura (`83` em `G3` até `115` em `S6`), atingindo $R_{\text{BESO}} = +0{,}6235$ em `S1–S6` ($C = 299{,}02\,\text{J}$, $V = 11{,}03\%$) e $+0{,}6128$ em `OOD G1–G4` ($C = 271{,}50\,\text{J}$, $V = 13{,}41\%$).

### 2.2 Quatro Vulnerabilidades Estruturais Medíveis do BESO 3D

Apesar da excelente qualidade morfológica de suas treliças (`hol = 54%–65%`), a auditoria quantitativa das soluções `BESO 3D Pareto` diretamente em `DOLFINx 0.10.0` (`scripts/audit_beso_optimality_gap.py`) revelou **quatro ineficiências estruturais exploráveis**:

1. **Massa morta aprisionada pelo raio de filtro $r_{\min} = 2{,}0$:** como o filtro de sensibilidade espalha artificialmente a energia alta de um banzo fino ou nó de carga ao longo de `2,0` voxels vizinhos, ele protege voxels adjacentes que trabalham quase sem tensão efetiva. Medindo a `SED` real sem filtro na malha final do `BESO 3D Pareto` (Painel A da Figura 3), observa-se na média dos 10 cenários que **`18,7%` de todos os voxels sólidos permanecem abaixo de `10%` da energia média ($\mathrm{SED} < 0{,}10\,\bar{u}$)** e **`25,0%` permanecem abaixo de `25%` ($\mathrm{SED} < 0{,}25\,\bar{u}$)** (`S2 = 30,6%`, `S4 = 27,4%`, `G2 = 30,7%`).
2. **Incapaz de realocar massa distante em regime estacionário (`AR_max = 0,02`):** uma vez abaixo do volume alvo, o `BESO` quase não realiza trocas de longo alcance (*swap* não local) porque a sensibilidade filtrada mantém artificialmente atrativas as bordas grossas já existentes em vez de transferir material diretamente para aumentar o braço de alavanca ou refinar diagonais primárias.
3. **Cegueira ao equilíbrio KKT v3.3 e à saturação $c_{\text{sat}}$:** o BESO minimiza unicamente $C$ dado um volume arbitrado por varredura de `ER`. Consequentemente, estaciona em pontos subótimos segundo $V^*(p) = 0{,}060801\,p$ (como em `G2_bridge_mbb`, retendo `13,23%` de volume mesmo já abaixo de $c_{\text{sat}} = 51{,}79\,\text{J}$) e em `G3_keepout_window` (`C = 601,8 J` para `V = 12,97%`).
4. **Alto orçamento de resoluções FEM (`97,8` iterações):** cada nova geometria começa obrigatoriamente de $V = 100\%$, gastando dezenas de chamadas FEM apenas para erodir massa obviamente inútil fora da envoltória estrutural.

### 2.3 Prova Construtiva de Existência em DOLFINx 0.10.0 (10/10 Cenários)

Para estabelecer de modo irrefutável — livre de conjecturas — se existem topologias binárias discretas na exata grade voxelizada de $64 \times 32 \times 8$ (e $48 \times 24 \times 12$ em `G4`) capazes de vencer o `BESO 3D Pareto` respeitando integralmente **conectividade em 1 ilha (`n_islands = 1`, zero voxels soltos)** e **alinhamento físico idêntico no `DOLFINx 0.10.0`**, executou-se o experimento em duas trilhas independentes (`scripts/audit_beso_optimality_gap.py`):

- **Trilha A (`Iso-V SWAP`):** parte da topologia `BESO 3D Pareto` e permite *apenas* trocas reais **estritamente a volume constante ou menor** ($V \le V_{\text{BESO}}$), transferindo pequenos lotes guiados pelo campo de `SED` real não filtrado dos voxels sub-solicitados da estrutura para locais de alta densidade de deformação energética na casca estrutural ativa, aceitando apenas configurações conectadas em 1 ilha com estrita redução de *compliance* $C$.
- **Trilha B (`Direct-R` KKT):** parte da mesma família e aplica operadores mistos de troca iso-volumétrica (`SWAP`) e remoção KKT (`REM`) nos cenários onde $\partial R / \partial V < 0$ ou $C < c_{\text{sat}}$, aceitando estritamente ganhos na recompensa v3.3 $R$ com 1 ilha conectada.

| Cenário | Suíte | `BESO 3D Pareto` ($V\% / C$ [J] / $R$) | Massa Morta `<0,10ū` / `<0,25ū` | Trilha A Iso-V: $C$ [J] ($\Delta C\%$) / Cham. | Trilha B Direct-R: $V\%$ / $C$ [J] / $R$ ($\Delta R$) | `hol` / $I_y$ Super-BESO | Conectividade |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `S1_cantilever_long_center` | Can. | `12,83%` / `289,6` / `+0,5676` | `10,0%` / `15,6%` | `243,1` (**`-16,1%`**) / `9` | `12,83%` / `243,1` / `+0,5943` (**`+0,0266`**) | `64,3%` / `0,476` | `1 ilha` |
| `S2_cantilever_tip_bottom` | Can. | `13,02%` / `381,1` / `+0,5210` | `23,4%` / `30,6%` | `296,2` (**`-22,3%`**) / `10` | `13,02%` / `296,2` / `+0,5593` (**`+0,0383`**) | `60,0%` / `0,394` | `1 ilha` |
| `S3_cantilever_midspan_top` | Can. | `10,85%` / `162,9` / `+0,7046` | `12,7%` / `17,8%` | `156,1` (**`-4,2%`**) / `6` | `10,85%` / `156,1` / `+0,7111` (**`+0,0065`**) | `53,5%` / `0,385` | `1 ilha` |
| `S4_rail_xy_center` | Can. | `11,54%` / `471,5` / `+0,5259` | `25,2%` / `27,4%` | `332,3` (**`-29,5%`**) / `8` | `11,39%` / `332,4` / `+0,5827` (**`+0,0568`**) | `61,7%` / `0,486` | `1 ilha` |
| `S5_rail_xy_3d_eccentric` | Can. | `9,91%` / `364,8` / `+0,6056` | `21,2%` / `26,1%` | `321,4` (**`-11,9%`**) / `7` | `9,91%` / `321,4` / `+0,6249` (**`+0,0192`**) | `63,1%` / `0,445` | `1 ilha` |
| `S6_short_deep_clamp` | Can. | `8,04%` / `124,3` / `+0,8160` | `16,3%` / `25,4%` | `121,5` (**`-2,2%`**) / `8` | `8,04%` / `121,5` / `+0,8194` (**`+0,0034`**) | `58,2%` / `0,278` | `1 ilha` |
| `G1_dual_pad_angled` | OOD | `16,99%` / `203,0` / `+0,5176` | `22,3%` / `25,8%` | `167,9` (**`-17,3%`**) / `6` | `16,75%` / `168,0` / `+0,5525` (**`+0,0349`**) | `54,7%` / `0,447` | `1 ilha` |
| `G2_bridge_mbb` | OOD | `13,23%` / `50,2` / `+0,8192` | `22,7%` / `30,7%` | `38,6` (**`-23,1%`**) / `5` | `10,53%` / `51,4` / `+0,8868` (**`+0,0676`**) | `56,3%` / `0,493` | `1 ilha` |
| `G3_keepout_window` | OOD | `12,97%` / `601,8` / `+0,4529` | `21,2%` / `24,3%` | `418,7` (**`-30,4%`**) / `7` | `12,97%` / `418,7` / `+0,5081` (**`+0,0551`**) | `57,7%` / `0,382` | `1 ilha` |
| `G4_thick_3d_48x24x12` | OOD | `10,45%` / `231,0` / `+0,6616` | `11,8%` / `26,5%` | `230,1` (**`-0,4%`**) / `8` | `10,45%` / `230,1` / `+0,6622` (**`+0,0006`**) | `49,1%` / `0,416` | `1 ilha` |
| **Média Canônica (`S1–S6`)** | **6/6** | `11,03%` / `299,02` / `+0,6235` | `18,1%` / `23,8%` | `245,09` (**`-14,36%`**) / `8,0` | `11,01%` / `245,10` / **`+0,6486`** (**`+0,0251`**) | `60,1%` / `0,411` | **6/6** |
| **Média OOD (`G1–G4`)** | **4/4** | `13,41%` / `271,50` / `+0,6128` | `19,5%` / `26,8%` | `213,82` (**`-17,79%`**) / `6,5` | `12,67%` / `217,04` / **`+0,6524`** (**`+0,0396`**) | `54,5%` / `0,435` | **4/4** |
| **Média Global (`10/10`)** | **10/10** | `11,98%` / `288,01` / `+0,6192` | `18,7%` / `25,0%` | `232,58` (**`-15,73%`**) / `7,4` | `11,67%` / `233,88` / **`+0,6501`** (**`+0,0309`**) | `57,9%` / `0,420` | **10/10** |

![Vulnerabilidades quantificadas do BESO 3D e prova construtiva em DOLFINx 0.10.0 nos 10 cenários.](figures/fig_beso_atk_03_beso_vulnerabilities_and_existence_proof.png)

O resultado de **10/10 vitórias estritas tanto em *compliance* a iso-volume (`-15,73%` global, pico `-30,4%` em `G3`, `-29,5%` em `S4`, `-22,3%` em `S2`) quanto em recompensa KKT (`+0,6192 -> +0,6501`, pico `+0,0676` em `G2`)** encerra qualquer dúvida teórica sobre a superabilidade do BESO 3D: a solução do BESO é apenas um ótimo local condicionado pelo filtro $r_{\min} = 2{,}0$ e pela dinâmica unidirecional de limiar.

---

## Parte III — Padrão Permanente de Visualização Ortográfica em 3 Vistas e Análise Morfológica

### 3.1 Especificação Normativa para Estudos Técnicos e Texto Final do TCC

Visualizações anteriores baseadas apenas na projeção `XY` e numa vista `YZ` tomada no sentido $+X$ escondiam duas informações críticas da engenharia tridimensional: (i) nos episódios canônicos `S1–S6`, o observador enxergava primeiro a chapa espessa do apoio ($x = 0$) na frente da carga excêntrica aplicada na extremidade livre ($x_{\max}$), dificultando a leitura do nó carregado e dos reforços locais; e (ii) faltava uma seção transversal explícita que revelasse se a alma no meio do vão é maciça ou oca.

A partir deste estudo e como **padrão permanente de todos os relatórios técnicos e do texto final do TCC** (implementado e validado em `scripts/study_viz_standard.py`), toda estrutura 3D será representada por um bloco ortográfico padronizado de **três vistas acopladas**:

1. **Vista 1 (`XY` — Fachada Lateral em Espessura Média):** projeção média da densidade ao longo da espessura $Z$ (`dens.mean(axis=2).T`), mantendo engastes/apoios à esquerda, vetor de carga em vermelho à direita (ou topo/centro), eventual janela *keepout* hachurada e **linha arquitetônica de corte `A–A'`** posicionada na coordenada média exata da **extensão ocupada da estrutura** no eixo $X$:
   $$x_{\text{mid}} = \operatorname{round}\!\left(\frac{x_{\min} + x_{\max}}{2}\right), \quad x_{\min} = \min\{x \mid \exists y, z : \rho_{x,y,z} > 0{,}5\}, \quad x_{\max} = \max\{x \mid \exists y, z : \rho_{x,y,z} > 0{,}5\}$$
   As setas da linha `A–A'` apontam no **sentido $-X$** (para a esquerda, da carga em direção aos apoios).
2. **Vista 2 (`YZ` — Fachada Frontal Observada no Sentido $-X$):** o observador situa-se além da extremidade livre ($+X$) olhando no sentido inverso do eixo $X$ ($-X$). Pela regra da mão direita com $+X$ apontando para o observador e $+Y$ apontando para cima, o eixo $+Z$ aponta para a esquerda (`Z = nz - 1` à esquerda e `Z = 0` à direita). A proximidade é codificada por profundidade monotônica em azul escuro nos voxels mais próximos do observador ($x \to x_{\max}$, extremidade de aplicação da carga, marcada com ponto vermelho em primeiro plano) e azul pálido nos elementos distantes junto ao apoio ($x \to x_{\min}$).
3. **Vista 3 (`Corte A–A'` — Seção Transversal Média Observada no Sentido $-X$):** exibe exatamente os voxels sólidos seccionados no plano $x = x_{\text{mid}}$ (`solid[x_mid, :, :]`) em contraste grafite/carvão escuro (`#0F172A`) sobreposto à projeção esmaecida dos planos recuados atrás do corte ($x < x_{\text{mid}}$), preservando a mesma convenção destrógira de $Z$ (`nz - 1 -> 0`).

### 3.2 Leitura Comparativa em Cinco Morfologias (`S1, S4, S5, S6, G1`)

![Comparação tridimensional no padrão ortográfico permanente em 3 vistas (XY + YZ [-X] + Corte A-A') entre AlphaBuilder v4.2, BESO 3D Pareto e Ótimo Discreto DOLFINx.](figures/fig_beso_atk_04_geometry_3view_standard_comparison.png)

A inspeção direta das quinze células na Figura 4 expõe visualmente a causa física da diferença de `4×` a `8×` em rigidez flexional:

- **Vigas longas (`S1`, `S4`, `S5`):** na fila superior (`AlphaBuilder v4.2 Gen 7`), o `Corte A–A'` em $x = 32$, $30$ e $26$ mostra um **retângulo sólido contínuo** na altura central (`oco = 0%–1%`, $I_y \approx 0{,}05$). Nas filas central (`BESO 3D Pareto`) e inferior (`Super-BESO DOLFINx`), o `Corte A–A'` mostra claramente **dois banzos extremos separados** no topo e na base (`y ≈ 0..3` e `y ≈ 28..31`) com núcleo completamente vazado (`oco = 62%–65%`).
- **Excentricidade tridimensional (`S5_rail_xy_3d_eccentric`):** na vista frontal `YZ (-X)`, observa-se a carga vermelha deslocada para a direita ($z = 1{,}5$, próximo a $Z = 0$) em primeiro plano; o `BESO 3D` e o `Super-BESO` esculpem uma seção em $C$ assimétrica em $Z$ para resistir à torção e flexão combinadas com apenas $9{,}91\%$ de volume, baixando $C$ de `1.568,8 J` (`AlphaBuilder`) e `364,8 J` (`BESO`) para `321,4 J` (`-11,9%` adicional a iso-volume).
- **Vão curto (`S6`) e dupla aba angulada (`G1` OOD):** onde o AlphaBuilder já conseguiu iniciar abertura de cavidades (`S6` com `oco = 22%` e `C = 96,0 J`, já mais rígido que `BESO Pareto` `124,3 J`, e `G1` com `oco = 31%` e $R = +0{,}5310 > +0{,}5176$ do `BESO Pareto`), o desempenho competitivo aparece imediatamente, confirmando que o bloqueio está na **incapacidade de abrir a bacia oca em vigas longas e espessas**, e não na representação geométrica da rede.

---

## Parte IV — Tese Conclusiva e Arquitetura Proposta (`v4.4 / v5.0`) para Aprovação

### 4.1 Tese Conclusiva

Com base nas evidências empíricas acumuladas da `Stage 5C` à `v4.3` e na prova construtiva obtida em `DOLFINx 0.10.0`, firma-se a seguinte tese técnica:

1. **Sobre a possibilidade teórica e numérica de superação:** é **comprovadamente possível** superar o `BESO 3D Pareto` na mesma discretização voxelizada tanto em **compliance a volume idêntico ou menor** (`10/10` cenários superados com média `-14,36%` em `S1–S6`, `-17,79%` em `G1–G4` e `-15,73%` global, mantendo `1` única ilha conectada) quanto em **recompensa v3.3** (`10/10` cenários superados com média global `+0,6501` contra `+0,6192`).
2. **Sobre a inviabilidade do caminho atual (`Bottom-Up + surface_only_remove`):** o pipeline atual `v4.2/v4.3` **não alcançará** o BESO 3D apenas com gerações extras no Kaggle porque parte da bacia errada (`Bottom-Up`), blinda o miolo da alma neutra, estrangula lotes de remoção (`48 -> 4`), apaga a árvore de busca a cada passo em `v4.3` e rejeita transições não convexas antes de consolidar os banzos.
3. **Sobre o método eficaz de superação:** o caminho consistente e economicamente mais barato que o próprio `BESO 3D` consiste em **combinar a predição global `blueprint_head` da `Phys-UViT 3D` como estado inicial (`Warm-Start` em ~20 ms)** com uma busca **MCTS guiada por KKT (`Free-Cavity BFS-Safe`)**, substituindo ~70–80 iterações FEM de erosão cega por um único passo *forward* da rede neural seguido de `20–30` refinamentos cirúrgicos em `DOLFINx` para explorar as quatro vulnerabilidades estruturais do BESO.

### 4.2 Os Cinco Pilares da Arquitetura `v4.4 / v5.0`

| Pilar | Componente / Arquivo Alvo | Modificação Proposta | Função Causal no Gargalo | Ganho Esperado |
| --- | --- | --- | --- | --- |
| **Pilar 1** | `runner.py`, `evaluate_inference_scenarios.py` | **`Blueprint-Seeded Warm-Start`:** usar `blueprint_probs` da `Phys-UViT 3D` no passo $t = 0$, binarizar ao volume KKT inicial (~12%–14%) com poda BFS de 1 ilha e suprimir a Fase 1 `Bottom-Up` como geradora primária na inferência | Elimina o aprisionamento em fios centrados (`I_y = 0,02–0,05`) e substitui `70–80` iterações de erosão FEM por `~20 ms` | Entrada imediata na bacia de banzos/treliças (`hol >= 40%`) com economia de ~`3,7×` em chamadas FEM |
| **Pilar 2** | `legal_moves.py`, `node.py`, `engine.py` | **`Free-Cavity BFS-Safe REM`:** suspender `surface_only_remove=True` na Fase 2 para candidatos com alta probabilidade `REM` ou baixa `SED`, validando desconexão via filtro BFS rápido em lote antes do FEM | Libera os `13,8%–21,9%` de voxels internos hoje mascarados e desfaz o funil `100% -> 10% -> 1%` | Perfuração direta de janelas na alma neutra em `1–2` passos |
| **Pilar 3** | `p2_control.py`, `node.py`, `engine.py` | **`KKT-Coupled Balanced SWAP / Macro-CARVE`:** substituir a redução `48 -> 32 -> 16 -> 8 -> 4` por agenda estável (`[48, 32, 24, 16, 12]`), acoplar `SWAP` iso-volumétrico explícito guiado por `SED` e escala $c_{\text{sat}} = 51{,}79\,\text{J}$ / $V^*(p) = 0{,}060801\,p$ | Remove os `18,7%–25,0%` de massa morta deixados pelo filtro $r_{\min}=2{,}0$ e ajusta volume ao ótimo exato de $R$ | Superação direta do `BESO 3D Pareto` tanto em `C` quanto em `R` |
| **Pilar 4** | `runner.py`, `run_selfplay_pipeline.py`, `engine.py` | **Correções `v4.3` e Calibração de Horizonte:** remover `mcts.clear_tree()` em cada passo P2 (apenas decair/podar raiz com atualização de `SED`), ativar `bidirectional_p1=True` no fallback de Fase 1, relaxar `Trust Region` multi-passo (`janela = 3` passos) e limpar o `replay buffer` de trajetórias `hol < 10%` | Restaura planejamento multi-passo em MCTS (`reuse`), elimina `75%` de inércia de viga maciça e tolera transições não convexas | Elimina regressão `v4.3` (`S3 = 23% -> 0%`) e estabiliza retorno da `Value Head` |
| **Pilar 5** | `dataset.py`, `train_selfplay_step.py` (`v5.0`) | **Auto-jogo Híbrido + Refino Pós-Blueprint (Offline-to-Online; Wang et al., 2020; Nakamoto et al., 2023):** retreinar `Value` e `Policy SWAP/REM` exclusivamente sobre trajetórias pós-*blueprint* em bacia oca para calibração final | Remove viés histórico da `Value Head` concentrada em vigas maciças | Convergência consistente acima do `BESO 3D Pareto` (`+0,63–+0,65`) em todos os cenários |

![Proposta v4.4/v5.0: envelope de qualidade projetado (*) vs baselines medidos e orçamento computacional FEM de ~26 chamadas vs 97,8 iterações do BESO 3D.](figures/fig_beso_atk_05_v44_architecture_and_gates.png)

O mecanismo de inferência híbrida proposto (`v4.4`) percorre o fluxo de seis estágios abaixo antes de qualquer novo treino caro em GPU:

1. **Entrada Física ($t = 0$):** grade `(bc_masks, forces, load_map)` entra uma única vez no tronco `Phys-UViT 3D`.
2. **Proposta Global via `blueprint_head`:** prediz densidade contínua em resolução integral ($\approx 20\,\text{ms}$, `Dice = 0,907`), projetada em banda alvo KKT com reparo de conectividade BFS para `1` ilha.
3. **Avaliação FEM Inicial em `DOLFINx 0.10.0`:** obtém $C_0$, $V_0$, $R_0$ e campo real de energia de deformação não filtrada (`SED_0`).
4. **Decisão de Regime KKT:** verifica $C_0 \le c_{\text{sat}}$ ($51{,}79\,\text{J}$) vs. regime ativo, priorizando `REM` quando $V$ excede $V^*(p)$ e `SWAP + CARVE` quando a massa sub-solicitada excede `10%`.
5. **Busca `Free-Cavity BFS-Safe MCTS` (Orçamento `20–30` chamadas FEM):** expande lotes de escavação livre e trocas de longo alcance com preservação de árvore MCTS entre passos (`reuse`) e tolerância multi-passo da região de confiança.
6. **Saída Discreta Verificada:** estrutura binária `1`-ilha com *compliance* e recompensa KKT auditadas em `DOLFINx`.

### 4.3 Protocolo Falsificável de Execução em 3 Gates (`Gate A` Local Pré-GPU -> `Gate B` -> `Gate C`)

Nenhuma hora de GPU no Kaggle deve ser consumida antes de o novo controlador provar ganho empírico sem retreinamento da rede neural:

- **`Gate A` (Validação Local em CPU/XPU — 0 horas de GPU, `Zero Retrain`):** implementar os Pilares 1, 2, 3 e 4 como ramo experimental de inferência usando exatamente os pesos existentes de `Phys-UViT 3D` (`v4.2` ou `v4.3`). Critério objetivo de avanço: alcançar em `S1–S6` **$\bar{R}_{\text{Can}} \ge +0{,}54$** (superando `SIMP contínuo` `+0,5092`) e **`hollow_xy >= 35%`**, com $\bar{R}_{\text{OOD}} \ge +0{,}52$ em `G1–G4` mantendo `10/10` conectados e orçamento $\le 32$ chamadas FEM por cenário.
- **`Gate B` (Auto-jogo Curto no Kaggle — 2 Gerações Finais com Buffer Limpo):** treinar `Phys-UViT 3D` com trajetórias pós-*blueprint* em MCTS livre de `surface_only_remove=True`. Critério de aprovação: superar **`+0,6235` em `S1–S6`** e **`+0,6128` em `G1–G4`** em pelo menos `7/10` cenários individuais, igualando ou batendo o `BESO 3D Pareto`.
- **`Gate C` (Auditoria Final Discreta em 10 Cenários — Consolidação `v5.0`):** consolidar paridade `Studio` + relatório final do TCC com vitória agregada nas duas métricas (iso-V *compliance* e recompensa `v3.3`), reduzindo o tempo por geração em ~`3,7×` em chamadas FEM frente ao BESO frio (`97,8 -> ~26`).

### 4.4 Checklist de Decisões para Aprovação

1. **Aprovar o congelamento definitivo da linha `v4.3` após o fechamento da `Gen 8` pelo `WALL GUARD` (`+0,4568` Ext, `+0,3729` OOD, `hol = 1,5%`, sem avanço à `Gen 9`)**, direcionando as `~5,16h` de GPU preservadas para a arquitetura `v4.4/v5.0`.
2. **Aprovar a mudança de paradigma em Fase 1/Fase 2 (`Blueprint-Seeded Warm-Start` em `v4.4`)** substituindo o crescimento obrigatório `Bottom-Up` na inferência pelo mapa já treinado do `blueprint_head` (`ValWU Dice = 0,907`) como semente inicial da busca MCTS.
3. **Aprovar a liberação de cavidades internas com guarda BFS (`Free-Cavity BFS-Safe REM`) + agenda de lote e `SWAP` acoplada ao ótimo KKT (`V*(p)`, `c_sat`)**, condicionando a submissão de GPU ao sucesso prévio do **`Gate A` local sem retreinamento**.
4. **Aprovar o padrão permanente de visualização ortográfica em 3 vistas (`XY` com corte `A–A'` + `YZ` em `-X` + `Corte A–A'` médio em `x_mid`)** de `scripts/study_viz_standard.py` como norma padrão dos próximos estudos e do texto final do TCC.
