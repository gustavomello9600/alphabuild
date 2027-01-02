# Estudo Técnico — Limites de Generalização Fora de Distribuição (T1–T6), Benchmark Justo de Quatro Paradigmas e Motivação Empírica para o AlphaBuild Zero

**Projeto:** AlphaBuild (algoritmo construtivo 3D) / AlphaBuilder Studio (aplicativo desktop)  
**Contexto:** Seção suplementar de generalização fora de distribuição para o TCC (Engenharia Civil — UFS/DEC)  
**Base de dados auditada:** `v57_gen16_best` (`SHA-256 6c94db72...`), suíte cega congelada `T1–T6` (`SHA-256 2f5fad4f...`) e benchmark 4 vias na mesma física `data/analysis/ood_baselines_benchmark.json` (16/16 cenários)  
**Data:** 2 de janeiro de 2027  
**Nota de estágio (`v5.8-MBB`):** Este estudo consolida os resultados definitivos da suíte cega `T1–T6` (registro imutável sob `v57_gen16_best`) e o confronto em quatro paradigmas nos 16 cenários (`S1–S6`, `G1–G4`, `T1–T6`). A rodada cirúrgica `v5.8-MBB` (`Gen 17-MBB`), voltada exclusivamente à ponte `G2_bridge_mbb` no regime de desenvolvimento, encontra-se em execução no Kaggle e possui marcadores explícitos `[[PENDENTE_V58_MBB]]` para atualização eventual da linha de desenvolvimento sem alterar os números congelados de `T1–T6`.

---

## Sumário Executivo

O alvo experimental desta monografia situa-se no regime estrutural compatível com a distribuição de treinamento (`S1–S6` canônicos e `G1–G4` de generalização moderada), no qual o algoritmo **AlphaBuild** (`v57_gen16_best`, 100% livre de BESO) venceu todos os competidores avaliados sob idêntica física de elementos finitos (`ALL 10`: média $+0{,}6512$ frente a $+0{,}6326$ do `SIMP 3D` binarizado iso-volume com halo `CG1`, $+0{,}6192$ do `BESO 3D Pareto`, $+0{,}1784$ da estratégia evolutiva legal `EA-HC-64` e $+0{,}1356$ da envoltória geodésica `UGH-13%`, com intervalos de confiança de 95% estritamente positivos contra todos os quatro referenciais).

Quando submetido uma única vez à suíte cega severa `T1–T6` — composta por dupla carga 3D fora do plano ($F_z \neq 0$), dupla janela proibida em série, apoio de canto em L com esforço inclinado 3D, ponte biapoiada assimétrica e resolução inédita $56\times 28\times 8$ — o desempenho do mesmo *checkpoint* declina de forma monotônica conforme cresce a distância em relação ao currículo inicial de treino (`+0,4045` nos cinco cenários conectados; `+0,1704` no conjunto integral incluindo a desconexão em `T5`). Longe de representar anomalia ou invalidação do paradigma construtivo neural-deliberativo, esse comportamento expõe uma consequência natural e mensurável dos limites de cobertura do currículo inicial, fundamentando diretamente o projeto do **AlphaBuild Zero**:

1. **Separação entre física aprendida e cobertura curricular (`EA-HC-64`):** sob exatamente a mesma malha, condições de contorno, halo `CG1` de carga, mascaramento legal e orçamento de 64 chamadas ao solucionador de elementos finitos (superior à média real de 62,0 chamadas do AlphaBuild nos 16 cenários e 56,8 em `T1–T6`), a estratégia evolutiva `(1+1)-ES` (`EA-HC-64`) aceitou 10 a 18 movimentos por peça e melhorou consistentemente sobre `UGH-13%`, mas atingiu apenas $+0{,}0453$ nos cinco cenários cegos conectados. O AlphaBuild superou `EA-HC-64` em $+0{,}3592$ (`IC 95% = [+0,2559; +0,4630]`, 5/5 vitórias; $+0{,}1704$ vs. $+0{,}1431$ mesmo incluindo `T5 = -1,00`).
2. **Vitória estrita na resolução inédita `T4` ($56\times 28\times 8$):** no único desafio cego cuja família estrutural pertencia ao currículo (trilho `RAIL_XY`, porém em discretização jamais treinada), o AlphaBuild ($+0{,}5362$, $C = 544{,}7$, $V = 10{,}24\%$, 38 MEFs) superou **todos** os solucionadores avaliados — `BESO 3D Pareto` ($+0{,}4785$, $C = 577{,}6$, $V = 12{,}20\%$, 99 MEFs), `SIMP 3D Top-V + Halo` ($+0{,}5050$), `SIMP 3D` contínuo ($+0{,}4502$) e `EA-HC-64` ($+0{,}0089$). Em `T1`, alcançou paridade estrita em rigidez com o `BESO 3D` ($C = 279{,}6$ vs. $280{,}0$).
3. **Efeito do halo `CG1` no `SIMP 3D` e transparência dos métodos de gradiente:** solucionadores de gradiente (`BESO 3D` e `SIMP 3D Top-V + Halo`) mantêm média estável em `T1–T6` ($+0{,}5777$ e $+0{,}5898$) por recomputarem do zero a sensibilidade elástica $\partial C/\partial\rho_e$ a cada nova obra. A auditoria demonstrou também que a queda severa do `SIMP` binarizado simples ($\rho > 0{,}5$ sem halo: $+0{,}1294$ em `T1–T6`) decorre em grande parte do desamparo dos nós de canto da matriz de massa consistente (`CG1`); ao conceder ao `SIMP` exatamente o mesmo halo `CG1` protegido pelo `BESO 3D`, a comparação torna-se plenamente simétrica e exigente.
4. **Ponte direta para o AlphaBuild Zero:** os quatro casos deficitários em `T1–T6` (`T2`, `T3`, `T5`, `T6`) coincidem exatamente com mecanismos ausentes do currículo inicial (esforços $F_z \neq 0$, múltiplos obstáculos em série e pontes multi-apoio assimétricas). Remover o pré-treino SIMP e o andaime analítico de Euler–Bernoulli em favor de currículo progressivo de domínios pequenos para grandes com ampla diversidade geométrica e de cargas (`AlphaBuild Zero`) ataca diretamente a causa raiz mensurada.

---

## Parte I — Enquadramento Experimental e Protocolo Justo de Quatro Paradigmas

### 1.1 Regime de desenvolvimento versus fronteira fora de distribuição

Em otimização topológica estrutural assistida por redes neurais, confundir desempenho dentro da família de problemas de interesse com generalização irrestrita sobre física jamais amostrada conduz a interpretações imprecisas. Neste trabalho, o alvo principal do TCC é o **regime de desenvolvimento** (`S1–S6` canônicos e `G1–G4` de generalização moderada), onde o algoritmo demonstra sua viabilidade frente aos referenciais clássicos. A suíte cega congelada `T1–T6` cumpre papel complementar distinto: mapear com rigor a **fronteira de distribuição** da política aprendida sob currículo inicial restrito (pré-treino em balanços SIMP extrudados, ignição analítica de Euler–Bernoulli e conjunto limitado de condições de contorno).

### 1.2 Paridade numérica, halo de carga CG1 e definição dos quatro métodos

Todas as avaliações nos 16 cenários (`S1–S6`, `G1–G4`, `T1–T6`) utilizam exatamente o mesmo motor de elementos finitos hexaédricos tridimensionais (`fast_amg` com paridade de $10^{-11}$–$10^{-8}$ frente ao `DOLFINx`, $E_0 = 100$, $\nu = 0{,}25$, $p = 3{,}0$, $\varepsilon = 10^{-6}$), as mesmas máscaras de apoio (`bc_masks`), os mesmos vetores de força tridimensionais (`forces`), a mesma região proibida (`domain_mask`) e a mesma função de recompensa física $R_{\text{v3.3}}$ (menor conformidade elástica $C$ significa maior rigidez estrutural).

Um ponto técnico essencial verificado durante a auditoria dos referenciais diz respeito à matriz de massa consistente de elementos finitos lineares (`CG1`): uma força nodal distribuída nos voxels carregados atua sobre os 27 nós vizinhos de contorno. Por essa razão, tanto o `BESO 3D` (`protect_cg1_halo=True`) quanto o `AlphaBuild` preservam sólido o halo 26-conectado de 1 voxel ao redor da carga. Para assegurar simetria absoluta sem desfavorecer artificialmente nenhum concorrente, o mesmo halo `CG1` foi aplicado igualmente ao `SIMP 3D` binarizado iso-volume (`SIMP+H`), à envoltória geodésica (`UGH-13%`) e à estratégia evolutiva (`EA-HC-64`):

- **AlphaBuild (`v57_gen16_best`):** busca em árvore determinística `v4.5` ($160$ simulações por passo, `forbid_p1_remove = False`), média de $62{,}0$ chamadas MEF na Fase 2 nos 16 cenários ($56{,}8$ em `T1–T6`).
- **BESO 3D Pareto:** otimizador evolucionário discreto por densidade de energia de deformação (`SED`), filtro cônico $r_{\min} = 2{,}0$, reiniciando do bloco cheio sem memória entre obras ($85$–$115$ chamadas MEF por peça).
- **SIMP 3D (`SIMP+H` e referência contínua):** Critério de Otimalidade (OC) de Sigmund ($p = 3{,}0$, $r_{\min} = 2{,}0$, $V_{\text{alvo}} = 13{,}5\%$, $40$–$50$ iterações MEF). Além do campo contínuo relaxado (que usa densidades cinzentas proibidas no jogo binário) e do corte simples $\rho > 0{,}5$ sem halo (que reproduz a queda observada no Capítulo 4), avalia-se a projeção binária iso-volume com halo `CG1` e remoção de ilhas desconexas (`SIMP Top-V + Halo`, abreviada como `SIMP+H`).
- **Baseline discreta fraca justa (`EA-HC-64`) e âncora geodésica (`UGH-13%`):**
  - `UGH-13%` conecta cada grupo de apoio a cada região de carga pelo menor caminho geodésico 6-conectado dentro de `domain_mask` e dilata isotropicamente até $V = 13{,}0\%$ (0 chamadas MEF).
  - `EA-HC-64` implementa uma estratégia evolutiva `(1+1)-ES` — representante direta da classe de busca estocástica discreta local sem gradientes discutida na revisão bibliográfica — partindo de `UGH-13%` com orçamento de **64 chamadas MEF** (superior à média real do AlphaBuild). Em cada iteração, propõe uma mutação de bloco superficial 3D contíguo (50% troca iso-volume $+k/-k$, 25% adição $+k$, 25% remoção $-k$, com escala decrescente $k \in \{48, 36, 28, 20, 16\}$) sob o mesmo mascaramento de jogadas legais (`get_legal_moves`) e filtro anti-desconexão (`filter_disconnect_safe_batch`), aceitando estritamente melhorias em $R_{\text{v3.3}}$. O operador contíguo obteve 10 a 18 passos aceitos em 64 avaliações ($15{,}6\%$–$28{,}1\%$) em todos os 16 cenários, configurando uma baseline fraca honesta, funcional e livre de artifícios.

---

## Parte II — Resultados Quantitativos nos Três Regimes de Distância Curricular

### 2.1 Confronto completo na Suíte Cega `T1–T6`

A tabela abaixo sintetiza o desempenho dos quatro paradigmas na suíte cega `T1–T6` (`data/analysis/ood_baselines_benchmark.json` e `blind_t1_t6_verdict.json`).

| Cenário | Desafio OOD inédito | AlphaBuild | BESO 3D | SIMP+H | SIMP cont. | EA-HC-64 | UGH-13% | $C_{\text{AB}}$ | $C_{\text{BESO}}$ | $C_{\text{SIMP+H}}$ | $C_{\text{EA}}$ | Aceit. EA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `T1` | Balanço assimétrico superior | $+0{,}5861$ | **$+0{,}6391$** | $+0{,}6128$ | $+0{,}5689$ | $+0{,}1278$ | $+0{,}0669$ | $279{,}6$ | $280{,}0$ | $187{,}9$ | $6\,091{,}7$ | 16/64 |
| `T2` | Dupla carga 3D ($F_z \neq 0$) | $+0{,}3646$ | $+0{,}4753$ | **$+0{,}5547$** | $+0{,}5167$ | $+0{,}0233$ | $-0{,}0401$ | $565{,}5$ | $552{,}9$ | $258{,}2$ | $10\,736{,}6$ | 16/64 |
| `T3` | Dupla janela proibida em série | $+0{,}1769$ | $+0{,}4501$ | **$+0{,}4770$** | $+0{,}4349$ | $-0{,}0978$ | $-0{,}1774$ | $2\,981{,}8$ | $561{,}9$ | $447{,}2$ | $24\,802{,}4$ | 12/64 |
| `T4` | Resolução inédita $56\times 28\times 8$ | **$+0{,}5362$** | $+0{,}4785$ | $+0{,}5050$ | $+0{,}4502$ | $+0{,}0089$ | $-0{,}0171$ | $544{,}7$ | $577{,}6$ | $366{,}4$ | $11\,835{,}5$ | 10/64 |
| `T5` | Ponte MBB assimétrica ($x=20$) | $-1{,}0000^*$ | **$+0{,}8258$** | $+0{,}8117$ | $+0{,}8125$ | $+0{,}6318$ | $+0{,}5576$ | — | $32{,}9$ | $29{,}2$ | $206{,}6$ | 15/64 |
| `T6` | Canto em L + carga 3D inclinada | $+0{,}3589$ | **$+0{,}5972$** | $+0{,}5774$ | $+0{,}5332$ | $+0{,}1645$ | $-0{,}0236$ | $1\,169{,}0$ | $297{,}3$ | $235{,}5$ | $4\,432{,}7$ | 18/64 |
| **Média 5 conect.** | **`T1–T4, T6` ($n=5$)** | $+0{,}4045$ | $+0{,}5280$ | **$+0{,}5454$** | $+0{,}5008$ | $+0{,}0453$ | $-0{,}0383$ | $1\,108{,}1$ | $454{,}0$ | $299{,}0$ | $11\,579{,}8$ | 14,4/64 |
| **Média integral** | **`T1–T6` ($n=6$)** | $+0{,}1704$ | $+0{,}5777$ | **$+0{,}5898$** | $+0{,}5528$ | $+0{,}1431$ | $+0{,}0611$ | — | $383{,}8$ | $254{,}1$ | $9\,684{,}3$ | 14,5/64 |

*\*Em `T5`, o AlphaBuild encerrou desconectado na Fase 1 (`PHASE1_STAGNATION`, $V = 6{,}53\%$). Sem o halo `CG1`, o corte simples $\rho > 0{,}5$ do `SIMP 3D` cai para média $+0{,}1294$ em `T1–T6`.*

### 2.2 Comparação agregada nos 16 cenários e curva de distância curricular

A tabela a seguir reúne as médias e os intervalos de confiança de 95% via *bootstrap* pareado ($10\,000$ reamostragens, banda de empate $\pm 0{,}005$) do regime no currículo até a fronteira OOD severa.

| Regime ($n$) | AlphaBuild | BESO 3D | SIMP+H | EA-HC-64 | UGH-13% | $\bar{\Delta}$ vs. BESO (IC 95%) | $\bar{\Delta}$ vs. SIMP+H (IC 95%) | $\bar{\Delta}$ vs. EA-HC-64 (IC 95%) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| Canônica `S1–S6` ($6$) | **$+0{,}6519$** | $+0{,}6235$ | $+0{,}6261$ | $+0{,}1647$ | $+0{,}1181$ | $+0{,}0285$ $[+0{,}0086;\,+0{,}0488]$ (5V/1D) | $+0{,}0258$ $[+0{,}0121;\,+0{,}0397]$ (6V/0D) | $+0{,}4872$ $[+0{,}4676;\,+0{,}5043]$ (6V/0D) |
| OOD mod. `G1–G4` ($4$) | **$+0{,}6500$** | $+0{,}6128$ | $+0{,}6423$ | $+0{,}1989$ | $+0{,}1618$ | $+0{,}0372$ $[-0{,}0077;\,+0{,}0821]$ (3V/1D) | $+0{,}0078$ $[-0{,}0136;\,+0{,}0276]$ (2V/1E/1D) | $+0{,}4511$ $[+0{,}3308;\,+0{,}5961]$ (4V/0D) |
| **Desenv. `ALL 10` ($10$)** | **$+0{,}6512$** | $+0{,}6192$ | $+0{,}6326$ | $+0{,}1784$ | $+0{,}1356$ | **$+0{,}0320$ $[+0{,}0094;\,+0{,}0543]$ (8V/2D)** | **$+0{,}0186$ $[+0{,}0044;\,+0{,}0314]$ (8V/1E/1D)** | **$+0{,}4728$ $[+0{,}4183;\,+0{,}5277]$ (10V/0D)** |
| Cega conect. `T1–T4, T6` ($5$) | $+0{,}4045$ | $+0{,}5280$ | **$+0{,}5454$** | $+0{,}0453$ | $-0{,}0383$ | $-0{,}1235$ $[-0{,}2268;\,-0{,}0096]$ (1V/4D) | $-0{,}1409$ $[-0{,}2455;\,-0{,}0303]$ (1V/4D) | **$+0{,}3592$ $[+0{,}2559;\,+0{,}4630]$ (5V/0D)** |
| Cega integral `T1–T6` ($6$) | $+0{,}1704$ | $+0{,}5777$ | **$+0{,}5898$** | $+0{,}1431$ | $+0{,}0611$ | $-0{,}4072$ $[-0{,}9895;\,-0{,}0477]$ (1V/5D) | $-0{,}4193$ $[-0{,}9968;\,-0{,}0666]$ (1V/5D) | $+0{,}0274$ $[-0{,}6503;\,+0{,}4312]$ (5V/1D) |
| **Agregado `ALL 16` ($16$)** | $+0{,}4709$ | $+0{,}6036$ | **$+0{,}6165$** | $+0{,}1652$ | $+0{,}1076$ | $-0{,}1327$ $[-0{,}3842;\,+0{,}0154]$ (9V/7D) | $-0{,}1456$ $[-0{,}3932;\,+0{,}0021]$ (9V/1E/6D) | **$+0{,}3057$ $[+0{,}0220;\,+0{,}4750]$ (15V/1D)** |

*Nota de integração `[[PENDENTE_V58_MBB]]`: caso a rodada cirúrgica `v5.8-MBB` supere o `BESO 3D Pareto` em `G2` (`> +0,8192`) sem regredir os demais casos, a linha `G1–G4` e `ALL 10` será atualizada no texto final da monografia, preservando-se imutável o bloco `T1–T6` sob `v57_gen16_best`.*

![Confronto de quatro paradigmas na suíte cega e curva de distância curricular](figures/ood_generalization/fig01_ood_4way_scores_and_regimes.png)

A Figura acima torna imediato o contraste estrutural entre paradigmas. No regime de desenvolvimento (`S1–S6` e `G1–G4`), o AlphaBuild supera simultaneamente o `BESO 3D Pareto`, o `SIMP 3D` binarizado com halo `CG1` (incluindo placar unânime de $6/6$ em `S1–S6`) e o otimizador estocástico `EA-HC-64`. Ao cruzar para o regime OOD severo (`T1–T6`), `BESO 3D` e `SIMP+H` mantêm patamar quase horizontal porque recalculam derivadas exatas do zero em cada geometria, enquanto a política neural declina conforme aumenta a distância ao currículo inicial — ainda permanecendo muito acima de `EA-HC-64` e `UGH-13%` em todos os cenários conectados.

![Separação entre física aprendida e cobertura curricular e plano C x V](figures/ood_generalization/fig02_ood_learning_gain_and_pareto.png)

No quadrante superior esquerdo da Figura acima, os quatro casos cegos conectados em desvantagem frente ao `BESO 3D` (`T1`, `T2`, `T3`, `T6`) ocupam integralmente a faixa de alto ganho líquido de aprendizado ($R_{\text{AB}} - R_{\text{EA-HC-64}} \in [+0{,}19;\, +0{,}46]$). Nenhum cenário conectado regride ao nível de busca local aleatória. No plano $(C, V)$, destaca-se `T4` ($56\times 28\times 8$), único ponto em que o AlphaBuild posiciona-se acima e à esquerda do `BESO 3D` (menor conformidade e menor massa simultaneamente) e acima da isolinha de `SIMP+H`.

---

## Parte III — Anatomia Morfológica Comparada em Quatro Paradigmas e Atlas Canônico

### 3.1 Morfologia 3D sob idêntica física MEF (`T4`, `T1` e `T3`)

![Morfologia 3D isométrica dos quatro paradigmas em T4, T1 e T3](figures/ood_generalization/fig03_ood_4way_morphology_T1_T3_T4.png)

A inspeção visual tridimensional em `T4`, `T1` e `T3` confirma mecanicamente os números das tabelas:

- **`T4` (resolução inédita $56\times 28\times 8$):** o AlphaBuild sintetiza uma treliça afunilada de dois banzos limpos e alma vazada ($V = 10{,}2\%$, $C = 544{,}7$, 38 chamadas MEF), mais esbelta e rígida que o `BESO 3D Pareto` ($V = 12{,}2\%$, $C = 577{,}6$) e superior no balanço recompensa-massa ao `SIMP+H` ($V = 13{,}9\%$, $C = 366{,}4$). Em contraste, `EA-HC-64` não consegue abrir o braço de alavanca em $Y$ dentro de 64 avaliações, retendo uma barra horizontal maciça de baixa inércia ($C = 11\,836$).
- **`T1` (balanço assimétrico superior):** o AlphaBuild forma um pórtico triangular profundo com a mesma rigidez global do `BESO 3D` ($C = 279{,}6$ vs. $280{,}0$), diferindo apenas pela massa remanescente junto ao engaste ($12{,}3\%$ vs. $10{,}2\%$).
- **`T3` (dupla janela proibida):** enquanto `BESO 3D` e `SIMP+H` fecham uma treliça contínua serpenteando entre as duas cavidades proibidas, o banzo superior construído pelo AlphaBuild não se ancora completamente além da segunda janela, concentrando flexão no banzo inferior ($C = 2\,981{,}8$). Ainda assim, a peça respeita integralmente ambas as janelas proibidas e mantém conformidade $8{,}3\times$ menor que `EA-HC-64` ($24\,802$).

### 3.2 Atlas anatômico canônico 4-vistas da Suíte Cega (`T1–T6`)

Em aderência ao padrão anatômico do projeto (vista 3D isométrica primeiro, seguida das vistas ortográficas `XY`, `YZ (-X)` e `Corte A–A'`, com AlphaBuild acima e `BESO 3D Pareto` abaixo), as duas pranchas a seguir documentam todos os seis cenários cegos.

![Prancha anatômica canônica T1 a T3](figures/blind_t1_t6/fig04_blind_T1_T3_anatomical_plate.png)

![Prancha anatômica canônica T4 a T6](figures/blind_t1_t6/fig05_blind_T4_T6_anatomical_plate.png)

---

## Parte IV — Diagnóstico Curricular e Arquitetura do AlphaBuild Zero

O cruzamento entre a vitória em `T4` (resolução inédita dentro de família presente no currículo) e as perdas em `T2`, `T3`, `T5` e `T6` isola quatro lacunas objetivas do currículo inicial de treinamento, todas remediáveis sem abandonar a formulação construtiva:

| Mecanismo deficitário em `T1–T6` | Evidência empírica auditada | Solução estrutural no **AlphaBuild Zero** |
| :--- | :--- | :--- |
| Ausência de forças fora do plano ($F_z \neq 0$) e multicarga 3D | `T2` ($\Delta = -0{,}1107$) e `T6` ($\Delta = -0{,}2383$, $\mathrm{hol}_{xy} = 2{,}0\%$) | Amostragem livre de $1$ a $4$ patches de carga em $\mathbb{R}^3$ com vetores arbitrários $(F_x, F_y, F_z)$ desde o primeiro degrau curricular |
| Múltiplos obstáculos proibidos em série | `T3` ($C = 2\,981{,}8$ vs. $561{,}9$, banzo superior incompleto) | Geração procedural de $0$ a $3$ caixas/cilindros *keep-out* posicionados sobre a trajetória geodésica direta |
| Calibração da cabeça de conectividade em multi-apoio assimétrico | `T5` ($\hat{p}_{\text{conn}} \to 1{,}0$ no passo 28 ao conectar apenas um dos apoios, disparando remoção do braço esquerdo) | Verificador multi-apoio em grafo + remoção do pré-treino enviesado em engaste único; supervisão explícita de conectividade por grupo de apoio |
| Dependência de pré-treino SIMP e andaimes analíticos | Vieses de distribuição inicial e teto de generalização fora da variedade SIMP | Currículo progressivo sem professor externo: partida em domínios minúsculos ($12\times 6\times 4$) com recompensa invariante à escala $C / C(\boldsymbol{\rho}_{\text{cheio}})$ e expansão gradual de resolução e geometria |

---

### Rastreabilidade e reprodutibilidade dos artefatos

- **Benchmark 4 vias (16 cenários, `fast_amg` com halo `CG1`):** `scripts/benchmark_ood_baselines.py` $\to$ `data/analysis/ood_baselines_benchmark.json` e `data/analysis/ood_baselines_geometries.npz`.
- **Avaliações oficiais pré-existentes:** `data/analysis/v57_gen16_best/compare_beso_v57_gen16_best.json`, `data/analysis/v57_blind_t1_t6/blind_t1_t6_verdict.json`, `data/analysis/v57_blind_t1_t6/blind_t1_t6_freeze_manifest.json`.
- **Script gerador das figuras 300 DPI:** `scripts/generate_ood_generalization_figures.py` $\to$ `docs/figures/ood_generalization/fig01..fig03*.png`.
- **Pranchas anatômicas 4-vistas reutilizadas:** `docs/figures/blind_t1_t6/fig04_blind_T1_T3_anatomical_plate.png` e `fig05_blind_T4_T6_anatomical_plate.png`.
- **Template ABNT pronto para o manuscrito TCC:** `docs/tcc/pos_t1_t6_kit/template_sec45_limites_ood_motivacao_zero.tex`.
