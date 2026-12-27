# Estudo Técnico — AlphaBuild v5.5 (Gerações 11 e 12): Progressão Visual, Anatomia dos Designs Vencedores e Curvas de Pareto frente ao BESO 3D

**Escopo:** Análise empírica e morfológica da campanha `v5.5` (Gerações 11 e 12, 100% livre de dados do BESO 3D e com regras de inferência inalteradas)  
**Referência experimental:** Kernel `gustavomello9600/alphabuilder-v5-5-path-a-gen11-12` (commit `680cb6a`, `642,4 min` em `2 × Tesla T4`)  
**Data:** 27 de dezembro de 2026

---

## Parte I — Escopo, Invariantes e Progressão da Linhagem (Gen 0 a Gen 12)

O objetivo da campanha `v5.5` (Gerações 11 e 12) foi verificar se o algoritmo construtivo **AlphaBuild** — que monta estruturas tridimensionais discretas voxel a voxel a partir dos apoios até as cargas, guiado por uma rede neural informada por física (`Phys-UViT 3D`) acoplada a uma árvore de busca de Monte Carlo (`MCTS`) — consegue superar sistematicamente a fronteira de eficiência do algoritmo clássico de otimização topológica discreta **BESO 3D** (*Bi-directional Evolutionary Structural Optimization*) sem utilizar nenhuma amostra gerada pelo próprio BESO durante o treinamento e sem alterar nenhuma regra do motor de inferência em produção.

Na campanha imediatamente anterior (`v5.4`, Gerações 9 e 10), a rede havia escapado pela primeira vez do mínimo local de vigas maciças (onde o material se acumula perto do eixo neutro em vez de se afastar para os bordos tracionado e comprimido). Ainda assim, um problema geométrico recorrente derrubou a média da Geração 10 em `S1–S6` para `+0,4906`: em cerca de 90% das partidas de autojogo, um dos dois banzos atingia a região da carga alguns passos antes do segundo banzo. Como a transição entre a Fase 1 (crescimento topológico sem análise estrutural) e a Fase 2 (refinamento com avaliação pelo Método dos Elementos Finitos, MEF) ocorria imediatamente nesse primeiro toque, o segundo banzo ficava desconectado da carga, apresentava energia de deformação praticamente nula e acabava sendo removido durante o refinamento.

A campanha `v5.5` atacou essa falha com quatro ajustes estritamente restritos à etapa de coleta e treinamento (mantendo intacta a avaliação em inferência pura com apenas 1 resolução de elementos finitos por passo da Fase 2):

1. **Sincronização de avanço dual-banzo na Fase 1:** durante a coleta em autojogo, a política de crescimento recebe um viés dinâmico que acelera o banzo atrasado e reduz o passo do banzo adiantado, buscando chegada simultânea à carga.
2. **Candidato de fechamento e escudo anti-amputação na Fase 2:** nos primeiros passos após a conexão, o torneio contrafactual de treino (comparação direta de movimentos candidatos via MEF apenas durante o treinamento) protege os voxels do banzo atrasado contra remoção prematura e testa um candidato de fechamento para completar o circuito estrutural.
3. **Alívio controlado de volume pós-fechamento:** após o fechamento dos dois banzos, o torneio libera remoções interiores mais cedo (`V >= 11,5%`) e restringe adições quando a massa já está controlada, empurrando as estruturas de `13–15%` para a faixa de `8–11%`.
4. **Higiene de vacuidade no banco de repetição (*Replay Buffer*):** ao retreinar a rede sobre o histórico acumulado de partidas (técnica em que episódios de várias gerações são misturados para estabilizar o aprendizado), mantiveram-se 100% das sondas de elementos finitos para calibrar a previsão de rigidez e de recompensa, mas foram mascarados os alvos de política da Fase 2 e do mapa global (*blueprint*) provenientes de episódios colapsados em vigas maciças (vacuidade lateral abaixo de `22%` e `25%`, respectivamente).

### 1.1 Progressão quantitativa da linhagem completa (Gen 0 a Gen 12)

A Tabela 1 reúne todas as gerações avaliadas sob o mesmo protocolo determinístico de inferência pura (`S1–S6` como suíte canônica de vigas em balanço e `G1–G4` como suíte de generalização geométrica e multirresolução, além da média combinada 50/50 chamada `Combo`).

| Marco / Geração (Inferência Pura) | `S1–S6` | `G1–G4` | `Combo` | `V` (`S1–S6`) | `Hol` (`S1–S6`) | `Iy` (`S1–S6`) | `Value MAE` (`S1–S6`) | Vitórias vs. BESO |
|:---|---:|---:|---:|---:|---:|---:|---:|:---:|
| Gen 0 (`Stage 5 Phys-UViT 3D`) | `+0,0762` | — | — | `7,67%` | `3,4%` | `0,037` | `0,4630` | `0/6` |
| Gen 2 (`v4.4`) | `+0,5277` | `+0,3808` | `+0,4542` | `14,42%` | `11,3%` | `0,214` | `0,0525` | `0/10` |
| Gen 5 (`v4.4`) | `+0,5001` | `+0,4293` | `+0,4647` | `14,96%` | `6,5%` | `0,188` | `0,0406` | `0/10` |
| Gen 7 (`v4.5`) | `+0,4904` | `+0,4396` | `+0,4650` | `15,81%` | `3,2%` | `0,159` | `0,0396` | `0/10` |
| Gen 8 (`v5.0`) | `+0,5093` | `+0,4442` | `+0,4768` | `16,27%` | `2,6%` | `0,195` | `0,0303` | `0/10` |
| `v5.3` PoC (Euler-Bernoulli, `best`) | `+0,5271` | `+0,5338` | `+0,5305` | `12,71%` | `16,3%` | `0,206` | `0,1088` | `0/10` |
| Gen 9 (`v5.4`) | `+0,5288` | `+0,4672` | `+0,4980` | `13,23%` | `18,9%` | `0,248` | `0,1171` | `0/10` |
| Gen 10 (`v5.4`) | `+0,4906` | `+0,4813` | `+0,4859` | `14,36%` | `9,1%` | `0,196` | `0,0617` | `1/10` (`S6`) |
| **Gen 11 (`v5.5 best.pt`, ép. 5)** | `+0,5480` | `+0,3983` | `+0,4732` | `13,09%` | `24,4%` | `0,308` | `0,0882` | `1/10` (`S1`) |
| **Gen 12 Primary (`v5.5 last.pt`, ép. 6)** | **`+0,5710`** | `+0,4884` | `+0,5297` | `12,16%` | **`33,0%`** | **`0,325`** | `0,0725` | **`4/10` (`S1, S4, S6, G3`)** |
| **Gen 12 Alt (`v5.5 best.pt`, ép. 1)** | `+0,5469` | **`+0,5336`** | **`+0,5403`** | **`12,04%`** | `26,0%` | `0,304` | `0,0887` | **`3/10` (`S1, G1, G3`)** |
| **Referência: BESO 3D Pareto** | **`+0,6235`** | **`+0,6128`** | **`+0,6181`** | `11,03%` | `60,8%` | `0,393` | — | — |

A Figura 1 sintetiza visualmente essa trajetória em quatro painéis complementares. No painel (A), o regime inicial de vigas maciças (`v4.4` a `v5.0`) oscila num teto rígido próximo de `+0,50` em `S1–S6` e `+0,47` no `Combo`, incapaz de vencer qualquer cenário frente ao BESO 3D Pareto. A partir da `v5.5`, o salto é simultâneo em rigidez por massa e em consistência: a Geração 11 já estabelece um novo recorde em `S1–S6` (`+0,5480`), e a Geração 12 Primary (`last.pt`) eleva esse marco para **`+0,5710`** (reduzindo a distância até o BESO 3D Pareto para apenas `-0,0525`), enquanto a Geração 12 Alt (`best.pt`, selecionada pela menor perda combinada de validação na época 1) atinge **`+0,5336`** em `G1–G4` e **`+0,5403`** no `Combo` (novo recorde histórico geral da linhagem livre de BESO).

![Progressão completa da linhagem BESO-free da Gen 0 à Gen 12 v5.5](figures/v55_fig1_lineage_progression.png)

O painel (B) explica o mecanismo físico subjacente ao salto de escore. Entre a Gen 8 (`v5.0`) e a Gen 12 (`last.pt`), a vacuidade média lateral em `S1–S6` (*hollowness*, razão entre vazios internos envolvidos pelo contorno estrutural e a altura total da envoltória na projeção XY) multiplicou-se por **12,7 vezes** (`2,6% -> 33,0%`), enquanto a fração volumétrica caiu de `16,27%` para `12,16%` (`-4,11` pontos percentuais de material). Em paralelo, o momento de inércia normalizado transversal $I_y$ subiu de `0,195` para `0,325`. Em termos de resistência dos materiais, o algoritmo deixou de depositar massa ociosa próxima à linha neutra e passou a concentrar área resistente nos banzos extremos, aumentando o braço de alavanca interno contra a flexão com menos material.

O painel (C) registra um segundo marco importante: a transferência gradual de autonomia da referência física de Euler-Bernoulli para a própria cabeça de mapa global da rede (*blueprint head*, mecanismo de auto-desvanecimento chamado Opção 2). Durante a coleta em autojogo, a rede só assume a condução da Fase 1 quando sua própria predição no passo zero (domínio completamente vazio) é conectada, vazada (`Hol >= 22%`), tem boa inércia (`Iy >= 0,26`) e núcleo interno bem definido (`>= 400` voxels vazios). Na Gen 10, apenas `12,5%` das partidas (`3/24`) atendiam a esse critério; na Gen 11 a taxa dobrou para `25,0%` (`9/36`); e na Gen 12 ultrapassou a marca de maioria absoluta, chegando a **`54,2%` (`13/24` episódios conduzidos puramente pelo *blueprint* neural)**. Ao término do treino DDP (paralelismo distribuído de dados em duas placas gráficas `Tesla T4`) da Gen 12, o checkpoint `v55_gen12_best.pt` atingiu **`7/10` cenários prontos no passo zero (`100%` dos seis cenários `S1–S6` mais `G1`)**, frente a `2/10` na Gen 10 e `4/10` na Gen 11.

O painel (D) acompanha o treinamento supervisionado sobre os dados coletados (6 épocas na Gen 11 em `38,3 min` e 6 épocas na Gen 12 em `42,8 min`). A acurácia de ordenação entre jogadas candidatas irmãs (*Sibling Accuracy*, medida de quão bem a cabeça de valor distingue qual entre dois estados vizinhos tem melhor desempenho real de elementos finitos) subiu para **`93,3%`** na época 1 da Gen 12 (com `92,9%` de acurácia global par-a-par e erro absoluto médio de valor `ValSP MAE = 0,0261`), enquanto o índice de sobreposição volumétrica (*Dice*) do mapa global previsto no domínio vazio (`SP_BP0`) saltou de `0,738` na Gen 11 para **`0,847`** na Gen 12.

### 1.2 Telemetria de coleta em autojogo e maturidade do mapa global neural

A Figura 2 detalha os `60` episódios coletados na campanha `v5.5` (`36` na Gen 11 em `250,5 min` e `24` na Gen 12 em `164,7 min`, dimensionados automaticamente pelo guarda de tempo limite de `11,3 h` da sessão). A taxa de conexão bem-sucedida subiu de `88,9%` (`32/36`) na Gen 11 para `91,7%` (`22/24`) na Gen 12, elevando a recompensa média dos episódios conectados de `+0,5825` (`V = 11,71%`) para **`+0,6240`** (`V = 10,99%`), já no patamar numérico do BESO 3D Pareto durante a exploração em autojogo.

![Telemetria dos 60 episódios de autojogo e evolução do Blueprint Neural Passo-0](figures/v55_fig8_selfplay_collection_and_neural_bp.png)

No painel (A) da Figura 2, observa-se que os episódios conduzidos pelo *blueprint* neural na Gen 12 (quadrados azuis preenchidos) concentram-se diretamente na região-alvo de alta eficiência (`V <= 11%` e `Score > +0,62`, com picos individuais entre `+0,77` e `+0,84` a volumes de `7,9%–8,6%`). No painel (B), o mapa de calor mostra cenário por cenário a consolidação da cabeça de *blueprint* no passo zero entre pós-Gen 10, pós-Gen 11 e pós-Gen 12 (`best.pt`): todos os seis cenários canônicos `S1–S6` tornaram-se vazados e válidos (`Hol` entre `31,5%` e `52,6%`), restando pendentes apenas `G2` (ponte MBB, cujo mapa neural ainda refletia a meia-ponte histórica com `Hol = 0,0%`), `G3` (`Hol = 18,6%`, muito próximo do limiar de `22%`) e `G4` (malha espessa `48×24×12`, cuja projeção já é `42,3%` vazada mas perdeu conectividade no limiar binário estrito).

---

## Parte II — Placar Completo vs. BESO 3D Pareto e Dominância nas Curvas $C(V)$

A Tabela 2 apresenta o desempenho completo de todos os 10 cenários em inferência pura para `v55_gen12_last.pt` (Primary) e `v55_gen12_best.pt` (Alt), lado a lado com o BESO 3D Pareto, incluindo a auditoria topológica de componentes 6-conectados (`cc6`, onde `cc6 = 1` indica corpo monolítico único sem ilhas soltas) e a auditoria de padrões de tabuleiro de xadrez 3D (`cb3D`, cubos alternados `2×2×2` sem contato de face).

| Cenário | Gen 12 `last.pt` | Gen 12 `best.pt` | BESO Pareto | $\Delta$ Melhor vs. BESO | $V$ (%) (Melhor) | $C$ (Melhor / BESO) | `Hol` (%) | `cc6` / `cb3D` |
|:---|---:|---:|---:|---:|---:|:---|---:|:---:|
| **`S1` (Balanço longo)** | **`+0,6102`** | **`+0,6037`** | `+0,5676` | **`+0,0425` (WIN)** | `7,21%` | `551,3` / `289,6` | `60,7%` | `1` / `0` |
| `S2` (Balanço inf.) | `+0,3921` | `+0,3734` | `+0,5210` | `-0,1289` | `15,89%` | `483,9` / `381,1` | `6,6%` | `2` / `0` |
| `S3` (Balanço sup.) | `+0,5692` | `+0,5516` | `+0,7046` | `-0,1353` | `17,08%` | **`142,5`** / `162,9` | `10,5%` | `1` / `0` |
| **`S4` (Trilho `RAIL_XY`)** | **`+0,5303`** | `+0,5209` | `+0,5259` | **`+0,0044` (WIN)** | `10,90%` | `508,4` / `471,5` | `51,2%` | `1` / `0` |
| `S5` (`RAIL_XY` 3D exc.) | `+0,5007` | `+0,4336` | `+0,6056` | `-0,1049` | `14,00%` | `370,9` / `364,8` | `21,2%` | `1` / `0` |
| **`S6` (Balanço curto)** | **`+0,8234`** | `+0,7982` | `+0,8160` | **`+0,0074` (WIN 3×)** | **`7,89%`** | **`121,4`** / `124,3` | `48,1%` | `1` / `0` |
| **`G1` (Dupla aba 30°)** | `+0,3366` | **`+0,5419`** | `+0,5176` | **`+0,0243` (WIN)** | `13,32%` | `316,6` / `203,0` | `37,6%` | `1` / `0` |
| `G2` (Ponte MBB) | `+0,5178` | `+0,5143` | `+0,8192` | `-0,3014` | `10,42%` | `457,3` / `50,2` | `0,7%` | `3` / `0` |
| **`G3` (Janela proibida)** | **`+0,5194`** | **`+0,5171`** | `+0,4529` | **`+0,0665` (WIN)** | `9,41%` | `697,6` / `601,8` | `55,9%` | `1` / `0` |
| `G4` (Bloco 3D 48×24×12) | `+0,5799` | `+0,5613` | `+0,6616` | `-0,0817` | `9,40%` | `469,8` / `231,0` | `46,9%` | `1` / `0` |

Três constatações emergem diretamente dos números auditados:

1. **Zero artefatos numéricos de *checkerboard* 3D (`cb3D = 0` em 100% das 30 estruturas avaliadas nas Gens 11 e 12).** Em todos os cinco designs vencedores (`S1`, `S4`, `S6`, `G1` e `G3`), a conectividade é estritamente monolítica (`cc6 = 1`), com zero voxels isolados sem vizinho de face (`z0 = 0`) e incidência de padrão diagonal 2D entre `0,1%` e `0,2%` — igual ou inferior à do próprio BESO 3D Pareto (`0,0%–0,5%`).
2. **Cinco cenários distintos já superam o BESO 3D Pareto em inferência pura**, sendo `4/10` em um único checkpoint (`v55_gen12_last.pt`: `S1`, `S4`, `S6` e `G3`) e `3/10` no checkpoint alternativo (`v55_gen12_best.pt`: `S1`, `G1` e `G3`). Em `S6`, a vitória é tripla e incondicional: o AlphaBuild supera o BESO simultaneamente em recompensa (`+0,8234 > +0,8160`), em rigidez (`C = 121,4 < 124,3`) e em economia de massa (`V = 7,89% < 8,04%`).
3. **Separação causal limpa entre vitórias e gargalos:** a Figura 3 exibe no painel (A) o salto por cenário entre a Gen 10 e a Gen 12 e, no painel (B), a margem frente ao BESO ($\Delta\text{Score}$) em função da vacuidade lateral e do número de ilhas. Todas as vitórias situam-se estritamente na região monolítica vazada (`cc6 = 1` e `Hol >= 37,6%`). Já a seta tracejada sobre `G1` ilustra um experimento natural decisivo: quando `G1` conecta apenas uma das duas abas de apoio (`last.pt`, `cc6 = 2`, `Hol = 2,6%`), o escore cai para `-0,181` abaixo do BESO; quando conecta as duas abas (`best.pt`, `cc6 = 1`, `Hol = 37,6%`), o mesmo cenário salta **`+0,205`** e vence o BESO por `+0,024`.

![Comparação cenário a cenário e causalidade estrutural do gap residual](figures/v55_fig2_scenario_head2head_and_gap.png)

### 2.1 Comparação justa nas curvas completas de Pareto $C(V)$ e em volume igual (*Iso-V*)

Uma crítica legítima a qualquer avaliação por função escalar de recompensa é perguntar se a vitória decorre apenas do peso relativo entre rigidez e volume ou se o algoritmo realmente produz estruturas melhores na curva física de compromisso $C(V)$ (menor energia de deformação adimensional $C$ para a mesma fração volumétrica $V$). A Figura 4 responde a essa questão exibindo, para todos os 10 cenários, a trajetória iterativa completa do BESO 3D desde volumes altos até seu ponto de colapso ou desconexão (marcado pelo `×` vermelho), comparada aos pontos das gerações `Gen 10`, `Gen 11` e `Gen 12`.

![Curvas completas de Pareto C(V) do BESO 3D vs. trajetória Gen 10 a Gen 12](figures/v55_fig3_pareto_cv_curves.png)

A leitura direta dos dez gráficos revela um fenômeno físico notável no **regime ultra-leve (`V = 7%–11%`)**:

- **`S1` (Balanço longo):** o AlphaBuild opera intacto em **`V = 7,21%`** com `C = 551,3` (`cc6 = 1`), ao passo que o BESO 3D já colapsa em **`V = 8,25%`** (`C = 250.345,7`, perda de rigidez superior a 450 vezes) e desconecta abaixo desse volume.
- **`S4` (Trilho `RAIL_XY`):** em volume equivalente (`V = 10,90%` no AlphaBuild vs. `V = 10,97%` na trajetória do BESO), a estrutura gerada pelo AlphaBuild é **7,8 vezes mais rígida** (`C = 508,4` contra `C = 3.946,7` do BESO no mesmo volume).
- **`S6` (Balanço curto):** o ponto da Gen 12 (`last.pt`, círculo azul) situa-se estritamente **abaixo e à esquerda** do losango preto do BESO 3D Pareto (`V = 7,89% < 8,04%` e `C = 121,4 < 124,3`), configurando dominância de Pareto estrita.
- **`G1` (Dupla aba com carga a 30°):** no checkpoint `best.pt` (`V = 13,32%`, `C = 316,6`), o AlphaBuild é **4,0 vezes mais rígido** que o BESO 3D no mesmo volume (`V = 13,25%`, `C = 1.263,9`), superando o pico Pareto do BESO (`+0,5419 > +0,5176`) com `3,67 p.p.` menos material.
- **`G3` (Janela proibida):** o BESO 3D desconecta completamente ao tentar descer abaixo de **`V = 12,97%`**, enquanto o AlphaBuild constrói dois banzos contínuos contornando a janela com apenas **`V = 9,41%`** (`-3,56 p.p.` mais leve que o limite mínimo de sobrevivência do BESO) e vence o escore Pareto por `+0,0665`.
- **`G4` (Bloco 3D espesso `48×24×12`):** mesmo perdendo para o pico Pareto do BESO (`V = 10,45%`, `C = 231,0`), em volume igual (`V = 9,40%` vs. `V = 9,32%` do BESO) o AlphaBuild já é **mais rígido que o BESO** (`C = 469,8 < 581,7`, `+0,5799 > +0,5492`).

Em síntese, como o BESO 3D remove material de fora para dentro a partir do bloco cheio por gradientes locais de sensibilidade, suas hastes delgadas tendem a romper ou a oscilar violentamente (picos serrilhados visíveis na Figura 4) abaixo de `10%–13%` de volume. A construção aditiva de baixo para cima aprendida pelo AlphaBuild evita esse colapso erosivo e alcança configurações treliçadas íntegras onde o método evolutivo clássico deixa de convergir.

---

## Parte III — Anatomia Morfológica e Dinâmica Construtiva dos 5 Designs Vencedores

Para inspecionar a forma real das estruturas tridimensionais geradas, adota-se o padrão ortográfico em três vistas: (1) elevação lateral **XY** (espessura média em profundidade Z, apoios em cinza escuro/âmbar, vetor de carga em vermelho e linha de corte `A–A'` na metade do vão ocupado em X); (2) fachada frontal **YZ (`-X`)** observada no sentido da carga para os apoios (voxels mais próximos da carga em tom mais escuro); e (3) **Corte `A–A'` (`-X`)** mostrando em preto sólido a seção transversal exata cortada no plano médio sobre o fundo rebatido até o apoio. Em cada par, o design do **AlphaBuild Gen 12** aparece **em cima (azul)** e a referência do **BESO 3D Pareto** aparece **embaixo (cinza)**, alinhados na mesma escala.

### 3.1 Comparação morfológica 3-vistas dos cinco vencedores (`S1`, `S4`, `S6`, `G1`, `G3`)

A Figura 5 reúne a anatomia completa dos cinco designs vencedores lado a lado com suas respectivas contrapartes do BESO 3D Pareto.

![Anatomia ortográfica 3-vistas dos 5 designs vencedores da Gen 12 vs. BESO 3D Pareto](figures/v55_fig4_winners_3view_anatomy.png)

A inspeção visual das três vistas revela escolhas estruturais coerentes com a mecânica clássica de treliças de Michell e vigas-parede:

- **`S1` (Balanço longo, `+0,6102` vs. `+0,5676`):** o AlphaBuild forma uma treliça em V limpo e esbelto com dois banzos periféricos convergindo simetricamente na ponta carregada (`V = 7,21%`, `Hol = 60,7%`), dispensando as diagonais intermediárias pesadas que elevam o volume do BESO para `12,83%`. No **Corte `A–A'` (`x = 32`)**, vê-se nitidamente dois banzos compactos separados por um núcleo completamente vazio, com simetria perfeita em relação ao plano médio em Z.
- **`S4` (Trilho `RAIL_XY`, `+0,5303` vs. `+0,5259`):** sob apoio deslizante na direção Z (onde apenas os deslocamentos X e Y são restringidos em `x = 0`), a rede posiciona os dois banzos nos extremos superior e inferior do domínio (`Iy = 0,498`, **superior ao próprio BESO** `Iy = 0,407`!), resultando em um corte `A–A'` com maior braço de alavanca vertical e menor volume (`10,90%` vs. `11,54%`).
- **`S6` (Balanço curto profundo, `+0,8234` vs. `+0,8160` — vitória tripla):** a razão de aspecto curta (`L/H ≈ 1,1`) transforma a estrutura em um console curto clássico (modelo biela-tirante). O AlphaBuild projeta um tirante superior e uma biela inferior mais afastados que os do BESO (`Iy = 0,382` contra `0,275`), com espessamento contínuo em direção ao ponto de carga. O resultado é visível no **Corte `A–A'` (`x = 19`)**: as duas mesas resistentes do AlphaBuild são mais bem distribuídas em Z e mais separadas em Y, entregando simultaneamente menor volume (`7,89%`) e maior rigidez (`C = 121,4`).
- **`G1` (Dupla aba engastada com carga inclinada a 30°, `best.pt`, `+0,5419` vs. `+0,5176`):** a assimetria da carga inclinada para a direita/baixo produz um banzo superior tracionado mais esguio ancorado na aba superior e uma escora inferior comprimida mais robusta ancorada na aba inferior, exatamente como no BESO — porém sem a concentração excessiva de massa perto do engaste (`V = 13,32%` contra `16,99%` do BESO) e com corte `A–A'` limpo (`cc6 = 1`).
- **`G3` (Janela proibida central, `+0,5194` vs. `+0,4529`):** a rede contorna integralmente a caixa proibida hachurada em vermelho com dois banzos paralelos quase horizontais sobre os bordos superior e inferior (`Iy = 0,492` vs. `0,346` do BESO), convergindo suavemente após a janela até a carga com `3,56 p.p.` menos volume e sem nenhuma diagonal supérflua.

### 3.2 Dinâmica passo a passo: por que os vencedores convergem em ~65 passos

A Figura 6 mostra a evolução temporal completa (passo a passo extraído diretamente dos bancos SQLite da avaliação) de volume $V(t)$, vacuidade $\text{Hol}(t)$, *compliance* $C(t)$ e recompensa $R(t)$ nos cinco designs vencedores.

![Dinâmica passo a passo da construção dos 5 designs vencedores](figures/v55_fig5_winners_phase_trajectories.png)

O padrão construtivo é notavelmente consistente:

1. **Fase 1 ultrarrápida e já vazada (`22–26` passos, 0 análises de elementos finitos):** antes mesmo do primeiro cálculo de MEF, os dois banzos crescem separados com vacuidade inicial entre `50%` e `80%`, conectando-se à carga com apenas `3,3%–5,1%` de volume.
2. **Entrada limpa na Fase 2 (`S1`, `S6`, `G3`):** quando ambos os banzos fecham juntos na carga, a *compliance* inicial $C_0$ já entra baixa (`2.730` em `S1`, `4.182` em `S6`, `11.894` em `G3`), permitindo que a recompensa $R(t)$ ultrapasse a linha tracejada do BESO 3D Pareto em menos de `10–15` passos de refinamento.
3. **Recuperação contrafactual em `S4` e `G1`:** mesmo quando um dos banzos toca a carga um ou dois passos antes (`C_0 = 294.965` em `S4` e `110.604` em `G1`), o espaço restante até o segundo banzo é suficientemente curto para que a busca MCTS na Fase 2 feche o triângulo nos primeiros passos, derrubando $C(t)$ em quase três ordens de grandeza (`295k -> 508` em `S4`; `111k -> 317` em `G1`) e encerrando o episódio por parada voluntária (`MCTS_STOP` ou convergência de recompensa) entre os passos `61` e `75`, usando pouquíssimas remoções (`12` a `48` voxels removidos ao todo).

### 3.3 Sequência cinematográfica de construção (`S1`, `S6` e `G3`)

Para visualizar diretamente como a rede "desenha" a estrutura do zero sem nenhum guia auxiliar na inferência, a Figura 7 apresenta cinco instantes congelados da projeção lateral `XY` (`25%` da Fase 1, `75%` da Fase 1, instante exato de conexão `P1 -> P2`, metade da Fase 2 e estado final) ao lado do design final do BESO 3D Pareto para os três casos emblemáticos (`S1`, `S6` e `G3`).

![Sequência visual de construção dos 3 designs emblemáticos S1, S6 e G3](figures/v55_fig6_winning_filmstrip_s1_s6_g3.png)

Fica evidente na primeira coluna (`t = 6..7`, menos de `1,4%` de volume) que a `Phys-UViT 3D` já semeia simultaneamente as raízes superior e inferior nos cantos de máxima alavanca do engaste — sem jamais tentar atravessar o miolo neutro ou a janela proibida de `G3`. Nos quadros de `75%` da Fase 1 (`t = 16..20`), os dois banzos avançam simetricamente em pinça rumo à carga; no quadro central (`Conexão`), fecham um triângulo enxuto com `3,3%–5,1%` de massa; e na Fase 2 a busca limita-se a dosar a espessura dos banzos segundo o fluxo real de tensões (alargando junto ao apoio onde o momento fletor é máximo e afinando junto à carga, especialmente visível no afunilamento limpo entre `t = 43` e `t = 65` em `S6`).

---

## Parte IV — Diagnóstico Visual dos 5 Cenários de Gap Residual (`S2`, `S3`, `S5`, `G2`, `G4`)

Se cinco cenários já superam o BESO 3D Pareto, o que explica a distância residual de `-0,0525` na média de `S1–S6` (`+0,5710` vs. `+0,6235`) e de `-0,0792` em `G1–G4` (`+0,5336` no `best.pt` vs. `+0,6128`)? A Figura 8 coloca os cinco cenários ainda atrás do BESO sob a mesma lupa ortográfica pareada (`Em cima = AlphaBuild Gen 12`, `Embaixo = BESO 3D Pareto`), tornando o diagnóstico imediatamente visível.

![Diagnóstico ortográfico 3-vistas dos 5 cenários de gap residual](figures/v55_fig7_gap_scenarios_3view_diagnosis.png)

A inspeção visual agrupa os cinco casos em apenas **três causas bem delimitadas**:

1. **Chegada assíncrona em balanços verticalmente excêntricos (`S2` e `S3`) — explica `-0,0440` dos `-0,0525` do gap de `S1–S6`:**
   - Em `S2` (carga baixa em `y = 6`) e `S3` (carga alta em `y = 24`), o banzo próximo da carga tem percurso geométrico mais curto que o banzo diagonal oposto. Na Fase 1, o banzo curto encosta primeiro na carga (`C_0 = 167k` em `S2` e `123k` em `S3`), disparando o refinamento antes de o segundo banzo fechar.
   - Sem o fechamento imediato, a Fase 2 entra em modo defensivo: executa entre `2.688` e `3.312` adições e `792` a `832` remoções até estourar o limite de `96` passos (`MAX_PHASE2_STEPS`), engordando a viga para `15,89%` (`S2`) e `17,08%` (`S3`) com vacuidade colapsada (`6,6%` e `10,5%`, visível no bloco maciço do **Corte `A–A'`**).
   - Um dado revelador em `S3`: o AlphaBuild já atinge **maior rigidez que o BESO** (`C = 142,5 < 162,9`), perdendo o escore exclusivamente pelo excesso de `+6,23 p.p.` de volume gasto para compensar a falta de separação entre banzos (`Iy = 0,271` vs. `0,375` no BESO).
   - A auditoria do treino `v5.5` revelou duas raízes técnicas diretas para essa persistência: (i) a sincronização da `v5.5` equilibrava apenas a *fração preenchida* de cada banzo — não a *distância restante até a carga*, que continua desigual em geometrias assimétricas — e não era aplicada no nó raiz da Fase 1; e (ii) o filtro de vacuidade do conjunto de treino (`--sp-policy-min-hollow`) mascarava apenas a política da Fase 2, deixando trajetórias antigas de banzo único das versões `v5.3`/`v5.4` continuarem supervisionando a política da Fase 1. Além disso, o candidato de fechamento da Fase 2 venceu apenas `5/390` vezes (`2/217` na Gen 11 e `3/173` na Gen 12) porque adicionava voxels espalhados ao redor do banzo solto sem transpor a lacuna em um único passo, sendo rejeitado pela região de confiança quando a *compliance* não caía imediatamente.

2. **Defeito físico de conectividade multi-apoio na ponte biapoiada (`G2_bridge_mbb`, `-0,3014`) — principal gargalo de `G1–G4`:**
   - O quarto par da Figura 8 dispensa longas explicações: enquanto o BESO 3D constrói um arco biapoiado completo conectando o pino esquerdo (`x = 0`) ao rolete direito (`x = 63`) com tirante inferior (`C = 50,2`, `Hol = 54,3%`), o AlphaBuild liga apenas o apoio esquerdo à carga central superior e deixa o rolete direito desconectado (`cc6 = 3`, `Hol = 0,7%`, `C = 457,3`).
   - A causa não foi incapacidade neural, mas um erro na definição de conectividade do ambiente (`analyze_structure_islands` / `check_structure_connectivity`): em domínios com múltiplos grupos de apoio desconexos (`BRIDGE_MBB` e `DUAL_PAD_CLAMP`), o verificador encerrava a Fase 1 assim que a carga encostava em *qualquer um* dos apoios, abortando a construção do segundo arco. Como verificado diretamente nos dados do BESO 3D Pareto, 100% das referências do BESO em `G1` e `G2` conectam ambos os apoios simultaneamente.

3. **Ajuste fino em estruturas 3D excêntricas já vazadas e monolíticas (`S5` e `G4`):**
   - Tanto `S5` (`cc6 = 1`, `Hol = 21,2%`, `C = 370,9` quase empatado com `364,8` do BESO) quanto `G4` (`cc6 = 1`, `Hol = 46,9%`, **já mais rígido que o BESO no mesmo volume** `9,4%`, como mostrado na Figura 4) exibem morfologia saudável no **Corte `A–A'`**, precisando apenas de banzos ligeiramente mais afastados (`Iy` maior) e menor espessura residual de alma para cruzar a linha do BESO Pareto.

---

## Parte V — Síntese Causal e Transição para a Campanha v5.6 (Gen 13 e Gen 14)

A campanha `v5.5` cumpriu o papel de provar empiricamente, sem nenhum dado do BESO 3D e sem alterar a inferência, que a arquitetura `Phys-UViT 3D + MCTS` consegue descobrir treliças tridimensionais vazadas, monolíticas (`cc6 = 1`), livres de *checkerboard* 3D (`cb3D = 0`) e capazes de superar o BESO 3D Pareto em cinco dos dez cenários avaliados — inclusive com dominância estrita de Pareto (`S6`) e sobrevivência estrutural em volumes onde o BESO 3D colapsa (`S1`, `S4`, `G1`, `G3`).

> **Separação entre medições empíricas e projeções operacionais:** Todos os escores, volumes, vacuidades, rigidezes, taxas de handoff e auditorias topológicas reportados nas Partes I a IV são medições diretas dos bancos SQLite e arquivos JSON verificados da campanha `v5.5` (`680cb6a`). Os ganhos esperados para a campanha `v5.6` listados abaixo constituem hipóteses de trabalho falsificáveis a serem confirmadas em avaliação determinística pura ao término das Gerações 13 e 14.

A análise gráfica das Figuras 1 a 8 traduziu-se diretamente em quatro ações precisas implementadas e submetidas na campanha `v5.6` (Gerações 13 e 14, kernel `alphabuilder-v5-6-path-a-gen13-14`, commit `931836e`):

1. **Congelamento prévio da Suíte de Teste Cego `T1–T6` (commit `2276e9e`):** seis cenários inéditos — incluindo carga múltipla 3D simultânea (`T2`), dupla janela proibida (`T3`), resolução inédita `56×28×8` (`T4`), ponte MBB assimétrica (`T5`) e suporte em L com carga inclinada fora do plano (`T6`) — foram travados em Git *antes* do código da `v5.6`, permanecendo fora de qualquer treino ou ajuste até a avaliação final única do modelo campeão.
2. **Correção física de conectividade multi-apoio (`reward.py`):** em problemas com dois ou mais apoios separados (`BRIDGE_MBB` e `DUAL_PAD_CLAMP`), a conectividade agora exige ligação efetiva de *todos* os grupos de apoio ativos à carga, sem penalizar o segundo arco em crescimento como resíduo solto e mantendo gradiente potencial PBRS suave até o fechamento completo.
3. **Sincronização de chegada por distância + ponte em 1 passo no treino (`--v56-arrival-sync`):** na Fase 1 do autojogo, o viés passa a medir a distância real de cada frente até a carga com um freio no halo final (`6,5` voxels) sobre o banzo adiantado até que o banzo diagonal alcance a mesma proximidade (aplicado também no nó raiz); na Fase 2, o candidato de fechamento traça a ponte 6-conectada mais curta até a carga para fechar lacunas residuais em um único passo verificável por MEF.
4. **Higiene de política da Fase 1 e quota focada nos gargalos (`--sp-p1-policy-min-hollow 0.22 --sp-require-multisup`, modo `v56`):** trajetórias antigas colapsadas ou de meia-ponte deixam de supervisionar a política da Fase 1 e a cabeça de *blueprint* (preservando 100% das sondas FEM para Valor e Pairwise), enquanto a quota de coleta dobra a amostragem nas famílias assimétricas (`full_clamp_asym`, `rail_xy_asym`) e em pontes biapoiadas (`bridge_mbb`).

Os critérios objetivos de sucesso para a `v5.6` ficam assim estabelecidos: (i) eliminar completamente as ilhas e a meia-ponte em `G2` (`cc6 = 1`, `Hol >= 35%`); (ii) elevar `S2` e `S3` ao regime vazado de entrada limpa (`Hol >= 35%`, `V <= 12%`); e (iii) ultrapassar de forma consistente a média do BESO 3D Pareto em inferência pura (`S1–S6 > +0,6235` e `Combo > +0,6181`) com `cb3D = 0` antes de executar a avaliação cega única em `T1–T6`.
