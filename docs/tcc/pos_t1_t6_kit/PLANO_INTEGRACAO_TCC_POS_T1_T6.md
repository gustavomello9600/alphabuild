# Plano Concreto de Integração Pós-T1–T6 no Manuscrito TCC

**Manuscrito-alvo (preservado intacto nesta etapa):** `docs/tcc/manuscrito/`  
**Classe normativa (fonte da verdade ABNT/UFS-DEC):** `docs/tcc/manuscrito/ufs-dec-abntex2.cls`  
**Skills normativas aplicadas:**
- `.agents/skills/tcc-manuscript-style/SKILL.md`
- `.agents/skills/technical-study-author/SKILL.md`

> **Aviso de estágio pré-cego:** Nenhuma linha de `docs/tcc/manuscrito/` foi sobrescrita agora, pois os candidatos finais da Geração 16 (`swa`/`last`) e a **Suíte Cega Congelada `T1–T6`** seguem em andamento/selados no Colab. Este kit versiona o plano exato de integração e os templates LaTeX com placeholders explícitos `[[PENDENTE_POS_T1_T6:...]]`, sem inventar números nem proclamar vitória antecipada.

---

## 1. Estrutura Planejada do Manuscrito Final (Corpo ~50 p. + Apêndices A–D)

### 1.1 Corpo Textual (`Capítulo 4 — Resultados e Discussão`, `capitulos/04_resultados_discussao.tex`)

Ordem narrativa obrigatória conforme diretriz permanente do autor:
**Resultados quantitativos e evidências de treino/progressão $\rightarrow$ Atlas anatômico dos cenários principais (Isométrica 3D primeiro + vistas ortográficas) $\rightarrow$ Discussão crítica.**

| Seção no Cap. 4 | Ação pós-`T1–T6` | Impacto estimado na meta de ~50 p. |
| :--- | :--- | :--- |
| `4.1` Validação MEF e Baselines (`L10–L80`) | Preservar integralmente (`tab:paridade_mef`, `tab:baselines_classicos`, `Super-BESO`). | `0` p. |
| `4.2` Pré-treino `SimpleBackbone` vs. `Phys-UViT 3D` (`L81–L130`) | Preservar integralmente (`tab:warmup_stage3_vs_stage5`, `fig:stage5_eval_cal`). | `0` p. |
| `4.3` Evolução do autojogo (`v4.1` a `campeão final`, `L131–L256`) | Atualizar `tab:trajetoria_selfplay` com marcos `v5.5–v5.7b`; **substituir no lugar** `fig_r2_generation_evolution_curves.png` pela figura consolidada de **treino e progressão** (`Gen 0 → campeão` + curvas de época/validação/MAE + fechamento de déficits); **substituir no lugar** `fig_r4_s1_s6` e `fig_r4_ood` (3 vistas `Gen 9/10`) pelas **pranchas anatômicas canônicas 4-vistas** (**Isométrica 3D primeiro** $\rightarrow$ `XY`, `YZ (-X)`, `Corte A–A'`, `AlphaBuild` em cima / `BESO 3D Pareto` embaixo). | `0` a `+0,5` p. (troca in-place) |
| `4.4` Resultados finais da campanha e Suíte Cega `T1–T6` (`L257–L262`) | Substituir o bloco `\begin{pendenterevisao}` pelo conteúdo de `template_sec44_resultados_finais_t1_t6.tex`: tabela consolidada (`S1–S6`, `G1–G4`, `T1–T6` + bootstrap IC 95% + `cc6`/`cb3d` + chamadas MEF), figura de inferência estatística/Pareto `C × V`, **prancha anatômica canônica dos cenários cegos `T1–T6`** (Isométrica $\rightarrow$ ortográficas) e captura nativa do `AlphaBuilder Studio` (pós-correção `c02fedb`/`e212bb2`). | `+2,5` a `+3,5` p. (compensável enxugando prosa duplicada de `Gen 9/10` em `4.3.2` e migrando detalhes históricos ao Complemento `C4`) |
| `4.5` Discussão crítica e balanço das hipóteses (`L264–L281`) | Consolidar contabilidade total de GPU-h, distinguir dominância estrita em rigidez vs. fronteira de massa, atualizar veredito empírico de H1 e H2 e remover `\begin{pendenterevisao}`. | `0` p. |
| `Cap. 5` (`05_conclusao.tex`) e `Resumo`/`Abstract` | Sincronizar números finais e veredito cego mantendo `Resumo` = **1 página exata** e `Abstract` = **1 página exata**. | `0` p. |

### 1.2 Elementos Pós-Textuais (`pos_textual/apendices.tex`) — Sem Renumerar A, B e C

| Apêndice | Título | Status pós-`T1–T6` |
| :--- | :--- | :--- |
| **Apêndice A** (`ap:complementos`) | *Textos de Complemento Sugeridos* (`C1`–`C5` + links Google Drive) | Preservar; atualizar `C4`/`C5` se houver migração de prosa histórica. |
| **Apêndice B** (`ap:hiperparametros`) | *Hiperparâmetros consolidados e especificação geométrica dos cenários* | Preservar e acrescentar os parâmetros `v5.5–v5.7b` e a tabela de coordenadas exatas dos 6 cenários `T1–T6`. |
| **Apêndice C** (`ap:codigo`) | *Trechos simplificados e comentados do código-fonte* | Preservar integralmente. |
| **Apêndice D (NOVO)** (`ap:atlas_projetos`) | ***Atlas Anatômico Completo e Catálogo de Projetos Estruturais Selecionados*** | Inserir ao final de `pos_textual/apendices.tex` via `template_apendice_d_atlas_projetos.tex`: galeria panorâmica + **pranchas A4 300 DPI individuais** de TODOS os 16 cenários (`S1–S6`, `G1–G4`, `T1–T6`) e **projetos estruturais mais interessantes** (individuais ou A/B vs. BESO 3D Pareto, com malha 3D isométrica + vistas ortográficas/corte + métricas oficiais + leitura crítica). |

---

## 2. Critérios Objetivos de Curadoria dos "Projetos Mais Interessantes" (Apêndice D.4)

Além dos 16 cenários formais de avaliação (`S1–S6`, `G1–G4`, `T1–T6`), a seção D.4 seleciona projetos de destaque (individuais do autojogo/Estúdio ou pares A/B) sob cinco critérios rastreáveis:

1. **Dominância estrita em rigidez:** soluções em que $C_{\text{AB}} < C_{\text{BESO}}$ com fração volumétrica empatada ou menor (ex.: `S6`, `G4` e equivalentes em `T1–T6`).
2. **Originalidade morfológica verificada:** menor sobreposição volumétrica (`IoU < 0,25`) combinada com vitória no escore, componente único (`cc6 = 1`) e ausência de padrão xadrez (`cb3d = 0`).
3. **Geometrias sob restrições não canônicas / 3D genuíno:** dupla janela proibida (`T3`), dupla carga 3D assimétrica (`T2`), apoio de canto em L com carga inclinada (`T6`), resolução inédita (`T4 56×28×8`), ponte MBB assimétrica (`T5`) e espesso 3D (`G4 48×24×12`).
4. **Autópsias educativas (casos-limite e derrotas):** casos em que a física expõe gargalos ou lições de engenharia (ex.: banzo pendurado vs. sincronizado; arco-tirante de `G2` com cavidade reduzida; desvio de calibração sob *covariate shift*).
5. **Destaques visuais de co-design no `AlphaBuilder Studio`:** capturas 4K nativas (pós-correção `c02fedb`) de geometrias selecionadas do autojogo ou editadas interativamente no Estúdio.

---

## 3. Segurança na Integração (Zero Sobrescrita Destrutiva)

- Antes de aplicar qualquer patch em `docs/tcc/manuscrito/`, confirmar `git status` limpo (todo o histórico anterior permanece recuperável via Git).
- Validar a compilação completa (`pdflatex` + `bibtex` + `pdflatex` ×2) com `0` erros, `0` referências `??`, conferência de páginas (`Resumo` = 1 p., `Abstract` = 1 p., corpo ≈ 50 p.) e auditoria visual de páginas via `pdftoppm` + `read_file`.
