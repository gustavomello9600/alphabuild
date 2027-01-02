# Plano Concreto de Integração Final no Manuscrito TCC (Pós-T1–T6 & Pré-v5.8-MBB)

**Manuscrito-alvo (preservado 100% intacto até o fechamento da run `v5.8-MBB`):** `docs/tcc/manuscrito/`  
**Classe normativa (fonte da verdade ABNT/UFS-DEC):** `docs/tcc/manuscrito/ufs-dec-abntex2.cls`  
**Skills normativas aplicadas (atualizadas com padrão OOD/AlphaBuild Zero):**
- `.agents/skills/tcc-manuscript-style/SKILL.md`
- `.agents/skills/technical-study-author/SKILL.md`

> **Status operacional:** Os resultados da campanha `v5.7b Gen 16 best` (`S1–S6`, `G1–G4`), da **Suíte Cega Congelada `T1–T6`** (`blind_t1_t6_verdict.json`) e do **benchmark justo de 4 vias na mesma física** (`AlphaBuild` × `BESO 3D Pareto` × `SIMP 3D` × `EA-HC-64`/`UGH-13%` em `data/analysis/ood_baselines_benchmark.json`) já estão integralmente auditados e preenchidos nos templates deste kit. Nenhuma linha de `docs/tcc/manuscrito/` foi alterada nesta etapa, pois aguarda-se apenas o encerramento da última run cirúrgica no Kaggle (`v5.8-MBB` / `Gen 17-MBB`, focada na ponte `G2_bridge_mbb`). Os únicos espaços abertos nos templates correspondem aos marcadores explícitos `[[PENDENTE_V58_MBB:...]]`.

---

## 1. Regra de Decisão para Incorporação da Run Final `v5.8-MBB`

Antes de aplicar o patch final em `docs/tcc/manuscrito/`, verificar o artefato oficial `v58_mbb_verdict.json` (saída do Kaggle):

- **Caso A (`v5.8-MBB` vence `G2 > 0,8192` mantendo `10/10` conectados e `Combo ≥ 0,6510`, sem regredir `S1–S6`):** promover o checkpoint vencedor de `v5.8-MBB` nos quadros do regime de desenvolvimento (`S1–S6` e `G1–G4`, Seção `4.4` e Apêndice `D.1`/`D.2`), atualizando os marcadores `[[PENDENTE_V58_MBB:...]]` e gerando a nova prancha 4-vistas de `G2`. **Preservar intacto** o registro imutável da suíte cega `T1–T6` sob `v57_gen16_best` (Seção `4.5` e Apêndice `D.3`), registrando claramente a separação temporal e metodológica entre avaliação cega congelada e refinamento pós-cego no regime de desenvolvimento.
- **Caso B (`v5.8-MBB` não supera `G2` ou degrada outros cenários):** manter `v57_gen16_best` (`Combo = +0,6510`, `8/10` vitórias, `IC 95% ALL 10 = [+0,0095; +0,0545]`) como campeão único definitivo do TCC, substituindo os marcadores `[[PENDENTE_V58_MBB:...]]` por uma breve nota factual sobre o experimento cirúrgico `v5.8-MBB` (sem omitir o resultado negativo).

---

## 2. Mapa Exato de Edições Linha por Linha (`docs/tcc/manuscrito/`)

### 2.1 Corpo Textual (Meta Preservada: ~50 Páginas de Cap. 1 a Cap. 5)

| Arquivo e linhas atuais | Ação de integração final | Template / Fonte | Impacto na meta de ~50 p. |
| :--- | :--- | :--- | :--- |
| `capitulos/04_resultados_discussao.tex` (`L4–L8`) | Remover `\begin{pendenterevisao}` inicial e atualizar o resumo de abertura do capítulo para incluir `v5.7b Gen 16` (+ `v5.8-MBB`) e a seção de limites OOD (`T1–T6`). | Redação direta | `-0,2` p. |
| `capitulos/04_resultados_discussao.tex` (`L10–L130`, Seções `4.1` e `4.2`) | Preservar integralmente (`tab:paridade_mef`, `tab:baselines_classicos`, `Super-BESO`, `tab:warmup_stage3_vs_stage5`, `fig:stage5_eval_cal`). | Intacto | `0,0` p. |
| `capitulos/04_resultados_discussao.tex` (`L131–L256`, Seção `4.3`) | Atualizar `tab:trajetoria_selfplay` (`L136–L162`) acrescentando marcos `v5.5 Gen 11`, `v5.6 Gen 14`, `v5.7b Gen 16 best` (e `v5.8-MBB`); **substituir no lugar** `fig_r2_generation_evolution_curves.png` (`L168`) pela figura consolidada de linhagem/treino (`docs/figures/gen16_best/fig01_lineage_evolution.png`); enxugar `tab:comparativo_v53_v54_beso` (`L184–L215`, migrando o detalhamento histórico `v5.3/v5.4` para Complemento `C4`); **substituir no lugar** `fig_r4_s1_s6` (`L245`) e `fig_r4_ood` (`L253`) pelas pranchas anatômicas canônicas 4-vistas (**Isométrica 3D primeiro** → `XY`, `YZ (-X)`, `Corte A–A'`, `AlphaBuild` em cima / `BESO 3D Pareto` embaixo). | `docs/figures/gen16_best/` | `-2,0` p. (libera espaço exato para `4.4` + `4.5`) |
| `capitulos/04_resultados_discussao.tex` (`L257–L262`, Seção `4.4 \label{sec:res_finais_pendente}`) | Substituir o bloco `\begin{pendenterevisao}` pelo conteúdo fechado de **`template_sec44_resultados_finais_t1_t6.tex`**: consolidação do regime de desenvolvimento (`S1–S6` e `G1–G4`, `8/10` vitórias, `Combo +0,6510`, bootstrap `IC 95%`, `cc6=1`, `cb3d=0,000%`, chamadas MEF), mapa `C × V`, atlas canônico 4-vistas e captura nativa 4K do `AlphaBuilder Studio` pós-QA (`c02fedb`/`e212bb2`). | `docs/tcc/pos_t1_t6_kit/template_sec44_resultados_finais_t1_t6.tex` | `+1,5` p. |
| `capitulos/04_resultados_discussao.tex` (nova **Seção `4.5`**, após `L262`) | Inserir **`template_sec45_limites_ood_motivacao_zero.tex`**: análise dos limites de generalização OOD na suíte cega `T1–T6` sob o enquadramento solicitado pelo autor (**consequência natural dos limites do currículo inicial, não fracasso do método → motivação direta para o `AlphaBuild Zero`**), com confronto justo de 4 métodos na mesma física (`AlphaBuild` × `BESO 3D Pareto` × `SIMP 3D` × `EA-HC-64`/`UGH-13%`), figura de regimes (`S1–S6` → `G1–G4` → `T1–T6`) e prancha anatômica canônica de `T1–T6`. | `docs/tcc/pos_t1_t6_kit/template_sec45_limites_ood_motivacao_zero.tex` | `+2,0` p. |
| `capitulos/04_resultados_discussao.tex` (`L264–L281`, renumerada para Seção `4.6`) | Atualizar contabilidade total de GPU-h (`L275`), consolidar veredito empírico de H1 e H2 no regime de desenvolvimento e na fronteira OOD (`L277`), e remover `\begin{pendenterevisao}` (`L279–L281`). | Edição pontual | `-0,2` p. |
| `capitulos/05_conclusao.tex` (`L11–L27`, `L51–L54`) | Atualizar síntese de resultados (`L11`), remover `\begin{pendenterevisao}` (`L13–L15`), incluir o limite de distribuição/currículo em `L22` conectando explicitamente a Seção `4.5` à subseção já existente `Criação do AlphaBuild Zero` (`L51–L54`, `\label{subsec:futuro_alphabuild_zero}`). | Edição pontual | `-0,1` p. |
| `pre_textual/resumo.tex` (`L8`) e `pre_textual/abstract.tex` (`L14`) | Atualizar placar final (`Gen 16 best` / `v5.8-MBB`, `8/10` ou `9/10` em desenvolvimento e análise de fronteira OOD motivando o `AlphaBuild Zero`), preservando **estritamente 1 página exata** para cada um (`~330–380` palavras). | Edição pontual | `0,0` p. (fora do corpo) |

**Saldo líquido projetado no corpo textual:** `50,0 - 0,2 - 2,0 + 1,5 + 2,0 - 0,2 - 0,1 = ~51,0 páginas` (facilmente ajustável a **50 páginas exatas** calibrando largura de floats e movendo 2 parágrafos históricos da Seção `4.3.1` ao Complemento `C4`).

---

### 2.2 Elementos Pós-Textuais (`pos_textual/apendices.tex`) — Sem Renumerar A, B e C

| Apêndice | Linhas atuais | Ação pós-`v5.8-MBB` |
| :--- | :--- | :--- |
| **Apêndice A** (`ap:complementos`) | `L3–L98` | Preservar; atualizar `C4_Resultados_Discussao_Complementos.pdf` no Drive com o histórico estendido `v5.3–v5.4` migrado de `4.3.2`. |
| **Apêndice B** (`ap:hiperparametros`) | `L99–L227` | Preservar; acrescentar hiperparâmetros `v5.5–v5.8` em `L104–L167` e a tabela de coordenadas exatas dos 6 cenários `T1–T6` + parâmetros `SIMP-OC`/`EA-HC-64` ao final da Seção `B.3` (`L226`). |
| **Apêndice C** (`ap:codigo`) | `L228+` | Preservar integralmente. |
| **Apêndice D (NOVO)** (`ap:atlas_projetos`) | Anexar antes de `\end{apendicesenv}` | Inserir `template_apendice_d_atlas_projetos.tex`: galeria panorâmica `5×2` + pranchas 4-vistas A4 300 DPI de **TODOS os 16 cenários (`S1–S6`, `G1–G4`, `T1–T6`)** + destaques selecionados (dominância estrita em rigidez `S6`/`G4`/`T4`, baixa `IoU` vencedora `S4`/`S1`/`G1`, 3D não canônico `G3`/`T2`/`T3`/`T6`, autópsias `G2`/`T5`, capturas nativas 4K do `AlphaBuilder Studio`). |

---

## 3. Chaves BibTeX Verificadas em `docs/tcc/manuscrito/referencias.bib`

Todas as citações usadas nos templates `template_sec44`, `template_sec45` e `template_apendice_d` foram auditadas contra `referencias.bib` (zero chaves inexistentes):
- Clássicos SIMP/BESO & benchmarking: `bendsoe1988generating`, `bendsoe2003topology`, `sigmund200199line`, `sigmund2011usefulness`, `sigmund2013topology`, `sigmund2022benchmarking`, `huang2007convergent`, `huang2010evolutionary`, `woldseth2022use`, `jia2024fenitop`.
- Família Alpha / RL / mascaramento / generalização OOD: `silver2016mastering`, `silver2017mastering`, `silver2018general`, `schrittwieser2020mastering`, `fawzi2022discovering`, `trinh2024solving`, `huang2022closer`, `behzadi2023taming`, `zhao2026variable`, `nakamoto2023calql`, `wang2020warmstart`.
- Repositório do projeto: `mello2026alphabuild`.

---

## 4. Checklist de Execução Rápida Pós-`v5.8-MBB`

1. Conferir `git status` limpo em `docs/tcc/manuscrito/`.
2. Preencher os marcadores `[[PENDENTE_V58_MBB:...]]` nos 3 templates com os números oficiais de `v58_mbb_verdict.json`.
3. Copiar/sincronizar as figuras 300 DPI auditadas (`docs/figures/gen16_best/`, `docs/figures/blind_t1_t6/`, `docs/figures/ood_generalization/`, `qa/studio_prints_tcc/export_4k/`) para `docs/tcc/manuscrito/figuras/`.
4. Aplicar as edições mapeadas na Seção 2 em `04_resultados_discussao.tex`, `05_conclusao.tex`, `resumo.tex`, `abstract.tex` e `apendices.tex`.
5. Compilar `pdflatex` → `bibtex` → `pdflatex` ×2 em `docs/tcc/manuscrito/main.tex` com `0` erros e `0` referências `??`.
6. Conferir `pdfinfo` e contagem por capítulo (`Resumo` = 1 p., `Abstract` = 1 p., corpo textual ≈ 50 p., Apêndices A–D íntegros) e inspecionar visualmente páginas-chave via `pdftoppm` + `read_file`.
