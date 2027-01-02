# Plano de Integração Final no Manuscrito TCC — Fase 1 Concluída (`v5.8c soup_C1_50`) & Checklist Fase 2 (`T1–T6` Final)

**Manuscrito ativo atualizado (Fase 1):** `docs/tcc/manuscrito/` (`main.pdf` compilado sob o teto rígido `<= 50` páginas textuais)  
**Classe normativa (fonte da verdade ABNT/UFS-DEC):** `docs/tcc/manuscrito/ufs-dec-abntex2.cls`  
**Regra editorial dura (inviolável):** **MÁXIMO ABSOLUTO DE 50 PÁGINAS TEXTUAIS** (`Capítulo 1 — Introdução` até `Capítulo 5 — Considerações Finais`, **EXCLUINDO** pré-textual e pós-textual/`Referências`/`Apêndices A–D`). **A entrega é bloqueada automaticamente se o PDF final compilado exceder 50 páginas textuais.**  
**Skills normativas aplicadas:**
- `.agents/skills/tcc-manuscript-style/SKILL.md` (sincronizada em `~/.gemini/config/skills/tcc-manuscript-style/`)
- `.agents/skills/technical-study-author/SKILL.md`

> **Status operacional (Fase 1 concluída — Fase 2 aguardando `alphabuilder-v5-8c-final-t1-t6` no Kaggle):**
> - **Modelo final oficial promovido para o TCC:** **`v5.8c soup_C1_50`** (`SHA-256 = e734e224e5b203765646278853143cf940f70422dc46fddfee169aaecc1a6ca3`, interpolação WiSE-FT 50/50 entre `v57_gen16_best` e `armC1_ep3p0`, apenas `4.035` parâmetros P2-exatos = `0,082%`, invariância bit-exata na Fase 1, `rel_weight_drift = 0,002357`).
> - **Placar oficial no regime de desenvolvimento (`data/analysis/v58c_p2only_final/`):** **`9/10` vitórias** (`5/6` canônica + **`4/4` OOD moderada**, incluindo vitória direta em `G2_bridge_mbb`: `+0,8285 > +0,8192`, `Δ = +0,0094`, `V = 12,48%`, `C = 55,16`), `Combo = +0,6576` vs. `+0,6181` (`Δ = +0,0395`), `ALL 10` bootstrap `Δ = +0,0379` (**`IC 95% = [+0,0195; +0,0575]`**, estritamente positivo nas três partições!), `10/10` componente única (`cc6 = 1`, `0` voxels soltos) e `57,8` chamadas MEF médias na Fase 2 (`-31,8%` vs. pico Pareto BESO).
> - **Preservação histórica:** todos os artefatos de `v57_gen16_best` (`SHA-256 6c94db72...`) e do disparo único original em `T1–T6` (`SHA-256 2f5fad4f...`) permanecem integralmente preservados sem reclassificação.
> - **Fase 2 (pendente apenas do kernel `gustavomello9600/alphabuilder-v5-8c-final-t1-t6` já submetido no Kaggle):** (1) preencher os resultados pós-abertura de `T1–T6` para `soup_C1_50` na `Subseção 4.5.3`, no `Capítulo 5` e no `Apêndice D`; (2) baixar os bancos `.db` de `soup_C1_50` (`canonical`/`ood`/`blind_t1_t6_finalmodel`) para regenerar as pranchas 4-vistas 3D atualizadas de Fase 2 (especialmente `G2`) e compilar o estudo suplementar `S4` em PDF; (3) subir `S1–S4` para o Google Drive e preencher os links diretos no `Apêndice A`.

---

## 1. Linha de Base Medida do Manuscrito Atual e Orçamento Rígido por Capítulo (`<= 50` Páginas Textuais)

Auditoria direta de `docs/tcc/manuscrito/main.pdf` atual (**90 páginas físicas no PDF**):

| Bloco / Capítulo | Intervalo atual (PDF) | Páginas atuais | Orçamento final pós-`v5.8c` | Conta no limite `<= 50`? |
| :--- | :---: | :---: | :---: | :---: |
| **Pré-textual** (capa → sumário; `Resumo`=p.8, `Abstract`=p.9) | `pp. 1–18` | `18` | `18` (`Resumo`=1 p., `Abstract`=1 p.) | **NÃO** |
| Cap. 1 — Introdução | `pp. 19–23` | `5` | `5` (`Δ = 0,0`) | **SIM** |
| Cap. 2 — Revisão Bibliográfica | `pp. 24–33` | `10` | `10` (`Δ = 0,0`) | **SIM** |
| Cap. 3 — Metodologia | `pp. 34–55` | `22` | `22` (`Δ = 0,0`) | **SIM** |
| Cap. 4 — Resultados e Discussão | `pp. 56–65` | `10` | **`9–10` (`TETO <= 10`)** | **SIM** |
| Cap. 5 — Considerações Finais | `pp. 66–68` | `3` | `3` (`Δ = -0,1`) | **SIM** |
| **SUBTOTAL TEXTUAL (Cap. 1 → Cap. 5)** | **`pp. 19–68` (ABNT `18–67`)** | **`50` (NO TETO!)** | **`49–50` (`<= 50` OBRIGATÓRIO)** | **LIMITE RÍGIDO `<= 50`** |
| **Pós-textual** (`Referências` + `Apêndices A–D`) | `pp. 69–90` | `22` | `~36–40` (com `Apêndice A` `S1–S3` + `Apêndice D`) | **NÃO** |

> **Implicação crítica da medição:** o manuscrito atual **já está exatamente no teto de 50 páginas textuais** (`pp. 19–68`). Portanto, a integração final em `Capítulo 4` exige **saldo líquido `<= 0,0` página** (`Cap. 4 <= 10` p.). Isso é garantido por três decisões editoriais integradas:
> 1. **Descarregamento integral do estudo OOD longo para o Apêndice A (`S1`/`S3` + opcional `S4`):** o estudo completo de 9 páginas (`docs/alphabuilder_estudo_limites_ood_motivacao_zero.pdf`, com tabelas de 13 colunas, 3 figuras OOD e metodologia `EA-HC-64`) e o relatório da suíte cega (`S3`, 8 páginas) ficam **FORA** do corpo textual como PDFs suplementares vinculados no `Apêndice A`. No corpo, a suíte `T1–T6` (incluindo eventual reavaliação pós-abertura do modelo final) aparece apenas como **menção breve ao final absoluto do Capítulo 4** (`Subseção 4.5.3`, `0,35–0,45` p., 2–3 parágrafos objetivos, **zero tabelas ou figuras OOD pesadas no corpo**) com link direto para o `Apêndice A` e para o `Apêndice D`.
> 2. **Substituição no lugar + migração do histórico `v5.3/v5.4` para `C4`:** em `Seção 4.3`, migram-se `tab:comparativo_v53_v54_beso` (`L184–215`) e parágrafos históricos da `v5.3/v5.4` para o Complemento `C4` (`-2,0` p.), e **substituem-se no lugar** `fig_r2_evolution`, `fig_r4_s1_s6` e `fig_r4_ood` pelas versões finais de treino/progressão e atlas 4-vistas (`0,0` p. líquido).
> 3. **Atlas completo e catálogo de projetos no Apêndice D (pós-textual):** todas as pranchas dos 16 cenários (`S1–S6`, `G1–G4`, `T1–T6`), a autópsia de `T5` e as exportações 4K nativas do `AlphaBuilder Studio` residem no **`Apêndice D`**, fora do limite de 50 páginas. **Válvula de segurança:** se após a compilação final o corpo registrar `51` páginas (`Cap. 4 = 11` p.), mover imediatamente `fig_f5_studio_nativo_G4_4k` da Seção `4.4` para a Seção `D.4` do Apêndice D (`-0,45` p.) e/ou comprimir `tab:trajetoria_selfplay` (`-0,3` p.), trazendo o corpo garantidamente a **`<= 50` páginas**.

---

## 2. Regra de Decisão para Incorporação da Run Final `v5.8c P2-only` / WiSE-FT `soup`

Antes de aplicar o patch final em `docs/tcc/manuscrito/`, verificar o artefato oficial `v58c_p2only_final_verdict.json` (saída do Kaggle):

- **Caso A (`v5.8c P2-only` — ex.: `soup_C1_50` ou `armC1_ep3p0` — vence `G2 > 0,8192` mantendo `10/10` conectados e `Combo >= 0,6510`, sem regredir `S1–S6`):**
  1. Promover o checkpoint vencedor de `v5.8c P2-only` / WiSE-FT `soup` nos quadros do regime de desenvolvimento (`S1–S6` e `G1–G4`, Seção `4.4` e Apêndice `D.1`/`D.2`), preenchendo os marcadores `[[PENDENTE_V58_MBB:...]]` e gerando a nova prancha 4-vistas de `G2` (e atualizando eventuais cenários modificados pela Fase 2).
  2. **Reexecutar obrigatoriamente a suíte congelada `T1–T6` sobre esse modelo final** usando `scripts/run_t1_t6_final_model_eval.py` (ou o caderno Kaggle `notebooks/alphabuilder-t1-t6-final-model-eval.ipynb`, já compatível com `promoted_candidate = "soup_C1_50"` → `soups/soup_C1_50.pt`) com `--out-dir blind_t1_t6_finalmodel` (diretório próprio, mesmo protocolo `v4.5` `160` sims, `forbid_p1_remove=False`, `SHA-256` da suíte `2f5fad4f...` e `SHA-256` do novo checkpoint registrados). **Preservar 100% intacto** o registro histórico do disparo único sobre `v57_gen16_best` (sem sobrescrever nem reclassificar o veredito antigo) e **divulgar honestamente** na Subseção `4.5.3` e no Apêndice `A` (`S4`) que se trata de **reavaliação pós-abertura da mesma suíte `T1–T6` no modelo final** (não de uma nova suíte virgem).
- **Caso B (`v5.8c P2-only` não preserva `10/10` ou `Combo >= 0,6510` na avaliação completa):** manter `v57_gen16_best` (`Combo = +0,6510`, `8/10` vitórias, `IC 95% ALL 10 = [+0,0095; +0,0545]`) como campeão único definitivo do TCC — **nada a reexecutar em `T1–T6`** — substituindo os marcadores `[[PENDENTE_V58_MBB:...]]` por uma breve nota factual sobre os experimentos cirúrgicos `v5.8`/`v5.8b`/`v5.8c` (sem omitir resultados negativos).

---

## 3. Mapa Exato de Edições Linha por Linha (`docs/tcc/manuscrito/`)

### 3.1 Corpo Textual (`Cap. 1` a `Cap. 5` — Teto Rígido `<= 50` Páginas)

| Arquivo e linhas atuais | Ação de integração final | Template / Fonte | Delta líquido (p.) |
| :--- | :--- | :--- | :---: |
| `capitulos/04_resultados_discussao.tex` (`L4–L8`) | Remover `\begin{pendenterevisao}` inicial e atualizar abertura do capítulo para incluir `v5.7b Gen 16`, refinamento `v5.8c P2-only` / WiSE-FT `soup` e síntese OOD (`T1–T6`). | Redação direta | `-0,20` |
| `capitulos/04_resultados_discussao.tex` (`L10–L130`, Seções `4.1`–`4.2`) | Preservar integralmente (`tab:paridade_mef`, `tab:baselines_classicos`, `Super-BESO`, `tab:warmup_stage3_vs_stage5`, `fig:stage5_eval_cal`). | Intacto | `0,00` |
| `capitulos/04_resultados_discussao.tex` (`L131–L256`, Seção `4.3`) | Atualizar `tab:trajetoria_selfplay` (`L136–162`) com `v5.5 Gen 11`, `v5.6 Gen 14`, `v5.7b Gen 16 best` (+ `v5.8c P2-only` / `soup`); **substituir no lugar** `fig_r2_generation_evolution_curves.png` (`L168`) pela figura consolidada de linhagem/treino (`fig01_lineage_evolution.png`); migrar `tab:comparativo_v53_v54_beso` (`L184–215`) e parágrafos históricos `v5.3/v5.4` para Complemento `C4`; **substituir no lugar** `fig_r4_s1_s6` (`L245`) e `fig_r4_ood` (`L253`) pelas pranchas canônicas 4-vistas (**Isométrica 3D primeiro** → `XY`, `YZ (-X)`, `Corte A–A'`, `AlphaBuild` em cima / `BESO 3D Pareto` embaixo). | `docs/figures/gen16_best/` | `-2,10` |
| `capitulos/04_resultados_discussao.tex` (`L257–L262`, Seção `4.4`) | Substituir `\begin{pendenterevisao}` por **`template_sec44_resultados_finais_t1_t6.tex`** (tabelas `ALL 10` e por cenário, mapa `C × V`, chamada ao atlas canônico substituído em `4.3` e, se couber em `<= 50` p., 1 captura 4K do Studio; caso contrário mover `fig_f5` para Apêndice D). | `docs/tcc/pos_t1_t6_kit/template_sec44_resultados_finais_t1_t6.tex` | `+1,60` (ou `+1,15` sem `fig_f5`) |
| `capitulos/04_resultados_discussao.tex` (`L264–L281`, Seção `4.5`, sem renumerar) | Atualizar contabilidade GPU-h (`L275`), consolidar veredito empírico de H1/H2 (`L277`), remover `\begin{pendenterevisao}` (`L279–281`) e **anexar ao final absoluto do Capítulo 4** a nova **`Subseção 4.5.3`** via **`template_sec45_limites_ood_motivacao_zero.tex`** (**menção breve de `0,35–0,45` p.**, 2 parágrafos objetivos sobre `T1–T6` + eventual reavaliação pós-abertura do modelo final + ponte para `AlphaBuild Zero` + link direto ao **Apêndice A [`S1`/`S3`/`S4`]** e ao **Apêndice D**, **zero tabelas ou figuras OOD no corpo**). | `docs/tcc/pos_t1_t6_kit/template_sec45_limites_ood_motivacao_zero.tex` | `+0,20` líquido (`-0,20` caixa + `+0,40` Subsec. `4.5.3`) |
| `capitulos/05_conclusao.tex` (`L11–L27`, `L51–L54`) | Atualizar síntese final (`L11`), remover `\begin{pendenterevisao}` (`L13–15`), ligar a Subseção `4.5.3` e o estudo `S1` à subseção `Criação do AlphaBuild Zero` (`\label{subsec:futuro_alphabuild_zero}`). | Edição pontual | `-0,10` |
| `pre_textual/resumo.tex` e `pre_textual/abstract.tex` | Atualizar placar final mantendo **estritamente 1 página exata cada** (`~330–380` palavras). | Edição pontual | `0,00` (pré-textual) |

**Saldo líquido projetado no corpo textual:** `50,0 - 0,20 - 2,10 + 1,60 + 0,20 - 0,10 = 49,4` → **`49–50` páginas textuais (`<= 50` HARD GATE GARANTIDO)**. Com a válvula de segurança (`fig_f5` no Apêndice D), cai para **`~49` páginas** com margem ainda mais confortável.

---

### 3.2 Elementos Pós-Textuais (`pos_textual/apendices.tex`) — Fora do Limite de 50 Páginas

| Apêndice | Linhas atuais | Ação pós-`v5.8c` | Template / Artefatos |
| :--- | :--- | :--- | :--- |
| **Apêndice A** (`ap:complementos`) | `L3–L98` | Preservar `C1–C5` intactos (atualizando `C4` no Drive com o histórico `v5.3/v5.4` migrado de `4.3`) e **anexar ao final de `Apêndice A`** a nova seção de **Estudos Técnicos Suplementares (`S1–S3`)** com links no Google Drive e caminhos exatos no repositório: **`S1`** (`docs/alphabuilder_estudo_limites_ood_motivacao_zero.pdf`, 9 p., estudo OOD 4 vias + `AlphaBuild Zero`), **`S2`** (`docs/alphabuilder_stage6_v57_gen16_best_estudo_tecnico.pdf`, 19 p., estudo técnico `Gen 16 best`), **`S3`** (`docs/alphabuilder_stage6_v57_campanha_final_t1_t6_relatorio.pdf`, 8 p., relatório final `v5.7b` + pós-morte `T1–T6`) e slot `S4` (`v5.8c P2-only` / WiSE-FT `soup` + reavaliação pós-abertura `T1–T6`). | `docs/tcc/pos_t1_t6_kit/template_apendice_a_estudos_suplementares.tex` |
| **Apêndice B** (`ap:hiperparametros`) | `L99–L227` | Preservar; acrescentar hiperparâmetros `v5.5–v5.8c` (incluindo congelamento P2-exato de 4.035 parâmetros e interpolação WiSE-FT `soup`) em `L104–L167` e a tabela de coordenadas exatas dos 6 cenários `T1–T6` + parâmetros `SIMP-OC`/`EA-HC-64` ao final da Seção `B.3` (`L226`). | Edição direta em `apendices.tex` |
| **Apêndice C** (`ap:codigo`) | `L228–L394` | Preservar integralmente. | Intacto |
| **Apêndice D (NOVO)** (`ap:atlas_projetos`) | Anexar antes de `\end{apendicesenv}` | Inserir galeria panorâmica `5×2`, pranchas 4-vistas A4 300 DPI de **TODOS os 16 cenários (`S1–S6`, `G1–G4`, `T1–T6`)**, curadoria de projetos de destaque (`S6`/`G4`/`T4`, `S4`/`S1`/`G1`, `G3`/`T3`/`T6`), autópsia de `T5` e capturas nativas 4K do `AlphaBuilder Studio`. **Não conta no limite de 50 páginas.** | `docs/tcc/pos_t1_t6_kit/template_apendice_d_atlas_projetos.tex` |

---

## 4. Chaves BibTeX Verificadas em `docs/tcc/manuscrito/referencias.bib`

Todas as citações usadas nos templates `template_sec44`, `template_sec45`, `template_apendice_a_estudos_suplementares` e `template_apendice_d` foram auditadas contra `referencias.bib` (zero chaves inexistentes):
- Clássicos SIMP/BESO & benchmarking: `bendsoe1988generating`, `bendsoe2003topology`, `sigmund200199line`, `sigmund2011usefulness`, `sigmund2013topology`, `sigmund2022benchmarking`, `huang2007convergent`, `huang2010evolutionary`, `woldseth2022use`, `jia2024fenitop`, `kane1996topological`.
- Família Alpha / RL / mascaramento / generalização OOD: `silver2016mastering`, `silver2017mastering`, `silver2018general`, `schrittwieser2020mastering`, `fawzi2022discovering`, `trinh2024solving`, `huang2022closer`, `behzadi2023taming`, `zhao2026variable`, `nakamoto2023calql`, `wang2020warmstart`.
- Repositório do projeto: `mello2026alphabuild`.

---

## 5. Checklist de Execução Rápida Pós-`v5.8c` (com Gate Bloqueante `<= 50` Páginas)

1. Conferir `git status` limpo em `docs/tcc/manuscrito/`.
2. Se o modelo final diferir de `v57_gen16_best`, executar `scripts/run_t1_t6_final_model_eval.py` (ou o caderno Kaggle `notebooks/alphabuilder-t1-t6-final-model-eval.ipynb`) com `--out-dir blind_t1_t6_finalmodel` e arquivar `final_model_t1_t6_reeval_record.json` + `blind_t1_t6_verdict.json` sem tocar no registro histórico de `v57_gen16_best`.
3. Preencher os marcadores `[[PENDENTE_V58_MBB:...]]` e `[[PENDENTE_FINALMODEL_T1_T6:...]]` nos 4 templates com os números oficiais auditados.
4. Subir os PDFs suplementares `S1–S3` (e `S4` se houver reavaliação final) para a pasta do Google Drive (`1mZtpw0sjzm6m9inV114TYqdd742qdGiA`) e preencher `% GDRIVE_SLOT:S1..S3` em `template_apendice_a_estudos_suplementares.tex`.
5. Copiar as figuras 300 DPI auditadas (`docs/figures/gen16_best/`, `docs/figures/blind_t1_t6/`, `qa/studio_prints_tcc/export_4k/`) para `docs/tcc/manuscrito/figuras/` (observação: `docs/figures/ood_generalization/` permanece no PDF suplementar `S1`, sem inflar o corpo do TCC).
6. Aplicar as edições mapeadas na Seção 3 em `04_resultados_discussao.tex`, `05_conclusao.tex`, `resumo.tex`, `abstract.tex` e `apendices.tex`.
7. Compilar `pdflatex` → `bibtex` → `pdflatex` ×2 em `docs/tcc/manuscrito/main.tex` com `0` erros e `0` referências `??`.
8. **Executar o gate bloqueante de contagem textual (`<= 50` páginas)** da Seção 1.1 de `.agents/skills/tcc-manuscript-style/references/abnt_ufs_dec_and_visual_standards.md`, registrando explicitamente os intervalos `Pré-textual`, `Textual (Cap. 1..5)` e `Pós-textual`. **Se `textual_pages > 50`, bloquear entrega e acionar a válvula de segurança (`fig_f5` → Apêndice D / enxugamento `4.3`) antes de finalizar.**
9. Confirmar `Resumo` = 1 p., `Abstract` = 1 p., Apêndices A–D íntegros no Sumário, e inspecionar visualmente páginas-chave via `pdftoppm` + `read_file`.
