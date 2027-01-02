# Fluxo de Integração Final no Manuscrito TCC (Pós-T1–T6)

Execute este roteiro **somente após** a existência dos artefatos oficiais imutáveis:
- `v57_final_promotion.json` e `data/analysis/v58c_p2only_final/v58c_p2only_final_verdict.json` (campeão final do manuscrito: **`v5.8c soup_C1_50`**, `SHA-256 e734e224...`, preservando integralmente o histórico `v57_gen16_best`)
- `blind_t1_t6_freeze_manifest.json` (hashes `SHA-256` congelados antes do teste cego — registro imutável)
- `blind_t1_t6_verdict.json` (veredito único `VITORIA`, `EMPATE_TECNICO` ou `DERROTA` em `T1–T6`)
- `data/analysis/ood_baselines_benchmark.json` (benchmark 4 vias na mesma física: `AlphaBuild` vs. `BESO 3D Pareto` vs. `SIMP 3D` contínuo/`>0,5`/`bin_topv` com halo CG1 vs. baseline fraca justa `EA-HC-64` [`(1+1)-ES` legal, 64 MEFs] + `UGH-13%`)
- Bancos SQLite finais de avaliação (`S1–S6`, `G1–G4`, `T1–T6`) e `beso3d_pareto_showcase.db` (estendido com `T1–T6`).

## Checklist Sequencial

0. **Decisão de reavaliação condicional da suíte `T1–T6` no modelo final:**
   - Como o modelo final escolhido para o manuscrito é **`v5.8c soup_C1_50`** (`SHA-256 e734e224...`, diferente de `v57_gen16_best` `SHA-256 6c94db726271...`): executar `scripts/run_t1_t6_final_model_eval.py` (ou o caderno Kaggle `notebooks/alphabuilder-t1-t6-final-model-eval.ipynb`, kernel `gustavomello9600/alphabuilder-v5-8c-final-t1-t6`) com `--out-dir blind_t1_t6_finalmodel`, rodando `evaluate_blind_suite_t1_t6.py --mode run-blind` no mesmo protocolo congelado (`v4.5`, `160` sims, `forbid_p1_remove=False`, suíte `2f5fad4fc64c...`), **sem alterar nem reclassificar** o veredito histórico do disparo único sobre `v57_gen16_best`, e divulgando explicitamente tratar-se de reavaliação pós-abertura da mesma suíte no modelo final.
   - Se o modelo final permanecer `v57_gen16_best`: **não reexecutar `T1–T6`** (usar diretamente o registro congelado existente).

1. **Auditoria de proveniência (zero números inventados):**
   - Conferir `SHA-256` do checkpoint campeão, commit Git, `forbid_p1_remove = False`, `160` sims `v4.5` e integridade de `blind_t1_t6_verdict.json`.
   - Extrair snapshots compactos em `data/analysis/<campeao_final>/` (`.json` + `.npz`, sem `.db`/`.pt`).
   - Confirmar `cc6` e `cb3d` em todos os 16 cenários (`S1–S6`, `G1–G4`, `T1–T6`).

2. **Geração de figuras finais 300 DPI e capturas nativas do Studio:**
   - Gerar gráficos finais de treino/progressão, bootstrap pareado (`S1–S6`, `G1–G4`, `T1–T6`), mapa `C × V` e dinâmicas de Fase 2.
   - Gerar pranchas anatômicas canônicas (**Isométrica 3D primeiro → `XY` → `YZ (-X)` → `Corte A–A'`**, `AlphaBuild` em cima / `BESO 3D Pareto` embaixo) para o corpo e para o Apêndice D.
   - Gerar capturas 4K nativas no `AlphaBuilder Studio` pós-correção (`c02fedb` / `e212bb2`) com enquadramento limpo e métricas oficiais.
   - Inspecionar visualmente **todas** as figuras com `read_file`.

3. **Integração segura no manuscrito (`docs/tcc/manuscrito/`) — SOB TETO RÍGIDO `<= 50` PÁGINAS TEXTUAIS:**
   - Garantir working tree limpa no Git antes de editar qualquer `.tex` (o histórico Git preserva integralmente a versão anterior).
   - Substituir o bloco provisório da Seção 4.4 (`\label{sec:res_finais_pendente}`) usando `docs/tcc/pos_t1_t6_kit/template_sec44_resultados_finais_t1_t6.tex` (regime de desenvolvimento `S1–S6` e `G1–G4` + atlas canônico resumido).
   - Atualizar Seção 4.5 (`4.5.1` e `4.5.2`: contabilidade GPU total + balanço empírico final de H1 e H2) e inserir ao **final absoluto do Capítulo 4** a **Subseção 4.5.3 breve (`<= 0,45` p.)** via `template_sec45_limites_ood_motivacao_zero.tex` (menção enxuta da suíte `T1–T6` — incluindo, se aplicável, a reavaliação pós-abertura do modelo final — sem tabelas/figuras OOD pesadas no corpo, apontando link direto no **Apêndice A (`S1`/`S3`/`S4`)** e no **Apêndice D** para tabelas, figuras, prontuário e diagnóstico aprofundado).
   - Substituir as figuras interinas `Gen 9/10` (`fig_r2_evolution`, `fig_r4_s1_s6`, `fig_r4_ood`) **no lugar** pelas versões finais (treino/progressão e atlas 4-vistas `Iso + XY + YZ + A–A'`) e migrar `tab:comparativo_v53_v54_beso` + narrativa histórica `v5.3/v5.4` para Complemento `C4` de modo a manter `Cap. 4 <= 10` p. e o total textual estritamente **`<= 50` páginas**.
   - Atualizar Capítulo 5 (`05_conclusao.tex`, ligando a Subseção 4.5.3 diretamente a `Criação do AlphaBuild Zero`), `Resumo` (1 página exata) e `Abstract` (1 página exata).
   - Atualizar **`Apêndice A`** anexando `docs/tcc/pos_t1_t6_kit/template_apendice_a_estudos_suplementares.tex` com as entradas e links dos PDFs técnicos suplementares (`S1` = estudo OOD 4 vias/Zero de 9 p., `S2` = estudo técnico Gen 16 `best` de 19 p., `S3` = relatório final `T1–T6` de 8 p.).
   - Atualizar **`Apêndice B`** (especificação geométrica de `T1–T6`, parâmetros `SIMP-OC`/`EA-HC-64` e hiperparâmetros `v5.5–v5.8b`).
   - Anexar **`Apêndice D — Atlas Anatômico Completo e Catálogo de Projetos Estruturais Selecionados`** (pós-textual, fora do limite de 50 páginas) em `pos_textual/apendices.tex` a partir de `docs/tcc/pos_t1_t6_kit/template_apendice_d_atlas_projetos.tex`.
   - Remover todos os blocos `\begin{pendenterevisao}` já quitados (manter apenas se restar alguma auditoria genuinamente pendente, ex.: malha $2^3$).

4. **Revisão estilística (`humanizer`), GATE BLOQUEANTE `<= 50` PÁGINAS e validação ABNT/PDF:**
   - Passar prosa editada pela disciplina `humanizer` (sem marcas artificiais de IA, tom sóbrio de banca de Engenharia Civil).
   - Compilar `main.tex` (`pdflatex` → `bibtex` → `pdflatex` ×2), confirmar 0 erros, 0 `??` e 0 avisos graves de `Overfull`.
   - **GATE BLOQUEANTE DE CONTAGEM TEXTUAL:** executar o script de auditoria `pdftotext` da referência `abnt_ufs_dec_and_visual_standards.md` sobre `docs/tcc/manuscrito/main.pdf`, registrando explicitamente `[Pré-textual: pp. X–Y | Textual: pp. A–B = N p. (Cap. 1..5) | Pós-textual: pp. C–D]`. Confirmar `Resumo` = 1 p., `Abstract` = 1 p., todos os `Apêndices A–D` íntegros no Sumário e **`N <= 50` páginas textuais**. **Se `N > 50`, BLOQUEAR a entrega e enxugar/migrar material para `Apêndice A`/`D` antes de prosseguir.**
   - Renderizar páginas-chave e todas as páginas novas via `pdftoppm` e inspecionar com `read_file`.
   - Atualizar complementos `C4`/`C5` (se afetados) e subir/vincular no Google Drive os PDFs suplementares `S1–S3` nos slots `% GDRIVE_SLOT:S1..S3` do `Apêndice A`.
