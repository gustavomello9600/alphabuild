# Fluxo de Integração Final no Manuscrito TCC (Pós-T1–T6)

Execute este roteiro **somente após** a existência dos artefatos oficiais imutáveis:
- `v57_final_promotion.json` (campeão único selecionado dentre `best`/`swa`/`last`, ex.: `v57_gen16_best`, e opcionalmente refinamento pós-cego de desenvolvimento `v5.8-MBB` claramente separado do veredito cego congelado)
- `blind_t1_t6_freeze_manifest.json` (hashes `SHA-256` congelados antes do teste cego — registro imutável)
- `blind_t1_t6_verdict.json` (veredito único `VITORIA`, `EMPATE_TECNICO` ou `DERROTA` em `T1–T6`)
- `data/analysis/ood_baselines_benchmark.json` (benchmark 4 vias na mesma física: `AlphaBuild` vs. `BESO 3D Pareto` vs. `SIMP 3D` contínuo/`>0,5`/`bin_topv` com halo CG1 vs. baseline fraca justa `EA-HC-64` [`(1+1)-ES` legal, 64 MEFs] + `UGH-13%`)
- Bancos SQLite finais de avaliação (`S1–S6`, `G1–G4`, `T1–T6`) e `beso3d_pareto_showcase.db` (estendido com `T1–T6`).

## Checklist Sequencial

1. **Auditoria de proveniência (zero números inventados):**
   - Conferir `SHA-256` do checkpoint campeão, commit Git, `forbid_p1_remove = False`, `160` sims `v4.5` e integridade de `blind_t1_t6_verdict.json`.
   - Extrair snapshots compactos em `data/analysis/<campeao_final>/` (`.json` + `.npz`, sem `.db`/`.pt`).
   - Confirmar `cc6` e `cb3d` em todos os 16 cenários (`S1–S6`, `G1–G4`, `T1–T6`).

2. **Geração de figuras finais 300 DPI e capturas nativas do Studio:**
   - Gerar gráficos finais de treino/progressão, bootstrap pareado (`S1–S6`, `G1–G4`, `T1–T6`), mapa `C × V` e dinâmicas de Fase 2.
   - Gerar pranchas anatômicas canônicas (**Isométrica 3D primeiro → `XY` → `YZ (-X)` → `Corte A–A'`**, `AlphaBuild` em cima / `BESO 3D Pareto` embaixo) para o corpo e para o Apêndice D.
   - Gerar capturas 4K nativas no `AlphaBuilder Studio` pós-correção (`c02fedb` / `e212bb2`) com enquadramento limpo e métricas oficiais.
   - Inspecionar visualmente **todas** as figuras com `read_file`.

3. **Integração segura no manuscrito (`docs/tcc/manuscrito/`):**
   - Garantir working tree limpa no Git antes de editar qualquer `.tex` (o histórico Git preserva integralmente a versão anterior).
   - Substituir o bloco provisório da Seção 4.4 (`\label{sec:res_finais_pendente}`) usando `docs/tcc/pos_t1_t6_kit/template_sec44_resultados_finais_t1_t6.tex` (regime de desenvolvimento `S1–S6` e `G1–G4` + atlas canônico) e inserir a Seção 4.5 (`template_sec45_limites_ood_motivacao_zero.tex`, limites OOD `T1–T6` sob confronto justo de 4 métodos como consequência natural do currículo inicial e motivação para o `AlphaBuild Zero`).
   - Substituir as figuras interinas `Gen 9/10` (`fig_r2_evolution`, `fig_r4_s1_s6`, `fig_r4_ood`) pelas versões finais com treino/progressão e atlas 4-vistas (`Iso + XY + YZ + A–A'`), preservando o teto de **~50 páginas de corpo textual**.
   - Atualizar Seção 4.6 (antiga 4.5: contabilidade GPU total + balanço empírico final de H1 e H2), Capítulo 5 (`05_conclusao.tex`, ligando a seção OOD diretamente a `Criação do AlphaBuild Zero`), `Resumo` (1 página exata) e `Abstract` (1 página exata).
   - Atualizar `Apêndice B` (especificação geométrica de `T1–T6` e hiperparâmetros `v5.5–v5.7b`).
   - Anexar **`Apêndice D — Atlas Anatômico Completo e Catálogo de Projetos Estruturais Selecionados`** em `pos_textual/apendices.tex` a partir de `docs/tcc/pos_t1_t6_kit/template_apendice_d_atlas_projetos.tex`.
   - Remover todos os blocos `\begin{pendenterevisao}` já quitados (manter apenas se restar alguma auditoria genuinamente pendente, ex.: malha $2^3$).

4. **Revisão estilística (`humanizer`) e validação ABNT/PDF:**
   - Passar prosa editada pela disciplina `humanizer` (sem marcas artificiais de IA, tom sóbrio de banca de Engenharia Civil).
   - Compilar `main.tex` (`pdflatex` → `bibtex` → `pdflatex` ×2), confirmar 0 erros, 0 `??` e 0 avisos graves de `Overfull`.
   - Verificar contagens: `Resumo` = 1 p., `Abstract` = 1 p., corpo textual ≈ 50 p., todos os `Apêndices A–D` íntegros no Sumário.
   - Renderizar páginas-chave e todas as páginas novas via `pdftoppm` e inspecionar com `read_file`.
   - Atualizar complementos `C4`/`C5` (se afetados) e sincronizar PDFs no Google Drive.
