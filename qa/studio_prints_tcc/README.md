# Caderno de figuras — AlphaBuild Gen16 best × BESO 3D Pareto (pós-correções QA)

Pasta entregue pelo QA do AlphaBuilder Studio. Contém **prints reais do aplicativo nativo corrigido** e figuras prontas para manuscrito TCC em **A4, 300 DPI**.

> **Estágio científico:** estudo pré-cego do gate robusto Gen16 best (`v5.7b`, época 1). As figuras **não usam T1–T6**; o selo "T1–T6 não utilizada nas figuras" permanece correto após eventual execução da suíte cega.
>
> **Versão do app nas imagens:** HEAD `v4.3.0` no commit **`e212bb2`**, que inclui as correções de produto `c02fedb` (QA-01…QA-06) e `e212bb2` (QA-07…QA-12, QA-14). As imagens foram **regeneradas depois dos fixes**; não são as capturas pré-fix.

## Conteúdo

| Pasta | Conteúdo | Especificação |
|---|---|---|
| `capturas_studio/` | 10 prints completos do AlphaBuilder Studio nativo, um por cenário, AlphaBuild no Slot A e BESO no Slot B | PNG 1702×1362, tema escuro, passo final 100%; enquadramento automático corrigido, sem zoom manual |
| `export_4k/` | 10 exportações nativas **PNG A/B 4K** do Comparador, sem UI | PNG RGBA 3840×2160; esquerda AlphaBuild, direita BESO; margens positivas auditadas nas quatro bordas de cada painel |
| `laminas_A4/` | 1 visão geral + 10 lâminas de cenário e PDF multipágina | PNG RGB 2480×3508 px a 300 DPI; PDF A4 com 11 páginas |
| `metricas_oficiais.json` | Snapshot de `compare_beso_v57_gen16_best.json` (2027-01-01T15:36:17Z) | Métricas oficiais de avaliação |
| `manifest.json` | Dimensões, bytes, SHA-256, DPI e margens dos painéis 4K | Gerado por `qa/studio/build_prints_manifest.py` |

Ordem: `00` visão geral · `01 S1` · `02 S2` · `03 S3` · `04 S4` · `05 S5` · `06 S6` · `07 G1` · `08 G2` · `09 G3` · `10 G4`.

Cada lâmina de cenário contém vista isométrica real AlphaBuild × BESO, score dos dois métodos, tabela de score/compliance/volume/vacuidade/conectividade e leitura crítica. **S3 e G2 são derrotas no score, marcadas em vermelho**; G2 é a única derrota OOD. A leitura de S3 foi revisada: AlphaBuild tem compliance 5,1% maior e volume ligeiramente maior (10,99% vs. 10,85%, +0,14 p.p.).

## Proveniência real

1. O app nativo **AlphaBuilder Studio HEAD v4.3.0**, commit `e212bb2`, foi compilado localmente para x86_64 (binário ELF com 16.550.976 bytes; Rust 1.101 + WebKitGTK headers em sysroot). O binário nativo final foi reiniciado para o smoke pós-fix.
2. No app nativo foram abertos os bancos SQLite reais:
   - AlphaBuild: `eval_v57_gen16_best_canonical.db` (S1–S6) e `eval_v57_gen16_best_ood.db` (G1–G4);
   - BESO: `beso3d_pareto_showcase.db`, convertido pelo script versionado no repo a partir de `beso3d_geometries.npz` + `beso3d_benchmark_results.json`.
3. Para cada cenário, os dois slots foram preenchidos, **Normalizado** foi levado a 100% e o rodapé foi conferido no passo final. O novo enquadramento automático sensível ao aspecto mantém os dois painéis completos, inclusive G4 `48×24×12`, sem roda do mouse.
4. As capturas UI são screenshots WebKitGTK reais. Os dez PNGs A/B 4K foram gerados pelo botão **PNG A/B 4K** do app corrigido.
5. As lâminas A4 foram compostas por `qa/studio/build_a4_plates.py` a partir dos 4K reais e das métricas oficiais. Não há geometria ou textura sintética.

## Métricas da UI corrigidas (verificadas no binário nativo)

O rodapé do Comparador agora usa o baseline B no percentual, sinaliza `p.p.` no volume e converte o deslocamento para metros por escala de cada slot. Exemplos reais observados:

- **S1:** Δ compliance `98.33`; Δ compliance % **`+33.95%`** (=98.33/289.594, baseline BESO); Δ volume **`-3.70 p.p.`**; Δ desloc. máx **`-3.13e-4 m`** (Inspetor: A `9.99e-5 m`). Antes: `+25.35%`, `-156.48` bruto.
- **G4:** Δ compliance `-39.68`; Δ compliance % **`-17.18%`**; Δ volume **`+0.44 p.p.`**; Δ desloc. **`-4.08e-4 m`**; auto-enquadramento completo dos dois painéis.

As lâminas A4 continuam usando os valores oficiais de avaliação (score/compliance/volume/vacuidade/conectividade). O estudo técnico oficial do Gen16 permanece em `docs/alphabuilder_stage6_v57_gen16_best_estudo_tecnico.pdf`.

## Experimento de regressão visual

- Capturas pré-fix preservadas como evidência em `qa/studio/evidence/native/compare_inicial_cortado_S1.png`, `..._G4.png` e `inspector_S1_final_desloc_metros.png`.
- Evidências pós-fix: `qa/studio/evidence/native/posfix_S1_metrics_fit_100.png`, `posfix_G4_autofit_metrics_100.png`, `posfix_STL_Studio_sucesso_78684B.png`.
- O STL real exportado do Estúdio corrigido foi validado como binário: 78.684 bytes, 1.572 triângulos, tamanho exato `84 + 50×1572`.

## Reproduzir / regerar

```bash
# a partir da raiz do repositório, com Pillow e Liberation Sans instaladas
python3 qa/studio/build_a4_plates.py
python3 qa/studio/build_prints_manifest.py
```

As fontes são localizadas automaticamente em Fedora/RHEL ou Debian/Ubuntu. O script lê `export_4k/` e `metricas_oficiais.json`; não altera o app nem os dados de avaliação.
