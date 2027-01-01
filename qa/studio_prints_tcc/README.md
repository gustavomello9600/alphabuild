# Caderno de figuras — AlphaBuild Gen16 best × BESO 3D Pareto

Pasta entregue pelo QA do AlphaBuilder Studio. Contém **prints reais do aplicativo nativo** e figuras prontas para manuscrito TCC em **A4, 300 DPI**.

> **Estágio:** estudo pré-cego do gate robusto Gen16 best (`v5.7b`, época 1). As figuras **não usam T1–T6**. Na geração, T1–T6 permanecia selada; o selo das lâminas foi redigido de forma a continuar correto após a eventual execução da suíte cega.

## Conteúdo

| Pasta | Conteúdo | Especificação |
|---|---|---|
| `capturas_studio/` | 10 prints completos do AlphaBuilder Studio nativo, um por cenário, com AlphaBuild no Slot A e BESO no Slot B | PNG 1702×1362, tema escuro, passo final (100%; A e B no último passo disponível) |
| `export_4k/` | 10 exportações nativas **PNG A/B 4K** do Comparador, sem UI sobreposta | PNG RGBA 3840×2160; metade esquerda = AlphaBuild, direita = BESO; margens auditadas |
| `laminas_A4/` | 11 lâminas A4 prontas para o TCC: 1 visão geral + 10 cenários, e PDF multipágina | PNG RGB 2480×3508 px a 300 DPI; PDF A4 com 11 páginas |
| `metricas_oficiais.json` | Snapshot do `compare_beso_v57_gen16_best.json` oficial de 2027-01-01T15:36:17Z usado nas tabelas | Dados de avaliação, não do rodapé do Comparador |
| `manifest.json` | Tamanhos, dimensões, SHA-256 e margens de conteúdo dos 4K | Auditoria reproduzível |

### Ordem das lâminas

`00` visão geral · `01 S1` · `02 S2` · `03 S3` · `04 S4` · `05 S5` · `06 S6` · `07 G1` · `08 G2` · `09 G3` · `10 G4`.

Cada lâmina de cenário traz: vista 3D isométrica real AlphaBuild × BESO, score dos dois métodos, tabela de score/compliance/volume/vacuidade/conectividade e leitura crítica. **S3 e G2 são derrotas no score e estão marcadas em vermelho**; G2 é a única derrota OOD.

## Proveniência real

1. O app nativo **AlphaBuilder Studio HEAD v4.3.0** foi compilado localmente para x86_64 (binário ELF de 16.544.048 bytes; commit de código `8b4a3f9`, documentação `87f763d`).
2. No app nativo foram abertos os bancos SQLite reais:
   - AlphaBuild: `eval_v57_gen16_best_canonical.db` (S1–S6) e `eval_v57_gen16_best_ood.db` (G1–G4);
   - BESO: `beso3d_pareto_showcase.db`, convertido pelo script versionado no repo a partir de `beso3d_geometries.npz` + `beso3d_benchmark_results.json`.
3. Cada cenário foi selecionado nos dois slots, a sincronização **Normalizado** foi levada a 100% e o estado foi conferido no rodapé (passo final, 100,00%).
4. As capturas dark são screenshots WebKitGTK reais do app. Os dez PNGs A/B 4K foram produzidos pelo próprio botão **PNG A/B 4K** do Studio.
5. O zoom de câmera foi ajustado manualmente com a roda do mouse para enquadrar as geometrias: o enquadramento inicial do Comparador corta modelos largos (ver QA-06). Para G4 o afastamento é substancialmente maior. Todos os 4K finais têm margem positiva nas quatro bordas de cada painel.
6. As lâminas A4 foram compostas com `Pillow` a partir dos 4K reais e das métricas oficiais; não há geometria ou textura sintética.

## Cautela científica sobre o rodapé da UI

As capturas completas mostram os valores **como o app os exibiu**. O QA encontrou dois problemas de comunicação científica no Comparador (corrigir antes de copiar métricas para o texto do TCC):

- **QA-04 — Δ compliance %:** o backend divide `(A−B)` pela compliance de **A (AlphaBuild)**, não pelo baseline B. Ex.: S1 exibe `+25,35%` (=98,33/387,93); relativo ao BESO seria `+33,96%` (=98,33/289,59). A referência não é declarada na UI.
- **QA-05 — Δ desloc. máx:** exibe a diferença de unidades internas sem conversão. Em S1 mostra `−156,48`; o Inspetor mostra o deslocamento físico convertido (ex.: `9,99e−5 m`). Não comparar esse delta numérico com a leitura em metros do Inspetor sem conversão explícita pela escala do problema.

As lâminas A4 e o estudo técnico usam os valores oficiais de avaliação (scores, compliance, volume, vacuidade e conectividade); **não** transportam os percentuais/deslocamentos defeituosos do Comparador. IoU 3D e Δ reward exibidos na UI conferem com o cálculo real observado.

## Métricas oficiais resumidas (Gen16 best)

- 10/10 conectados; 4/4 gates pré-cegos aprovados; Combo **0,650979 × 0,618143**, Δ **+0,032837**.
- EXT n=6: Δ +0,028475, IC95% [+0,009018, +0,048837], 5W/0T/1L.
- OOD n=4: Δ +0,037198, IC95% [−0,007730, +0,082125], 3W/0T/1L.
- Todos os 10: Δ +0,031964, IC95% [+0,009523, +0,054497], 8W/0T/2L.

## Reproduzir / regerar lâminas

```bash
# na raiz do repositório, com Pillow e as fontes Liberation Sans instaladas
python3 qa/studio/build_a4_plates.py
```

O script lê os PNGs em `export_4k/` e `metricas_oficiais.json`; qualquer revisão textual ou de layout pode ser refeita sem tocar no app nem nos dados originais.
