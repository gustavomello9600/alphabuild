# Normas ABNT/UFS-DEC, Padrão Visual e Armazenamento do Manuscrito TCC

Referência operacional da skill `tcc-manuscript-style`, auditada diretamente sobre
`docs/tcc/manuscrito/ufs-dec-abntex2.cls` e o histórico editorial do projeto.

---

## 1. Parâmetros Normativos da Classe `ufs-dec-abntex2.cls`

| Elemento | Configuração obrigatória | Referência no código |
| :--- | :--- | :--- |
| Papel e margens | A4 (`210×297 mm`), superior/esquerda `3 cm`, inferior/direita `2 cm` | `ufs-dec-abntex2.cls:120-122` |
| Tipografia e corpo | Times New Roman `12 pt` (`newtxtext` + `newtxmath`), espaçamento `1,5`, recuo `1,25 cm` | `ufs-dec-abntex2.cls:52-53,125-127` |
| Decimais e unidades | Vírgula decimal brasileira via `siunitx` (`0{,}6510`, `\,` para milhares) | `ufs-dec-abntex2.cls:69-81` |
| Citações e bibliografia | ABNT autor-data (`abntex2cite`, `alf`, `abnt-etal-list=3`), `\cite` e `\citeonline` | `ufs-dec-abntex2.cls:113,353-363` |
| Legendas e fontes | `\caption{...}` **SEMPRE ACIMA** (`position=top`, meia-risca `–`); `\legend{Fonte: ...}` **ABAIXO** | `ufs-dec-abntex2.cls:401-428` |
| Tabelas vs. Quadros | `table`: `booktabs` sem linhas verticais externas; `quadro`: grade fechada (`|...|`, `\hline`) | `ufs-dec-abntex2.cls:370-381` |
| Blocos provisórios | `\begin{pendenterevisao}[Título] ... \end{pendenterevisao}` (monocromático cinza) | `ufs-dec-abntex2.cls:479-499` |
| Pré-textuais críticos | `Resumo` em 1 página exata; `Abstract` em 1 página exata (incluindo palavras-chave) | `pre_textual/{resumo,abstract}.tex` |
| Meta de extensão textual | **~50 páginas** de corpo textual (Cap. 1 Introdução até Cap. 5 Considerações Finais) | Decisão editorial consolidada |

---

## 2. Anatomia Padrão de Figuras e Pranchas (300 DPI)

### 2.1 Gráficos de Treino e Progressão (obrigatórios no Capítulo 4)
1. **Evolução da linhagem (`Gen 0 → campeão`):** painel multi-eixo com escores (`S1–S6`, `G1–G4`,
   `Combo`) vs. linhas horizontais do `BESO 3D Pareto`, rompimento da barreira de inércia
   (`hol_xy`), fechamento de déficits crônicos (`S2`, `G2`, `G4`) e convergência por época da
   geração campeã (`train_loss`, `comb_val`, `val_sp_mae`).
2. **Inferência estatística pareada:** barras pareadas + deltas divergentes (faixa de empate
   $\pm 0{,}005$) + *Forest Plot* / distribuições de bootstrap pareado (`10.000` reamostragens,
   IC 95%, $P(\Delta > 0)$) cobrindo `S1–S6`, `G1–G4`, `ALL 10` e `T1–T6`.
3. **Fronteira física e dinâmica de Fase 2:** mapa vetorial `Compliance` (escala log, menor =
   mais rígido) vs. `Volume` sobre isolinhas exatas de $R_{\text{v3.3}}$, trajetórias passo a
   passo da Fase 2 e eficiência de chamadas MEF frente às iterações do BESO 3D.

### 2.2 Atlas Anatômico Multi-Vista (Isométrica PRIMEIRO → Ortográficas)
Toda prancha anatômica de geometria estrutural segue rigorosamente o arranjo:
- **Colunas (esquerda → direita):**
  1. **Vista 3D Isométrica sombreada** (malha de voxels reais com sombreamento/AO, apoios, cargas
     e janelas `keepout` visíveis).
  2. **Vista Lateral `XY`** (elevação longitudinal).
  3. **Vista Frontal `YZ (-X)`** (olhando da carga para os apoios).
  4. **Corte Transversal `A–A'`** (no meio do vão ocupado, revelando alma vazada e banzos).
- **Linhas em comparações A/B:**
  - **Linha superior:** `AlphaBuild` (azul / ciano).
  - **Linha inferior:** `BESO 3D Pareto` (grafite / cinza), na mesma escala e enquadramento.
- **Lâminas A4 300 DPI (`2480×3508 px`) no Apêndice D:** combinam vista isométrica 4K real do
  `AlphaBuilder Studio` e/ou prancha 4-vistas (`Iso + XY + YZ + A–A'`), tabela de métricas oficiais
  (`R`, `C`, `V`, `hol`, `cc6`, `cb3d`, `IoU`), leitura mecânica honesta (vitória em rigidez vs.
  economia de massa vs. derrota) e selo de estágio (`PRÉ-CEGO` ou `FINAL · T1–T6 AUDITADA`).

---

## 3. Convenção de Nomenclatura e Armazenamento no Repositório

| Tipo de artefato | Caminho canônico no repositório | Regra de nomenclatura |
| :--- | :--- | :--- |
| Fontes do manuscrito TCC | `docs/tcc/manuscrito/` | `capitulos/04_resultados_discussao.tex`, `pos_textual/apendices.tex` |
| Figuras incluídas no TCC | `docs/tcc/manuscrito/figuras/` | `fig_f1_lineage_final.png`, `fig_f2_bootstrap_t1_t6.png`, `fig_f3_atlas_canonico_iso_ort.png`, `fig_ap_d_01_S1.png` |
| Figuras de estudos técnicos | `docs/figures/<campanha>/` | `fig01_*.png` .. `fig11_*.png` (300 DPI) |
| Prints nativos 4K e lâminas Studio | `qa/studio_prints_tcc/` | `capturas_studio/`, `export_4k/`, `laminas_A4/`, `manifest.json` |
| Snapshots compactos de auditoria | `data/analysis/<campanha>/` | `compare_beso_*.json`, `*_geometries.npz`, `*_trajectories.json` (nunca `.db`/`.pt`) |
| Complementos extensos (Apêndice A) | `docs/tcc/manuscrito/complementos/` | `C1..C5_*.pdf` sincronizados in-place no Google Drive |
| Kit de integração pós-`T1–T6` | `docs/tcc/pos_t1_t6_kit/` | Templates `.tex`, plano de integração e checklist de fechamento |

---

## 4. Regras de Ouro de Qualidade Editorial

- Nunca misture unidades internas com metros sem conversão explícita (`real_scale_factor`).
- Nunca copie valores defeituosos do rodapé antigo do Studio (`QA-04/05`); use exclusivamente o
  JSON oficial de avaliação (ou Studio pós-correção `c02fedb` verificado).
- Toda figura inserida no LaTeX deve seguir exatamente:
```latex
\begin{figure}[htbp]
  \centering
  \caption{Título descritivo e autocontido acima da figura}
  \label{fig:identificador_unico}
  \includegraphics[width=0.96\textwidth]{figuras/nome_arquivo_300dpi.png}
  \legend{Fonte: Elaborado pelo autor (2026). Nota explicativa breve sobre linhas superior/inferior, convenção de cores e origem dos dados.}
\end{figure}
```
