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
| **Teto rígido de extensão textual** | **MÁXIMO ABSOLUTO `<= 50` páginas textuais** (Cap. 1 Introdução até Cap. 5 Considerações Finais, **EXCLUINDO** pré-textual e pós-textual/`Referências`/`Apêndices A–D`). **Bloquear entrega se `> 50` p.** | Regra editorial obrigatória do autor |

### 1.1 Protocolo Obrigatório de Auditoria de Contagem Textual (`<= 50` páginas)

Toda compilação final de `docs/tcc/manuscrito/main.pdf` DEVE executar a auditoria automática de
intervalos de páginas antes da entrega, explicitando separadamente pré-textual, textual (por
capítulo) e pós-textual:

```bash
python3 - <<'PY'
import subprocess, sys, pathlib

pdf = pathlib.Path("docs/tcc/manuscrito/main.pdf")
n_pages = int([l.split(":")[1].strip()
               for l in subprocess.check_output(["pdfinfo", str(pdf)], text=True).splitlines()
               if l.startswith("Pages:")][0])

markers = {}
keys = [
    ("resumo", "RESUMO"),
    ("abstract", "ABSTRACT"),
    ("cap1", "1 INTRODUÇÃO"),
    ("cap2", "2 REVISÃO BIBLIOGRÁFICA"),
    ("cap3", "3 METODOLOGIA"),
    ("cap4", "4 RESULTADOS E DISCUSSÃO"),
    ("cap5", "5 CONSIDERAÇÕES FINAIS"),
    ("refs", "REFERÊNCIAS"),
    ("apA", "APÊNDICE A"),
]
for pg in range(1, n_pages + 1):
    txt = subprocess.check_output(["pdftotext", "-f", str(pg), "-l", str(pg), str(pdf), "-"], text=True)
    lines = [l.strip().upper() for l in txt.splitlines() if l.strip()][:5]
    # Ignora páginas de Sumário / Listas que contêm pontilhados (". . .")
    if any("SUMÁRIO" == l or ". . ." in l for l in lines):
        continue
    for k, pat in keys:
        if k not in markers and any(l == pat or l.startswith(pat + " ") or l.startswith(pat + " –") for l in lines):
            markers[k] = pg

pre_end = markers["cap1"] - 1
text_start = markers["cap1"]
text_end = markers["refs"] - 1
textual_pages = text_end - text_start + 1

print(f"Total PDF:   {n_pages} páginas")
print(f"Pré-textual: PDF pp. 1–{pre_end} ({pre_end} p.) | Resumo=p.{markers.get('resumo')} | Abstract=p.{markers.get('abstract')}")
print(f"Textual:     PDF pp. {text_start}–{text_end} = {textual_pages} páginas (TETO RÍGIDO <= 50)")
for label, a, b in [
    ("Cap. 1 (Introdução)", markers["cap1"], markers["cap2"] - 1),
    ("Cap. 2 (Revisão)", markers["cap2"], markers["cap3"] - 1),
    ("Cap. 3 (Metodologia)", markers["cap3"], markers["cap4"] - 1),
    ("Cap. 4 (Resultados)", markers["cap4"], markers["cap5"] - 1),
    ("Cap. 5 (Considerações)", markers["cap5"], markers["refs"] - 1),
]:
    print(f"  - {label}: PDF pp. {a}–{b} ({b - a + 1} p.)")
print(f"Pós-textual: PDF pp. {markers['refs']}–{n_pages} ({n_pages - markers['refs'] + 1} p.)")

if textual_pages > 50:
    print(f"BLOQUEADO: corpo textual com {textual_pages} páginas excede o teto rígido de 50 páginas!", file=sys.stderr)
    sys.exit(1)
print("APROVADO: corpo textual dentro do limite rígido (<= 50 páginas).")
PY
```

**Política de descarregamento quando o corpo se aproximar de 50 páginas:**
- **Material extenso fora de distribuição (`OOD` / `T1–T6`) e relatórios longos de campanha** ficam **FORA** do texto principal como PDFs suplementares vinculados no **`Apêndice A`** (`S1–S3` + opcional `S4`), preservando no corpo apenas uma **menção breve ao final de `Capítulo 4 — Resultados e Discussão`** (`Subseção 4.5.3`, `<= 0,45` p., sem tabelas/figuras pesadas) com link explícito ao Apêndice A e ao Apêndice D.
- **Reavaliação condicional de `T1–T6` no modelo final:** se o modelo final escolhido para o manuscrito diferir de `v57_gen16_best`, reexecutar `T1–T6` em diretório separado (`blind_t1_t6_finalmodel/`) via `scripts/run_t1_t6_final_model_eval.py` (sem sobrescrever o registro histórico de `v57_gen16_best`), divulgando com transparência tratar-se de reavaliação pós-abertura da mesma suíte e mantendo o detalhamento completo no Apêndice A/D.
- **Pranchas completas dos 16 cenários, capturas 4K estendidas e catálogo de projetos interessantes** ficam no **`Apêndice D`** (pós-textual, fora do limite de 50 páginas).
- **Detalhamentos históricos antigos (`v5.3`/`v5.4`)** migram para o Complemento `C4` (`Apêndice A`).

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
| Complementos extensos (Apêndice A — `C1–C5`) | `docs/tcc/manuscrito/complementos/` | `C1..C5_*.pdf` sincronizados in-place no Google Drive |
| Estudos suplementares longos (Apêndice A — `S1–S3`/`S4`) | `docs/alphabuilder_*.pdf` | `S1` (OOD/Zero, 9 p.), `S2` (Gen 16, 19 p.), `S3` (`T1–T6`, 8 p.) + `S4` (reavaliação final se houver) vinculados no Drive via Apêndice A |
| Runner de reavaliação `T1–T6` do modelo final | `scripts/run_t1_t6_final_model_eval.py` + `notebooks/alphabuilder-t1-t6-final-model-eval.ipynb` | Reexecuta `T1–T6` em `blind_t1_t6_finalmodel/` somente se modelo final $\neq$ `v57_gen16_best`, preservando histórico imutável |
| Kit de integração pós-`T1–T6` | `docs/tcc/pos_t1_t6_kit/` | Templates `.tex` (`Sec. 4.4`, `Subsec. 4.5.3` breve ao final do Cap. 4, `Apêndice A` suplementares, `Apêndice D`), plano e checklist |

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
