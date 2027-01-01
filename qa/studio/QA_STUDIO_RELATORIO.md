# Relatório de QA — AlphaBuilder Studio v4.3.0

**Data:** 2027-01-01 (UTC) — auditoria inicial sobre `8b4a3f9`; **fechamento pós-correções sobre `e212bb2`**.  
**Objeto:** `apps/studio` `v4.3.0`, branch `feat/stage6-v44-gate-a`. Auditoria inicial em `8b4a3f9`; correções de produto em **`c02fedb`** (QA-01…QA-06) e **`e212bb2`** (QA-07…QA-12 e QA-14).  
**Escopo:** QA funcional, visual, responsivo e de integração percebida do Studio, com uso real do binário nativo, dados reais de avaliação Gen16 best e BESO, suíte E2E reproduzível no frontend real e reverificação independente após os fixes.  
**Natureza:** auditoria, evidências e verificação de regressão. O relatório preserva a reprodução histórica dos defeitos no código pré-fix e registra abaixo o estado corrigido.

---

## 1. Resumo executivo

| Camada | Método | Resultado |
|---|---|---|
| A — Gates estáticos | `tsc --noEmit`, Vitest, Vite build no HEAD final `e212bb2` | **RC 0 / 0 / 0** · **40/40 testes Vitest (6 arquivos)** · build OK · aviso não bloqueante: chunk JS principal 914,89 kB > 500 kB |
| B — E2E pós-fix | `qa/studio/run_qa.mjs`, 64 casos no frontend real com IPC mockado | **63 passed · 1 informativo · 0 defeitos conhecidos reproduzidos · 0 falhas inesperadas** |
| B0 — Baseline pré-fix | mesma suíte em `8b4a3f9` | 52 passed · 1 informativo · **11 defeitos reproduzidos** · 0 falhas inesperadas |
| C — Nativo x86_64 pós-fix | Binário corrigido `e212bb2` recompilado, WebKitGTK + SQLite/WebGL reais | STL real do Estúdio validado (78.684 B, 1.572 triângulos); S1/G4 completos sem zoom manual; Δ% baseline B, `p.p.` e metros confirmados; 10 cenários recapturados/exportados 4K |
| D — Figuras TCC pós-fix | 10 capturas UI + 10 PNGs A/B 4K + 11 lâminas A4 300 DPI + PDF | todas regeneradas no app corrigido; margens positivas auditadas nos 4K; PDF A4 11 páginas |

**Produto:** 14 achados catalogados — **7 P1** e **7 P2**. **13 estão corrigidos e verificados** (11 por regressão automatizada + QA-05/QA-06 por smoke nativo). Permanece aberto apenas **QA-15 (release/empacotamento)**: o AppImage público ainda é v4.0.8; o código e as figuras já usam o HEAD corrigido `e212bb2`.  
**Recomendação de liberação:** o código auditado está apto para as figuras científicas e para gerar um novo release a partir de `e212bb2`; **não distribuir ainda o AppImage antigo v4.0.8 como entrega científica**. Publicar novo AppImage/instalador do HEAD corrigido antes da distribuição final.

### Status pós-correções — verificação independente

- **`c02fedb` — P1:** QA-01 exporta `{kind:"studio", state}` para STL/OBJ/VTI; QA-02 reclampa cargas/config; QA-03 normaliza o preset ao adicionar keepout; QA-04 usa `(A−B)/B·100` (ou nulo se B zero); QA-05 converte cada deslocamento pela sua escala e entrega `delta_max_displacement_m`; QA-06 aplica fit sensível ao aspecto. Também corrigiu sinal `+` e unidade `p.p.` no Δ volume.
- **`e212bb2` — P2:** paginação/“carregar mais” na Biblioteca, refresh de episódios e empty-state só sem erro, ritmo real de 8×, paleta de lentes ciente do modo ativo, Home/End, ressincronização de Normalizado e filmstrip sem quebra em 1280×720.
- **Regressão independente local:** após `git reset --hard e212bb2`, `npm run typecheck` RC0, `npm test` 40/40, `npm run build` RC0; `node run_qa.mjs` → 64 casos, 63 passed + 1 informativo, RC0. `report.json` marca os 11 defeitos automatizados como `fixed-verified-by-regression`, QA-05/06 como `fixed-verified-native`, QA-15 como `open-release-tracking`.
- **Smoke nativo real pós-fix:** binário `alphabuilder-studio` 16.550.976 B recompilado. Exportação Viga→STL produziu arquivo binário de 78.684 B com 1.572 triângulos (`84 + 50×1572 = 78.684`). S1 mostrou `Δ compliance % +33.95%`, `Δ volume −3.70 p.p.`, `Δ desloc. máx −3.13e−4 m`. G4 `48×24×12` carregou completo nos dois painéis sem qualquer zoom manual e mostrou `Δ compliance % −17.18%`, `Δ volume +0.44 p.p.`, `Δ desloc. −4.08e−4 m`. Evidências: `evidence/native/posfix_*.png`.
- **Figuras:** `qa/studio_prints_tcc/` foi regenerado no binário corrigido (README/manifest atualizados). As antigas capturas pré-fix ficam apenas como evidência histórica em `evidence/native/compare_inicial_cortado_*.png` e `inspector_S1_final_desloc_metros.png`.

### Fundamentos do produto que passaram

- Inicialização vazia, marca, Command Palette (abrir/buscar/Enter/Escape), tema dark/TCC e Modo Figura.
- Biblioteca: descoberta de bancos, seleção, busca, ordenação por reward/compliance/seed, abertura de episódio e erro exibido.
- Inspetor: replay por `→`, `Shift+→`, `[`, `]`, play/pause, lentes 1–7, atalhos D/S, Blueprint, abas de telemetria, colapsar/reexpedir docks.
- Comparador: dois viewports reais, cópia do Inspetor para Slot A, carga independente de Slot B, métricas calculadas via IPC, lentes por teclado/toolbar, sincronização de câmera, Normalizado após interação, exportação PNG A/B e recuperação de erro.
- Estúdio: templates Viga/Ponte/Vazio, 10 presets de contorno, resoluções, edição 3D real por clique (pintar/suporte/carga sem mutar grid ao orbitar), topologia automática, inferência, FEM, sessão ao vivo com eventos, pausa/retomada e erros de pré-condição.
- Compute: perfis online/offline, carregamento de modelo, sidecar start/stop, consulta Harvest.
- Exportação científica: PNG 4K funcionou no Estúdio e no Inspetor; STL/OBJ/VTI funcionaram no Inspetor; cancelamento e erro de escrita tratados.
- Responsividade medida em 4 viewports × 3 modos sem overflow do documento nem controle essencial fora da viewport; a quebra interna do filmstrip em 1280×720 é o achado visual QA-14.

---

## 2. Como reproduzir

```bash
# 1) frontend real
cd apps/studio && npm ci && npm run dev -- --host 127.0.0.1 --port 1420

# 2) suíte QA (outro terminal)
cd qa/studio && npm install
CHROME_PATH=/usr/bin/google-chrome npm run qa       # gera report.json e evidence/screenshots/
npm run visual                                     # gera evidence/responsive_summary.md
```

O mock em `qa/studio/mock_ipc.template.js` respeita os contratos de `apps/studio/src/lib/ipc.ts`, usa o fixture ABMESH01 real do repositório e inclui bancos mock de 3/4/5/137 episódios, perfis online/offline, sessão MCTS com eventos e injeção de falhas. Ele **não substitui** os testes nativos: a decodificação SQLite/WebGL foi validada separadamente no binário real.

Logs dos gates: `qa/studio/evidence/gates/{typecheck,vitest,vite_build}.log`.  
Resultado estruturado: `qa/studio/report.json` (cada caso, detalhe, defeito e evidência).  
Capturas: `qa/studio/evidence/screenshots/` (31 PNGs, incluindo 12 combinações responsivas).  
Nativo: `qa/studio/evidence/native/` e `qa/studio_prints_tcc/`.

---

## 3. Catálogo de defeitos

Legenda: **P1** fluxo quebrado, integridade/validade científica ou obstrução visual grave; **P2** funcionalidade secundária/legibilidade/acessibilidade; **P3** cosmético. “Auto” indica caso de regressão que falha enquanto o bug existir.

| ID | Sev. | Área | Achado | Evidência principal | Auto |
|---|---|---|---|---|---|---:|
| QA-01 | P1 | Exportação | Estúdio anuncia exportar a escultura, mas STL/OBJ/VTI falham sem Inspetor carregado; com Inspetor carregado exportariam o frame antigo, não a escultura | `QA01`/F02; `evidence/screenshots/19_export_studio_stl_error.png` | sim |
| QA-02 | P1 | Estúdio / integridade | Trocar resolução não reclampa `loadConfig/loadPatches`; após 64×32×8→48×24×12, `x=63` com máximo 47 | `E07`; `16_studio_resolution_stale_bounds.png` | sim |
| QA-03 | P1 | Estúdio / contorno | “+ caixa” muda `bcType` para `KEEPOUT_WINDOW` sem recalcular apoios do preset: Ponte MBB fica com 80 apoios em vez de 256 | `E06`; `state.bc_type/custom_supports` no relatório | sim |
| QA-04 | P1 | Comparador / métricas | Δ compliance % é `(A−B)/A`, usando AlphaBuild como denominador; UI não declara. S1 mostra +25,35% em vez de +33,96% relativo ao BESO | `D04`; backend `datasets.rs:1544-1547`; `10_compare...png` | sim |
| QA-05 | P1 | Comparador / unidades | Δ desloc. máx usa unidades internas brutas; S1 exibe −156,48 enquanto o Inspetor mostra 9,99e−5 m | `evidence/native/inspector_S1_final_desloc_metros.png` × `capturas_studio/S1...png` | nativo |
| QA-06 | P1 | Comparador / visual | Enquadramento inicial corta geometrias nas bordas; em G4 o corte é severo. Necessário zoom manual em cada sessão | `evidence/native/compare_inicial_cortado_S1.png`, `..._G4.png` | nativo |
| QA-07 | P2 | Biblioteca | Banco com 137 episódios renderiza 80 e não oferece próxima página/carregar mais; busca por ID alcança ocultos | `B06`; `report.json` | sim |
| QA-08 | P2 | Biblioteca / erro | Após falha de `list_entries`, “Atualizar biblioteca” só recarrega bancos; episódios continuam vazios e erro + estado vazio aparecem juntos | `B07`; `06_library_error_state.png` | sim |
| QA-09 | P2 | Inspetor / replay | Velocidade 8× é capada em 40 ms, igual a 4×: medições ≈1,40 s vs ≈1,39 s para 27 passos | `C06`; `TimelineDock.tsx:30` | sim |
| QA-10 | P2 | Paleta / Comparador | “Lente Estrutura/Policy…” na Command Palette altera apenas `useInspectorStore`, invisível no modo Comparador | `D06`; `CommandPalette.tsx:126-150` | sim |
| QA-11 | P2 | Atalhos | Paleta anuncia Home/End para primeiro/último passo, mas o handler global não trata essas teclas | `C02`; `App.tsx` switch de keydown | sim |
| QA-12 | P2 | Comparador / sincronização | Alternar Índice→Normalizado não atualiza fração até mover o slider; cabeçalho fica “Passo A 27 · Passo B 19 · 0,00%” | `D07`; `CompareView.tsx:76-85` | sim |
| QA-14 | P2 | Responsividade A4 | Em 1280×720, `Passo 9 / 27`, R, V e C quebram em múltiplas linhas no cartão temporal, com altura 29 px por item | `C07`; `08_inspector_light_1280x720_step9.png` | sim |
| QA-15 | P1 | Release | AppImage público v4.0.8 está defasado do HEAD v4.3.0: não cobre novos `bc_type`/UI OOD usados em G1–G4 | smoke nativo AppImage × build HEAD | manual |

**Observações sem promoção a defeito:** (a) bundle JS 914,89 kB gera aviso de chunk; (b) erro offline do Compute aparece duplicado no card de conexão e no rodapé do popover — cosmético; (c) Estúdio não oferece undo/redo de edição voxel (não havia controle a testar); (d) o Comparador copia metadado/episódio do Inspetor para Slot A, mas inicia no passo 0 — comportamento observado, não classificado como regressão; (e) `python_bin`/porta e persistência real de perfis/compute dependem do backend Python e não foram validados com GPU real local.

---

## 4. Detalhamento dos achados

> As subseções abaixo documentam a **reprodução histórica no baseline `8b4a3f9`**. Todas as correções foram aplicadas em `c02fedb`/`e212bb2` e verificadas conforme a seção de status pós-correções; QA-15 permanece como pendência de empacotamento/release.

### QA-01 — Exportação de geometria do Estúdio quebrada (P1)

**Repro:** abrir app → Estúdio → Viga → `E`/Exportar → STL binário → Exportar STL. Resultado: “Abra um episódio para exportar geometria.”; `export_geometry` não é chamado. O próprio modal afirma “O Estúdio exporta a escultura atual… reconstruída no Rust a partir do grid esparso”.  
**Causa:** `ExportModal.tsx:61-70` exige `source && entryId` do Inspetor e envia `{kind:"frame"}`. O backend já aceita `ExportSource::Studio { state }` (`commands/export.rs:135`), mas o frontend nunca o envia.  
**Impacto:** impossível exportar STL/OBJ/VTI produzidos no Estúdio. Se houver episódio antigo no Inspetor, o arquivo exportado seria o frame antigo, silenciosamente errado para a escultura. PNG 4K do Estúdio funciona (usa o viewport ativo).  
**Correção sugerida:** em modo `studio`, montar `useStudioStore.getState().voxelState()` e chamar `exportGeometry({kind:"studio", state}, format, path)` para formatos geométricos; usar nome-base da escultura; manter `hasData` coerente.

### QA-02 — Coordenadas de carga ficam fora do domínio após reduzir resolução (P1)

**Repro:** Estúdio → Viga (64×32×8; P1 x=63) → botão `48×24×12`. O campo x exibe 63 apesar de `max=47`; `state.load_patches[0].x=63` e `load_config.x=63` continuam sendo enviados a análise/inferência/FEM.  
**Causa:** `useStudioStore.ts:208-219` troca `resolution` e gera preview, mas mantém `loadConfig/loadPatches` originais; `setResolution` não reclampa.  
**Impacto:** estado de domínio inválido, possível rejeição ou interpretação silenciosa divergente no backend, cargas deslocadas.  
**Correção sugerida:** ao trocar resolução, aplicar clamp a x/y/z_start/z_end de todos os patches e sincronizar `loadConfig` ao primeiro patch; opcionalmente manter posição relativa explicitamente.

### QA-03 — Adicionar keepout troca o preset sem recalcular apoios (P1)

**Repro:** Estúdio → Ponte MBB: `bc_type=BRIDGE_MBB`, 80 apoios. Clicar `+ caixa`: `bc_type=KEEPOUT_WINDOW`, porém `custom_supports` continua com 80 (o preset KEEPOUT_WINDOW gera 256). O mesmo vale a partir de CUSTOM (0 apoios) ou outros presets.  
**Causa:** `useStudioStore.ts:306-316` apenas acrescenta caixa e faz `bcType:"KEEPOUT_WINDOW"`; não chama `buildBoundaryPreview` nem atualiza supports/forces.  
**Impacto:** simulação FEM/inferência recebe contorno inconsistente com o rótulo; risco de resultados científicos inválidos sem erro visível.  
**Correção sugerida:** ou preservar o `bcType` atual ao adicionar caixa, ou reaplicar o preset KEEPOUT_WINDOW completo (supports/forces/keepouts) antes de adicionar; nunca deixar rótulo e arrays divergirem. Evitar também duplicar caixa default idêntica em cada clique.

### QA-04 / QA-05 — Métricas do Comparador podem induzir erro científico (P1)

- **Percentual (QA-04):** backend `commands/datasets.rs:1544-1547` calcula `delta_compliance_pct = (A−B)/A·100`. No nativo S1: A=387,93; B=289,59; Δ=98,33. UI exibe **+25,35%**; contra o baseline BESO seria **+33,96%**. O Mock da suíte foi alinhado ao Rust e o caso D04 demonstra (A=387,9, B=50,2 ⇒ 87,06% exibido vs 672,71% relativo a B). Se a intenção for “variação em relação ao AlphaBuild”, o rótulo precisa dizer isso; para comparação contra baseline científico, usar denominador B e rotular “vs BESO”.
- **Deslocamento (QA-05):** o mesmo comando subtrai `max_displacement` bruto dos metadados. No nativo S1, UI A/B exibe **−156,48**. O Inspetor exibe deslocamento físico **9,99e−5 m** porque `formatMaxDisplacement` aplica `real_scale_factor`. São grandezas/aparências incompatíveis na mesma sessão. Converter ambos para unidade física (ou declarar unidade interna normalizada) antes de exibir Δ.

**Evidência nativa:** `qa/studio/evidence/native/inspector_S1_final_desloc_metros.png`, `qa/studio_prints_tcc/capturas_studio/S1_...png`; auditoria de todos os rodapés em `evidence/native/auditoria_rodapes_10_capturas.png`.  
**Mitigação entregue:** as lâminas TCC e o estudo técnico usam apenas score/compliance/volume/vacuidade oficiais; não propagam o percentual ou Δdeslocamento defeituosos.

### QA-06 — Enquadramento inicial do Comparador corta os modelos (P1 visual)

**Repro nativo:** abrir S1 no Inspetor (vista integral), alternar para Comparador e ativar Normalizado/100%. Os dois painéis exibem as estruturas cortadas nas bordas laterais/inferiores. Em G4 48×24×12 o corte é severo: grande parte das duas geometrias fica fora do painel. Foi necessário roda do mouse para afastar a câmera; G4 exigiu vários passos.  
**Evidência:** `evidence/native/compare_inicial_cortado_S1.png` e `..._G4.png`.  
**Impacto:** a função primária de comparação visual/print científico não entrega a geometria completa no estado inicial, especialmente no domínio não canônico.  
**Correção sugerida:** calcular bounding box do frame e enquadrar a câmera por painel (fit-to-view) ao carregar/trocar frame ou redimensionar, considerando o aspecto do viewport e o dock inferior; botão Reset deve voltar a um enquadramento que caiba.

### QA-07 — Lista de episódios sem paginação (P2)

Com 137 episódios, cabeçalho mostra 137, DOM contém 80 `.entry-row`; nenhum botão próxima/anterior/mais. `LibraryDrawer.tsx:112-118` fixa `limit:80, offset:0`. Buscar `episode-137` encontra o oculto, então há contorno, mas exploração sequencial perde 57 itens. Implementar paginação/infinite scroll ou elevar limite com aviso.

### QA-08 — Recuperação de erro incompleta na Biblioteca (P2)

Com `list_entries` falhando, UI mostra corretamente “SQLite corrompido (simulado)”, mas também “Nenhum episódio com esses filtros…” (verdadeiro apenas porque `entries=[]`). Após backend recuperar, clicar “Atualizar biblioteca” só chama `refreshDatabases`; `loadEntries` não é reexecutado (depende de `selected/open/search/sort`) e a lista continua vazia até mudar filtro. Evidência `06_library_error_state.png`, caso B07. Sugestão: incluir contador de refresh nas dependências ou reexecutar carga do selecionado; não mostrar empty-state quando `error` setado.

### QA-09 — 8× não é duas vezes mais rápido que 4× (P2)

`TimelineDock.tsx:30`: `setInterval(..., Math.max(40, 160 / playbackSpeed))`. 8×→20 ms vira 40 ms; 4×→40 ms. Medido no frontend real: 8× ≈1404 ms e 4× ≈1391 ms para os mesmos 27 passos (razão≈1,0; esperado≈0,5). Remover piso ou usar acumulador temporal/render loop para permitir 20 ms.

### QA-10 — Paleta de comandos dessincroniza lente no Comparador (P2)

No Comparador com lente `policy` via tecla 2, Ctrl+K → “Lente Estrutura” → Enter mantém a lente visível em `policy`. `CommandPalette.tsx:126-150` chama `useInspectorStore.setLens` diretamente; `CompareView` usa `useCompareStore.lens`. Teclas e toolbar funcionam. Sugestão: comando deve despachar para o store do modo ativo (e respeitar disponibilidade de displacement).

### QA-11 — Atalhos Home/End anunciados, mas não implementados (P2)

Itens virtuais da paleta “Ir ao primeiro/último passo” têm hints `Home`/`End`. No Inspetor, com foco fora de campos, End/Home não alteram o passo; somente os comandos via paleta ou botões do filmstrip funcionam. `App.tsx` keydown não possui casos `Home`/`End`. Implementar coerente com passo máximo/min 0 ou remover hints.

### QA-12 — Troca para Normalizado não ressincroniza estado (P2)

Após Índice no fim, cabeçalho mostra Passo A 27 / B 19. Ao clicar Normalizado, `fraction` antiga (0) é exibida como **0,00%** enquanto os passos continuam 27/19. `CompareView.tsx:76-85` só recalcula quando mudam totais de passos; `setNormalized` não ajusta fração. Incluir `linkMode`/toggling na lógica ou atualizar fracão no store ao ativar. Após interagir com slider (Home/End) funciona.

### QA-14 — Filmstrip ilegível/quebrado em 1280×720 (P2 visual)

Em 1280×720, passo 9 de S1 no tema TCC claro, quatro itens de `.timeline-meta` medem 29 px de altura e quebram em 2–3 linhas (Passo 9 / 27; R +0.6656; V6.00%; C716.7), deixando o rodapé temporal irregular. Em 1702×1362 nativo não ocorre. Evidência `08_inspector_light_1280x720_step9.png`. Sugestão: `white-space: nowrap`, reduzir gaps/fontes ou esconder progressivamente itens secundários em larguras A4 menores; validar screenshot.

### QA-15 — AppImage público defasado (P1 de release)

O AppImage `v4.0.8` x86_64 foi baixado e executado com sucesso como smoke real (Biblioteca/diálogo GTK), porém a UI/contrato é anterior aos novos `bc_type` de G1–G4 e à UI v4.3.0. O código atual compilou localmente (Rust 1.101 + WebKitGTK headers em sysroot) e gerou binário nativo v4.3.0 que abriu os bancos reais; o binário corrigido `e212bb2` foi recompilado e revalidado. Não publicar v4.0.8 como entrega científica do estado atual; gerar AppImage/instalador do HEAD corrigido. Este é o único achado ainda aberto após a verificação pós-fix.

---

## 5. Cobertura e limitações

- **Frontend:** 64 casos, 31 screenshots. O runner controla erros `pageerror`/console.error em todos os grupos e falha se houver erro inesperado.
- **WebGL real:** canvas Three.js executado com SwiftShader; foram observados pintura, órbita e screenshot de export PNG. A renderização WebKitGTK real foi validada separadamente no binário nativo.
- **Backend nativo:** abertura SQLite, decode de densidade, render dos 10 cenários, sincronização Normalizado, geração de 10 PNGs A/B 4K e consumo real dos bancos BESO showcase. Não foi criada automação de UI nativa dentro do runner Node (CUA foi usado exploratoriamente); por isso QA-05/06/15 são evidência nativa manual. Problemas de escrita em disco/FS real não foram induzidos no app nativo; caminhos de erro foram exercitados no frontend com injeção no IPC.
- **Fora de escopo desta rodada:** servidor Python/GPU real, treinamento, MCTS remoto de produção, autenticação de perfis, persistência de segredos. O smoke CUA confirmou o app nativo real e as telas descritas; testes de carga/sessões longas do Studio não foram executados.
- **Prints TCC:** ver `qa/studio_prints_tcc/README.md` e `manifest.json`. Todos os 10 4K finais têm margem positiva nas quatro bordas de cada painel; todas as capturas UI foram feitas em passo final 100% e auditadas visualmente.

## 6. Arquivos entregues

```
qa/studio/
  README.md, package.json, run_qa.mjs, visual_audit.mjs, mock_ipc.template.js, build_a4_plates.py
  report.json, QA_STUDIO_RELATORIO.md
  evidence/gates/*.log
  evidence/screenshots/*.png
  evidence/native/*.png
  evidence/responsive_summary.md
qa/studio_prints_tcc/
  README.md, manifest.json, metricas_oficiais.json
  capturas_studio/       10 PNG 1702×1362
  export_4k/             10 PNG 3840×2160
  laminas_A4/            11 PNG A4 300 DPI + PDF 11 páginas
```
