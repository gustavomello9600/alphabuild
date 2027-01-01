# QA — AlphaBuilder Studio v4.3.0

Suíte reproduzível de QA do app de desktop. Ver o relatório completo em [`QA_STUDIO_RELATORIO.md`](QA_STUDIO_RELATORIO.md) e os resultados estruturados em [`report.json`](report.json).

## Conteúdo

- `run_qa.mjs` — 64 casos E2E/regressão sobre o **frontend real** (React/Zustand/Three.js/CSS do HEAD) usando Chromium via `playwright-core`; o backend Rust é substituído por `mock_ipc.template.js`, fiel aos contratos `src/lib/ipc.ts`.
- `visual_audit.mjs` — extrai de `report.json` o resumo das 12 medições responsivas (4 viewports × Inspetor/Comparador/Estúdio).
- `mock_ipc.template.js` — mock Tauri com fixture ABMESH01 real, bancos de 3/4/5/137 episódios, perfis online/offline, sessão MCTS, diálogos e injeção de falhas. Nunca é importado pelo app de produção.
- `build_a4_plates.py` — compõe as lâminas A4 300 DPI e PDF a partir dos PNGs 4K reais em `../studio_prints_tcc/export_4k`.
- `evidence/gates/` — logs de `tsc --noEmit`, Vitest e Vite build no HEAD final `e212bb2` (app v4.3.0).
- `evidence/screenshots/` — 31 PNGs das jornadas, estados de erro, temas e viewports.
- `evidence/native/` — evidências dos defeitos no binário pré-fix e das correções verificadas no binário nativo pós-fix (`posfix_*.png`).
- `../studio_prints_tcc/` — caderno de figuras: capturas nativas, 4K, lâminas A4 e manifesto SHA-256.

## Executar

Requisitos: Node 22+, Chrome/Chromium local, Pillow (apenas para regerar lâminas). O servidor de desenvolvimento do Studio precisa estar ativo.

```bash
# terminal 1 — na raiz do repo
cd apps/studio
npm ci
npm run dev -- --host 127.0.0.1 --port 1420

# terminal 2
cd qa/studio
npm install
CHROME_PATH=/usr/bin/google-chrome npm run qa
npm run visual
```

Saída esperada no HEAD corrigido **`e212bb2`**: **63 passed · 1 informativo · 0 defeitos conhecidos reproduzidos · 0 falhas inesperadas**, exit code 0. No baseline histórico `8b4a3f9` a mesma suíte dava 52 passed, 1 informativo e 11 defeitos reproduzidos. Um caso marcado como `knownIssue` falha de propósito enquanto o defeito existir; quando o produto é corrigido, ele passa e deixa de contar como reproduzido. Falhas fora do catálogo fazem o processo retornar código 1.

Dos 14 achados, 11 são cobertos por regressão automatizada; QA-05 e QA-06 foram corrigidos em `c02fedb` e verificados no binário nativo real (evidências `posfix_*.png`). QA-15 (AppImage público ainda v4.0.8) permanece pendência de release/empacotamento, fora do mock.

## Gates estáticos

```bash
cd apps/studio
npm run typecheck && npm test && npm run build
```

Resultado registrado no HEAD final `e212bb2`: RC 0/0/0; **40/40** testes Vitest em 6 arquivos (baseline `8b4a3f9`: 29/29); aviso não bloqueante de chunk principal Vite com 914,89 kB.
