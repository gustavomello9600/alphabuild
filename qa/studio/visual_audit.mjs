#!/usr/bin/env node
/** Extrai o resumo da auditoria responsiva coletada por run_qa.mjs (não reexecuta o browser). */
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const report = JSON.parse(await fs.readFile(path.join(HERE, 'report.json'), 'utf8'));
const summary = report.cases.find((c) => c.id === 'G-SUMMARY');
if (!summary) throw new Error('Rode npm run qa antes: G-SUMMARY ausente em report.json');
const rows = summary.detail;
const lines = [
  '# Auditoria responsiva — AlphaBuilder Studio v4.3.0',
  '',
  'Coletada por `run_qa.mjs` em frontend real + IPC mockado. Para cada viewport foram abertos Inspetor, Comparador e Estúdio (template Viga).',
  '',
  '| Estado | Viewport | scrollW×scrollH | Overflow | Observações |',
  '|---|---:|---:|---|---|',
];
for (const r of rows) {
  let note = '';
  if (r.state === 'info') note = '';
  if (r.state === 'inspector') note = `dock direita=${r.dockVisibleRight}px; bottom-dock=${r.bottomDockVisible}`;
  if (r.state === 'compare') note = `toolbar ${r.toolbar.left}–${r.toolbar.right} (scroll interno=${r.toolbar.scrollW}/${r.toolbar.clientW}); delta bottom=${r.delta.bottom}`;
  if (r.state === 'studio') note = `painel ${r.panel.l}–${r.panel.r}/${r.panel.b}; corpo rolável=${r.panelScrollable}; lentes=${r.lens ? `${r.lens.l}–${r.lens.r}` : 'ocultas sem sessão'}`;
  lines.push(`| ${r.state} | ${r.w}×${r.h} | ${r.scrollW}×${r.scrollH} | ${JSON.stringify(r.overflowControls || [])} | ${note} |`);
}
const out = path.join(HERE, 'evidence/responsive_summary.md');
await fs.writeFile(out, lines.join('\n') + '\n');
console.log(`Escrito ${path.relative(HERE, out)} (${rows.length} medições).`);
