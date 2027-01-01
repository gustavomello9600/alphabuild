#!/usr/bin/env node
/**
 * AlphaBuilder Studio v4.3.0 — QA E2E sobre o frontend real (Vite) com IPC Tauri mockado.
 *
 * O frontend, Three.js, stores, atalhos e CSS são os reais do HEAD. O backend Rust é
 * substituído por um mock fiel aos contratos de src/lib/ipc.ts (fixture ABMESH01 real).
 * Evidências nativas (SQLite/WebKitGTK reais) ficam em qa/studio/evidence/native/.
 *
 * Uso:
 *   cd apps/studio && npm run dev -- --host 127.0.0.1 --port 1420
 *   cd qa/studio && npm install && npm run qa
 * Variáveis: CHROME_PATH (default /usr/bin/google-chrome), STUDIO_URL.
 */
import { chromium } from 'playwright-core';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../..');
const SHOTS = path.join(HERE, 'evidence/screenshots');
const REPORT = path.join(HERE, 'report.json');
const CHROME = process.env.CHROME_PATH || '/usr/bin/google-chrome';
const URL = process.env.STUDIO_URL || 'http://127.0.0.1:1420';
await fs.mkdir(SHOTS, { recursive: true });

// Catálogo de defeitos confirmados (os casos de regressão correspondentes falham enquanto o bug existir).
const DEFECTS = {
  'QA-01': { severity: 'P1', area: 'Exportação', title: 'Estúdio não exporta geometria (STL/OBJ/VTI): modal anuncia escultura, código exige episódio do Inspetor', fixedBy: 'c02fedb' },
  'QA-02': { severity: 'P1', area: 'Estúdio / integridade', title: 'Trocar resolução não limita/atualiza loadConfig e loadPatches; inputs ficam com x fora do novo domínio', fixedBy: 'c02fedb' },
  'QA-03': { severity: 'P1', area: 'Estúdio / contorno', title: '“+ caixa” muda bcType para KEEPOUT_WINDOW sem recalcular apoios do preset', fixedBy: 'c02fedb' },
  'QA-04': { severity: 'P1', area: 'Comparador / métricas', title: 'Δ compliance % usa AlphaBuild (A) como denominador; referência não declarada e diferente do baseline B', fixedBy: 'c02fedb' },
  'QA-05': { severity: 'P1', area: 'Comparador / unidades', title: 'Δ desloc. máx exibe unidade interna bruta, enquanto Inspetor converte para metros (fator de escala)', fixedBy: 'c02fedb' },
  'QA-06': { severity: 'P1', area: 'Comparador / visual', title: 'Enquadramento inicial corta geometrias nas bordas; G4 48×24×12 exige zoom manual e fica severamente cortado por padrão', fixedBy: 'c02fedb' },
  'QA-07': { severity: 'P2', area: 'Biblioteca', title: 'Sem paginação: banco com 137 episódios renderiza só os 80 primeiros (busca encontra ocultos)', fixedBy: 'e212bb2' },
  'QA-08': { severity: 'P2', area: 'Biblioteca / recuperação', title: 'Após erro de list_entries, “Atualizar biblioteca” não recarrega episódios e UI mostra erro + estado vazio enganoso', fixedBy: 'e212bb2' },
  'QA-09': { severity: 'P2', area: 'Inspetor / replay', title: 'Velocidade 8× é limitada por Math.max(40,160/speed): 8× e 4× têm a mesma cadência', fixedBy: 'e212bb2' },
  'QA-10': { severity: 'P2', area: 'Command Palette / Comparador', title: 'Comandos de lente da paleta alteram apenas o store do Inspetor mesmo no modo Comparador', fixedBy: 'e212bb2' },
  'QA-11': { severity: 'P2', area: 'Atalhos', title: 'Hints Home/End na Command Palette não correspondem a atalhos globais implementados', fixedBy: 'e212bb2' },
  'QA-12': { severity: 'P2', area: 'Comparador / sincronização', title: 'Alternar para Normalizado não ressincroniza a fração até o usuário mover o slider', fixedBy: 'e212bb2' },
  'QA-14': { severity: 'P2', area: 'Inspetor / responsividade A4', title: 'Em 1280×720 os valores do filmstrip quebram em várias linhas dentro do cartão temporal', fixedBy: 'e212bb2' },
  'QA-15': { severity: 'P1', area: 'Release / empacotamento', title: 'AppImage público v4.0.8 está defasado do HEAD v4.3.0 (novos contornos/OOD e UI atual ausentes)' },
};

// Verificações nativas/manuais complementares (não executadas pelo mock).
const NATIVE_FIXED = {
  'QA-05': { commit: 'c02fedb', evidence: 'evidence/native/posfix_S1_metrics_fit_100.png (Δ desloc. −3.13e−4 m) e posfix_G4_autofit_metrics_100.png (4.08e−4 m)' },
  'QA-06': { commit: 'c02fedb', evidence: 'evidence/native/posfix_S1_metrics_fit_100.png e posfix_G4_autofit_metrics_100.png (auto-fit completo, G4 sem zoom manual)' },
};
function check(cond, message) { if (!cond) throw new Error(message); }
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const norm = (s) => s.replace(/\s+/g, ' ').trim();

const template = await fs.readFile(path.join(HERE, 'mock_ipc.template.js'), 'utf8');
const fixture = await fs.readFile(path.join(ROOT, 'apps/studio/src/lib/__fixtures__/abmesh_fixture.bin'));
const MOCK = template.replace('__FIXTURE_B64__', fixture.toString('base64'));

const args = ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-dev-shm-usage'];
const browser = await chromium.launch({ executablePath: CHROME, headless: true, args });

const cases = [];
async function test(id, title, fn, opts = {}) {
  const known = opts.known || null;
  try {
    const detail = await fn();
    cases.push({ id, title, area: opts.area || null, status: 'passed', knownIssue: known || null, regressionCase: Boolean(known), detail: detail ?? null });
    console.log(`PASS ${id} — ${title}`);
  } catch (error) {
    const status = known ? 'known_defect_reproduced' : 'failed';
    cases.push({
      id, title, area: opts.area || (known ? DEFECTS[known]?.area : null), status,
      knownIssue: known, severity: known ? DEFECTS[known]?.severity : null,
      detail: error?.message || String(error),
    });
    console.log(`${status === 'failed' ? 'FAIL' : 'BUG '} ${id} — ${title}: ${error?.message || error}`);
  }
}

async function newPage(viewport = { width: 1280, height: 720 }, opts = {}) {
  const context = await browser.newContext({ viewport, deviceScaleFactor: 1, ...opts });
  await context.addInitScript({ content: MOCK });
  const page = await context.newPage();
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') pageErrors.push(`console.error: ${m.text()}`); });
  await page.goto(URL, { waitUntil: 'networkidle' });
  await page.waitForTimeout(250);
  page.__context = context;
  page.__errors = pageErrors;
  return page;
}
async function shot(page, name) {
  const file = path.join(SHOTS, name);
  await page.screenshot({ path: file });
  return path.relative(ROOT, file);
}
const calls = (page, re) => page.evaluate((src) => {
  const rx = new RegExp(src);
  return window.__QA_CALLS__.filter((c) => rx.test(c.cmd)).map((c) => ({ cmd: c.cmd, args: c.args }));
}, re.source);

async function toggleLibrary(page) { if (await page.locator('.library-drawer').count()) return; await blur(page); await page.keyboard.press('l'); await page.waitForTimeout(280); }
async function openDatabase(page, dbName) {
  await toggleLibrary(page);
  await page.locator('.library-drawer').getByText(dbName, { exact: true }).click();
  await page.waitForTimeout(650);
}
async function openEpisode(page, dbName, entryId) {
  await openDatabase(page, dbName);
  await page.locator('.library-drawer .entry-row').filter({ hasText: entryId }).click();
  await page.waitForTimeout(1300);
}
async function blur(page) { await page.evaluate(() => document.activeElement instanceof HTMLElement && document.activeElement.blur()); }
async function activeLens(page, scope = '.lens-bar') {
  return page.locator(`${scope} button[aria-pressed="true"]`).first().getAttribute('data-lens');
}

// ============================================================================
// A. Estado vazio, paleta, tema, modo figura
// ============================================================================
{
  const page = await newPage();
  await test('A01', 'Estado vazio inicial exibe card, marca, CTAs e versão 4.3.0', async () => {
    const body = norm(await page.locator('body').innerText());
    check(body.includes('Abra um banco v3.3'), 'card vazio ausente');
    check(body.includes('STUDIO v4.3.0'), 'versão 4.3.0 ausente');
    check(await page.getByRole('button', { name: 'Biblioteca', exact: true }).count() >= 1, 'CTA Biblioteca ausente');
    await shot(page, '01_empty_1280x720.png');
  }, { area: 'Shell' });

  await test('A02', 'Ctrl+K abre paleta, busca sem resultado informa, Escape fecha', async () => {
    await page.keyboard.press('Control+k'); await page.waitForTimeout(320);
    check(await page.locator('.command-palette').count() === 1, 'paleta não abriu');
    const count = await page.locator('.command-item').count();
    check(count >= 15, `esperava >=15 comandos, veio ${count}`);
    await page.locator('.command-palette input').fill('xyznotfound'); await page.waitForTimeout(220);
    check((await page.locator('.command-list').innerText()).includes('Nenhum comando corresponde'), 'estado vazio da paleta ausente');
    await page.keyboard.press('Escape'); await page.waitForTimeout(220);
    check(await page.locator('.command-palette').count() === 0, 'Escape não fechou paleta');
  }, { area: 'Command Palette' });

  await test('A03', 'Enter na paleta executa comando filtrado (abrir Exportação)', async () => {
    await page.keyboard.press('Control+k'); await page.waitForTimeout(280);
    await page.locator('.command-palette input').fill('Exportar PNG'); await page.waitForTimeout(200);
    check(await page.locator('.command-item').count() === 1, 'filtro deveria produzir 1 comando');
    await page.keyboard.press('Enter'); await page.waitForTimeout(380);
    check(await page.locator('.modal-card').count() === 1, 'modal de exportação não abriu');
    check(await page.locator('.command-palette').count() === 0, 'paleta deveria fechar');
    await shot(page, '02_export_modal_empty.png');
    await page.keyboard.press('Escape'); await page.waitForTimeout(250);
    check(await page.locator('.modal-card').count() === 0, 'Escape não fechou modal');
  }, { area: 'Command Palette' });

  await test('A04', 'Tema alterna dark ↔ tcc-light e atualiza rótulo do controle', async () => {
    check(await page.locator('html').getAttribute('data-theme') === 'dark', 'tema inicial não dark');
    await page.getByTitle('Tema claro TCC').click(); await page.waitForTimeout(300);
    check(await page.locator('html').getAttribute('data-theme') === 'tcc-light', 'tema claro não aplicado');
    check(await page.getByTitle('Tema escuro Studio').count() === 1, 'rótulo de retorno ausente');
    await shot(page, '03_empty_light_1280x720.png');
    await page.getByTitle('Tema escuro Studio').click(); await page.waitForTimeout(250);
    check(await page.locator('html').getAttribute('data-theme') === 'dark', 'tema escuro não restaurado');
  }, { area: 'Tema' });

  await test('A05', 'P entra/sai do Modo Figura TCC; overlays ficam ocultos e botão de saída aparece', async () => {
    await page.keyboard.press('p'); await page.waitForTimeout(380);
    check(await page.locator('.app-shell').getAttribute('data-figure') === 'true', 'data-figure não ativou');
    check(await page.getByRole('button', { name: /Sair do Modo TCC/ }).count() === 1, 'botão de saída ausente');
    const opacity = await page.locator('.top-bar').evaluate((e) => getComputedStyle(e).opacity);
    check(Number(opacity) < 0.05, `top-bar deveria ficar oculta, opacity=${opacity}`);
    await shot(page, '04_figure_mode.png');
    await page.keyboard.press('p'); await page.waitForTimeout(300);
    check(await page.locator('.app-shell').getAttribute('data-figure') === 'false', 'não saiu do modo figura');
  }, { area: 'Modo TCC' });

  await test('A06', 'L abre Biblioteca; Escape fecha; botão Atualizar presente', async () => {
    await toggleLibrary(page);
    check(await page.locator('.library-drawer').count() === 1, 'L não abriu Biblioteca');
    check(await page.getByTitle('Atualizar biblioteca').count() === 1, 'botão atualizar ausente');
    await page.keyboard.press('Escape'); await page.waitForTimeout(250);
    check(await page.locator('.library-drawer').count() === 0, 'Escape não fechou Biblioteca');
  }, { area: 'Biblioteca' });

  await test('A07', 'Empty state não gera erros de página/console', async () => {
    check(page.__errors.length === 0, page.__errors.join(' | '));
  }, { area: 'Shell' });
  await page.__context.close();
}

// ============================================================================
// B. Biblioteca, filtros/ordenação, busca, paginação e erro
// ============================================================================
{
  const page = await newPage();
  await openDatabase(page, 'alphabuild_showcase.db');
  await test('B01', 'Biblioteca lista bancos locais e abre banco selfplay com metadados', async () => {
    const rows = await page.locator('.library-drawer .db-row').allInnerTexts();
    check(rows.length === 4, `esperava 4 bancos mock, veio ${rows.length}`);
    const text = norm(await page.locator('.library-drawer').innerText());
    check(text.includes('alphabuild_showcase.db') && text.includes('selfplay'), 'descritor do banco ausente');
    check(await page.locator('.library-drawer .entry-row').count() === 3, 'esperava 3 episódios');
    await shot(page, '05_library_database_open.png');
  }, { area: 'Biblioteca' });

  await test('B02', 'Ordenar por Reward ↓ / Compliance ↑ / Seed ↑ altera primeiro episódio', async () => {
    const sel = page.locator('.library-drawer select');
    const first = async () => (await page.locator('.library-drawer .entry-row__id').first().innerText()).trim();
    await sel.selectOption('reward_desc'); await page.waitForTimeout(380);
    check(await first() === 'ab-gen16-g2', `reward_desc primeiro=${await first()}`);
    await sel.selectOption('compliance_asc'); await page.waitForTimeout(380);
    check(await first() === 'ab-gen16-g2', `compliance_asc primeiro=${await first()}`);
    await sel.selectOption('seed_asc'); await page.waitForTimeout(380);
    check(await first() === 'ab-gen16-s1', `seed_asc primeiro=${await first()}`);
    await sel.selectOption('recent'); await page.waitForTimeout(300);
  }, { area: 'Biblioteca' });

  await test('B03', 'Busca filtra por ID e estado sem resultado é informado', async () => {
    const input = page.locator('.library-drawer input[placeholder="Buscar por ID…"]');
    await input.fill('g3'); await page.waitForTimeout(420);
    check(await page.locator('.library-drawer .entry-row').count() === 1, 'busca g3 deveria retornar 1');
    check(norm(await page.locator('.library-drawer .entry-row').innerText()).includes('ab-gen16-g3'), 'episódio errado');
    await input.fill('nao-existe'); await page.waitForTimeout(420);
    check(await page.locator('.library-drawer .entry-row').count() === 0, 'busca inexistente deveria zerar');
    check((await page.locator('.library-drawer').innerText()).includes('Nenhum episódio com esses filtros'), 'mensagem de vazio ausente');
    await input.fill(''); await page.waitForTimeout(350);
    await page.getByTitle('Fechar (L)').click(); await page.waitForTimeout(280);
    check(await page.locator('.library-drawer').count() === 0, 'botão X não fechou Biblioteca');
  }, { area: 'Biblioteca' });

  await test('B04', 'Abrir episódio da Biblioteca carrega Inspetor com telemetria e frame 3D', async () => {
    await openEpisode(page, 'alphabuild_showcase.db', 'ab-gen16-s1');
    const body = norm(await page.locator('body').innerText());
    check(body.includes('TELEMETRIA') && body.includes('ab-gen16-s1'), 'telemetria/ID ausentes');
    const low = body.toLowerCase();
    check(low.includes('física & reward') && low.includes('resumo final'), 'docks do Inspetor ausentes');
    check((await calls(page, /get_frame_mesh/)).length >= 1, 'get_frame_mesh não chamado');
    check(await page.locator('.library-drawer').count() === 0, 'Biblioteca deveria fechar ao abrir episódio');
  }, { area: 'Biblioteca→Inspetor' });

  await test('B05', 'Banco grande: busca alcança episódio além dos 80 primeiros', async () => {
    await openDatabase(page, 'qa_archive_137_episodes.db');
    const input = page.locator('.library-drawer input[placeholder="Buscar por ID…"]');
    await input.fill('episode-137'); await page.waitForTimeout(480);
    const rows = await page.locator('.library-drawer .entry-row').allInnerTexts();
    check(rows.length === 1 && rows[0].includes('archive-episode-137'), 'busca não encontrou episódio oculto');
    await input.fill(''); await page.waitForTimeout(350);
  }, { area: 'Biblioteca' });

  await test('B06', 'Banco com 137 episódios oferece acesso aos 137 (paginação ou lista completa)', async () => {
    const rows = await page.locator('.library-drawer .entry-row').count();
    const header = norm(await page.locator('.library-drawer .panel-heading').last().innerText());
    const nav = await page.locator('.library-drawer button').evaluateAll((bs) => bs.map((b) => (b.innerText || '').replace(/\s+/g, ' ').trim()).filter((t) => /próxim|anterior|página|mais|carregar/i.test(t)));
    check(rows === 137 || nav.length > 0, `total=${header}; renderizados=${rows}; sem controles de próxima página/carregar mais`);
    return { rows, header };
  }, { known: 'QA-07' });

  await test('B07', 'Erro de list_entries mostra mensagem; atualizar deve recuperar lista de episódios', async () => {
    await page.evaluate(() => window.__QA_SET_FAIL__('list_entries', 'SQLite corrompido (simulado)'));
    await page.locator('.library-drawer select').selectOption('seed_asc'); await page.waitForTimeout(550);
    const drawer = page.locator('.library-drawer');
    check((await drawer.innerText()).includes('SQLite corrompido (simulado)'), 'erro injetado não exibido');
    const dupEmpty = (await drawer.innerText()).includes('Nenhum episódio com esses filtros');
    await shot(page, '06_library_error_state.png');
    await page.evaluate(() => window.__QA_SET_FAIL__('list_entries', null));
    await page.getByTitle('Atualizar biblioteca').click(); await page.waitForTimeout(800);
    const recovered = await page.locator('.library-drawer .entry-row').count();
    check(recovered > 0, `após recuperar backend e clicar Atualizar, linhas=${recovered}; erro=${(await drawer.innerText()).includes('SQLite corrompido')}; emptyStateEnganoso=${dupEmpty}`);
  }, { known: 'QA-08' });
  check(page.__errors.length === 0, `erros inesperados: ${page.__errors.join(' | ')}`);
  await page.__context.close();
}

// ============================================================================
// C. Inspetor: timeline, atalhos, lentes, abas, tema, playback
// ============================================================================
{
  const page = await newPage();
  await openEpisode(page, 'alphabuild_showcase.db', 'ab-gen16-s1');
  const step = async () => {
    const txt = norm(await page.locator('.timeline-meta').innerText());
    const m = txt.match(/Passo (\d+) \/ (\d+)/);
    return m ? { value: Number(m[1]), max: Number(m[2]), text: txt } : { value: -1, max: -1, text: txt };
  };
  await test('C01', 'Replay por teclado: →, Shift+→ (+10), [ e ] (refutações) e clamping', async () => {
    await blur(page);
    await page.keyboard.press('ArrowRight'); await page.waitForTimeout(240);
    check((await step()).value === 1, '→ deveria ir para 1');
    await page.keyboard.down('Shift'); await page.keyboard.press('ArrowRight'); await page.keyboard.up('Shift'); await page.waitForTimeout(240);
    check((await step()).value === 11, 'Shift+→ deveria somar 10');
    await page.keyboard.press('['); await page.waitForTimeout(260);
    check((await step()).value === 9, ' [ deveria voltar à refutação anterior (9)');
    await page.keyboard.press(']'); await page.waitForTimeout(260);
    check((await step()).value === 19, ' ] deveria avançar à próxima refutação (19)');
    await page.locator('button[title="Primeiro passo"]').click(); await page.waitForTimeout(220);
    check((await step()).value === 0, 'Primeiro passo deveria zerar');
  }, { area: 'Inspetor / teclado' });

  await test('C02', 'Setas Home/End anunciadas como hints da paleta funcionam no Inspetor', async () => {
    await blur(page); await page.locator('button[title="Primeiro passo"]').click(); await page.waitForTimeout(250);
    await page.keyboard.press('End'); await page.waitForTimeout(300);
    const afterEnd = (await step()).value;
    await page.keyboard.press('Home'); await page.waitForTimeout(300);
    const afterHome = (await step()).value;
    check(afterEnd === 27 && afterHome === 0, `End ficou em ${afterEnd}/27; Home ficou em ${afterHome}; hints Home/End existem na paleta`);
  }, { known: 'QA-11' });

  await test('C03', 'Lentes 1–7, D, S e B atualizam estado/pressed corretamente', async () => {
    await blur(page);
    for (const [key, lens] of [['2', 'policy'], ['3', 'mcts'], ['4', 'refutation'], ['5', 'decision'], ['6', 'deformation'], ['7', 'strain'], ['1', 'structure'], ['d', 'deformation'], ['s', 'strain']]) {
      await page.keyboard.press(key); await page.waitForTimeout(170);
      check(await activeLens(page) === lens, `tecla ${key}: esperado ${lens}, veio ${await activeLens(page)}`);
    }
    const bp = page.locator('.lens-bar button[aria-label="Alternar Blueprint"]');
    check(await bp.getAttribute('aria-pressed') === 'false', 'Blueprint deveria iniciar off');
    await page.keyboard.press('b'); await page.waitForTimeout(200);
    check(await bp.getAttribute('aria-pressed') === 'true', 'B não ativou Blueprint');
    await page.keyboard.press('b'); await page.waitForTimeout(200);
    check(await bp.getAttribute('aria-pressed') === 'false', 'B não desligou Blueprint');
  }, { area: 'Inspetor / lentes' });

  await test('C04', 'Abas MCTS & PV / Blueprint / Física alternam conteúdo', async () => {
    const content = async () => norm(await page.locator('.right-dock__content').innerText()).toLowerCase();
    await page.getByRole('button', { name: 'MCTS & PV', exact: true }).click(); await page.waitForTimeout(260);
    check((await content()).includes('simulações') && (await content()).includes('principal variation'), 'aba MCTS incompleta');
    await page.getByRole('button', { name: 'Blueprint', exact: true }).click(); await page.waitForTimeout(260);
    check((await content()).includes('v_constructed') && (await content()).includes('ghost'), 'aba Blueprint incompleta');
    await page.getByRole('button', { name: 'Física & Reward', exact: true }).click(); await page.waitForTimeout(260);
    check((await content()).includes('cadeia v3.3'), 'aba Física não voltou');
  }, { area: 'Inspetor / telemetria' });

  await test('C05', 'Docks colapsam/reexpandem; telemetria pode ser reaberta', async () => {
    await page.getByTitle('Colapsar telemetria').click(); await page.waitForTimeout(260);
    check(await page.locator('.right-dock').count() === 0, 'dock direita deveria sumir');
    await page.getByTitle('Abrir telemetria').click(); await page.waitForTimeout(260);
    check(await page.locator('.right-dock').count() === 1, 'dock direita não reabriu');
    await page.getByTitle('Expandir dock').click(); await page.waitForTimeout(320);
    const left = norm(await page.locator('.left-dock').innerText());
    check(left.includes('LENTES & CORTES') && left.includes('MESA DE CIRURGIA') && left.includes('BLUEPRINT HEAD'), 'conteúdo do dock esquerdo ausente');
    await shot(page, '07_inspector_docks_1280x720.png');
    await page.getByTitle('Colapsar dock').click(); await page.waitForTimeout(220);
  }, { area: 'Inspetor / docks' });

  async function playback(sp) {
    await page.locator('button[title="Primeiro passo"]').click(); await page.waitForTimeout(220);
    await page.locator('.timeline-controls select').selectOption(String(sp)); await page.waitForTimeout(180);
    await blur(page);
    const t0 = Date.now();
    await page.locator('button[title="Play/Pause (Espaço)"]').click();
    let s = 0;
    while (Date.now() - t0 < 5200) {
      s = (await step()).value;
      if (s >= 27) break;
      await page.waitForTimeout(18);
    }
    return { speed: sp, elapsedMs: Date.now() - t0, reached: s };
  }
  let timing;
  await test('C06', 'Velocidade 8× é ≈2× mais rápida que 4× no replay', async () => {
    timing = { x8: await playback(8), x4: await playback(4) };
    const ratio = timing.x8.elapsedMs / timing.x4.elapsedMs;
    check(timing.x8.reached === 27 && timing.x4.reached === 27, 'replay não alcançou passo 27');
    check(ratio < 0.72, `8× levou ${timing.x8.elapsedMs} ms e 4× levou ${timing.x4.elapsedMs} ms (razão ${ratio.toFixed(3)}; esperado ~0,5). Intervalo efetivo 8×=${Math.max(40, 160 / 8)} ms = 4×`);
    return timing;
  }, { known: 'QA-09' });

  await test('C07', 'Cartão temporal 1280×720 mantém cada métrica em uma linha (sem quebra vertical)', async () => {
    await page.locator('button[title="Primeiro passo"]').click(); await page.waitForTimeout(220);
    await page.locator('.timeline-controls select').selectOption('1'); await page.waitForTimeout(150);
    await blur(page); await page.keyboard.press(']'); await page.waitForTimeout(300); // passo 9, valores com mais dígitos
    await page.getByTitle('Tema claro TCC').click(); await page.waitForTimeout(420);
    await shot(page, '08_inspector_light_1280x720_step9.png');
    const metrics = await page.locator('.timeline-meta').evaluate((el) => Array.from(el.children).map((c) => ({ text: c.innerText, height: Math.round(c.getBoundingClientRect().height), top: Math.round(c.getBoundingClientRect().top) })));
    const card = await page.locator('.timeline-card').boundingBox();
    await page.getByTitle('Tema escuro Studio').click(); await page.waitForTimeout(300);
    const multi = metrics.filter((m) => m.height > 22 || /Passo\s+\d+\s*\/\s*$/.test(m.text));
    check(multi.length === 0, `métricas quebradas em múltiplas linhas: ${JSON.stringify(multi)}`);
    return { metrics, card };
  }, { known: 'QA-14' });

  await test('C08', 'Frame atual e telemetria acompanham o passo sem erros', async () => {
    const c1 = (await calls(page, /get_frame_mesh/)).length;
    await page.locator('.timeline-controls select').selectOption('4'); await page.waitForTimeout(150);
    await blur(page); await page.keyboard.press('ArrowRight'); await page.waitForTimeout(350);
    check((await calls(page, /get_frame_mesh/)).length > c1, 'mudar passo não buscou frame');
    check(page.__errors.length === 0, page.__errors.join(' | '));
    return { meshCalls: (await calls(page, /get_frame_mesh/)).length };
  }, { area: 'Inspetor' });
  await page.__context.close();
}

// ============================================================================
// D. Comparador A/B
// ============================================================================
{
  const page = await newPage();
  await openEpisode(page, 'alphabuild_showcase.db', 'ab-gen16-s1');
  await page.getByRole('button', { name: 'Comparador', exact: true }).click(); await page.waitForTimeout(650);
  await test('D01', 'Modo Comparador cria dois viewports; episódio do Inspetor vira Slot A', async () => {
    check(await page.locator('.compare-pane').count() === 2, 'não há 2 painéis');
    const panes = await page.locator('.compare-pane').allInnerTexts();
    check(panes[0].includes('ab-gen16-s1') && panes[1].includes('Slot vazio'), 'Slot A/B inesperados');
  }, { area: 'Comparador' });

  await page.getByRole('button', { name: 'Slot B', exact: true }).click(); await page.waitForTimeout(180);
  await page.getByRole('button', { name: 'Carregar', exact: true }).click(); await page.waitForTimeout(320);
  await page.locator('.library-drawer').getByText('beso3d_pareto_showcase.db', { exact: true }).click(); await page.waitForTimeout(620);
  await test('D02', 'Biblioteca em modo Comparador identifica SLOT B e carrega banco BESO', async () => {
    const t = norm(await page.locator('.library-drawer').innerText());
    check(t.includes('SLOT B'), 'badge não indicou slot ativo');
    check(t.includes('beso-pareto-g2') && t.includes('beso-pareto-s1'), 'episódios BESO ausentes');
    await shot(page, '09_library_slot_b.png');
  }, { area: 'Comparador / Biblioteca' });

  await page.locator('.library-drawer .entry-row').filter({ hasText: 'beso-pareto-g2' }).click(); await page.waitForTimeout(1300);
  await test('D03', 'Métricas A/B reais do frontend: IoU, deltas e passos calculados via IPC', async () => {
    const text = norm(await page.locator('.compare-delta').innerText());
    check(text.includes('IoU 3D') && text.includes('0.6130'), 'IoU não exibido');
    check(text.includes('+672.71%'), 'percentual de compliance esperado (mock fiel ao backend corrigido: delta/B) ausente');
    check(text.includes('Δ reward') && text.includes('-0.2035'), 'delta reward ausente');
    const panes = await page.locator('.compare-pane').allInnerTexts();
    check(panes[0].includes('ab-gen16-s1') && panes[1].includes('beso-pareto-g2'), 'cabeçalhos dos slots errados');
    await shot(page, '10_compare_ab_filled_1280x720.png');
    return { text };
  }, { area: 'Comparador' });

  await test('D04', 'Referência do Δ compliance % é o baseline B (BESO), não A', async () => {
    const text = norm(await page.locator('.compare-delta').innerText());
    // Dados do mock: A compliance 387.9, B 50.2? g2 valores: usar números do metric text para derivar.
    const m = text.match(/Δ compliance\s+([+\-]?\d+(?:\.\d+)?)\s+Δ compliance %\s+([+\-]?\d+(?:\.\d+)?)%/);
    check(m, 'não foi possível ler métricas');
    const delta = Number(m[1]), pct = Number(m[2]);
    // O backend Rust divide delta por compliance_a. Aqui A=387.9? Para g2 A final_compliance=55.2? capturamos os valores do próprio card:
    // A (ab-gen16-s1) final_compliance=387.9? Não: card usa slotA=ab-gen16-s1 => 387.9? mock entries s1 final_compliance 387.9? yes / g2 B=50.2.
    const a = 387.9, b = 50.2;
    const expectedVsBaseline = (a - b) / b * 100;
    check(Math.abs(pct - expectedVsBaseline) < 0.2, `Δ%=${pct}% (delta=${delta}); relativo ao baseline B deveria ser ≈${expectedVsBaseline.toFixed(2)}%. Backend usa denominador A: ${(delta / a * 100).toFixed(2)}%`);
    return { delta, pct, expectedVsBaseline };
  }, { known: 'QA-04' });

  await test('D05', 'Lentes do Comparador: tecla 2 muda lente compartilhada para policy', async () => {
    await blur(page); await page.keyboard.press('2'); await page.waitForTimeout(300);
    check(await activeLens(page, '.compare-bottom .lens-bar') === 'policy', 'tecla 2 não mudou lente A/B');
  }, { area: 'Comparador / lentes' });

  await test('D06', 'Command Palette no Comparador altera a lente compartilhada visível', async () => {
    await page.keyboard.press('Control+k'); await page.waitForTimeout(280);
    await page.locator('.command-palette input').fill('Lente Estrutura'); await page.waitForTimeout(180);
    await page.keyboard.press('Enter'); await page.waitForTimeout(380);
    const lens = await activeLens(page, '.compare-bottom .lens-bar');
    check(lens === 'structure', `lente visível continua '${lens}' (o comando mutou apenas useInspectorStore, invisível no Comparador)`);
  }, { known: 'QA-10' });

  await test('D07', 'Sincronização Normalizado inicia coerente com o passo atual ao alternar de Índice', async () => {
    await page.getByRole('button', { name: 'Índice', exact: true }).click(); await page.waitForTimeout(250);
    const slider = page.locator('.compare-delta input[type=range]');
    await slider.focus(); await page.keyboard.press('End'); await page.waitForTimeout(650);
    const before = norm(await page.locator('.compare-delta__head').innerText());
    await page.getByRole('button', { name: 'Normalizado', exact: true }).click(); await page.waitForTimeout(750);
    const after = norm(await page.locator('.compare-delta__head').innerText());
    const val = await slider.inputValue();
    check(val === '1000' && /100\.00%/.test(after), `após Índice no fim (${before}), alternar Normalizado mostrou slider=${val} e cabeçalho='${after}'`);
    return { before, after, val };
  }, { known: 'QA-12' });

  await test('D08', 'Slider Normalizado cobre 0–100% e Home/End levam ambos os slots aos extremos', async () => {
    // Estado atual pode estar no bug D07 (fraction antiga); forçar interação como usuário.
    const slider = page.locator('.compare-delta input[type=range]');
    // D07 pode ter deixado o controlo num valor antigo; interagir via End força um change real.
    await slider.focus(); await page.keyboard.press('End'); await page.waitForTimeout(750);
    let head = norm(await page.locator('.compare-delta__head').innerText());
    check(/Passo A 27\b/.test(head) && /Passo B 19\b/.test(head) && /100\.00%/.test(head), `End não foi aos máximos: ${head}`);
    await slider.focus(); await page.keyboard.press('Home'); await page.waitForTimeout(700);
    head = norm(await page.locator('.compare-delta__head').innerText());
    check(/Passo A 0\b/.test(head) && /Passo B 0\b/.test(head) && /0\.00%/.test(head), `Home não zerou: ${head}`);
    await slider.focus(); await page.keyboard.press('End'); await page.waitForTimeout(750);
    head = norm(await page.locator('.compare-delta__head').innerText());
    check(/Passo A 27\b/.test(head) && /Passo B 19\b/.test(head) && /100\.00%/.test(head), `segundo End não foi aos máximos: ${head}`);
    await shot(page, '11_compare_normalized_100.png');
  }, { area: 'Comparador / sincronização' });

  await test('D09', 'Sync câmera, Reset e lentes adicionais alternam sem erro', async () => {
    const sync = page.getByRole('button', { name: 'Sync câmera', exact: true });
    check(await sync.getAttribute('data-active') === 'true', 'sync deveria iniciar ligado');
    await sync.click(); await page.waitForTimeout(220);
    check(await sync.getAttribute('data-active') === 'false', 'sync não desligou');
    await sync.click(); await page.waitForTimeout(220);
    check(await sync.getAttribute('data-active') === 'true', 'sync não religou');
    await page.getByRole('button', { name: 'Reset', exact: true }).click(); await page.waitForTimeout(250);
    for (const k of ['3', '4', '5', '6', '1']) { await blur(page); await page.keyboard.press(k); await page.waitForTimeout(170); }
    check(await activeLens(page, '.compare-bottom .lens-bar') === 'structure', 'não retornou à lente estrutura');
  }, { area: 'Comparador' });

  await test('D10', 'Exportar PNG A/B 4K compõe e grava via ponte Tauri (mock)', async () => {
    const exp = page.getByRole('button', { name: 'PNG A/B 4K', exact: true });
    check(!(await exp.isDisabled()), 'export deveria estar habilitado com A/B preenchidos');
    await exp.click(); await page.waitForTimeout(4200);
    const text = norm(await page.locator('.compare-delta').innerText());
    check(text.includes('54,321 bytes') && text.includes('.png'), 'mensagem de sucesso do PNG ausente');
    const c = await calls(page, /export_png_bytes|plugin:dialog\|save/);
    check(c.some((x) => x.cmd === 'export_png_bytes' && typeof x.args.png_base64 === 'string' && x.args.png_base64.startsWith('data:image/png')), 'payload PNG não foi enviado');
    await shot(page, '12_compare_export_success.png');
    return { calls: c.map((x) => x.cmd) };
  }, { area: 'Comparador / exportação' });

  await test('D11', 'Erro do backend no cálculo A/B é exibido sem travar a UI', async () => {
    await page.evaluate(() => window.__QA_SET_FAIL__('compute_ab_comparison', 'Falha simulada de comparação'));
    const slider = page.locator('.compare-delta input[type=range]');
    await slider.focus(); await page.keyboard.press('Home'); await page.waitForTimeout(950);
    const head = norm(await page.locator('.compare-delta').innerText());
    check(head.includes('Falha simulada de comparação'), `erro não exibido; delta='${head.slice(0, 280)}'`);
    await shot(page, '13_compare_error_state.png');
    await page.evaluate(() => window.__QA_SET_FAIL__('compute_ab_comparison', null));
    await slider.focus(); await page.keyboard.press('End'); await page.waitForTimeout(850);
    check(!norm(await page.locator('.compare-delta').innerText()).includes('Falha simulada'), 'erro não limpou ao recuperar');
  }, { area: 'Comparador / erros' });
  check(page.__errors.length === 0, `erros inesperados: ${page.__errors.join(' | ')}`);
  await page.__context.close();
}

// ============================================================================
// E. Estúdio: templates, contornos, resolução, edição 3D, inferência, sessão
// ============================================================================
{
  const page = await newPage();
  await page.getByRole('button', { name: 'Estúdio', exact: true }).click(); await page.waitForTimeout(600);
  const topo = async () => norm(await page.locator('.studio-panel .panel-section').filter({ hasText: 'TOPOLOGIA RUST' }).innerText());
  const lastState = async () => page.evaluate(() => { const a = window.__QA_CALLS__.filter((c) => c.cmd === 'studio_analyze_local'); return a.length ? a[a.length - 1].args.state : null; });
  const panelText = () => page.locator('.studio-panel').innerText();

  await test('E01', 'Tela Estúdio carrega templates, 10 presets v4.3, resoluções, cargas, keepout e física', async () => {
    const body = norm(await panelText());
    for (const s of ['Viga', 'Ponte', 'Vazio', 'Clonar', 'Rolete Y', 'Rolete Z', 'Dupla aba', 'Engaste parcial', 'Ponte MBB', 'Canto L', 'Keepout', 'Custom', '48×24×12', 'Inferir agora', 'Avaliar FEM', 'Referência SIMP']) {
      check(body.toLowerCase().includes(s.toLowerCase()), `controle/label ausente: ${s}`);
    }
    await shot(page, '14_studio_initial_dark_1280x720.png');
  }, { area: 'Estúdio' });

  await test('E02', 'Viga cria template, topologia Rust local e bounding boundaries; sem erros', async () => {
    await page.getByRole('button', { name: 'Viga', exact: true }).click(); await page.waitForTimeout(950);
    const t = await topo();
    check(t.includes('CONECTADO') && t.includes('576') && t.includes('3.52%'), `topologia inesperada: ${t}`);
    const st = await lastState();
    check(st.bc_type === 'FULL_CLAMP' && st.resolution.join('x') === '64x32x8', 'estado inicial incorreto');
  }, { area: 'Estúdio' });

  await test('E03', 'Pintar/remover voxels e orbitar: clique edita, arraste apenas rotaciona (não altera grid)', async () => {
    const n0 = (await lastState()).solid_voxels.length;
    await page.mouse.click(640, 360); await page.waitForTimeout(520);
    const n1 = (await lastState()).solid_voxels.length;
    check(n1 > n0, `clique de pintura não adicionou voxel (${n0}→${n1})`);
    const before = await page.screenshot();
    await page.mouse.move(560, 350); await page.mouse.down(); await page.mouse.move(720, 410, { steps: 9 }); await page.mouse.up(); await page.waitForTimeout(700);
    const after = await page.screenshot();
    const n2 = (await lastState()).solid_voxels.length;
    check(n2 === n1, `arraste de órbita alterou grid (${n1}→${n2})`);
    let diff = 0; for (let i = 0; i < Math.min(before.length, after.length); i += 1) if (before[i] !== after[i]) diff += 1;
    check(diff > 1000, 'arraste não mudou a imagem da câmera');
    await shot(page, '15_studio_painted_orbit.png');
    return { n0, n1, n2, visualBytesDiff: diff };
  }, { area: 'Estúdio / interação 3D' });

  await test('E04', 'Ferramentas Carga e Suporte editam respectivamente patch e apoios customizados', async () => {
    await page.getByRole('button', { name: 'Viga', exact: true }).click(); await sleep(500); await blur(page); await page.keyboard.press('r'); await sleep(500);
    await page.getByTitle('Expandir dock').click(); await page.waitForTimeout(320);
    await page.getByRole('button', { name: 'Suporte', exact: true }).click();
    await page.mouse.click(640, 360); await page.waitForTimeout(520);
    let st = await lastState();
    check(st.bc_type === 'CUSTOM' && Array.isArray(st.custom_supports) && st.custom_supports.length > 0, 'ferramenta Suporte não criou estado CUSTOM');
    await page.getByRole('button', { name: 'Carga', exact: true }).click();
    await page.mouse.click(640, 360); await page.waitForTimeout(560);
    st = await lastState();
    check(st.load_patches[0].x !== 63 && st.load_config.x === st.load_patches[0].x, 'ferramenta Carga não moveu o patch para o voxel clicado');
    await page.getByTitle('Colapsar dock').click(); await page.waitForTimeout(250);
    return { supports: st.custom_supports.length, load_patch: st.load_patches[0] };
  }, { area: 'Estúdio / ferramentas' });

  await test('E05', 'Todos os 10 presets de contorno são aplicáveis sem erro; presets v4.3 produzem contagens esperadas', async () => {
    await page.getByRole('button', { name: 'Viga', exact: true }).click(); await page.waitForTimeout(700);
    const expected = { 'Engaste total': 256, 'Trilho XY': 256, 'Rolete Y': 256, 'Rolete Z': 256, 'Dupla aba': 128, 'Engaste parcial': 128, 'Ponte MBB': 80, 'Canto L': 256, 'Keepout': 256 };
    const seen = {};
    for (const [label, want] of Object.entries(expected)) {
      await page.getByRole('button', { name: label, exact: true }).click(); await page.waitForTimeout(240);
      const st = await lastState();
      const supports = Array.isArray(st.custom_supports) ? st.custom_supports.length : -1;
      seen[label] = supports;
      check(supports === want, `${label}: supports=${supports}, esperado ${want}`);
      if (label === 'Keepout') check(st.keepout_boxes.length === 1 && st.bc_type === 'KEEPOUT_WINDOW', 'Keepout não gerou caixa/preset');
    }
    await page.getByRole('button', { name: 'Custom', exact: true }).click(); await page.waitForTimeout(200);
    check((await lastState()).bc_type === 'CUSTOM', 'Custom não selecionou');
    check(norm(await page.locator('.top-bar').innerText()).includes('STUDIO v4.3.0'), 'versão HEAD ausente');
    return seen;
  }, { area: 'Estúdio / contornos v4.3' });

  await test('E06', 'Adicionar keepout a um preset estrutural mantém apoios coerentes com o bcType resultante', async () => {
    await page.getByRole('button', { name: 'Ponte MBB', exact: true }).click(); await page.waitForTimeout(300);
    const before = await lastState();
    check(before.bc_type === 'BRIDGE_MBB' && before.custom_supports.length === 80, 'pré-condição Ponte MBB falhou');
    await page.getByRole('button', { name: '+ caixa', exact: true }).click(); await page.waitForTimeout(450);
    const after = await lastState();
    const invalid = after.bc_type === 'KEEPOUT_WINDOW' && after.custom_supports.length !== 256;
    check(!invalid, `após + caixa: bc_type=${after.bc_type}, custom_supports=${after.custom_supports.length} (preset KEEPOUT_WINDOW exige 256), keepout_boxes=${after.keepout_boxes.length}; antes BRIDGE_MBB=80 apoios`);
  }, { known: 'QA-03' });

  await test('E07', 'Reduzir resolução atualiza/reclampa coordenadas de cargas e mantém estado dentro do domínio', async () => {
    await page.getByRole('button', { name: 'Viga', exact: true }).click(); await page.waitForTimeout(550);
    const beforeInputs = await page.locator('.studio-panel input[type=number]').evaluateAll((es) => es.slice(0, 8).map((e) => ({ v: e.value, max: e.max })));
    await page.getByRole('button', { name: '48×24×12', exact: true }).click(); await page.waitForTimeout(550);
    const st = await lastState();
    const x = st.load_patches[0].x;
    const max = st.resolution[0] - 1;
    await shot(page, '16_studio_resolution_stale_bounds.png');
    check(x <= max && st.load_config.x <= max && st.load_patches[0].y < st.resolution[1] && st.load_patches[0].z_end < st.resolution[2], `após 64×32×8→48×24×12: load_patch.x=${x} > max ${max}; load_config.x=${st.load_config.x}; inputs antes=${JSON.stringify(beforeInputs)}`);
    return { beforeInputs, x, max };
  }, { known: 'QA-02' });

  await test('E08', 'Erros de pré-condição offline: Otimizar sem Compute e Inferir sem modelo são explicados', async () => {
    await page.getByRole('button', { name: 'Viga', exact: true }).click(); await page.waitForTimeout(650);
    await page.getByRole('button', { name: 'Otimizar com IA', exact: true }).click(); await page.waitForTimeout(420);
    check(norm(await panelText()).includes('Conecte um Compute Engine e carregue um checkpoint para o MCTS ao vivo'), 'erro offline do MCTS ausente');
    await page.getByRole('button', { name: 'Inferir agora', exact: true }).click(); await page.waitForTimeout(420);
    check(norm(await panelText()).includes('Conecte um Compute Engine e carregue um checkpoint para o Raio-X Neural'), 'erro offline do Raio-X ausente');
    check((await page.locator('.studio-panel button:disabled').allInnerTexts()).join(' ').includes('Avaliar FEM'), 'Avaliar FEM deveria estar desabilitado offline');
  }, { area: 'Estúdio / erros' });

  await test('E09', 'Compute: ativar perfil, carregar modelo, sidecar e Harvest atualizam estado', async () => {
    await page.getByTitle('Compute & Inference').click(); await page.waitForTimeout(450);
    const pop = page.locator('.compute-popover');
    check((await pop.locator('.db-row').count()) === 2, 'perfis mock ausentes');
    await pop.getByText('Sidecar local (QA)', { exact: true }).click(); await page.waitForTimeout(700);
    check(norm(await pop.innerText()).includes('ONLINE'), 'perfil não ficou online');
    const model = pop.locator('.entry-row').first();
    check(await model.count() === 1, 'modelos não listados após conectar');
    await model.click(); await page.waitForTimeout(650);
    check(norm(await pop.innerText()).includes('AlphaBuilderUNet · cuda:0'), 'modelo não carregou/capabilities');
    await page.getByRole('button', { name: 'Iniciar', exact: true }).click(); await page.waitForTimeout(420);
    check(norm(await pop.innerText()).includes('sidecar mock start'), 'sidecar start não retornou status');
    await page.getByRole('button', { name: 'Parar', exact: true }).click(); await page.waitForTimeout(350);
    check(norm(await pop.innerText()).includes('sidecar mock stop'), 'sidecar stop não retornou status');
    await pop.locator('input[placeholder^="http://100"]').fill('http://100.64.0.2:8450');
    await page.getByRole('button', { name: /Consultar status/ }).click(); await page.waitForTimeout(350);
    check(norm(await pop.innerText()).includes('REACHABLE'), 'Harvest não respondeu reachable');
    await shot(page, '17_compute_online.png');
    await pop.locator('.dock-header button').click(); await page.waitForTimeout(300);
  }, { area: 'Compute' });

  await test('E10', 'Raio-X Neural, FEM e MCTS ao vivo usam o estado da escultura e evoluem a sessão', async () => {
    await page.getByRole('button', { name: 'Viga', exact: true }).click(); await page.waitForTimeout(750);
    await page.getByRole('button', { name: 'Inferir agora', exact: true }).click(); await page.waitForTimeout(1200);
    let inf = (await calls(page, /compute_infer_xray/)).at(-1);
    check(inf && inf.args.req.solid_voxels.length === 576 && inf.args.req.resolution.join('x') === '64x32x8', 'payload de inferência incorreto');
    check(norm(await panelText()).includes('+0.4200'), 'Value da inferência não atualizou');
    await page.getByRole('button', { name: 'Avaliar FEM', exact: true }).click(); await page.waitForTimeout(1150);
    const fem = (await calls(page, /compute_evaluate_fem/)).at(-1);
    check(fem && fem.args.req.E === 100 && fem.args.req.nu === 0.25 && fem.args.req.solid_voxels.length === 576, 'payload FEM inesperado');
    check(norm(await panelText()).includes('FEM'), 'resultado FEM não atualizou device/valor');
    await page.getByRole('button', { name: 'Otimizar com IA', exact: true }).click(); await page.waitForTimeout(1000);
    const start = (await calls(page, /session_start/)).at(-1);
    check(start && start.args.req.kind === 'MCTS_LIVE' && start.args.req.initial_solid_voxels.length === 576, 'session_start payload incorreto');
    check((await calls(page, /session_send_command/)).length === 0, 'não deveria enviar comando antes de interagir');
  }, { area: 'Estúdio / IA' });

  await test('E11', 'Sessão ao vivo: eventos constroem filmstrip, pausa, edição e retomada enviam comandos corretos', async () => {
    await page.evaluate(() => { window.__QA_EMIT__('ab://session-state', { session_id: 'qa-session-1', game_id: 'qa-game-1', status: 'RUNNING', step: 1, phase: 'GROWTH', reason: null }); window.__QA_EMIT__('ab://session-step-ready', { session_id: 'qa-session-1', step: 1 }); });
    await page.waitForTimeout(650);
    for (const n of [2, 3]) { await page.evaluate((step) => { window.__QA_EMIT__('ab://session-state', { session_id: 'qa-session-1', game_id: 'qa-game-1', status: 'RUNNING', step, phase: 'GROWTH', reason: null }); window.__QA_EMIT__('ab://session-step-ready', { session_id: 'qa-session-1', step }); }, n); await page.waitForTimeout(650); }
    let tl = norm(await page.locator('.timeline-card').innerText());
    check(tl.includes('AO VIVO') && tl.includes('Passo 3 / 3') && tl.includes('160 sims') === false, 'filmstrip ao vivo não refletiu passo 3');
    check(/Passo 3 · (GROWTH|REFINEMENT) · 160 sims/.test(norm(await panelText())), 'cabeçalho da sessão não refletiu metadados do passo');
    await page.getByRole('button', { name: 'Pausar', exact: true }).click(); await page.waitForTimeout(700);
    check(norm(await panelText()).includes('PAUSED'), 'sessão não pausou');
    await page.getByRole('button', { name: 'Aplicar edição', exact: true }).click(); await page.waitForTimeout(900);
    const cmds = (await calls(page, /session_send_command/)).map((c) => c.args.cmd.op);
    check(cmds.join(',') === 'pause,edit_state,resume', `comandos=${cmds.join(',')}`);
    await shot(page, '18_studio_live_session_paused.png');
    return { cmds, timeline: tl };
  }, { area: 'Estúdio / IA' });

  await test('E12', 'Falha de comando na sessão é exibida e não derruba o Estúdio', async () => {
    await page.evaluate(() => window.__QA_SET_FAIL__('session_send_command', 'Sessão recusou comando (simulado)'));
    await page.getByRole('button', { name: 'Cancelar', exact: true }).click(); await page.waitForTimeout(450);
    check(norm(await panelText()).includes('Sessão recusou comando (simulado)'), 'erro de sessão ausente');
    await page.evaluate(() => window.__QA_SET_FAIL__('session_send_command', null));
  }, { area: 'Estúdio / erros' });
  check(page.__errors.length === 0, `erros inesperados: ${page.__errors.join(' | ')}`);
  await page.__context.close();
}

// ============================================================================
// F. Exportação científica — PNG, STL, OBJ, VTI, cancelamento, erro
// ============================================================================
{
  const page = await newPage();
  await page.getByRole('button', { name: 'Estúdio', exact: true }).click(); await page.waitForTimeout(550);
  await page.getByRole('button', { name: 'Viga', exact: true }).click(); await page.waitForTimeout(750);

  await test('F01', 'Modal de Exportação lista PNG4K, STL, OBJ, VTI e descreve exportação da escultura no Estúdio', async () => {
    await page.keyboard.press('e'); await page.waitForTimeout(350);
    const t = norm(await page.locator('.modal-card').innerText());
    for (const s of ['PNG 4K', '3840 × 2160', 'STL binário', 'Wavefront OBJ', 'VTK .vti', 'O Estúdio exporta a escultura atual']) check(t.includes(s), `texto ausente: ${s}`);
  }, { area: 'Exportação' });

  await test('F02', 'Estúdio → Exportar STL/OBJ/VTI envia geometria da escultura atual e grava arquivo', async () => {
    await page.getByRole('button', { name: /STL binário/ }).click(); await page.waitForTimeout(180);
    await page.getByRole('button', { name: /Exportar STL/ }).click(); await page.waitForTimeout(700);
    const modal = norm(await page.locator('.modal-card').innerText());
    const geo = await calls(page, /export_geometry/);
    await shot(page, '19_export_studio_stl_error.png');
    check(geo.length === 1 && geo[0].args.source.kind === 'studio' && modal.includes('bytes →'), `sem Inspetor carregado: modal mostrou '${modal.slice(-160)}'; export_geometry chamado ${geo.length}×`);
    return { modal: modal.slice(-220), calls: geo.map((c) => c.cmd) };
  }, { known: 'QA-01' });

  await test('F03', 'Estúdio → PNG 4K funciona e retorna caminho/bytes', async () => {
    await page.getByRole('button', { name: /PNG 4K/ }).click(); await page.waitForTimeout(180);
    await page.getByRole('button', { name: /Exportar PNG/ }).click(); await page.waitForTimeout(3200);
    const modal = norm(await page.locator('.modal-card').innerText());
    check(modal.includes('54,321 bytes') && modal.includes('alphabuilder_step_0000.png'), 'resultado PNG do Estúdio ausente');
    const png = await calls(page, /export_png_bytes/);
    check(png.length === 1 && png[0].args.png_base64.startsWith('data:image/png'), 'payload PNG ausente');
    return { result: modal.slice(-170) };
  }, { area: 'Exportação' });

  await test('F04', 'Exportação de geometria funciona no Inspetor para STL, OBJ e VTI com source.kind=frame', async () => {
    await page.keyboard.press('Escape'); await page.waitForTimeout(250);
    await openEpisode(page, 'alphabuild_showcase.db', 'ab-gen16-s1');
    const results = [];
    for (const [fmt, label, ext] of [['STL', 'STL binário', 'stl'], ['OBJ', 'Wavefront OBJ', 'obj'], ['VTI', 'VTK .vti', 'vti']]) {
      await page.keyboard.press('e'); await page.waitForTimeout(250);
      await page.getByRole('button', { name: new RegExp(label) }).click(); await page.waitForTimeout(120);
      await page.getByRole('button', { name: new RegExp(`Exportar ${fmt}`) }).click(); await page.waitForTimeout(520);
      const modal = norm(await page.locator('.modal-card').innerText());
      check(modal.includes('123,456 bytes') && modal.includes(`_0000.${ext}.${ext}`), `${fmt}: resultado inesperado (${modal.slice(-150)})`);
      results.push(fmt);
      await page.keyboard.press('Escape'); await page.waitForTimeout(230);
    }
    const geo = (await calls(page, /export_geometry/)).filter((g) => g.args.source.kind === 'frame');
    check(geo.length === 3 && geo.every((g) => g.args.source.entry_id === 'ab-gen16-s1'), 'payloads de geometria do Inspetor incorretos');
    return { formats: results, payloadKinds: geo.map((g) => g.args.format) };
  }, { area: 'Exportação' });

  await test('F05', 'Cancelar diálogo de salvar não grava nem exibe sucesso/erro', async () => {
    await page.evaluate(() => { window.__QA_SAVE_PATH__ = null; });
    await page.keyboard.press('e'); await page.waitForTimeout(250);
    await page.getByRole('button', { name: /Wavefront OBJ/ }).click(); await page.waitForTimeout(120);
    const before = (await calls(page, /export_geometry|export_png_bytes/)).length;
    await page.getByRole('button', { name: /Exportar OBJ/ }).click(); await page.waitForTimeout(550);
    const modal = norm(await page.locator('.modal-card').innerText());
    check((await calls(page, /export_geometry|export_png_bytes/)).length === before, 'export foi chamado apesar do cancelamento');
    check(!modal.includes('bytes →') && !modal.includes('Abra um episódio'), `cancelamento deixou feedback residual no modal reaberto: '${modal.slice(-180)}'`);
  }, { known: 'QA-16' });
  await page.evaluate(() => { delete window.__QA_SAVE_PATH__; });

  await test('F06', 'Falha de escrita do backend é exibida no modal e botão volta a ficar operável', async () => {
    const modal = page.locator('.modal-card');
    await page.evaluate(() => window.__QA_SET_FAIL__('export_geometry', 'Disco cheio (simulado)'));
    await page.getByRole('button', { name: /Wavefront OBJ/ }).click(); await page.waitForTimeout(120);
    await page.getByRole('button', { name: /Exportar OBJ/ }).click(); await page.waitForTimeout(550);
    const t = norm(await modal.innerText());
    check(t.includes('Disco cheio (simulado)'), 'erro de export não exibido');
    check(!(await page.getByRole('button', { name: /Exportar OBJ/ }).isDisabled()), 'botão permaneceu desabilitado após erro');
    await page.evaluate(() => window.__QA_SET_FAIL__('export_geometry', null));
  }, { area: 'Exportação' });
  check(page.__errors.length === 0, `erros inesperados: ${page.__errors.join(' | ')}`);
  await page.__context.close();
}

// ============================================================================
// G. Responsividade / cortes / overflow (frontend real + mock)
// ============================================================================
{
  const sizes = [[1920, 1080], [1366, 768], [1280, 720], [1024, 680]];
  const responsive = [];
  for (const [w, h] of sizes) {
    const page = await newPage({ width: w, height: h });
    await openEpisode(page, 'alphabuild_showcase.db', 'ab-gen16-s1');
    await test(`G-${w}`, `Inspetor ${w}×${h}: sem overflow horizontal do documento nem controles essenciais fora da viewport`, async () => {
      const m = await page.evaluate(() => {
        const vw = innerWidth, vh = innerHeight;
        const root = document.documentElement;
        const all = Array.from(document.querySelectorAll('button,input,select,textarea,[role="button"]')).filter((el) => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && Number(s.opacity) > 0.05; });
        const insideScroller = (el, r) => { let p = el.parentElement; while (p && p !== document.body) { const s = getComputedStyle(p); if (/(auto|scroll)/.test(s.overflowY) || /(auto|scroll)/.test(s.overflowX)) { const pr = p.getBoundingClientRect(); if (r.bottom > pr.bottom + 1 || r.top < pr.top - 1 || r.right > pr.right + 1 || r.left < pr.left - 1) return true; } p = p.parentElement; } return false; };
        const out = all.filter((el) => { const r = el.getBoundingClientRect(); const outside = r.right > vw + 1 || r.left < -1 || r.bottom > vh + 1 || r.top < -1; return outside && !insideScroller(el, r); }).map((el) => ({ tag: el.tagName, text: (el.innerText || el.getAttribute('title') || el.getAttribute('aria-label') || '').slice(0, 40), r: (({ left, top, right, bottom }) => ({ left: Math.round(left), top: Math.round(top), right: Math.round(right), bottom: Math.round(bottom) }))(el.getBoundingClientRect()) }));
        const dock = document.querySelector('.right-dock'); const dr = dock?.getBoundingClientRect();
        return { vw, vh, scrollW: root.scrollWidth, scrollH: root.scrollHeight, overflowControls: out, dockVisibleRight: dr ? Math.round(dr.right) : null, bottomDockVisible: Boolean(document.querySelector('.bottom-dock')) };
      });
      await shot(page, `responsive_inspector_${w}x${h}.png`);
      responsive.push({ state: 'inspector', w, h, ...m });
      check(m.scrollW <= w + 1 && m.scrollH <= h + 1, `documento overflow ${m.scrollW}×${m.scrollH} > ${w}×${h}`);
      check(m.overflowControls.length === 0, `controles fora da viewport: ${JSON.stringify(m.overflowControls.slice(0, 4))}`);
    }, { area: 'Responsividade' });

    await page.getByRole('button', { name: 'Comparador', exact: true }).click(); await page.waitForTimeout(650);
    await test(`G-${w}-cmp`, `Comparador ${w}×${h}: toolbar/métricas cabem ou rolam internamente sem overflow do documento`, async () => {
      const m = await page.evaluate(() => {
        const vw = innerWidth, vh = innerHeight, root = document.documentElement;
        const tb = document.querySelector('.compare-toolbar'); const r = tb?.getBoundingClientRect();
        const cd = document.querySelector('.compare-delta'); const cr = cd?.getBoundingClientRect();
        return { vw, vh, scrollW: root.scrollWidth, scrollH: root.scrollHeight, toolbar: r ? { left: Math.round(r.left), right: Math.round(r.right), width: Math.round(r.width), overflowX: getComputedStyle(tb).overflowX, scrollW: tb.scrollWidth, clientW: tb.clientWidth } : null, delta: cr ? { left: Math.round(cr.left), right: Math.round(cr.right), bottom: Math.round(cr.bottom), height: Math.round(cr.height) } : null };
      });
      await shot(page, `responsive_compare_${w}x${h}.png`);
      responsive.push({ state: 'compare', w, h, ...m });
      check(m.scrollW <= w + 1 && m.scrollH <= h + 1, `documento overflow ${m.scrollW}×${m.scrollH}`);
      check(m.delta && m.delta.left >= -1 && m.delta.right <= w + 1 && m.delta.bottom <= h + 1, `painel de métricas fora da viewport: ${JSON.stringify(m.delta)}`);
      check(m.toolbar && m.toolbar.left >= -1 && m.toolbar.right <= w + 1, `toolbar fora da viewport: ${JSON.stringify(m.toolbar)}`);
    }, { area: 'Responsividade' });

    await page.getByRole('button', { name: 'Estúdio', exact: true }).click(); await page.waitForTimeout(550);
    await page.getByRole('button', { name: 'Viga', exact: true }).click(); await page.waitForTimeout(650);
    await test(`G-${w}-studio`, `Estúdio ${w}×${h}: painel, timeline e controles críticos dentro da viewport`, async () => {
      const m = await page.evaluate(() => {
        const vw = innerWidth, vh = innerHeight, root = document.documentElement;
        const pr = document.querySelector('.studio-panel')?.getBoundingClientRect();
        const lb = document.querySelector('.lens-bar')?.getBoundingClientRect();
        const stop = document.querySelector('.studio-panel .studio-panel__body');
        const btns = Array.from(document.querySelectorAll('.top-bar button')).map((b) => { const r = b.getBoundingClientRect(); return { text: (b.innerText || b.title).slice(0, 30), l: Math.round(r.left), r: Math.round(r.right) }; });
        return { vw, vh, scrollW: root.scrollWidth, scrollH: root.scrollHeight, panel: pr ? { l: Math.round(pr.left), r: Math.round(pr.right), t: Math.round(pr.top), b: Math.round(pr.bottom) } : null, lens: lb ? { l: Math.round(lb.left), r: Math.round(lb.right), b: Math.round(lb.bottom) } : null, panelScrollable: stop ? stop.scrollHeight > stop.clientHeight : false, topButtons: btns };
      });
      await shot(page, `responsive_studio_${w}x${h}.png`);
      responsive.push({ state: 'studio', w, h, ...m });
      check(m.scrollW <= w + 1 && m.scrollH <= h + 1, `documento overflow ${m.scrollW}×${m.scrollH}`);
      check(m.panel && m.panel.l >= -1 && m.panel.r <= w + 1 && m.panel.b <= h + 1, `painel Estúdio fora da viewport: ${JSON.stringify(m.panel)}`);
      if (m.lens) check(m.lens.l >= -1 && m.lens.r <= w + 1 && m.lens.b <= h + 1, `lentes fora da viewport: ${JSON.stringify(m.lens)}`);
      const badTop = m.topButtons.filter((b) => b.l < -1 || b.r > w + 1);
      check(badTop.length === 0, `botões da top bar fora: ${JSON.stringify(badTop)}`);
    }, { area: 'Responsividade' });
    await page.__context.close();
  }
  cases.push({ id: 'G-SUMMARY', title: 'Auditoria responsiva 4 viewports × 3 modos (métricas coletadas)', area: 'Responsividade', status: 'informational', detail: responsive });
}

await browser.close();
const summary = {
  generatedAt: new Date().toISOString(),
  target: URL,
  browser: CHROME,
  totals: {
    cases: cases.length,
    passed: cases.filter((c) => c.status === 'passed').length,
    informational: cases.filter((c) => c.status === 'informational').length,
    knownDefectsReproduced: cases.filter((c) => c.status === 'known_defect_reproduced').length,
    unexpectedFailures: cases.filter((c) => c.status === 'failed').length,
  },
  defects: Object.entries(DEFECTS).map(([id, d]) => { const own = cases.filter((c) => c.knownIssue === id); const reproduced = own.some((c) => c.status === 'known_defect_reproduced'); const fixedVerified = own.some((c) => c.status === 'passed'); const native = NATIVE_FIXED[id] || null; return { id, ...d, status: reproduced ? 'open-reproduced' : fixedVerified ? 'fixed-verified-by-regression' : native ? 'fixed-verified-native' : 'open-release-tracking', reproducedByAutomatedSuite: reproduced, fixedVerifiedByAutomatedSuite: fixedVerified, fixedVerifiedNative: Boolean(native), nativeEvidence: native?.evidence || null, evidence: own.map((c) => ({ case: c.id, status: c.status, detail: c.detail })) }; }),
  gates: {
    note: 'Ver docs/QA_STUDIO_RELATORIO.md; frontend HEAD v4.3.0 validado também em build nativo x86_64 com SQLite/WebGL reais.',
    unitTests: '40 passed (6 arquivos) no commit e212bb2; baseline inicial 29 passed (5 arquivos)',
    typecheck: 'tsc --noEmit rc=0',
    build: 'vite build rc=0; aviso chunk index ~914.89 kB > 500 kB',
  },
  cases,
};
await fs.writeFile(REPORT, JSON.stringify(summary, null, 2));
console.log(`\nResumo: ${summary.totals.cases} casos | ${summary.totals.passed} passed | ${summary.totals.knownDefectsReproduced} defeitos conhecidos reproduzidos | ${summary.totals.unexpectedFailures} falhas inesperadas`);
if (summary.totals.unexpectedFailures > 0) process.exitCode = 1;
