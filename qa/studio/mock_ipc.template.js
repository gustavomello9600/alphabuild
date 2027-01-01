(() => {
  const FIXTURE_B64 = "__FIXTURE_B64__";
  const raw = atob(FIXTURE_B64);
  const fixture = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) fixture[i] = raw.charCodeAt(i);
  const callbacks = new Map();
  const eventHandlers = new Map();
  let nextCallback = 1;
  const callLog = [];
  window.__QA_CALLS__ = callLog;
  window.__QA_EVENTS__ = eventHandlers;
  const emit = (name, payload) => {
    for (const [id, meta] of eventHandlers) if (meta.event === name) {
      const cb = callbacks.get(meta.handler);
      if (cb) cb({ event: name, id: meta.id, payload });
    }
  };
  window.__QA_EMIT__ = emit;

  const dbs = {
    'mock_ab_showcase.db': { db_id: 'mock_ab_showcase.db', name: 'alphabuild_showcase.db', path_display: '/mock/alphabuild_showcase.db', kind: 'selfplay', item_count: 3, total_steps: 84, size_mb: 3.8, has_legacy_pickle: false },
    'mock_beso_showcase.db': { db_id: 'mock_beso_showcase.db', name: 'beso3d_pareto_showcase.db', path_display: '/mock/beso3d_pareto_showcase.db', kind: 'selfplay', item_count: 2, total_steps: 40, size_mb: 2.1, has_legacy_pickle: false },
    'mock_harvest.db': { db_id: 'mock_harvest.db', name: 'studio_fixture_v33.db', path_display: '/mock/studio_fixture_v33.db', kind: 'harvest_v33', item_count: 5, total_steps: 600, size_mb: 0.2, has_legacy_pickle: false },
    'mock_many.db': { db_id: 'mock_many.db', name: 'qa_archive_137_episodes.db', path_display: '/mock/qa_archive_137_episodes.db', kind: 'selfplay', item_count: 137, total_steps: 5206, size_mb: 12.4, has_legacy_pickle: false },
  };
  const entriesByDb = {
    'mock_ab_showcase.db': [
      { entry_id: 'ab-gen16-s1', kind: 'selfplay', total_steps: 28, steps_phase1: 8, steps_phase2: 20, final_reward: 0.6157, final_compliance: 387.9, final_volume: 0.0913, bc_type: 'FULL_CLAMP', strategy: null, neural_engine: 'v4.5', checkpoint_version: 'v57_gen16_best', seed: 2026, is_connected: true, created_at: '2027-01-01T14:20:00Z' },
      { entry_id: 'ab-gen16-g2', kind: 'selfplay', total_steps: 30, steps_phase1: 9, steps_phase2: 21, final_reward: 0.78, final_compliance: 55.2, final_volume: 0.086, bc_type: 'BRIDGE_MBB', strategy: null, neural_engine: 'v4.5', checkpoint_version: 'v57_gen16_best', seed: 2026, is_connected: true, created_at: '2027-01-01T14:22:00Z' },
      { entry_id: 'ab-gen16-g3', kind: 'selfplay', total_steps: 26, steps_phase1: 7, steps_phase2: 19, final_reward: 0.5422, final_compliance: 768.2, final_volume: 0.0811, bc_type: 'KEEPOUT_WINDOW', strategy: null, neural_engine: 'v4.5', checkpoint_version: 'v57_gen16_best', seed: 2026, is_connected: true, created_at: '2027-01-01T14:24:00Z' },
    ],
    'mock_beso_showcase.db': [
      { entry_id: 'beso-pareto-s1', kind: 'selfplay', total_steps: 20, steps_phase1: 6, steps_phase2: 14, final_reward: 0.5676, final_compliance: 612.3, final_volume: 0.1283, bc_type: 'FULL_CLAMP', strategy: 'BESO3D-Pareto', neural_engine: null, checkpoint_version: null, seed: null, is_connected: true, created_at: '2026-12-01T00:00:00Z' },
      { entry_id: 'beso-pareto-g2', kind: 'selfplay', total_steps: 20, steps_phase1: 6, steps_phase2: 14, final_reward: 0.8192, final_compliance: 50.2, final_volume: 0.1323, bc_type: 'BRIDGE_MBB', strategy: 'BESO3D-Pareto', neural_engine: null, checkpoint_version: null, seed: null, is_connected: true, created_at: '2026-12-01T00:00:00Z' },
    ],
    'mock_harvest.db': [
      { entry_id: 'fixture-episode', kind: 'harvest_v33', total_steps: 120, steps_phase1: 60, steps_phase2: 60, final_reward: 0.4, final_compliance: 280, final_volume: 0.12, bc_type: 'FULL_CLAMP', strategy: 'MCTS', neural_engine: 'v3.3', checkpoint_version: 'v33', seed: 7, is_connected: true, created_at: null },
      { entry_id: 'harvest-bridge-01', kind: 'harvest_v33', total_steps: 88, steps_phase1: 40, steps_phase2: 48, final_reward: 0.31, final_compliance: 120.5, final_volume: 0.105, bc_type: 'BRIDGE_MBB', strategy: 'MCTS', neural_engine: 'v3.3', checkpoint_version: 'v33', seed: 12, is_connected: true, created_at: null },
      { entry_id: 'harvest-keepout-02', kind: 'harvest_v33', total_steps: 64, steps_phase1: 22, steps_phase2: 42, final_reward: -0.1, final_compliance: 500.2, final_volume: 0.14, bc_type: 'KEEPOUT_WINDOW', strategy: 'MCTS', neural_engine: 'v3.3', checkpoint_version: 'v33', seed: 31, is_connected: false, created_at: null },
      { entry_id: 'harvest-rail-03', kind: 'harvest_v33', total_steps: 90, steps_phase1: 30, steps_phase2: 60, final_reward: 0.22, final_compliance: 310, final_volume: 0.09, bc_type: 'RAIL_XY', strategy: 'MCTS', neural_engine: 'v3.3', checkpoint_version: 'v33', seed: 4, is_connected: true, created_at: null },
      { entry_id: 'harvest-corner-04', kind: 'harvest_v33', total_steps: 72, steps_phase1: 20, steps_phase2: 52, final_reward: 0.05, final_compliance: 520, final_volume: 0.12, bc_type: 'CORNER_L', strategy: 'MCTS', neural_engine: 'v3.3', checkpoint_version: 'v33', seed: 91, is_connected: true, created_at: null },
    ],
  };
  entriesByDb['mock_many.db'] = Array.from({ length: 137 }, (_, i) => ({ entry_id: `archive-episode-${String(i + 1).padStart(3, '0')}`, kind: 'selfplay', total_steps: 38, steps_phase1: 12, steps_phase2: 26, final_reward: Number((0.1 + ((i * 37) % 70) / 100).toFixed(2)), final_compliance: 80 + ((i * 53) % 800), final_volume: 0.07 + (i % 8) / 100, bc_type: i % 2 ? 'FULL_CLAMP' : 'BRIDGE_MBB', strategy: null, neural_engine: 'v4.5', checkpoint_version: 'qa_mock', seed: 1000 + i, is_connected: true, created_at: '2027-01-01T00:00:00Z' }));
  const bcFor = (bc) => bc;
  function metaFor(source, entryId) {
    const e = entriesByDb[source.db_id].find(x => x.entry_id === entryId);
    const n = e.total_steps;
    const isFem = e.kind === 'selfplay';
    const phase = Array.from({ length: n }, (_, i) => i < e.steps_phase1 ? 'GROWTH' : 'REFINEMENT');
    const value_history = Array.from({ length: n }, (_, i) => Number((0.15 + 0.5 * Math.min(1, i / Math.max(1, e.steps_phase1)) + 0.02 * Math.sin(i / 4)).toFixed(4)));
    const volume_history = Array.from({ length: n }, (_, i) => Number((0.03 + 0.09 * Math.min(1, i / Math.max(1, n - 1))).toFixed(4)));
    const compliance_history = Array.from({ length: n }, (_, i) => isFem ? Number((900 - 550 * Math.min(1, i / Math.max(1, n - 1))).toFixed(1)) : null);
    const supports = [{ x: 0, y: 0, z: 0, mask_x: true, mask_y: true, mask_z: true }];
    const forces = [{ x: Math.floor((e.bc_type === 'BRIDGE_MBB' ? 64 : 16) / 2), y: 4, z: 2, fx: 0, fy: -1, fz: 0 }];
    const load_config = { x: forces[0].x, y: 4, z_start: 1, z_end: 3, bc_type: e.bc_type };
    return {
      entry_id: e.entry_id, kind: e.kind, resolution: [64, 32, 8], bc_type: e.bc_type,
      strategy: e.strategy, neural_engine: e.neural_engine, checkpoint_version: e.checkpoint_version, seed: e.seed,
      total_steps: n, steps_phase1: e.steps_phase1, steps_phase2: e.steps_phase2,
      final_score: e.final_reward, final_compliance: e.final_compliance, final_volume: e.final_volume,
      final_max_displacement: isFem ? 0.006 : 0.012,
      real_scale_factor: 500000, stiffness_e: 200000000000,
      load_config, has_blueprint: true, has_rho_cont: false, has_displacement: isFem,
      supports, forces,
      load_patches: [{ x: load_config.x, y: load_config.y, z_start: 1, z_end: 3, fx: 0, fy: -1, fz: 0 }],
      keepout_boxes: e.bc_type === 'KEEPOUT_WINDOW' ? [{ x0: 24, x1: 40, y0: 10, y1: 20, z0: 0, z1: 8 }] : [],
      phase_history: phase, value_history, volume_history, compliance_history,
      refutation_steps: isFem ? [Math.max(1, Math.floor(n * 0.35)), Math.max(2, Math.floor(n * 0.7))] : [],
    };
  }
  function frameFor(source, entryId, step) {
    const m = metaFor(source, entryId);
    const s = Math.max(0, Math.min(m.total_steps - 1, Number(step) || 0));
    const phase = m.phase_history[s];
    const vol = m.volume_history[s] ?? 0.1;
    return {
      step: s, phase, value: m.value_history[s], value_target: m.final_score, fem_reward: m.final_score,
      compliance_fem: m.compliance_history ? m.compliance_history[s] : null,
      max_displacement: m.has_displacement ? 0.006 : null,
      volume_fraction: vol, is_connected: m.has_displacement ? s >= Math.max(1, Math.floor(m.steps_phase1 * 0.35)) : true,
      n_islands: 1, loose_voxels: 0, connected_load_fraction: 1, island_penalty: 0,
      reward_v33: { compliance_score: 0.61, volume_bonus: 0.22, fem_score: m.has_displacement ? 0.58 : null, displacement_penalty: 0, island_penalty: 0, connectivity_bonus: 0, total_reward: m.final_score ?? 0.3, is_collapsed: false },
      mcts_stats: { num_simulations: 160, nodes_expanded: 1200, max_depth: 12, cache_hits: 50, top8_concentration: 0.67, refutation: m.refutation_steps.includes(s) },
      selected_actions: [{ channel: 0, x: 18 + (s % 5), y: 12 + (s % 3), z: 1, visits: 42, q_value: 0.71 }],
      inference_ms: 12.5, step_elapsed_ms: 420.2, legal_add_count: 1800, legal_remove_count: 920,
      reward_components: { compliance: 0.6, volume: 0.2, displacement: 0.1 }, fem_enabled: m.has_displacement,
      load_patches: m.load_patches, keepout_boxes: m.keepout_boxes,
    };
  }
  const profiles = window.__QA_PROFILES__ ?? [
    { id: 'profile-local', name: 'Sidecar local (QA)', mode: 'local_sidecar', base_url: 'http://127.0.0.1:8765', api_token: '', python_bin: 'python3' },
    { id: 'profile-offline', name: 'Servidor offline (QA)', mode: 'remote', base_url: 'http://127.0.0.1:9', api_token: '' },
  ];
  const failures = new Map();
  window.__QA_SET_FAIL__ = (cmd, message) => { if (message == null) failures.delete(cmd); else failures.set(cmd, String(message)); };
  window.__QA_INSPECT__ = () => ({ profiles: JSON.parse(JSON.stringify(profiles)), connection: JSON.parse(JSON.stringify(connection)), activeSession: JSON.parse(JSON.stringify(activeSession)) });
  let connection = { profile_id: '', connected: false, rtt_ms: 0, capabilities: null, active_model: null, error: null };
  let activeSession = null;
  const invokeMock = async (cmd, args = {}) => {
    callLog.push({ cmd, args });
    if (failures.has(cmd)) throw new Error(failures.get(cmd));
    switch (cmd) {
      case 'plugin:event|listen': {
        const id = nextCallback++;
        eventHandlers.set(id, args);
        return id;
      }
      case 'plugin:event|unlisten': { eventHandlers.delete(args.eventId ?? args.event_id); return null; }
      case 'plugin:window|is_fullscreen': return false;
      case 'plugin:window|set_fullscreen': return null;
      case 'plugin:window|start_dragging': return null;
      case 'plugin:window|minimize': return null;
      case 'plugin:window|toggle_maximize': return null;
      case 'plugin:window|close': return null;
      case 'plugin:window|set_title': return null;
      case 'plugin:window|set_size': return null;
      case 'plugin:window|set_position': return null;
      case 'plugin:opener|open_url': return null;
      case 'plugin:dialog|open': return window.__QA_OPEN_PATH__ ?? '/mock/studio_fixture_v33.db';
      case 'plugin:dialog|save': {
        if (Object.prototype.hasOwnProperty.call(window, '__QA_SAVE_PATH__')) return window.__QA_SAVE_PATH__;
        const options = args.options || args || {};
        const ext = options.filters?.[0]?.extensions?.[0] || 'bin';
        const fallback = (options.defaultPath || 'export') + '.' + ext;
        return '/tmp/qa_exports/' + fallback;
      }
      case 'list_local_databases': return Object.values(dbs);
      case 'open_database_file': {
        const path = String(args.path || '/mock/studio_fixture_v33.db');
        const name = path.split('/').pop();
        const d = Object.values(dbs).find(x => x.name === name) || { ...dbs['mock_harvest.db'], db_id: 'mock_' + name, name, path_display: path };
        dbs[d.db_id] = d;
        return d;
      }
      case 'list_entries': {
        const q = args.query || {};
        let arr = [...(entriesByDb[args.source?.db_id] || [])];
        if (q.search) arr = arr.filter(e => e.entry_id.toLowerCase().includes(String(q.search).toLowerCase()));
        if (q.bc_type) arr = arr.filter(e => e.bc_type === q.bc_type);
        if (q.connected_only) arr = arr.filter(e => e.is_connected);
        const sort = q.sort || 'recent';
        const val = (e, k) => { const v = e[k]; return v === null || v === undefined ? Number.POSITIVE_INFINITY : v; };
        if (sort === 'reward_desc') arr.sort((a, b) => (b.final_reward ?? -Infinity) - (a.final_reward ?? -Infinity));
        if (sort === 'compliance_asc') arr.sort((a, b) => val(a, 'final_compliance') - val(b, 'final_compliance'));
        if (sort === 'seed_asc') arr.sort((a, b) => val(a, 'seed') - val(b, 'seed'));
        const total_count = arr.length;
        const offset = q.offset || 0, limit = q.limit || 50;
        return { total_count, items: arr.slice(offset, offset + limit) };
      }
      case 'get_entry_metadata': return metaFor(args.source, args.entry_id);
      case 'get_frame_mesh': return fixture.buffer.slice(fixture.byteOffset, fixture.byteOffset + fixture.byteLength);
      case 'prefetch_frames': return null;
      case 'compute_ab_comparison': {
        const a = metaFor(args.a.source, args.a.entry_id), b = metaFor(args.b.source, args.b.entry_id);
        return { iou_3d: 0.613, delta_compliance: (a.final_compliance ?? 0) - (b.final_compliance ?? 0), delta_compliance_pct: b.final_compliance ? ((a.final_compliance ?? 0) - (b.final_compliance ?? 0)) / b.final_compliance * 100 : null, delta_volume: (a.final_volume ?? 0) - (b.final_volume ?? 0), delta_reward: (a.final_score ?? 0) - (b.final_score ?? 0), delta_max_displacement: (a.final_max_displacement ?? 0) - (b.final_max_displacement ?? 0), delta_max_displacement_m: ((a.final_max_displacement ?? 0) - (b.final_max_displacement ?? 0)) / 500000, delta_steps: a.total_steps - b.total_steps };
      }
      case 'studio_analyze_local': {
        const st = args.state; const n = st?.solid_voxels?.length || 0;
        return { is_connected: n > 20, n_islands: n > 0 ? 1 : 0, loose_voxels: n > 20 ? 2 : 0, volume_fraction: n / (st?.resolution?.reduce((a, b) => a * b, 1) || 1), connected_load_fraction: n > 20 ? 1 : 0, island_penalty: 0, legal_add_count: 2048 - n, legal_remove_count: n };
      }
      case 'studio_build_mesh': return fixture.buffer.slice(fixture.byteOffset, fixture.byteOffset + fixture.byteLength);
      case 'compute_list_profiles': return profiles;
      case 'compute_save_profile': { const p = args.profile; const i = profiles.findIndex(x => x.id === p.id); if (i >= 0) profiles[i] = p; else profiles.push(p); return p; }
      case 'compute_delete_profile': { const i = profiles.findIndex(x => x.id === args.profile_id); if (i >= 0) profiles.splice(i, 1); return null; }
      case 'compute_activate_profile': { const p = profiles.find(x => x.id === args.profile_id); const offline = !p || p.id === 'profile-offline'; connection = { profile_id: args.profile_id, connected: !offline, rtt_ms: offline ? 0 : 8, capabilities: offline ? null : { hostname: 'mock-host', os: 'linux', arch: 'x86_64', devices: [{ id: 'cpu', available: true, name: 'CPU QA' }, { id: 'cuda:0', available: true, name: 'Mock GPU' }], features: { has_torch: true, has_monai: false, has_openvino: false, has_fenics: true, has_fenitop_simp: true, has_harvest_supervisor: false }, limits: { max_voxels: 200000, max_concurrent_sessions: 1 }, reward_spec: { v33: 'mock' }, active_model: null }, active_model: null, error: offline ? (p ? 'Falha de conexão simulada (offline)' : 'Perfil não encontrado') : null }; emit('ab://compute-status', connection); return connection; }
      case 'compute_sidecar_control': return { running: args.action !== 'stop', pid: args.action === 'stop' ? null : 4242, port: args.port || 8765, message: 'sidecar mock ' + args.action };
      case 'compute_list_models': return [{ model_id: 'v57_gen16_best.pt', name: 'v57_gen16_best.pt', size_mb: 18.8, modified_at: '2027-01-01T12:00:00Z', config_preview: { epochs: 5 } }, { model_id: 'v56_gen14_last.pt', name: 'v56_gen14_last.pt', size_mb: 18.8, modified_at: '2026-12-30T03:00:00Z', config_preview: { epochs: 5 } }];
      case 'compute_load_model': { if (!connection.connected) throw new Error('Compute offline'); const info = { loaded: true, model_id: args.req.model_id, architecture: 'AlphaBuilderUNet', feature_size: 48, in_channels: 5, has_blueprint_head: true, device_resolved: 'cuda:0', epoch: 5, val_loss: 0.75, load_time_ms: 35 }; connection = { ...connection, active_model: info }; emit('ab://compute-status', connection); return info; }
      case 'compute_unload_model': connection = { ...connection, active_model: null }; emit('ab://compute-status', connection); return null;
      case 'compute_harvest_status': return { configured: !!args.supervisor_url, reachable: !!args.supervisor_url, supervisor_url: args.supervisor_url ?? null, payload: args.supervisor_url ? { nodes: 2, active: 1 } : null, error: null };
      case 'compute_infer_xray': case 'compute_evaluate_fem': return fixture.buffer.slice(fixture.byteOffset, fixture.byteOffset + fixture.byteLength);
      case 'session_start': {
        activeSession = { session_id: 'qa-session-1', game_id: 'qa-game-1', status: 'RUNNING', fem_enabled: true, ws_url: 'ws://127.0.0.1:8765/ws/mock' };
        setTimeout(() => emit('ab://session-state', { session_id: activeSession.session_id, game_id: activeSession.game_id, status: 'RUNNING', step: 0, phase: 'GROWTH', reason: null }), 100);
        return activeSession;
      }
      case 'session_get_step_mesh': return fixture.buffer.slice(fixture.byteOffset, fixture.byteOffset + fixture.byteLength);
      case 'session_send_command': {
        if (!activeSession) throw new Error('Nenhuma sessão ativa');
        const op = args.cmd?.op;
        const status = op === 'resume' || op === 'step_once' ? 'RUNNING' : op === 'pause' ? 'PAUSED' : op === 'edit_state' ? 'PAUSED' : op === 'cancel' ? 'CANCELLED' : 'PAUSED';
        activeSession = { ...activeSession, status };
        if (op !== 'edit_state') setTimeout(() => emit('ab://session-state', { session_id: activeSession.session_id, game_id: activeSession.game_id, status, step: 1, phase: 'GROWTH', reason: null }), 100);
        return null;
      }
      case 'export_geometry': return { ok: true, bytes_written: 123456, output_path: args.output_path };
      case 'export_png_bytes': return { ok: true, bytes_written: 54321, output_path: args.output_path };
      default: throw new Error(`QA mock: unhandled Tauri command ${cmd}`);
    }
  };
  window.__TAURI_EVENT_PLUGIN_INTERNALS__ = { unregisterListener() {} };
  window.__TAURI_INTERNALS__ = {
    invoke: invokeMock,
    transformCallback(callback, once) { const id = nextCallback++; callbacks.set(id, once ? (arg) => { callbacks.delete(id); return callback(arg); } : callback); return id; },
    unregisterCallback(id) { callbacks.delete(id); },
    convertFileSrc(filePath) { return filePath; },
    metadata: { currentWindow: { label: 'main' }, currentWebview: { label: 'main' } },
    plugins: {},
  };
})();
