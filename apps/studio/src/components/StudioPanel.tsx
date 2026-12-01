import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Box,
  Copy,
  FlaskConical,
  Grid3X3,
  Pause,
  Play,
  RefreshCw,
  ScanLine,
  StepForward,
  Square,
  Trash2,
  Wand2,
} from "lucide-react";
import { useComputeStore } from "../store/useComputeStore";
import { useInspectorStore } from "../store/useInspectorStore";
import { resolveStudioTopology, useStudioStore } from "../store/useStudioStore";
import type { BcType, LoadConfig, LoadPatch } from "../types/contracts";
import { parseAbMesh01 } from "../lib/abmesh";
import { BC_PRESET_LABELS, BC_PRESETS, buildBoundaryPreview, buildForces } from "../lib/boundaryPresets";
import { getActiveEngine } from "../lib/engineBus";
import {
  computeEvaluateFem,
  computeInferXray,
  sessionSendCommand,
  sessionStart,
} from "../lib/ipc";
import { formatMilliseconds, formatPercent, formatReward, formatSigned } from "../lib/formatters";
import { BrandMark } from "./BrandMark";

const RESOLUTIONS: Record<string, [number, number, number]> = {
  cantilever: [64, 32, 8],
  bridge: [64, 32, 8],
  empty: [64, 32, 8],
};

function cantileverSolid(dims: [number, number, number]): Set<number> {
  const [d, h, w] = dims;
  const solid = new Set<number>();
  const y0 = Math.floor(h / 2) - 1;
  const y1 = Math.floor(h / 2) + 2;
  const z0 = Math.floor(w / 2) - 1;
  const z1 = Math.floor(w / 2) + 2;
  for (let x = 0; x < d; x += 1) {
    for (let y = y0; y < y1; y += 1) {
      for (let z = z0; z < z1; z += 1) {
        solid.add(x * h * w + y * w + z);
      }
    }
  }
  return solid;
}

function bridgeSolid(dims: [number, number, number]): Set<number> {
  const [d, h, w] = dims;
  const solid = new Set<number>();
  const y0 = Math.max(1, Math.floor(h / 4));
  const y1 = y0 + 3;
  const z0 = Math.floor(w / 2) - 1;
  const z1 = Math.floor(w / 2) + 2;
  for (let x = 0; x < d; x += 1) {
    for (let y = y0; y < y1; y += 1) {
      for (let z = z0; z < z1; z += 1) {
        solid.add(x * h * w + y * w + z);
      }
    }
  }
  return solid;
}

function setsEqual(a: Set<number>, b: Set<number>): boolean {
  if (a.size !== b.size) return false;
  for (const item of a) {
    if (!b.has(item)) return false;
  }
  return true;
}

export function StudioPanel() {
  const store = useStudioStore();
  const compute = useComputeStore();
  const metadata = useInspectorStore((state) => state.metadata);
  const inspectorFrame = useInspectorStore((state) => state.frame);
  const blueprint = useInspectorStore((state) => state.blueprintEnabled);
  const toggleBlueprint = useInspectorStore((state) => state.toggleBlueprint);
  const lastSent = useRef<Set<number>>(new Set());
  const [busy, setBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    if (
      store.sessionStatus !== "PAUSED" ||
      !store.sessionFrame ||
      !store.sessionFollowLive
    ) {
      return;
    }
    const next = new Set(store.sessionFrame.voxelIds);
    if (next.size > 0) {
      store.setSolidVoxels(next);
      lastSent.current = new Set(next);
    }
  }, [store.sessionStatus, store.sessionFrame, store.sessionFollowLive]);

  function applyTemplate(kind: "cantilever" | "bridge" | "empty") {
    const dims = RESOLUTIONS[kind] ?? [64, 32, 8];
    const solid =
      kind === "cantilever"
        ? cantileverSolid(dims)
        : kind === "bridge"
          ? bridgeSolid(dims)
          : new Set<number>();
    const bcType: BcType = kind === "bridge" ? "BRIDGE_MBB" : "FULL_CLAMP";
    const loadConfig: LoadConfig = {
      x: kind === "bridge" ? Math.floor(dims[0] / 2) : dims[0] - 1,
      y: kind === "bridge" ? Math.max(2, Math.floor(dims[1] / 3)) : dims[1] / 2,
      z_start: Math.floor(dims[2] / 2) - 1,
      z_end: Math.floor(dims[2] / 2) + 1,
      bc_type: bcType,
    };
    const loadPatches: LoadPatch[] = [
      {
        x: loadConfig.x,
        y: loadConfig.y,
        z_start: loadConfig.z_start,
        z_end: loadConfig.z_end,
        fx: 0,
        fy: -1,
        fz: 0,
      },
    ];
    const preview = buildBoundaryPreview(bcType, dims, loadPatches);
    useStudioStore.setState({
      resolution: dims,
      bcType,
      loadConfig,
      loadPatches,
      keepoutBoxes: preview.keepout_boxes,
      solidVoxels: solid,
      customSupports: preview.supports,
      customForces: preview.forces,
      overlay: null,
      session: null,
      sessionFrame: null,
      sessionHistory: [],
      sessionViewFrame: null,
      sessionViewStep: null,
      sessionFollowLive: true,
      sessionStatus: "IDLE",
      inferenceValue: null,
      inferenceError: null,
      report: null,
    });
    lastSent.current = new Set(solid);
  }

  function cloneInspector() {
    if (!metadata || !inspectorFrame) {
      setLocalError("Abra um episódio no Inspetor antes de clonar o estado.");
      return;
    }
    const solid = new Set<number>(inspectorFrame.voxelIds);
    const loadPatches: LoadPatch[] = metadata.load_patches?.length
      ? metadata.load_patches
      : [
          {
            x: metadata.load_config.x,
            y: metadata.load_config.y,
            z_start: metadata.load_config.z_start,
            z_end: metadata.load_config.z_end,
            fx: 0,
            fy: -1,
            fz: 0,
          },
        ];
    useStudioStore.setState({
      resolution: metadata.resolution,
      bcType: metadata.bc_type,
      loadConfig: metadata.load_config,
      loadPatches,
      keepoutBoxes: metadata.keepout_boxes ?? [],
      solidVoxels: solid,
      customSupports: metadata.supports,
      customForces: buildForces(metadata.resolution, loadPatches),
      overlay: null,
      inferenceValue: null,
      inferenceError: null,
      report: null,
    });
    lastSent.current = new Set(solid);
  }

  async function inferNow() {
    if (!compute.connection?.connected || !compute.activeModel) {
      setLocalError("Conecte um Compute Engine e carregue um checkpoint para o Raio-X Neural.");
      return;
    }
    const state = store.voxelState();
    setBusy(true);
    setLocalError(null);
    try {
      const buffer = await computeInferXray({
        resolution: state.resolution,
        bc_type: state.bc_type,
        load_config: state.load_config,
        custom_supports: state.custom_supports,
        custom_forces: state.custom_forces,
        solid_voxels: state.solid_voxels,
        include_blueprint: true,
        policy_mode: "masked_probs",
        policy_temperature: 1.0,
        policy_top_k: 512,
      });
      const parsed = parseAbMesh01(buffer);
      getActiveEngine()?.applyFrame(parsed);
      store.setInference(
        parsed.metadata.value,
        parsed.metadata.inference_ms ?? null,
        (parsed.metadata as { device?: string }).device ?? null,
      );
    } catch (error) {
      setLocalError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }

  async function evaluateFem() {
    const features = compute.capabilities?.features;
    if (!features?.has_fenics) {
      setLocalError("FEniCSx não está disponível neste servidor (capability has_fenics=false).");
      return;
    }
    const state = store.voxelState();
    setBusy(true);
    setLocalError(null);
    try {
      const buffer = await computeEvaluateFem({
        resolution: state.resolution,
        bc_type: state.bc_type,
        load_config: state.load_config,
        custom_supports: state.custom_supports,
        custom_forces: state.custom_forces,
        solid_voxels: state.solid_voxels,
        E: 100,
        nu: 0.25,
        force_magnitude: -1.125,
        include_displacement_map: true,
        include_displacement_vector: false,
      });
      const parsed = parseAbMesh01(buffer);
      getActiveEngine()?.applyFrame(parsed);
      store.setInference(
        parsed.metadata.reward_v33?.total_reward ?? null,
        null,
        "FEM",
      );
    } catch (error) {
      setLocalError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }

  async function startLiveMcts() {
    if (!compute.connection?.connected || !compute.activeModel) {
      setLocalError("Conecte um Compute Engine e carregue um checkpoint para o MCTS ao vivo.");
      return;
    }
    const state = store.voxelState();
    setBusy(true);
    setLocalError(null);
    try {
      const handle = await sessionStart({
        kind: "MCTS_LIVE",
        resolution: state.resolution,
        bc_type: state.bc_type,
        load_config: state.load_config,
        custom_supports: state.bc_type === "CUSTOM" ? state.custom_supports : null,
        custom_forces: null,
        load_patches: state.load_patches,
        keepout_boxes: state.keepout_boxes,
        initial_solid_voxels: state.solid_voxels,
        persist_to_db: false,
        start_paused: false,
        include_blueprint: true,
        allow_neural_only_phase2: true,
        episode_config: {
          max_steps: 600,
          max_phase1_steps: 200,
          target_volume_fraction: 0.15,
          use_guided_value: true,
          generation: 0,
          guidance_decay_generations: 5,
        },
        phase1_mcts: {
          num_simulations: 160,
          batch_size: 8,
          action_batch_size: 32,
          c_puct: 1.2,
          top_k_expansion: 64,
          mixmax_beta: 0.75,
        },
        phase2_mcts: {
          num_simulations: 160,
          batch_size: 8,
          action_batch_size: 8,
          c_puct: 0.8,
          top_k_expansion: 64,
          mixmax_beta: 1.0,
        },
      });
      lastSent.current = new Set(state.solid_voxels);
      store.clearSessionHistory();
      useInspectorStore.getState().setLens("structure");
      useInspectorStore.getState().setBlueprintEnabled(false);
      store.setSession(handle);
      store.setSessionStatus(handle.status, 0);
      store.setSessionProgress(0);
    } catch (error) {
      setLocalError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }

  async function startSimp() {
    const features = compute.capabilities?.features;
    if (!features?.has_fenitop_simp || !features.has_fenics) {
      setLocalError("FEniTop SIMP exige FEniCSx/fenitop no servidor.");
      return;
    }
    if (store.bcType !== "FULL_CLAMP" && store.bcType !== "RAIL_XY") {
      setLocalError("SIMP legado aceita apenas FULL_CLAMP ou RAIL_XY. Use MCTS para os novos presets.");
      return;
    }
    const state = store.voxelState();
    setBusy(true);
    setLocalError(null);
    try {
      const handle = await sessionStart({
        kind: "SIMP",
        resolution: state.resolution,
        bc_type: state.bc_type,
        load_config: state.load_config,
        initial_solid_voxels: state.solid_voxels,
        strategy: "FULL_DOMAIN",
        target_vol_frac: 0.15,
        max_iter: 80,
        r_min: 1.5,
        seed: 42,
      });
      lastSent.current = new Set(state.solid_voxels);
      store.clearSessionHistory();
      useInspectorStore.getState().setLens("structure");
      useInspectorStore.getState().setBlueprintEnabled(false);
      store.setSession(handle);
      store.setSessionStatus(handle.status, 0);
      store.setSessionProgress(0);
    } catch (error) {
      setLocalError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }

  async function send(op: "pause" | "resume" | "step_once" | "cancel") {
    if (!store.session) return;
    try {
      await sessionSendCommand(store.session.session_id, { op });
    } catch (error) {
      store.setSessionError(error instanceof Error ? error.message : String(error));
    }
  }

  async function applyEditAndContinue() {
    if (!store.session) return;
    const current = store.solidVoxels;
    const added = Array.from(current).filter((idx) => !lastSent.current.has(idx));
    const removed = Array.from(lastSent.current).filter((idx) => !current.has(idx));
    try {
      await sessionSendCommand(store.session.session_id, {
        op: "edit_state",
        add_voxels: added,
        remove_voxels: removed,
        load_config: store.loadConfig,
        bc_type: store.bcType,
        custom_supports: store.bcType === "CUSTOM" ? store.customSupports : null,
        custom_forces: null,
        load_patches: store.loadPatches,
        keepout_boxes: store.keepoutBoxes,
      });
      lastSent.current = new Set(current);
      await sessionSendCommand(store.session.session_id, { op: "resume" });
    } catch (error) {
      store.setSessionError(error instanceof Error ? error.message : String(error));
    }
  }

  const session = store.session;
  const sessionMeta = (store.sessionViewFrame ?? store.sessionFrame)?.metadata;
  const running = store.sessionStatus === "RUNNING";
  const paused = store.sessionStatus === "PAUSED";
  const hasLocalEdits =
    paused && store.sessionFollowLive && !setsEqual(store.solidVoxels, lastSent.current);
  const topology = resolveStudioTopology({
    session: store.session,
    sessionFrame: store.sessionFrame,
    sessionViewFrame: store.sessionViewFrame,
    sessionStatus: store.sessionStatus,
    sessionFollowLive: store.sessionFollowLive,
    report: store.report,
    hasLocalEdits,
  });

  return (
    <aside className="studio-panel glass">
      <div className="dock-header">
        <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
          <BrandMark variant="layered" size={19} alt="" />
          <span className="dock-title">Estúdio generativo</span>
        </div>
        <span className="badge" data-tone={store.sessionStatus === "IDLE" ? undefined : "accent"}>
          {store.sessionStatus}
        </span>
      </div>

      <div className="studio-panel__body scroll-thin">
        <section className="panel-section">
          <div className="panel-heading">
            <span>Templates</span>
            <Grid3X3 size={12} />
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
            <button type="button" className="pill-button" onClick={() => applyTemplate("cantilever")}>
              <Box size={12} /> Viga
            </button>
            <button type="button" className="pill-button" onClick={() => applyTemplate("bridge")}>
              <Wand2 size={12} /> Ponte
            </button>
            <button type="button" className="pill-button" onClick={() => applyTemplate("empty")}>
              <Trash2 size={12} /> Vazio
            </button>
            <button type="button" className="pill-button" onClick={cloneInspector}>
              <Copy size={12} /> Clonar
            </button>
          </div>
        </section>

        <section className="panel-section">
          <div className="panel-heading">
            <span>Condições de contorno</span>
            <span className="mono">{store.bcType}</span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
            {BC_PRESETS.map((bc) => (
              <button
                key={bc}
                type="button"
                className="pill-button"
                data-active={store.bcType === bc}
                title={bc}
                onClick={() => store.applyBcPreset(bc)}
                style={{ height: 26, padding: "0 7px", fontSize: 9.5, justifyContent: "center" }}
              >
                {BC_PRESET_LABELS[bc]}
              </button>
            ))}
          </div>
          <div className="mono muted" style={{ fontSize: 9.5 }}>
            {store.customSupports?.length ?? 0} apoios · {store.loadPatches.length} carga(s)
            {store.keepoutBoxes.length ? ` · ${store.keepoutBoxes.length} keepout` : ""}
          </div>
          <div className="mono muted" style={{ fontSize: 8.5 }}>
            ciano=engaste · laranja=rolete · violeta=trilho/pino · vermelho=keepout
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
            {([
              [64, 32, 8],
              [48, 32, 8],
              [64, 24, 8],
              [48, 24, 12],
            ] as Array<[number, number, number]>).map((resolution) => (
              <button
                key={resolution.join("x")}
                type="button"
                className="pill-button"
                data-active={
                  store.resolution[0] === resolution[0] &&
                  store.resolution[1] === resolution[1] &&
                  store.resolution[2] === resolution[2]
                }
                onClick={() => store.setResolution(resolution)}
                style={{ height: 24, padding: "0 6px", fontSize: 9, justifyContent: "center" }}
              >
                {resolution.join("×")}
              </button>
            ))}
          </div>
        </section>

        <section className="panel-section">
          <div className="panel-heading">
            <span>Cargas (patches)</span>
            <button
              type="button"
              className="pill-button"
              onClick={() => store.addLoadPatch()}
              style={{ height: 20, padding: "0 7px", fontSize: 9 }}
            >
              + carga
            </button>
          </div>
          {store.loadPatches.map((patch, index) => (
            <div
              key={`load-${index}`}
              style={{
                border: "1px solid var(--hairline)",
                borderRadius: 9,
                padding: 6,
                display: "flex",
                flexDirection: "column",
                gap: 4,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span className="badge" data-tone="accent">P{index + 1}</span>
                <button
                  type="button"
                  className="icon-button"
                  onClick={() => store.removeLoadPatch(index)}
                  disabled={store.loadPatches.length <= 1}
                  title="Remover carga"
                  style={{ width: 20, height: 20 }}
                >
                  <Trash2 size={10} />
                </button>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 3 }}>
                <NumberField label="x" value={patch.x} max={store.resolution[0] - 1} onChange={(x) => store.updateLoadPatch(index, { ...patch, x })} />
                <NumberField label="y" value={patch.y} max={store.resolution[1] - 1} onChange={(y) => store.updateLoadPatch(index, { ...patch, y })} />
                <NumberField label="z0" value={patch.z_start} max={store.resolution[2] - 1} onChange={(z_start) => store.updateLoadPatch(index, { ...patch, z_start })} />
                <NumberField label="z1" value={patch.z_end} max={store.resolution[2] - 1} onChange={(z_end) => store.updateLoadPatch(index, { ...patch, z_end })} />
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 3 }}>
                <NumberField label="Fx" value={patch.fx} max={1} min={-1} step={0.1} round={false} onChange={(fx) => store.updateLoadPatch(index, { ...patch, fx })} />
                <NumberField label="Fy" value={patch.fy} max={1} min={-1} step={0.1} round={false} onChange={(fy) => store.updateLoadPatch(index, { ...patch, fy })} />
                <NumberField label="Fz" value={patch.fz} max={1} min={-1} step={0.1} round={false} onChange={(fz) => store.updateLoadPatch(index, { ...patch, fz })} />
              </div>
            </div>
          ))}
        </section>

        <section className="panel-section">
          <div className="panel-heading">
            <span>Keepout</span>
            <button
              type="button"
              className="pill-button"
              onClick={() => store.addKeepoutBox()}
              style={{ height: 20, padding: "0 7px", fontSize: 9 }}
            >
              + caixa
            </button>
          </div>
          {store.keepoutBoxes.length === 0 ? (
            <span className="mono muted" style={{ fontSize: 9.5 }}>
              Nenhuma região proibida.
            </span>
          ) : null}
          {store.keepoutBoxes.map((box, index) => (
            <div
              key={`keepout-${index}`}
              style={{
                border: "1px solid var(--hairline)",
                borderRadius: 9,
                padding: 6,
                display: "flex",
                flexDirection: "column",
                gap: 4,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span className="badge" data-tone="danger">K{index + 1}</span>
                <button
                  type="button"
                  className="icon-button"
                  onClick={() => store.removeKeepoutBox(index)}
                  title="Remover keepout"
                  style={{ width: 20, height: 20 }}
                >
                  <Trash2 size={10} />
                </button>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 3 }}>
                <NumberField label="x0" value={box.x0} max={store.resolution[0] - 1} onChange={(x0) => store.updateKeepoutBox(index, { ...box, x0 })} />
                <NumberField label="x1" value={box.x1} max={store.resolution[0] - 1} onChange={(x1) => store.updateKeepoutBox(index, { ...box, x1 })} />
                <span />
                <NumberField label="y0" value={box.y0} max={store.resolution[1] - 1} onChange={(y0) => store.updateKeepoutBox(index, { ...box, y0 })} />
                <NumberField label="y1" value={box.y1} max={store.resolution[1] - 1} onChange={(y1) => store.updateKeepoutBox(index, { ...box, y1 })} />
                <span />
                <NumberField label="z0" value={box.z0} max={store.resolution[2] - 1} onChange={(z0) => store.updateKeepoutBox(index, { ...box, z0 })} />
                <NumberField label="z1" value={box.z1} max={store.resolution[2] - 1} onChange={(z1) => store.updateKeepoutBox(index, { ...box, z1 })} />
                <span />
              </div>
            </div>
          ))}
        </section>

        <section className="panel-section">
          <div className="panel-heading">
            <span>Raio-X Neural</span>
            <ScanLine size={12} />
          </div>
          <label className="reward-row" style={{ cursor: "pointer" }}>
            <span className="reward-row__name">Live (debounce 120 ms)</span>
            <input
              type="checkbox"
              checked={store.liveXray}
              onChange={(event) => store.setLiveXray(event.target.checked)}
            />
          </label>
          <label className="reward-row" style={{ cursor: "pointer" }}>
            <span className="reward-row__name">Blueprint ghost (B)</span>
            <input type="checkbox" checked={blueprint} onChange={toggleBlueprint} />
          </label>
          <div className="stat-grid">
            <Stat label="Value" value={formatSigned(store.inferenceValue, 4)} />
            <Stat label="Latência" value={formatMilliseconds(store.inferenceMs)} />
            <Stat label="Device" value={store.inferenceDevice ?? "—"} />
            <Stat label="Modelo" value={compute.activeModel?.model_id?.split("/").pop() ?? "—"} />
          </div>
          <button
            type="button"
            className="pill-button pill-button--accent"
            onClick={() => void inferNow()}
            disabled={busy}
          >
            <RefreshCw size={12} /> {busy ? "Inferindo…" : "Inferir agora"}
          </button>
          {store.inferenceError ? (
            <div className="badge" data-tone="danger" style={{ height: "auto", padding: "6px 8px" }}>
              {store.inferenceError}
            </div>
          ) : null}
        </section>

        <section className="panel-section">
          <div className="panel-heading">
            <span>Topologia Rust</span>
            <button
              type="button"
              className="icon-button"
              onClick={() => void store.analyze()}
              disabled={running}
              title={running ? "Topologia acompanha a sessão ao vivo" : "Recalcular topologia local"}
            >
              <RefreshCw size={12} />
            </button>
          </div>
          {topology ? (
            <>
              <div className="stat-grid">
                <Stat label="Ilhas" value={String(topology.n_islands)} />
                <Stat label="Soltos" value={String(topology.loose_voxels)} />
                <Stat label="Volume" value={formatPercent(topology.volume_fraction)} />
                <Stat
                  label="Carga conectada"
                  value={formatPercent(topology.connected_load_fraction)}
                />
                <Stat
                  label="Legal +"
                  value={
                    topology.legal_add_count !== null ? String(topology.legal_add_count) : "—"
                  }
                />
                <Stat
                  label="Legal −"
                  value={
                    topology.legal_remove_count !== null
                      ? String(topology.legal_remove_count)
                      : "—"
                  }
                />
              </div>
              <span className="badge" data-tone={topology.is_connected ? "growth" : "warn"}>
                {topology.is_connected ? "CONECTADO" : "DESCONECTADO"}
              </span>
            </>
          ) : (
            <div className="empty-card">
              Pinte alguns voxels ou carregue um template. A topologia é recalculada em Rust.
            </div>
          )}
        </section>

        <section className="panel-section">
          <div className="panel-heading">
            <span>Física real</span>
            <FlaskConical size={12} />
          </div>
          <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
            <button
              type="button"
              className="pill-button"
              onClick={() => void evaluateFem()}
              disabled={busy || !compute.capabilities?.features.has_fenics}
              title="Requires FEniCSx"
            >
              <FlaskConical size={12} /> Avaliar FEM
            </button>
            <button
              type="button"
              className="pill-button"
              onClick={() => void startSimp()}
              disabled={!compute.capabilities?.features.has_fenitop_simp}
              title="Requires FEniTop SIMP"
            >
              <Grid3X3 size={12} /> Referência SIMP
            </button>
          </div>
        </section>

        <section className="panel-section">
          <div className="panel-heading">
            <span>Co-Design · MCTS ao vivo</span>
            <span className="badge" data-tone={running ? "growth" : paused ? "warn" : undefined}>
              {store.sessionStatus}
            </span>
          </div>
          {!session ? (
            <button
              type="button"
              className="pill-button pill-button--accent"
              onClick={() => void startLiveMcts()}
              disabled={busy}
            >
              <Play size={12} /> Otimizar com IA
            </button>
          ) : (
            <>
              <div className="slider-label">
                <span>
                  Passo {store.sessionStep} · {sessionMeta?.phase ?? "GROWTH"} ·{" "}
                  {sessionMeta?.mcts_stats?.num_simulations ?? 0} sims
                </span>
                <span>{store.sessionProgress.toFixed(0)}%</span>
              </div>
              <div
                style={{
                  height: 4,
                  borderRadius: 99,
                  background: "var(--hairline)",
                  overflow: "hidden",
                }}
              >
                <div
                  style={{
                    height: "100%",
                    width: `${store.sessionProgress}%`,
                    background: "var(--accent-cyan)",
                    transition: "width 200ms var(--ease-out)",
                  }}
                />
              </div>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                {running ? (
                  <button type="button" className="pill-button" onClick={() => void send("pause")}>
                    <Pause size={12} /> Pausar
                  </button>
                ) : (
                  <button type="button" className="pill-button" onClick={() => void send("resume")}>
                    <Play size={12} /> Continuar
                  </button>
                )}
                <button
                  type="button"
                  className="pill-button"
                  onClick={() => void send("step_once")}
                  disabled={!paused}
                >
                  <StepForward size={12} /> 1 passo
                </button>
                <button
                  type="button"
                  className="pill-button pill-button--accent"
                  onClick={() => void applyEditAndContinue()}
                  disabled={!paused}
                >
                  Aplicar edição
                </button>
                <button type="button" className="pill-button" onClick={() => void send("cancel")}>
                  <Square size={12} /> Cancelar
                </button>
              </div>
              <div className="stat-grid">
                <Stat label="Score" value={formatReward(sessionMeta?.reward_v33?.total_reward)} />
                <Stat label="Value" value={formatSigned(sessionMeta?.value, 3)} />
                <Stat label="Volume" value={formatPercent(sessionMeta?.volume_fraction)} />
                <Stat
                  label="Refutação"
                  value={sessionMeta?.mcts_stats?.refutation ? "SIM" : "não"}
                />
              </div>
            </>
          )}
          {store.sessionError ? (
            <div className="badge" data-tone="danger" style={{ height: "auto", padding: "6px 8px" }}>
              {store.sessionError}
            </div>
          ) : null}
        </section>

        {localError ? (
          <div className="empty-card" style={{ borderColor: "var(--accent-magenta)" }}>
            <AlertTriangle size={14} style={{ color: "var(--accent-magenta)", marginBottom: 4 }} />
            {localError}
          </div>
        ) : null}

        <div className="mono muted" style={{ fontSize: 9.5, lineHeight: 1.5 }}>
          Edições pausam o MCTS: clique Pausar → esculpa/mova a carga → Aplicar edição → Continuar.
          A árvore e o cache são resetados no servidor.
        </div>
      </div>
    </aside>
  );
}

function NumberField(props: {
  label: string;
  value: number;
  max: number;
  min?: number;
  step?: number;
  round?: boolean;
  onChange: (value: number) => void;
}) {
  const min = props.min ?? 0;
  const step = props.step ?? 1;
  const round = props.round ?? true;
  return (
    <label style={{ display: "flex", flexDirection: "column", gap: 2 }}>
      <span className="mono muted" style={{ fontSize: 8.5 }}>
        {props.label}
      </span>
      <input
        className="field-input"
        type="number"
        min={min}
        max={props.max}
        step={step}
        value={round ? Math.round(props.value) : props.value}
        onChange={(event) =>
          props.onChange(Math.max(min, Math.min(props.max, Number(event.target.value))))
        }
        style={{ height: 26, padding: "0 5px", fontSize: 10.5 }}
      />
    </label>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat-card">
      <div className="stat-card__label">{label}</div>
      <div className="stat-card__value">{value}</div>
    </div>
  );
}
