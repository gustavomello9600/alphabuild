import { create } from "zustand";
import type {
  BcType,
  CachedInferOverlay,
  EntryMetadata,
  ForceVector,
  KeepoutBox,
  LoadConfig,
  LoadPatch,
  LocalTopologyReport,
  ParsedAbMesh,
  SessionHandle,
  StepFrameMetadata,
  StudioVoxelState,
  SupportVoxel,
} from "../types/contracts";
import { studioAnalyzeLocal } from "../lib/ipc";
import { buildBoundaryPreview, buildForces, defaultKeepoutBoxes } from "../lib/boundaryPresets";

export type StudioTool = "paint" | "erase" | "load" | "support";

export interface SessionHistoryEntry {
  step: number;
  metadata: StepFrameMetadata;
}

export interface StudioTopologyView {
  is_connected: boolean;
  n_islands: number;
  loose_voxels: number;
  volume_fraction: number;
  connected_load_fraction: number;
  legal_add_count: number | null;
  legal_remove_count: number | null;
  source: "session" | "local";
}

export function resolveStudioTopology(input: {
  session: SessionHandle | null;
  sessionFrame: ParsedAbMesh | null;
  sessionViewFrame: ParsedAbMesh | null;
  sessionStatus: string;
  sessionFollowLive: boolean;
  report: LocalTopologyReport | null;
  hasLocalEdits: boolean;
}): StudioTopologyView | null {
  const displayFrame = input.session ? (input.sessionViewFrame ?? input.sessionFrame) : null;
  const editingPausedLive =
    input.sessionStatus === "PAUSED" && input.sessionFollowLive && input.hasLocalEdits;
  if (displayFrame && !editingPausedLive) {
    const meta = displayFrame.metadata;
    return {
      source: "session",
      is_connected: meta.is_connected,
      n_islands: meta.n_islands,
      loose_voxels: meta.loose_voxels,
      volume_fraction: meta.volume_fraction,
      connected_load_fraction:
        meta.is_connected && meta.connected_load_fraction === 0 ? 1 : meta.connected_load_fraction,
      legal_add_count: meta.legal_add_count ?? null,
      legal_remove_count: meta.legal_remove_count ?? null,
    };
  }
  if (input.report) {
    return {
      source: "local",
      is_connected: input.report.is_connected,
      n_islands: input.report.n_islands,
      loose_voxels: input.report.loose_voxels,
      volume_fraction: input.report.volume_fraction,
      connected_load_fraction: input.report.connected_load_fraction,
      legal_add_count: input.report.legal_add_count,
      legal_remove_count: input.report.legal_remove_count,
    };
  }
  return null;
}

interface StudioStore {
  resolution: [number, number, number];
  bcType: BcType;
  loadConfig: LoadConfig;
  loadPatches: LoadPatch[];
  keepoutBoxes: KeepoutBox[];
  solidVoxels: Set<number>;
  customSupports: SupportVoxel[] | null;
  customForces: ForceVector[] | null;
  inferenceValue: number | null;
  inferenceMs: number | null;
  inferenceDevice: string | null;
  inferenceError: string | null;
  report: LocalTopologyReport | null;
  overlay: CachedInferOverlay | null;
  tool: StudioTool;
  brushSize: 1 | 3;
  liveXray: boolean;
  session: SessionHandle | null;
  sessionFrame: ParsedAbMesh | null;
  sessionHistory: SessionHistoryEntry[];
  sessionViewFrame: ParsedAbMesh | null;
  sessionViewStep: number | null;
  sessionFollowLive: boolean;
  sessionStatus: string;
  sessionStep: number;
  sessionProgress: number;
  sessionError: string | null;
  setResolution: (resolution: [number, number, number]) => void;
  setBcType: (bcType: BcType) => void;
  applyBcPreset: (bcType: BcType) => void;
  setLoadConfig: (config: LoadConfig) => void;
  setLoadPatches: (patches: LoadPatch[]) => void;
  updateLoadPatch: (index: number, patch: LoadPatch) => void;
  addLoadPatch: () => void;
  removeLoadPatch: (index: number) => void;
  setKeepoutBoxes: (boxes: KeepoutBox[]) => void;
  updateKeepoutBox: (index: number, box: KeepoutBox) => void;
  addKeepoutBox: () => void;
  removeKeepoutBox: (index: number) => void;
  setTool: (tool: StudioTool) => void;
  setBrushSize: (size: 1 | 3) => void;
  setLiveXray: (value: boolean) => void;
  setVoxel: (flatIdx: number, solid: boolean, brush?: 1 | 3) => void;
  setSolidVoxels: (voxels: Set<number>) => void;
  setSupportVoxel: (flatIdx: number, enabled: boolean) => void;
  setLoadFromVoxel: (x: number, y: number, z: number) => void;
  setInference: (value: number | null, ms: number | null, device: string | null) => void;
  setInferenceError: (error: string | null) => void;
  clear: () => void;
  loadMetadata: (metadata: EntryMetadata) => void;
  setOverlay: (overlay: CachedInferOverlay | null) => void;
  analyze: () => Promise<void>;
  setSession: (session: SessionHandle | null) => void;
  setSessionFrame: (frame: ParsedAbMesh | null) => void;
  appendSessionStep: (step: number, metadata: StepFrameMetadata) => void;
  setSessionViewFrame: (frame: ParsedAbMesh | null, step: number | null) => void;
  setSessionFollowLive: (value: boolean) => void;
  clearSessionHistory: () => void;
  setSessionStatus: (status: string, step?: number) => void;
  setSessionProgress: (value: number) => void;
  setSessionError: (error: string | null) => void;
  voxelState: () => StudioVoxelState;
}

const defaultLoadConfig: LoadConfig = {
  x: 31,
  y: 16,
  z_start: 3,
  z_end: 5,
  bc_type: "FULL_CLAMP",
};

function inKeepout(
  boxes: KeepoutBox[],
  dims: [number, number, number],
  index: number,
): boolean {
  if (boxes.length === 0) return false;
  const plane = dims[1] * dims[2];
  const x = Math.floor(index / plane);
  const y = Math.floor((index % plane) / dims[2]);
  const z = index % dims[2];
  return boxes.some(
    (box) =>
      x >= box.x0 && x <= box.x1 && y >= box.y0 && y <= box.y1 && z >= box.z0 && z <= box.z1,
  );
}

function patchFromConfig(config: LoadConfig): LoadPatch {
  return {
    x: config.x,
    y: config.y,
    z_start: config.z_start,
    z_end: config.z_end,
    fx: 0,
    fy: -1,
    fz: 0,
  };
}

export const useStudioStore = create<StudioStore>((set, get) => ({
  resolution: [64, 32, 8],
  bcType: "FULL_CLAMP",
  loadConfig: defaultLoadConfig,
  loadPatches: [patchFromConfig(defaultLoadConfig)],
  keepoutBoxes: [],
  solidVoxels: new Set<number>(),
  customSupports: null,
  customForces: null,
  inferenceValue: null,
  inferenceMs: null,
  inferenceDevice: null,
  inferenceError: null,
  report: null,
  overlay: null,
  tool: "paint",
  brushSize: 1,
  liveXray: false,
  session: null,
  sessionFrame: null,
  sessionHistory: [],
  sessionViewFrame: null,
  sessionViewStep: null,
  sessionFollowLive: true,
  sessionStatus: "IDLE",
  sessionStep: 0,
  sessionProgress: 0,
  sessionError: null,
  setResolution: (resolution) => {
    const state = get();
    const preview = buildBoundaryPreview(state.bcType, resolution, state.loadPatches);
    set({
      resolution,
      solidVoxels: new Set(),
      customSupports: state.bcType === "CUSTOM" ? null : preview.supports,
      customForces: preview.forces,
      keepoutBoxes: state.bcType === "CUSTOM" ? state.keepoutBoxes : preview.keepout_boxes,
    });
  },
  setBcType: (bcType) => get().applyBcPreset(bcType),
  applyBcPreset: (bcType) => {
    const state = get();
    if (bcType === "CUSTOM") {
      set({ bcType });
      return;
    }
    const preview = buildBoundaryPreview(bcType, state.resolution, state.loadPatches);
    set({
      bcType,
      customSupports: preview.supports,
      customForces: preview.forces,
      keepoutBoxes: preview.keepout_boxes,
    });
  },
  setLoadConfig: (loadConfig) => {
    const state = get();
    const patches = state.loadPatches.length
      ? state.loadPatches.map((patch, index) =>
          index === 0
            ? {
                ...patch,
                x: loadConfig.x,
                y: loadConfig.y,
                z_start: loadConfig.z_start,
                z_end: loadConfig.z_end,
              }
            : patch,
        )
      : [patchFromConfig(loadConfig)];
    set({
      loadConfig,
      loadPatches: patches,
      customForces: buildForces(state.resolution, patches),
    });
  },
  setLoadPatches: (loadPatches) => {
    const state = get();
    const first = loadPatches[0];
    set({
      loadPatches,
      loadConfig: first
        ? {
            ...state.loadConfig,
            x: first.x,
            y: first.y,
            z_start: first.z_start,
            z_end: first.z_end,
          }
        : state.loadConfig,
      customForces: buildForces(state.resolution, loadPatches),
    });
  },
  updateLoadPatch: (index, patch) => {
    const next = get().loadPatches.slice();
    if (!next[index]) return;
    next[index] = patch;
    get().setLoadPatches(next);
  },
  addLoadPatch: () => {
    const state = get();
    const [nx, ny, nz] = state.resolution;
    const last = state.loadPatches[state.loadPatches.length - 1];
    get().setLoadPatches([
      ...state.loadPatches,
      {
        x: last ? Math.max(0, last.x - 4) : nx - 1,
        y: last ? Math.max(0, last.y - 2) : ny / 2,
        z_start: last ? last.z_start : Math.max(0, nz / 2 - 1),
        z_end: last ? last.z_end : Math.min(nz - 1, nz / 2 + 1),
        fx: 0,
        fy: -0.5,
        fz: 0,
      },
    ]);
  },
  removeLoadPatch: (index) => {
    const next = get().loadPatches.filter((_, i) => i !== index);
    get().setLoadPatches(next.length ? next : [patchFromConfig(get().loadConfig)]);
  },
  setKeepoutBoxes: (keepoutBoxes) => set({ keepoutBoxes }),
  updateKeepoutBox: (index, box) => {
    const next = get().keepoutBoxes.slice();
    if (!next[index]) return;
    next[index] = box;
    set({ keepoutBoxes: next });
  },
  addKeepoutBox: () => {
    const state = get();
    const defaults = defaultKeepoutBoxes("KEEPOUT_WINDOW", state.resolution, state.loadPatches);
    const fallback: KeepoutBox = defaults[0] ?? {
      x0: 1,
      x1: Math.max(2, state.resolution[0] - 2),
      y0: 1,
      y1: Math.max(2, state.resolution[1] - 2),
      z0: 0,
      z1: state.resolution[2] - 1,
    };
    set({ keepoutBoxes: [...state.keepoutBoxes, fallback], bcType: "KEEPOUT_WINDOW" });
  },
  removeKeepoutBox: (index) =>
    set({ keepoutBoxes: get().keepoutBoxes.filter((_, i) => i !== index) }),
  setTool: (tool) => set({ tool }),
  setBrushSize: (brushSize) => set({ brushSize }),
  setLiveXray: (liveXray) => set({ liveXray }),
  setVoxel: (flatIdx, solid, brush = get().brushSize) => {
    const [d, h, w] = get().resolution;
    const plane = h * w;
    const x = Math.floor(flatIdx / plane);
    const y = Math.floor((flatIdx % plane) / w);
    const z = flatIdx % w;
    const state = get();
    const next = new Set(state.solidVoxels);
    const radius = brush === 3 ? 1 : 0;
    for (let dx = -radius; dx <= radius; dx += 1) {
      for (let dy = -radius; dy <= radius; dy += 1) {
        for (let dz = -radius; dz <= radius; dz += 1) {
          const nx = x + dx;
          const ny = y + dy;
          const nz = z + dz;
          if (nx < 0 || ny < 0 || nz < 0 || nx >= d || ny >= h || nz >= w) continue;
          const idx = nx * plane + ny * w + nz;
          if (solid) {
            if (!inKeepout(state.keepoutBoxes, state.resolution, idx)) next.add(idx);
          } else {
            next.delete(idx);
          }
        }
      }
    }
    set({ solidVoxels: next });
  },
  setSolidVoxels: (solidVoxels) => set({ solidVoxels, report: null }),
  setSupportVoxel: (flatIdx, enabled) => {
    const state = get();
    const dims = state.resolution;
    const plane = dims[1] * dims[2];
    const x = Math.floor(flatIdx / plane);
    const y = Math.floor((flatIdx % plane) / dims[2]);
    const z = flatIdx % dims[2];
    const existing = new Map((state.customSupports ?? []).map((item) => [`${item.x},${item.y},${item.z}`, item]));
    const key = `${x},${y},${z}`;
    const targetIndex = x * plane + y * dims[2] + z;
    if (enabled && !inKeepout(state.keepoutBoxes, dims, targetIndex)) {
      existing.set(key, { x, y, z, mask_x: true, mask_y: true, mask_z: true });
    } else {
      existing.delete(key);
    }
    set({
      customSupports: Array.from(existing.values()),
      bcType: "CUSTOM",
    });
  },
  setLoadFromVoxel: (x, y, z) => {
    const state = get();
    const [d, h, w] = state.resolution;
    get().setLoadConfig({
      ...state.loadConfig,
      x: Math.min(d - 1, Math.max(0, Math.round(x))),
      y: Math.min(h - 1, Math.max(0, Math.round(y))),
      z_start: Math.min(w - 1, Math.max(0, Math.round(z))),
      z_end: Math.min(w - 1, Math.max(0, Math.round(z) + 1)),
    });
  },
  setInference: (inferenceValue, inferenceMs, inferenceDevice) =>
    set({ inferenceValue, inferenceMs, inferenceDevice, inferenceError: null }),
  setInferenceError: (inferenceError) => set({ inferenceError }),
  clear: () =>
    set({
      solidVoxels: new Set(),
      report: null,
      overlay: null,
      customSupports: null,
      customForces: buildForces(get().resolution, [patchFromConfig(get().loadConfig)]),
      loadPatches: [patchFromConfig(get().loadConfig)],
      keepoutBoxes: [],
      inferenceValue: null,
    }),
  loadMetadata: (metadata) => {
    const patches = metadata.load_patches?.length
      ? metadata.load_patches
      : [patchFromConfig(metadata.load_config)];
    set({
      resolution: metadata.resolution,
      bcType: metadata.bc_type,
      loadConfig: metadata.load_config,
      loadPatches: patches,
      keepoutBoxes: metadata.keepout_boxes ?? [],
      solidVoxels: new Set(),
      customSupports: null,
      customForces: buildForces(metadata.resolution, patches),
      report: null,
      overlay: null,
      inferenceValue: null,
    });
  },
  setOverlay: (overlay) => set({ overlay }),
  analyze: async () => {
    try {
      const report = await studioAnalyzeLocal(get().voxelState());
      set({ report });
    } catch (error) {
      set({ sessionError: error instanceof Error ? error.message : String(error) });
    }
  },
  setSession: (session) =>
    set((state) => {
      if (session?.session_id === state.session?.session_id) {
        return { session, sessionStatus: session?.status ?? "IDLE" };
      }
      return {
        session,
        sessionStatus: session?.status ?? "IDLE",
        sessionFrame: null,
        sessionHistory: [],
        sessionViewFrame: null,
        sessionViewStep: null,
        sessionFollowLive: true,
      };
    }),
  setSessionFrame: (sessionFrame) => set({ sessionFrame }),
  appendSessionStep: (step, metadata) =>
    set((state) => {
      const next = state.sessionHistory.filter((entry) => entry.step !== step);
      next.push({ step, metadata });
      next.sort((a, b) => a.step - b.step);
      return { sessionHistory: next };
    }),
  setSessionViewFrame: (sessionViewFrame, sessionViewStep) =>
    set({ sessionViewFrame, sessionViewStep }),
  setSessionFollowLive: (sessionFollowLive) => set({ sessionFollowLive }),
  clearSessionHistory: () =>
    set({
      sessionFrame: null,
      sessionHistory: [],
      sessionViewFrame: null,
      sessionViewStep: null,
      sessionFollowLive: true,
    }),
  setSessionStatus: (sessionStatus, step) =>
    set((state) => ({ sessionStatus, sessionStep: step ?? state.sessionStep })),
  setSessionProgress: (sessionProgress) => set({ sessionProgress }),
  setSessionError: (sessionError) => set({ sessionError }),
  voxelState: () => {
    const state = get();
    return {
      resolution: state.resolution,
      bc_type: state.bcType,
      load_config: state.loadConfig,
      load_patches: state.loadPatches,
      keepout_boxes: state.keepoutBoxes,
      custom_supports: state.customSupports,
      custom_forces: buildForces(state.resolution, state.loadPatches),
      solid_voxels: Array.from(state.solidVoxels).sort((a, b) => a - b),
    };
  },
}));
