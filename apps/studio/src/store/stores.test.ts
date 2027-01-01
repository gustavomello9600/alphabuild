import { beforeEach, describe, expect, it } from "vitest";
import type {
  DataSourceRef,
  EntryMetadata,
  LocalTopologyReport,
  ParsedAbMesh,
  SessionHandle,
  StepFrameMetadata,
} from "../types/contracts";
import { useAppStore } from "./useAppStore";
import { useInspectorStore } from "./useInspectorStore";
import { resolveStudioTopology, useStudioStore } from "./useStudioStore";
import { useCompareStore } from "./useCompareStore";

const source: DataSourceRef = {
  origin: "local",
  db_id: "/tmp/test.db",
  kind: "harvest_v33",
};

const metadata: EntryMetadata = {
  entry_id: "episode-1",
  kind: "harvest_v33",
  resolution: [8, 4, 2],
  bc_type: "FULL_CLAMP",
  strategy: "FULL_DOMAIN",
  neural_engine: null,
  checkpoint_version: "v3.3",
  seed: 42,
  total_steps: 12,
  steps_phase1: 5,
  steps_phase2: 7,
  final_score: 0.5,
  final_compliance: 412.8,
  final_volume: 0.11,
  final_max_displacement: 41.2,
  real_scale_factor: 500_000,
  stiffness_e: 200e9,
  load_config: { x: 7, y: 2, z_start: 0, z_end: 2 },
  has_blueprint: true,
  has_rho_cont: true,
  has_displacement: true,
  supports: [{ x: 0, y: 1, z: 1, mask_x: true, mask_y: true, mask_z: true }],
  forces: [{ x: 7, y: 2, z: 1, fx: 0, fy: -1, fz: 0 }],
  phase_history: ["GROWTH", "GROWTH", "REFINEMENT"],
  value_history: [0.1, 0.2, 0.3],
  volume_history: [0.05, 0.08, 0.11],
  compliance_history: [null, null, 412.8],
  refutation_steps: [2],
};

beforeEach(() => {
  useAppStore.setState({ mode: "inspector", theme: "dark", libraryOpen: false });
  useInspectorStore.getState().closeEntry();
  useStudioStore.setState({
    resolution: [64, 32, 8],
    bcType: "FULL_CLAMP",
    loadPatches: [{ x: 31, y: 16, z_start: 3, z_end: 5, fx: 0, fy: -1, fz: 0 }],
    keepoutBoxes: [],
    customSupports: null,
    customForces: null,
    solidVoxels: new Set(),
  });
  useCompareStore.setState({
    slotA: null,
    slotB: null,
    stepA: 0,
    stepB: 0,
    lens: "structure",
    metrics: null,
  });
});

describe("app store", () => {
  it("switches modes and theme", () => {
    useAppStore.getState().setMode("studio");
    expect(useAppStore.getState().mode).toBe("studio");
    useAppStore.getState().toggleTheme();
    expect(useAppStore.getState().theme).toBe("tcc-light");
  });
});

describe("inspector store", () => {
  it("opens an entry and clamps the step", () => {
    const store = useInspectorStore.getState();
    store.openEntry(source, "episode-1", metadata);
    expect(useInspectorStore.getState().step).toBe(0);
    useInspectorStore.getState().setStep(999);
    expect(useInspectorStore.getState().step).toBe(11);
    useInspectorStore.getState().setStep(-3);
    expect(useInspectorStore.getState().step).toBe(0);
  });

  it("keeps Blueprint off by default and never flips it on frame changes", () => {
    useInspectorStore.getState().openEntry(source, "episode-1", metadata);
    expect(useInspectorStore.getState().blueprintEnabled).toBe(false);
    useInspectorStore.getState().toggleBlueprint();
    expect(useInspectorStore.getState().blueprintEnabled).toBe(true);
    useInspectorStore.getState().openEntry(source, "episode-1", metadata);
    expect(useInspectorStore.getState().blueprintEnabled).toBe(false);
    useInspectorStore.getState().closeEntry();
    expect(useInspectorStore.getState().blueprintEnabled).toBe(false);
  });

  it("hides deformation and strain lenses when the DB has no FEM fields", () => {
    const trainingData = {
      ...metadata,
      has_displacement: false,
      has_rho_cont: false,
    };
    useInspectorStore.getState().openEntry(source, "warmup", trainingData);
    useInspectorStore.getState().setLens("deformation");
    expect(useInspectorStore.getState().lens).toBe("structure");
    useInspectorStore.getState().setLens("strain");
    expect(useInspectorStore.getState().lens).toBe("structure");
    useInspectorStore.getState().setLens("policy");
    expect(useInspectorStore.getState().lens).toBe("policy");
  });

  it("does not enable Blueprint for datasets without v_constructed", () => {
    useInspectorStore.getState().openEntry(source, "no-blueprint", {
      ...metadata,
      has_blueprint: false,
    });
    useInspectorStore.getState().toggleBlueprint();
    expect(useInspectorStore.getState().blueprintEnabled).toBe(false);
  });

  it("clamps clips and blueprint threshold", () => {
    const store = useInspectorStore.getState();
    store.openEntry(source, "episode-1", metadata);
    useInspectorStore.getState().setClip("x", 100);
    expect(useInspectorStore.getState().clipX).toBe(8);
    useInspectorStore.getState().setBlueprintThreshold(2);
    expect(useInspectorStore.getState().blueprintThreshold).toBe(0.9);
    useInspectorStore.getState().setLens("strain");
    expect(useInspectorStore.getState().lens).toBe("strain");
  });
});

function makeSessionFrame(overrides: Partial<StepFrameMetadata> = {}): ParsedAbMesh {
  const emptyView = new DataView(new ArrayBuffer(0));
  return {
    flags: 0,
    stepIndex: overrides.step ?? 1,
    dims: [64, 32, 8],
    dispP99: 0,
    strainP99: 0,
    positions: new Float32Array(0),
    normals: new Float32Array(0),
    aoAndScalars: new Float32Array(0),
    voxelIds: new Uint32Array(0),
    indices: new Uint32Array(0),
    blueprintPositions: new Float32Array(0),
    blueprintNormals: new Float32Array(0),
    blueprintIndices: new Uint32Array(0),
    policyAddRaw: emptyView,
    policyAddCount: 0,
    policyRemRaw: emptyView,
    policyRemCount: 0,
    mctsAddRaw: emptyView,
    mctsAddCount: 0,
    mctsRemRaw: emptyView,
    mctsRemCount: 0,
    diffAdded: new Uint32Array(0),
    diffRemoved: new Uint32Array(0),
    metadata: {
      step: 1,
      phase: "GROWTH",
      value: 0.2,
      value_target: null,
      fem_reward: null,
      compliance_fem: null,
      max_displacement: null,
      volume_fraction: 0.05,
      is_connected: false,
      n_islands: 1,
      loose_voxels: 0,
      connected_load_fraction: 0.25,
      island_penalty: 0,
      reward_v33: {
        compliance_score: null,
        volume_bonus: null,
        fem_score: null,
        displacement_penalty: 0,
        island_penalty: 0,
        connectivity_bonus: 0,
        pbrs_delta: 0,
        total_reward: 0.2,
        is_collapsed: false,
      },
      mcts_stats: null,
      selected_actions: [],
      ...overrides,
    },
  };
}

describe("studio store", () => {
  it("applies boundary presets, multi-patch loads and keepout to voxel state", () => {
    useStudioStore.getState().applyBcPreset("BRIDGE_MBB");
    expect(useStudioStore.getState().bcType).toBe("BRIDGE_MBB");
    const supports = useStudioStore.getState().customSupports ?? [];
    expect(supports.some((support) => support.x === 63 && support.mask_y && !support.mask_z)).toBe(true);
    expect(supports.some((support) => support.x === 0 && support.mask_z)).toBe(true);

    useStudioStore.getState().addLoadPatch();
    expect(useStudioStore.getState().loadPatches).toHaveLength(2);
    useStudioStore.getState().applyBcPreset("KEEPOUT_WINDOW");
    expect(useStudioStore.getState().keepoutBoxes.length).toBeGreaterThan(0);
    const state = useStudioStore.getState().voxelState();
    expect(state.load_patches).toHaveLength(2);
    expect(state.keepout_boxes.length).toBeGreaterThan(0);
    expect(state.bc_type).toBe("KEEPOUT_WINDOW");
  });

  it("paints a 3x3x3 brush and validates serialization", () => {
    useStudioStore.setState({ resolution: [4, 4, 4], solidVoxels: new Set() });
    useStudioStore.getState().setVoxel(2 * 16 + 2 * 4 + 2, true, 3);
    expect(useStudioStore.getState().solidVoxels.size).toBe(27);
    const state = useStudioStore.getState().voxelState();
    expect(state.solid_voxels).toHaveLength(27);
    expect(state.resolution).toEqual([4, 4, 4]);
    useStudioStore.getState().setVoxel(2 * 16 + 2 * 4 + 2, false, 1);
    expect(useStudioStore.getState().solidVoxels.size).toBe(26);
  });

  it("resolves local vs live session vs replay topology accurately", () => {
    const localReport: LocalTopologyReport = {
      is_connected: false,
      n_islands: 0,
      loose_voxels: 0,
      volume_fraction: 0,
      connected_load_fraction: 0,
      island_penalty: 0,
      legal_add_count: 512,
      legal_remove_count: 0,
    };
    const session: SessionHandle = {
      session_id: "sess_1",
      game_id: "game_1",
      status: "RUNNING",
      fem_enabled: true,
      ws_url: "/api/v1/ws/sessions/sess_1",
    };
    const liveFrame = makeSessionFrame({
      step: 36,
      phase: "REFINEMENT",
      is_connected: true,
      n_islands: 1,
      loose_voxels: 0,
      volume_fraction: 0.0703,
      connected_load_fraction: 1,
      legal_add_count: 880,
      legal_remove_count: 112,
    });
    const replayFrame = makeSessionFrame({
      step: 10,
      phase: "GROWTH",
      is_connected: false,
      n_islands: 2,
      loose_voxels: 4,
      volume_fraction: 0.02,
      connected_load_fraction: 0,
      legal_add_count: 240,
      legal_remove_count: 320,
    });

    const expectedLocal = {
      source: "local" as const,
      is_connected: false,
      n_islands: 0,
      loose_voxels: 0,
      volume_fraction: 0,
      connected_load_fraction: 0,
      legal_add_count: 512,
      legal_remove_count: 0,
    };

    expect(
      resolveStudioTopology({
        session: null,
        sessionFrame: null,
        sessionViewFrame: null,
        sessionStatus: "IDLE",
        sessionFollowLive: true,
        report: localReport,
        hasLocalEdits: false,
      }),
    ).toEqual(expectedLocal);

    expect(
      resolveStudioTopology({
        session,
        sessionFrame: liveFrame,
        sessionViewFrame: null,
        sessionStatus: "RUNNING",
        sessionFollowLive: true,
        report: localReport,
        hasLocalEdits: false,
      }),
    ).toEqual({
      source: "session",
      is_connected: true,
      n_islands: 1,
      loose_voxels: 0,
      volume_fraction: 0.0703,
      connected_load_fraction: 1,
      legal_add_count: 880,
      legal_remove_count: 112,
    });

    expect(
      resolveStudioTopology({
        session,
        sessionFrame: liveFrame,
        sessionViewFrame: replayFrame,
        sessionStatus: "RUNNING",
        sessionFollowLive: false,
        report: localReport,
        hasLocalEdits: false,
      }),
    ).toEqual({
      source: "session",
      is_connected: false,
      n_islands: 2,
      loose_voxels: 4,
      volume_fraction: 0.02,
      connected_load_fraction: 0,
      legal_add_count: 240,
      legal_remove_count: 320,
    });

    expect(
      resolveStudioTopology({
        session,
        sessionFrame: liveFrame,
        sessionViewFrame: liveFrame,
        sessionStatus: "PAUSED",
        sessionFollowLive: true,
        report: localReport,
        hasLocalEdits: false,
      })?.source,
    ).toBe("session");

    expect(
      resolveStudioTopology({
        session,
        sessionFrame: liveFrame,
        sessionViewFrame: liveFrame,
        sessionStatus: "PAUSED",
        sessionFollowLive: true,
        report: localReport,
        hasLocalEdits: true,
      }),
    ).toEqual(expectedLocal);

    const legacyConnectedFrame = makeSessionFrame({
      step: 40,
      phase: "REFINEMENT",
      is_connected: true,
      connected_load_fraction: 0,
    });
    expect(
      resolveStudioTopology({
        session,
        sessionFrame: legacyConnectedFrame,
        sessionViewFrame: null,
        sessionStatus: "RUNNING",
        sessionFollowLive: true,
        report: null,
        hasLocalEdits: false,
      })?.connected_load_fraction,
    ).toBe(1);
  });

  it("QA-02: clamps loadPatches and loadConfig inside the domain when resolution shrinks", () => {
    const store = useStudioStore.getState();
    store.setLoadPatches([{ x: 63, y: 31, z_start: 6, z_end: 7, fx: 0, fy: -1, fz: 0 }]);
    store.setResolution([48, 24, 12]);
    const next = useStudioStore.getState();
    const first = next.loadPatches[0]!;
    expect(first.x).toBe(47);
    expect(next.loadConfig.x).toBe(47);
    expect(first.y).toBe(23);
    expect(next.loadConfig.y).toBe(23);
    expect(first.z_start).toBe(6);
    expect(first.z_end).toBe(7);

    // Shrink Z below current z_start/z_end too
    store.setResolution([32, 16, 4]);
    const smaller = useStudioStore.getState();
    const firstSmall = smaller.loadPatches[0]!;
    expect(firstSmall.x).toBeLessThanOrEqual(31);
    expect(firstSmall.y).toBeLessThanOrEqual(15);
    expect(firstSmall.z_start).toBeLessThanOrEqual(3);
    expect(firstSmall.z_end).toBeLessThanOrEqual(3);
    expect(smaller.loadConfig.x).toBe(firstSmall.x);
    expect(smaller.loadConfig.z_end).toBe(firstSmall.z_end);
  });

  it("QA-03: rebuilds KEEPOUT_WINDOW supports when adding a keepout box from another preset and avoids duplicates", () => {
    const store = useStudioStore.getState();
    store.applyBcPreset("BRIDGE_MBB");
    expect(useStudioStore.getState().bcType).toBe("BRIDGE_MBB");
    expect(useStudioStore.getState().customSupports?.length).toBe(80);

    store.addKeepoutBox();
    const afterFirst = useStudioStore.getState();
    expect(afterFirst.bcType).toBe("KEEPOUT_WINDOW");
    expect(afterFirst.customSupports?.length).toBe(256);
    expect(afterFirst.keepoutBoxes.length).toBe(1);

    // Second click adds a distinct box rather than duplicating the default box
    store.addKeepoutBox();
    const afterSecond = useStudioStore.getState();
    expect(afterSecond.keepoutBoxes.length).toBe(2);
    expect(afterSecond.keepoutBoxes[1]).not.toEqual(afterSecond.keepoutBoxes[0]);
    expect(afterSecond.customSupports?.length).toBe(256);
  });
});

describe("compare store", () => {
  it("clamps independent timeline steps", () => {
    useCompareStore.getState().setSlot("a", { source, entryId: "episode-1", metadata });
    useCompareStore.getState().setSlot("b", { source, entryId: "episode-1", metadata });
    useCompareStore.getState().setStep("a", 100);
    expect(useCompareStore.getState().stepA).toBe(11);
    useCompareStore.getState().setStep("b", 3);
    expect(useCompareStore.getState().stepB).toBe(3);
  });

  it("shares the view lens and blocks FEM lenses without displacement", () => {
    useCompareStore.getState().setSlot("a", { source, entryId: "episode-1", metadata });
    useCompareStore.getState().setSlot("b", { source, entryId: "episode-1", metadata });
    useCompareStore.getState().setLens("strain");
    expect(useCompareStore.getState().lens).toBe("strain");

    useCompareStore.getState().setSlot("b", {
      source,
      entryId: "warmup",
      metadata: { ...metadata, has_displacement: false },
    });
    expect(useCompareStore.getState().lens).toBe("structure");
    useCompareStore.getState().setLens("deformation");
    expect(useCompareStore.getState().lens).toBe("structure");
    useCompareStore.getState().setLens("policy");
    expect(useCompareStore.getState().lens).toBe("policy");
  });

  it("QA-12: resyncs fraction from current step when toggling to normalized mode", () => {
    const metaA: EntryMetadata = { ...metadata, total_steps: 28 };
    const metaB: EntryMetadata = { ...metadata, total_steps: 20 };
    useCompareStore.getState().setSlot("a", { source, entryId: "ep-a", metadata: metaA });
    useCompareStore.getState().setSlot("b", { source, entryId: "ep-b", metadata: metaB });
    useCompareStore.getState().setNormalized(false);
    useCompareStore.getState().setLinkedStep(27);
    expect(useCompareStore.getState().stepA).toBe(27);
    expect(useCompareStore.getState().stepB).toBe(19);

    useCompareStore.getState().setNormalized(true);
    const synced = useCompareStore.getState();
    expect(synced.linkMode).toBe("normalized");
    expect(synced.fraction).toBeCloseTo(1.0, 6);
    expect(synced.stepA).toBe(27);
    expect(synced.stepB).toBe(19);

    // Mid-trajectory resync
    useCompareStore.getState().setNormalized(false);
    useCompareStore.getState().setStep("a", 14);
    useCompareStore.getState().setNormalized(true);
    const mid = useCompareStore.getState();
    expect(mid.fraction).toBeCloseTo(14 / 27, 6);
    expect(mid.stepA).toBe(14);
    expect(mid.stepB).toBe(Math.round((14 / 27) * 19));
  });
});
