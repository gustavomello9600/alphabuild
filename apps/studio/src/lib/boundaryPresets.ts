import type {
  BcType,
  ForceVector,
  KeepoutBox,
  LoadPatch,
  SupportVoxel,
} from "../types/contracts";

export interface BoundaryPreview {
  supports: SupportVoxel[];
  forces: ForceVector[];
  keepout_boxes: KeepoutBox[];
}

function push(
  supports: SupportVoxel[],
  x: number,
  y: number,
  z: number,
  maskX: boolean,
  maskY: boolean,
  maskZ: boolean,
) {
  supports.push({ x, y, z, mask_x: maskX, mask_y: maskY, mask_z: maskZ });
}

export function defaultKeepoutBoxes(
  preset: BcType,
  [nx, ny, nz]: [number, number, number],
  loadPatches: LoadPatch[] = [],
): KeepoutBox[] {
  if (preset !== "KEEPOUT_WINDOW") return [];
  const loadX = loadPatches[0]?.x ?? nx - 1;
  const x0 = Math.min(Math.max(1, Math.floor(nx / 4)), Math.max(1, nx - 8));
  const x1 = Math.min(
    nx - 2,
    Math.max(x0 + 2, Math.floor(nx / 2) + 4),
    Math.max(x0 + 1, Math.round(loadX) - 6),
  );
  const y0 = Math.min(Math.max(1, Math.floor(ny / 2) - 5), Math.max(1, ny - 4));
  const y1 = Math.max(y0, Math.min(ny - 2, Math.floor(ny / 2) + 5));
  return [{ x0, x1, y0, y1, z0: 0, z1: nz - 1 }];
}

export function buildSupports(
  preset: BcType,
  [nx, ny, nz]: [number, number, number],
): SupportVoxel[] {
  const supports: SupportVoxel[] = [];
  const fullFace = (x: number, yStart: number, yEnd: number) => {
    for (let y = yStart; y < yEnd; y += 1) {
      for (let z = 0; z < nz; z += 1) push(supports, x, y, z, true, true, true);
    }
  };

  switch (preset) {
    case "RAIL_XY":
      for (let y = 0; y < ny; y += 1) {
        for (let z = 0; z < nz; z += 1) push(supports, 0, y, z, true, true, false);
      }
      break;
    case "ROLLER_Y":
      for (let y = 0; y < ny; y += 1) {
        for (let z = 0; z < nz; z += 1) push(supports, 0, y, z, false, true, false);
      }
      break;
    case "ROLLER_Z":
      for (let y = 0; y < ny; y += 1) {
        for (let z = 0; z < nz; z += 1) push(supports, 0, y, z, false, false, true);
      }
      break;
    case "DUAL_PAD_CLAMP": {
      const pad = Math.max(4, Math.floor(ny / 4));
      fullFace(0, 0, pad);
      fullFace(0, Math.max(0, ny - pad), ny);
      break;
    }
    case "PARTIAL_CLAMP":
      fullFace(0, Math.max(2, Math.floor(ny / 4)), Math.min(ny - 2, Math.floor((3 * ny) / 4)));
      break;
    case "BRIDGE_MBB": {
      const pad = Math.max(4, Math.floor(ny / 6));
      fullFace(0, 0, pad);
      for (let y = 0; y < pad; y += 1) {
        for (let z = 0; z < nz; z += 1) push(supports, nx - 1, y, z, false, true, false);
      }
      break;
    }
    case "CORNER_L": {
      const wall = Math.max(8, Math.floor(ny / 2));
      const floor = Math.max(8, Math.floor(nx / 4));
      fullFace(0, 0, wall);
      for (let x = 0; x < floor; x += 1) {
        for (let z = 0; z < nz; z += 1) push(supports, x, 0, z, true, true, true);
      }
      break;
    }
    case "CUSTOM":
      break;
    case "FULL_CLAMP":
    case "KEEPOUT_WINDOW":
    default:
      fullFace(0, 0, ny);
      break;
  }
  return supports;
}

export function buildForces(
  [nx, ny, nz]: [number, number, number],
  patches: LoadPatch[],
): ForceVector[] {
  const forces: ForceVector[] = [];
  const seen = new Set<string>();
  for (const patch of patches) {
    const x = Math.max(0, Math.min(nx - 1, Math.round(patch.x)));
    const zCenter = (patch.z_start + patch.z_end) / 2;
    const yMin = Math.max(0, Math.trunc(patch.y - 1));
    const yMax = Math.min(ny, Math.trunc(patch.y + 1) + 1);
    const zMin = Math.max(0, Math.trunc(zCenter - 1));
    const zMax = Math.min(nz, Math.trunc(zCenter + 1) + 1);
    for (let y = yMin; y < yMax; y += 1) {
      for (let z = zMin; z < zMax; z += 1) {
        const key = `${x},${y},${z}`;
        if (seen.has(key)) continue;
        seen.add(key);
        forces.push({ x, y, z, fx: patch.fx, fy: patch.fy, fz: patch.fz });
      }
    }
  }
  return forces;
}

export function buildBoundaryPreview(
  preset: BcType,
  resolution: [number, number, number],
  loadPatches: LoadPatch[],
): BoundaryPreview {
  return {
    supports: buildSupports(preset, resolution),
    forces: buildForces(resolution, loadPatches),
    keepout_boxes: defaultKeepoutBoxes(preset, resolution, loadPatches),
  };
}

export const BC_PRESET_LABELS: Record<BcType, string> = {
  FULL_CLAMP: "Engaste total",
  RAIL_XY: "Trilho XY",
  ROLLER_Y: "Rolete Y",
  ROLLER_Z: "Rolete Z",
  DUAL_PAD_CLAMP: "Dupla aba",
  PARTIAL_CLAMP: "Engaste parcial",
  BRIDGE_MBB: "Ponte MBB",
  CORNER_L: "Canto L",
  KEEPOUT_WINDOW: "Keepout",
  CUSTOM: "Custom",
};

export const BC_PRESETS: BcType[] = [
  "FULL_CLAMP",
  "RAIL_XY",
  "ROLLER_Y",
  "ROLLER_Z",
  "DUAL_PAD_CLAMP",
  "PARTIAL_CLAMP",
  "BRIDGE_MBB",
  "CORNER_L",
  "KEEPOUT_WINDOW",
  "CUSTOM",
];
