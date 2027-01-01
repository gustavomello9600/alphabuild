import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { CameraRig, type CameraPreset } from "./CameraRig";

function makeStubElement(): HTMLElement {
  const listeners = new Map<string, Set<EventListener>>();
  const doc = {
    addEventListener: () => {},
    removeEventListener: () => {},
  };
  return {
    style: {},
    clientWidth: 800,
    clientHeight: 1280,
    ownerDocument: doc,
    addEventListener(type: string, fn: EventListener) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type)!.add(fn);
    },
    removeEventListener(type: string, fn: EventListener) {
      listeners.get(type)?.delete(fn);
    },
    getRootNode() {
      return doc;
    },
    setPointerCapture() {},
    releasePointerCapture() {},
  } as unknown as HTMLElement;
}

function maxProjectedNdc(camera: THREE.PerspectiveCamera, dims: [number, number, number]): {
  maxAbsX: number;
  maxAbsY: number;
  minZ: number;
} {
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
  const [d, h, w] = dims;
  const centerY = h / 2;
  let maxAbsX = 0;
  let maxAbsY = 0;
  let minZ = Infinity;
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const pt = new THREE.Vector3((sx * d) / 2, centerY + (sy * h) / 2, (sz * w) / 2);
        pt.project(camera);
        maxAbsX = Math.max(maxAbsX, Math.abs(pt.x));
        maxAbsY = Math.max(maxAbsY, Math.abs(pt.y));
        minZ = Math.min(minZ, pt.z);
      }
    }
  }
  return { maxAbsX, maxAbsY, minZ };
}

describe("CameraRig aspect-aware framing (QA-06)", () => {
  const cases: Array<{ label: string; dims: [number, number, number]; aspect: number }> = [
    { label: "S1 wide inspector 16:9", dims: [64, 32, 8], aspect: 16 / 9 },
    { label: "S1 compare split 1280x720", dims: [64, 32, 8], aspect: 640 / 720 },
    { label: "S1 compare narrow native 1702x1362", dims: [64, 32, 8], aspect: 851 / 1362 },
    { label: "G4 thick 3D wide inspector 16:9", dims: [48, 24, 12], aspect: 16 / 9 },
    { label: "G4 thick 3D compare split 1280x720", dims: [48, 24, 12], aspect: 640 / 720 },
    { label: "G4 thick 3D compare narrow native 1702x1362", dims: [48, 24, 12], aspect: 851 / 1362 },
    { label: "G4 compare 4K half-pane 1920x2160", dims: [48, 24, 12], aspect: 1920 / 2160 },
  ];

  const presets: CameraPreset[] = ["iso", "xy", "xz", "yz"];

  for (const { label, dims, aspect } of cases) {
    it(`frames all 8 domain corners inside viewport for ${label}`, () => {
      const camera = new THREE.PerspectiveCamera(42, aspect, 0.1, 2000);
      const rig = new CameraRig(camera, makeStubElement());
      rig.setDims(dims);
      for (const preset of presets) {
        rig.setPreset(preset);
        const { maxAbsX, maxAbsY, minZ } = maxProjectedNdc(camera, dims);
        expect(maxAbsX, `${label} ${preset} X clipped`).toBeLessThan(0.92);
        expect(maxAbsY, `${label} ${preset} Y clipped`).toBeLessThan(0.92);
        expect(minZ, `${label} ${preset} behind near plane`).toBeGreaterThan(-1);
        expect(rig.hasUserAdjusted()).toBe(false);
      }
      rig.dispose();
    });
  }

  it("backs camera further out for narrower compare aspect than wide inspector", () => {
    const dims: [number, number, number] = [48, 24, 12];
    const wideCam = new THREE.PerspectiveCamera(42, 16 / 9, 0.1, 2000);
    const wideRig = new CameraRig(wideCam, makeStubElement());
    wideRig.setDims(dims);
    wideRig.setPreset("iso");

    const narrowCam = new THREE.PerspectiveCamera(42, 0.62, 0.1, 2000);
    const narrowRig = new CameraRig(narrowCam, makeStubElement());
    narrowRig.setDims(dims);
    narrowRig.setPreset("iso");

    const center = new THREE.Vector3(0, dims[1] / 2, 0);
    expect(narrowCam.position.distanceTo(center)).toBeGreaterThan(
      wideCam.position.distanceTo(center) * 1.4,
    );
    wideRig.dispose();
    narrowRig.dispose();
  });
});
