import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export type CameraPreset = "iso" | "xy" | "xz" | "yz";

export class CameraRig {
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  private dims: [number, number, number] = [64, 32, 8];
  private syncing = false;
  private userAdjusted = false;
  private changeHandlers: Array<(state: { position: THREE.Vector3; target: THREE.Vector3 }) => void> =
    [];

  constructor(camera: THREE.PerspectiveCamera, element: HTMLElement) {
    this.camera = camera;
    this.controls = new OrbitControls(camera, element);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.rotateSpeed = 0.72;
    this.controls.zoomSpeed = 0.9;
    this.controls.panSpeed = 0.8;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 800;
    this.controls.addEventListener("start", () => {
      if (!this.syncing) this.userAdjusted = true;
    });
    this.controls.addEventListener("change", () => {
      if (this.syncing) return;
      const state = this.state();
      for (const handler of this.changeHandlers) handler(state);
    });
  }

  setDims(dims: [number, number, number]): void {
    this.dims = dims;
  }

  hasUserAdjusted(): boolean {
    return this.userAdjusted;
  }

  state(): { position: THREE.Vector3; target: THREE.Vector3 } {
    return {
      position: this.camera.position.clone(),
      target: this.controls.target.clone(),
    };
  }

  applyState(state: { position: THREE.Vector3; target: THREE.Vector3 }): void {
    this.syncing = true;
    this.userAdjusted = true;
    this.camera.position.copy(state.position);
    this.controls.target.copy(state.target);
    this.controls.update();
    this.syncing = false;
  }

  onChange(handler: (state: { position: THREE.Vector3; target: THREE.Vector3 }) => void): () => void {
    this.changeHandlers.push(handler);
    return () => {
      this.changeHandlers = this.changeHandlers.filter((item) => item !== handler);
    };
  }

  setPreset(preset: CameraPreset): void {
    const [d, h, w] = this.dims;
    const center = new THREE.Vector3(0, h / 2, 0);

    let viewDir: THREE.Vector3;
    let worldUp: THREE.Vector3;
    if (preset === "xy") {
      viewDir = new THREE.Vector3(0, 0, 1);
      worldUp = new THREE.Vector3(0, 1, 0);
    } else if (preset === "xz") {
      viewDir = new THREE.Vector3(0, 1, 0.0001).normalize();
      worldUp = new THREE.Vector3(0, 0, -1);
    } else if (preset === "yz") {
      viewDir = new THREE.Vector3(1, 0, 0);
      worldUp = new THREE.Vector3(0, 1, 0);
    } else {
      viewDir = new THREE.Vector3(0.78, 0.55, 0.92).normalize();
      worldUp = new THREE.Vector3(0, 1, 0);
    }

    // Orthonormal camera basis (right, up, viewDir) matching Three.js lookAt(center)
    const right = new THREE.Vector3().crossVectors(worldUp, viewDir).normalize();
    const camUp = new THREE.Vector3().crossVectors(viewDir, right).normalize();

    const vfovRad = THREE.MathUtils.degToRad(this.camera.fov || 42);
    const aspect = Number.isFinite(this.camera.aspect) && this.camera.aspect > 0.05 ? this.camera.aspect : 1;
    const tanHalfV = Math.tan(vfovRad / 2);
    const tanHalfH = tanHalfV * aspect;

    // Leave comfortable visual clearance for floating toolbars/docks and boundary gizmos.
    const fillX = 0.82;
    const fillY = 0.72;
    const hx = d / 2 + 1.0;
    const hy = h / 2 + 1.0;
    const hz = w / 2 + 1.0;

    let requiredDist = 8;
    const corner = new THREE.Vector3();
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        for (const sz of [-1, 1]) {
          corner.set(sx * hx, sy * hy, sz * hz);
          const rx = Math.abs(corner.dot(right));
          const ry = Math.abs(corner.dot(camUp));
          const rz = corner.dot(viewDir);
          const distX = rx / (tanHalfH * fillX) + rz;
          const distY = ry / (tanHalfV * fillY) + rz;
          requiredDist = Math.max(requiredDist, distX, distY);
        }
      }
    }

    this.syncing = true;
    this.userAdjusted = false;
    this.camera.position.copy(center).addScaledVector(viewDir, requiredDist);
    this.camera.up.copy(worldUp);
    this.controls.target.copy(center);
    this.camera.lookAt(center);
    this.camera.updateMatrixWorld(true);
    this.controls.update();
    this.syncing = false;
  }

  cycle(current: CameraPreset): CameraPreset {
    const order: CameraPreset[] = ["iso", "xy", "xz", "yz"];
    const index = order.indexOf(current);
    return order[(index + 1) % order.length] ?? "iso";
  }

  dispose(): void {
    this.controls.dispose();
    this.changeHandlers = [];
  }
}
