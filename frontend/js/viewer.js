// Brain-region 3D viewer (Three.js).
//
// Geometry: Allen CCF v3 surfaces for the brain shell and the three recorded
// areas (public/models/brain_regions.glb, built by tools/build_brain_meshes.py).
// Units mm, Y-up, +z anterior.
//
// Three visual states, kept deliberately distinct:
//   decorative  landing page only: slow auto-rotation, no data
//   selection   the selected group's area outlined in its identity colour
//               (teal = group A, purple = group B); NOT activity
//   activity    emissive glow driven by the measured response for the current
//               stimulus, on a scale shared by both groups

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

export const IDENTITY = [0x22b0a2, 0x9d7bf0];
const REGIONS = ['VISp', 'VISl', 'VISal'];
const REGION_BASE = { VISp: 0x2f6f9f, VISl: 0x3f8a52, VISal: 0xa86a3a }; // muted manifest hues
const POS = new THREE.Color(0x22b0a2), POS_HOT = new THREE.Color(0xd9fff9), NEG = new THREE.Color(0x3a4a8c);
const DEFAULT_CAM = new THREE.Vector3(10.5, 12, -15);   // posterior-dorsal-lateral: both hemispheres' visual areas in view
const DEFAULT_TARGET = new THREE.Vector3(0, 0.6, -0.8);
const BG = 0x080d18;

let gltfPromise = null;
function loadBrain(url) {
  if (!gltfPromise) gltfPromise = new Promise((res, rej) => new GLTFLoader().load(url, res, undefined, rej));
  return gltfPromise;
}

class Viewport {
  constructor(host, opts) {
    this.host = host; this.opts = opts;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.setClearColor(BG, 1);
    host.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BG);
    this.camera = new THREE.PerspectiveCamera(38, 1, 0.05, 200);
    this.camera.position.copy(DEFAULT_CAM);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true; this.controls.dampingFactor = 0.08;
    this.controls.target.copy(DEFAULT_TARGET);
    this.controls.minDistance = 2; this.controls.maxDistance = 60;
    this.ambient = new THREE.AmbientLight(0x8fa3c8, 0.75);
    this.key = new THREE.DirectionalLight(0xffffff, 1.1); this.key.position.set(6, 10, 8);
    this.rim = new THREE.DirectionalLight(0x9d7bf0, 0.5); this.rim.position.set(-8, 3, -10);
    this.scene.add(this.ambient, this.key, this.rim);
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.85, 0.55, 0.18);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
    this.useBloom = true;
    this.regions = {}; this.shell = null;
    this.label = document.createElement('div'); this.label.className = 'vlabel'; host.appendChild(this.label);
    this.value = document.createElement('div'); this.value.className = 'vval'; host.appendChild(this.value);
    new ResizeObserver(() => this.resize()).observe(host);
  }
  attach(gltf, shellOpacity) {
    const root = gltf.scene.clone(true);
    root.traverse(o => {
      if (!o.isMesh) return;
      const name = o.name || o.parent?.name;
      if (name === 'brain_shell') {
        o.material = new THREE.MeshPhysicalMaterial({ color: 0xa9bce6, emissive: 0x1a2a50, emissiveIntensity: 0.6, transparent: true,
          opacity: shellOpacity, roughness: 0.5, metalness: 0, depthWrite: false, side: THREE.FrontSide });
        o.renderOrder = 2; this.shell = o;
      } else if (REGIONS.includes(name)) {
        o.material = new THREE.MeshStandardMaterial({ color: REGION_BASE[name], roughness: 0.45, metalness: 0.05,
          emissive: 0x000000, emissiveIntensity: 0 });
        o.renderOrder = 1; this.regions[name] = o;
        const edges = new THREE.LineSegments(new THREE.EdgesGeometry(o.geometry, 40),
          new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0 }));
        edges.name = name + '_outline'; o.add(edges); o.userData.outline = edges;
      }
    });
    this.scene.add(root); this.root = root;
    this.resize();
  }
  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false); this.composer.setSize(w, h);
  }
  render() {
    this.controls.update();
    if (this.useBloom) this.composer.render(); else this.renderer.render(this.scene, this.camera);
  }
  dispose() { this.renderer.dispose(); this.renderer.domElement.remove(); this.label.remove(); this.value.remove(); }
}

export class BrainViewer {
  constructor(host, { decorative = false, modelUrl = '/models/brain_regions.glb' } = {}) {
    this.host = host; this.decorative = decorative; this.modelUrl = modelUrl;
    this.viewports = []; this.groups = []; this.mode = 'idle'; this.activity = null;
    this.shellOpacity = decorative ? 0.16 : 0.12; this.isolate = 'all';
    this.ready = loadBrain(modelUrl).then(g => { this.gltf = g; this.setLayout(1); return this; })
      .catch(err => { host.innerHTML = `<div class="notice err" style="margin:12px">3D model failed to load: ${err?.message || err}</div>`; throw err; });
    const loop = () => {
      requestAnimationFrame(loop);
      if (this.decorative && this.viewports[0]) this.viewports[0].root && (this.viewports[0].root.rotation.y += 0.0025);
      this.viewports.forEach(v => v.render());
    };
    loop();
  }
  setLayout(n) {
    if (!this.gltf || this.viewports.length === n) return;
    const keep = this.viewports[0] ? { pos: this.viewports[0].camera.position.clone(), tgt: this.viewports[0].controls.target.clone() } : null;
    this.viewports.forEach(v => { v.dispose(); v.host.remove(); });
    this.viewports = [];
    this.host.classList.toggle('two', n === 2);
    for (let i = 0; i < n; i++) {
      const el = document.createElement('div'); el.className = 'vp'; this.host.appendChild(el);
      const vp = new Viewport(el, {}); vp.attach(this.gltf, this.shellOpacity);
      if (keep) { vp.camera.position.copy(keep.pos); vp.controls.target.copy(keep.tgt); }
      if (this.decorative) { vp.controls.enabled = false; vp.camera.position.set(11, 9, 17); vp.label.hidden = vp.value.hidden = true; }
      this.viewports.push(vp);
    }
    // keep both cameras in step so the two groups are always seen from the same angle
    this.viewports.forEach((vp, i) => vp.controls.addEventListener('change', () => {
      if (this._syncing) return; this._syncing = true;
      this.viewports.forEach((o, j) => { if (j !== i) { o.camera.position.copy(vp.camera.position); o.controls.target.copy(vp.controls.target); } });
      this._syncing = false;
    }));
    this.apply();
  }
  // groups: [{area, label}]
  setGroups(groups) { this.groups = groups || []; this.setLayout(Math.max(1, this.groups.length)); this.apply(); }
  setMode(mode) { this.mode = mode; this.apply(); }
  // values: per group {normalized, raw, scene}
  setActivity(values) { this.activity = values; this.apply(); }
  setShellOpacity(v) { this.shellOpacity = v; this.viewports.forEach(vp => vp.shell && (vp.shell.material.opacity = v)); }
  setLight(v) { this.viewports.forEach(vp => { vp.key.intensity = v; vp.ambient.intensity = 0.5 * v; }); }
  setBloom(on) { this.viewports.forEach(vp => vp.useBloom = on); }
  setIsolate(which) { this.isolate = which; this.apply(); }
  reset() {
    this.viewports.forEach(vp => { vp.camera.position.copy(DEFAULT_CAM); vp.controls.target.copy(DEFAULT_TARGET); vp.root && vp.root.rotation.set(0, 0, 0); });
  }
  focus() {
    const area = this.groups[0]?.area; const vp = this.viewports[0];
    if (!area || !vp?.regions[area]) return;
    const box = new THREE.Box3().setFromObject(vp.regions[area]); const c = box.getCenter(new THREE.Vector3());
    const dir = vp.camera.position.clone().sub(vp.controls.target).normalize();
    const dist = box.getSize(new THREE.Vector3()).length() * 1.6;
    this.viewports.forEach(v => { v.controls.target.copy(c); v.camera.position.copy(c.clone().add(dir.multiplyScalar(dist))); });
  }
  apply() {
    this.viewports.forEach((vp, i) => {
      const g = this.groups[i];
      for (const name of REGIONS) {
        const m = vp.regions[name]; if (!m) continue;
        const mat = m.material; const out = m.userData.outline;
        const isSel = g && g.area === name;
        m.visible = this.isolate === 'all' || (this.isolate === 'selected' ? isSel : name === this.isolate);
        mat.transparent = false; mat.opacity = 1;
        mat.color.setHex(REGION_BASE[name]); mat.emissive.setHex(0); mat.emissiveIntensity = 0;
        out.material.opacity = 0;
        if (this.decorative) { mat.emissive.setHex(REGION_BASE[name]); mat.emissiveIntensity = 0.35; continue; }
        if (!g) continue;
        if (!isSel) { mat.color.setHex(0x2a3348); mat.transparent = true; mat.opacity = 0.55; continue; }
        if (this.mode === 'selection' || !this.activity) {
          mat.color.setHex(IDENTITY[i]); mat.emissive.setHex(IDENTITY[i]); mat.emissiveIntensity = 0.12;
          out.material.color.setHex(IDENTITY[i]); out.material.opacity = 0.5;
        } else {
          const a = this.activity[i]; const v = Math.max(-1, Math.min(1, a?.normalized ?? 0));
          if (v >= 0) {
            const c = POS.clone().lerp(POS_HOT, Math.max(0, v - 0.6) / 0.4);
            mat.color.copy(c).multiplyScalar(0.35 + 0.4 * v); mat.emissive.copy(c); mat.emissiveIntensity = 0.05 + 2.4 * v;
          } else {
            mat.color.copy(NEG).multiplyScalar(0.4 + 0.3 * -v); mat.emissive.copy(NEG); mat.emissiveIntensity = 0.25 * -v;
          }
          out.material.color.setHex(IDENTITY[i]); out.material.opacity = 0.35;
        }
      }
      if (!this.decorative) {
        vp.label.textContent = g ? `${i === 0 ? 'A' : 'B'} · ${g.label}` : 'No group selected';
        vp.label.style.borderColor = g ? '#' + IDENTITY[i].toString(16).padStart(6, '0') : '';
        const a = this.activity?.[i];
        vp.value.innerHTML = (this.mode === 'activity' && a) ?
          `${a.raw >= 0 ? '+' : ''}${a.raw.toFixed(3)}<br><span style="font-weight:400;color:#8d9ab3">scene ${a.scene} · ${(a.normalized * 100).toFixed(0)}% of scale</span>` :
          (this.mode === 'selection' && g ? '<span style="font-weight:400;color:#8d9ab3">selection highlight</span>' : '');
      }
    });
  }
  snapshot() { return this.viewports.map(v => v.renderer.domElement.toDataURL('image/png')); }
}
