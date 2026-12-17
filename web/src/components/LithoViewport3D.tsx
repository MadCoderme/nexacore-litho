import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { CadMetadata, CadPartMeta, CameraPreset, PrintabilityResponse } from '../types/litho';

interface LithoViewport3DProps {
  theme: 'light' | 'dark';
  glbBuffer: ArrayBuffer | null;
  metadata: CadMetadata | null;
  progress: number;
  isPlaying: boolean;
  cinematicCam: boolean;
  onUserOrbitStart: () => void;
  cutaway: boolean;
  xray: boolean;
  explodePct: number;
  showRays: boolean;
  hiddenSubsystems: string[];
  cameraPreset: CameraPreset;
  audit: PrintabilityResponse | null;
  runDilt: boolean;
  onCanvasReady?: (canvas: HTMLCanvasElement | null) => void;
}

interface NodeRecord {
  object: THREE.Object3D;
  meta: CadPartMeta;
  basePos: THREE.Vector3;
  materials: { mat: THREE.MeshStandardMaterial; baseOpacity: number; baseTransparent: boolean }[];
}

function wavelengthHex(wlNm: number): number {
  if (wlNm >= 390) return 0x8b5cf6;
  if (wlNm >= 340) return 0x6366f1;
  if (wlNm >= 255) return 0x0ea5e9;
  return 0x3b82f6;
}

function smoothstep01(x: number): number {
  const c = Math.max(0, Math.min(1, x));
  return c * c * (3 - 2 * c);
}

function createOpticalHoleGridTexture(isDark: boolean): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = isDark ? '#1e2530' : '#cfd6e0';
  ctx.fillRect(0, 0, 256, 256);

  // Subtle brushed grain lines
  ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.025)' : 'rgba(15,23,42,0.03)';
  ctx.lineWidth = 1;
  for (let y = 0; y < 256; y += 4) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(256, y);
    ctx.stroke();
  }

  // M6 tapped breadboard hole grid
  ctx.fillStyle = isDark ? '#0b0e14' : '#64748b';
  for (let gx = 16; gx < 256; gx += 32) {
    for (let gy = 16; gy < 256; gy += 32) {
      ctx.beginPath();
      ctx.arc(gx, gy, 2.3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(8, 6);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildMachineBenchGroup(meta: CadMetadata): { group: THREE.Group; floorY: number } {
  const group = new THREE.Group();
  const topY = meta.min_z_mm;
  const [bx, by] = meta.bounding_box_mm;
  const pid = meta.preset_id;

  if (pid === 'industrial_krf_248') {
    // Fab sub-floor concrete/epoxy isolation pedestal
    const w = Math.max(2700, bx * 1.24);
    const d = Math.max(2250, by * 1.24);
    const h = 160;
    const plinth = new THREE.Mesh(
      new THREE.BoxGeometry(w, h, d),
      new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.15, roughness: 0.82 })
    );
    plinth.position.set(0, topY - h * 0.5, 0);
    group.add(plinth);

    const trim = new THREE.Mesh(
      new THREE.BoxGeometry(w + 24, 18, d + 24),
      new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.78, roughness: 0.28 })
    );
    trim.position.set(0, topY - 9, 0);
    group.add(trim);

    return { group, floorY: topY - h };
  }

  if (pid === 'edu_405_desktop') {
    // Compact ESD Lab Workbench + anodized optical breadboard
    const w = Math.max(660, bx * 1.85);
    const d = Math.max(540, by * 1.80);
    const topH = 34;
    const holeTex = createOpticalHoleGridTexture(true);

    const topPlate = new THREE.Mesh(
      new THREE.BoxGeometry(w, topH, d),
      new THREE.MeshStandardMaterial({ map: holeTex, metalness: 0.75, roughness: 0.34 })
    );
    topPlate.position.set(0, topY - topH * 0.5, 0);
    group.add(topPlate);

    const frameRim = new THREE.Mesh(
      new THREE.BoxGeometry(w + 16, 16, d + 16),
      new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.82, roughness: 0.28 })
    );
    frameRim.position.set(0, topY - topH - 8, 0);
    group.add(frameRim);

    const legH = 380;
    const legGeo = new THREE.BoxGeometry(36, legH, 36);
    const legMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.70, roughness: 0.38 });
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const leg = new THREE.Mesh(legGeo, legMat);
        leg.position.set(sx * (w * 0.5 - 42), topY - topH - 16 - legH * 0.5, sz * (d * 0.5 - 42));
        group.add(leg);
      }
    }

    const shelf = new THREE.Mesh(
      new THREE.BoxGeometry(w - 60, 14, d - 60),
      new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.55, roughness: 0.48 })
    );
    shelf.position.set(0, topY - topH - legH * 0.68, 0);
    group.add(shelf);

    return { group, floorY: topY - topH - 16 - legH };
  }

  // Pro-365 & Flagship B2-266: Cleanroom Vibration-Isolated Optical Table
  const w = Math.max(1220, bx * 1.52);
  const d = Math.max(980, by * 1.52);
  const coreH = 104;
  const skinH = 14;
  const totalTopH = coreH + skinH;
  const holeTex = createOpticalHoleGridTexture(false);

  const topSkin = new THREE.Mesh(
    new THREE.BoxGeometry(w, skinH, d),
    new THREE.MeshStandardMaterial({ map: holeTex, metalness: 0.85, roughness: 0.24 })
  );
  topSkin.position.set(0, topY - skinH * 0.5, 0);
  group.add(topSkin);

  const core = new THREE.Mesh(
    new THREE.BoxGeometry(w - 10, coreH, d - 10),
    new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.45, roughness: 0.55 })
  );
  core.position.set(0, topY - skinH - coreH * 0.5, 0);
  group.add(core);

  const legH = 440;
  const legGeo = new THREE.CylinderGeometry(46, 52, legH, 24);
  const legMat = new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.78, roughness: 0.30 });
  const collarGeo = new THREE.CylinderGeometry(58, 58, 28, 24);
  const collarMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.88, roughness: 0.22 });
  const footGeo = new THREE.CylinderGeometry(64, 68, 18, 24);
  const footMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.15, roughness: 0.82 });

  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const lx = sx * (w * 0.5 - 125);
      const lz = sz * (d * 0.5 - 125);
      const leg = new THREE.Mesh(legGeo, legMat);
      leg.position.set(lx, topY - totalTopH - legH * 0.5, lz);
      group.add(leg);

      const collar = new THREE.Mesh(collarGeo, collarMat);
      collar.position.set(lx, topY - totalTopH - 22, lz);
      group.add(collar);

      const foot = new THREE.Mesh(footGeo, footMat);
      foot.position.set(lx, topY - totalTopH - legH - 9, lz);
      group.add(foot);
    }
  }

  // Tie-bar crossbars between optical table legs
  const barXGeo = new THREE.BoxGeometry(w - 250, 26, 26);
  for (const sz of [-1, 1]) {
    const bar = new THREE.Mesh(barXGeo, legMat);
    bar.position.set(0, topY - totalTopH - legH * 0.72, sz * (d * 0.5 - 125));
    group.add(bar);
  }

  return { group, floorY: topY - totalTopH - legH - 18 };
}

export const LithoViewport3D: React.FC<LithoViewport3DProps> = ({
  theme,
  glbBuffer,
  metadata,
  progress,
  isPlaying,
  cinematicCam,
  onUserOrbitStart,
  cutaway,
  xray,
  explodePct,
  showRays,
  hiddenSubsystems,
  cameraPreset,
  audit,
  runDilt,
  onCanvasReady,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  const animStateRef = useRef({
    progress,
    isPlaying,
    cinematicCam,
    cameraPreset,
    cutaway,
    xray,
    explodePct,
    showRays,
    hiddenSubsystems,
    wavelengthNm: metadata?.wavelength_nm ?? 266,
  });
  animStateRef.current = {
    progress,
    isPlaying,
    cinematicCam,
    cameraPreset,
    cutaway,
    xray,
    explodePct,
    showRays,
    hiddenSubsystems,
    wavelengthNm: metadata?.wavelength_nm ?? 266,
  };

  const userOrbitCbRef = useRef(onUserOrbitStart);
  userOrbitCbRef.current = onUserOrbitStart;
  const canvasReadyCbRef = useRef(onCanvasReady);
  canvasReadyCbRef.current = onCanvasReady;

  const sceneHandlesRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    cadWorldGroup: THREE.Group;
    benchGroup: THREE.Group;
    clipPlane: THREE.Plane;
    nodes: NodeRecord[];
    beamGroup: THREE.Group;
    beamCones: THREE.Mesh[];
    beamLines: THREE.Line[];
    particlesPoints: THREE.Points | null;
    particleRoutes: THREE.Vector3[][];
    alignLaser: THREE.Line | null;
    focalGlow: THREE.Mesh | null;
    waferPrintOverlay: THREE.Mesh | null;
    waferCanvas: HTMLCanvasElement | null;
    waferCtx: CanvasRenderingContext2D | null;
    waferTex: THREE.CanvasTexture | null;
    waferDieImg: HTMLImageElement | null;
    dmdMaskPlane: THREE.Mesh | null;
    dmdTex: THREE.Texture | null;
    cameraLerpTarget: { pos: THREE.Vector3; target: THREE.Vector3 } | null;
    metadata: CadMetadata | null;
    lastDieDrawFrac: number;
    floorLight: THREE.GridHelper;
    floorDark: THREE.GridHelper;
  } | null>(null);

  // 1. Initialize Three.js WebGLRenderer, Studio Lighting & OrbitControls once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xeef2f7);

    const w = container.clientWidth || window.innerWidth;
    const h = container.clientHeight || window.innerHeight;
    const camera = new THREE.PerspectiveCamera(40, w / h, 1, 25000);
    camera.position.set(820, 480, 920);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(w, h);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.localClippingEnabled = true;
    container.appendChild(renderer.domElement);
    canvasReadyCbRef.current?.(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envTex = pmrem.fromScene(roomEnv, 0.04).texture;
    scene.environment = envTex;
    roomEnv.dispose();

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 40;
    controls.maxDistance = 8500;

    const hemi = new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 0.9);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffffff, 2.3);
    keyLight.position.set(950, 1500, 950);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 1.0);
    rimLight.position.set(-900, 750, -800);
    scene.add(rimLight);

    const floorLight = new THREE.GridHelper(4200, 48, 0xcbd5e1, 0xe2e8f0);
    floorLight.name = '__studio_floor_light';
    scene.add(floorLight);

    const floorDark = new THREE.GridHelper(4200, 48, 0x1e293b, 0x0f172a);
    floorDark.name = '__studio_floor_dark';
    floorDark.visible = false;
    scene.add(floorDark);

    const benchGroup = new THREE.Group();
    scene.add(benchGroup);

    const cadWorldGroup = new THREE.Group();
    cadWorldGroup.rotation.x = -Math.PI / 2;
    scene.add(cadWorldGroup);

    const beamGroup = new THREE.Group();
    cadWorldGroup.add(beamGroup);

    const clipPlane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0);

    sceneHandlesRef.current = {
      renderer,
      scene,
      camera,
      controls,
      cadWorldGroup,
      benchGroup,
      clipPlane,
      nodes: [],
      beamGroup,
      beamCones: [],
      beamLines: [],
      particlesPoints: null,
      particleRoutes: [],
      alignLaser: null,
      focalGlow: null,
      waferPrintOverlay: null,
      waferCanvas: null,
      waferCtx: null,
      waferTex: null,
      waferDieImg: null,
      dmdMaskPlane: null,
      dmdTex: null,
      cameraLerpTarget: null,
      metadata: null,
      lastDieDrawFrac: -1,
      floorLight,
      floorDark,
    };

    const cancelAutoCam = () => {
      if (sceneHandlesRef.current) sceneHandlesRef.current.cameraLerpTarget = null;
      userOrbitCbRef.current();
    };
    controls.addEventListener('start', cancelAutoCam);

    const ro = new ResizeObserver(() => {
      if (!container) return;
      const cw = container.clientWidth;
      const ch = container.clientHeight;
      if (cw > 0 && ch > 0) {
        camera.aspect = cw / ch;
        camera.updateProjectionMatrix();
        renderer.setSize(cw, ch);
      }
    });
    ro.observe(container);

    let rafId = 0;
    const startMs = performance.now();

    const desiredPos = new THREE.Vector3();
    const desiredTarget = new THREE.Vector3();
    const vTmpA = new THREE.Vector3();
    const vTmpB = new THREE.Vector3();
    const tTmpA = new THREE.Vector3();

    const tick = (nowMs: number) => {
      rafId = requestAnimationFrame(tick);
      const hdl = sceneHandlesRef.current;
      if (!hdl) return;
      const st = animStateRef.current;
      const t = st.progress;
      const meta = hdl.metadata;
      const elapsedS = (nowMs - startMs) * 0.001;

      const waferR = meta?.wafer_radius_mm ?? 25;
      const scanAmp = Math.max(4, Math.min(28, waferR * 0.55));
      let scanDx = 0;
      let scanDy = 0;
      let stageLoadDz = 0;
      let waferExtraDx = 0;
      let waferExtraDy = 0;
      let waferExtraDz = 0;

      const scanAt = (sFrac: number) => {
        const rows = 4;
        const rawRow = Math.min(0.9999, Math.max(0, sFrac)) * rows;
        const rowIdx = Math.min(rows - 1, Math.floor(rawRow));
        const rowFrac = rawRow - rowIdx;
        const dir = rowIdx % 2 === 0 ? 1 : -1;
        return {
          dx: dir * (-scanAmp + 2 * scanAmp * rowFrac),
          dy: -scanAmp * 0.72 + (rowIdx / (rows - 1)) * (1.44 * scanAmp),
        };
      };

      if (t < 0.24) {
        // Stage 1: Smoothly enter the silicon wafer from the front-right load port onto the vacuum chuck
        const slideU = smoothstep01(Math.min(1, t / 0.18));
        const settleU = smoothstep01(Math.max(0, Math.min(1, (t - 0.14) / 0.08)));
        waferExtraDx = waferR * 1.45 * (1 - slideU);
        waferExtraDy = -waferR * 2.15 * (1 - slideU);
        waferExtraDz = 14.0 * (1 - settleU);
        scanDy = -scanAmp * 0.72 * (1 - slideU);
      } else if (t >= 0.38 && t < 0.84) {
        const sFrac = (t - 0.38) / 0.46;
        const pos = scanAt(sFrac);
        scanDx = pos.dx;
        scanDy = pos.dy;
      } else if (t >= 0.84) {
        // Stage 4/5: Smoothly lift and bring the printed wafer out toward the camera for inspection
        const settle = Math.min(1, (t - 0.84) / 0.10);
        scanDx = scanAmp * (1 - settle);
        scanDy = scanAmp * 0.72 * (1 - settle);
        const ejectU = smoothstep01(Math.min(1, (t - 0.84) / 0.11));
        const liftU = smoothstep01(Math.min(1, (t - 0.84) / 0.05));
        waferExtraDx = waferR * 0.35 * ejectU;
        waferExtraDy = -waferR * 1.95 * ejectU;
        waferExtraDz = 16.0 * liftU;
      }

      // Cinematic Movie Camera Choreography:
      // Stage 1 (0.00 -> 0.24): Wide 135-deg Showcase Tour around the machine & optical bench BEFORE zooming in
      // Stage 2 (0.24 -> 0.38): Crane up & zoom into DMD/reticle head as pattern loads
      // Stage 3a (0.38 -> 0.49): Follow photon beam down through optics
      // Stage 3b (0.49 -> 0.84): Close-up wafer scan tracking orbit
      // Stage 4/5 (0.84 -> 1.00): Pull back to wide hero reveal on bench
      if (meta && st.cinematicCam && (st.isPlaying || (t > 0.002 && t < 0.998))) {
        const span = Math.max(...meta.bounding_box_mm, 450);
        const c = meta.center_mm;
        const heroTarget = new THREE.Vector3(c[0], c[2] - span * 0.06, -c[1]);
        const dmdC = meta.dmd_center_mm || [0, 0, 250];
        const dmdTarget = new THREE.Vector3(dmdC[0], dmdC[2], -dmdC[1]);
        const dmdPos = new THREE.Vector3(
          dmdTarget.x + span * 0.30,
          dmdTarget.y - span * 0.04,
          dmdTarget.z + span * 0.34
        );
        const waferFocus = new THREE.Vector3(scanDx, 2, -scanDy);
        const waferZoomR = Math.max(72, waferR * 2.65);

        if (t < 0.24) {
          // Showcase arc around the machine on its optical bench before zooming in
          const u = t / 0.24;
          const orbitR = span * (1.42 - 0.18 * smoothstep01(u));
          const theta = 0.78 - u * 2.15; // wide front-right -> front -> left-side tour
          const camY = heroTarget.y + span * (0.42 - 0.18 * Math.sin(u * Math.PI));
          desiredPos.set(
            heroTarget.x + orbitR * Math.sin(theta),
            camY,
            heroTarget.z + orbitR * Math.cos(theta)
          );
          desiredTarget.copy(heroTarget);
        } else if (t < 0.38) {
          // Smooth approach & crane up to DMD modulator head
          const u = smoothstep01((t - 0.24) / 0.12);
          const endTourOrbit = span * 1.24;
          const endTheta = 0.78 - 2.15;
          vTmpA.set(
            heroTarget.x + endTourOrbit * Math.sin(endTheta),
            heroTarget.y + span * 0.42,
            heroTarget.z + endTourOrbit * Math.cos(endTheta)
          );
          desiredPos.lerpVectors(vTmpA, dmdPos, u);
          desiredTarget.lerpVectors(heroTarget, dmdTarget, u);
        } else if (t < 0.49) {
          // Follow cascading UV beam down through lenses/mirrors toward wafer
          const u = smoothstep01((t - 0.38) / 0.11);
          const orbitStart = new THREE.Vector3(waferZoomR * 0.62, waferZoomR * 0.85, waferZoomR * 0.86);
          desiredPos.lerpVectors(dmdPos, orbitStart, u);
          desiredTarget.lerpVectors(dmdTarget, waferFocus, u);
        } else if (t < 0.84) {
          // Intimate close-up wafer scan tracking orbit
          const u = (t - 0.49) / 0.35;
          const angle = 0.62 - u * 1.24;
          const dist = waferZoomR * (1.0 - 0.12 * Math.sin(u * Math.PI));
          desiredPos.set(
            waferFocus.x + dist * Math.sin(angle),
            waferZoomR * 0.78,
            waferFocus.z + dist * Math.cos(angle)
          );
          desiredTarget.copy(waferFocus);
        } else {
          // Bring printed wafer out to the front & frame it cleanly for the camera
          const u = smoothstep01((t - 0.84) / 0.16);
          const endAngle = -0.62;
          const ejectedWaferTarget = new THREE.Vector3(waferExtraDx, waferExtraDz + 2, -waferExtraDy);
          vTmpA.set(
            waferFocus.x + waferZoomR * Math.sin(endAngle),
            waferZoomR * 0.78,
            waferFocus.z + waferZoomR * Math.cos(endAngle)
          );
          const inspectR = Math.max(95, waferR * 2.55);
          vTmpB.set(
            ejectedWaferTarget.x + inspectR * 0.55,
            ejectedWaferTarget.y + inspectR * 0.92,
            ejectedWaferTarget.z + inspectR * 0.95
          );
          desiredPos.lerpVectors(vTmpA, vTmpB, u);
          tTmpA.copy(waferFocus);
          desiredTarget.lerpVectors(tTmpA, ejectedWaferTarget, u);
        }

        hdl.camera.position.lerp(desiredPos, 0.065);
        hdl.controls.target.lerp(desiredTarget, 0.065);
      } else if (hdl.cameraLerpTarget) {
        hdl.camera.position.lerp(hdl.cameraLerpTarget.pos, 0.08);
        hdl.controls.target.lerp(hdl.cameraLerpTarget.target, 0.08);
        if (hdl.camera.position.distanceTo(hdl.cameraLerpTarget.pos) < 1.5) {
          hdl.cameraLerpTarget = null;
        }
      }

      const expFrac = st.explodePct / 100.0;
      const hiddenSet = new Set(st.hiddenSubsystems);

      for (const rec of hdl.nodes) {
        const isHidden = hiddenSet.has(rec.meta.subsystem);
        rec.object.visible = !isHidden;

        const ox = rec.meta.exploded_offset_mm[0] * expFrac;
        const oy = rec.meta.exploded_offset_mm[1] * expFrac;
        const oz = rec.meta.exploded_offset_mm[2] * expFrac;
        const isWafer = rec.meta.role === 'wafer';
        const isMoving = rec.meta.role === 'stage_moving' || isWafer;
        const sx = (isMoving ? scanDx : 0) + (isWafer ? waferExtraDx : 0);
        const sy = (isMoving ? scanDy : 0) + (isWafer ? waferExtraDy : 0);
        const sz = (isMoving ? stageLoadDz : 0) + (isWafer ? waferExtraDz : 0);
        rec.object.position.set(rec.basePos.x + ox + sx, rec.basePos.y + oy + sy, rec.basePos.z + oz + sz);

        const autoCloseXray =
          (st.cinematicCam && t >= 0.24 && t < 0.85) ||
          st.cameraPreset === 'dmd' ||
          st.cameraPreset === 'optics' ||
          st.cameraPreset === 'wafer';
        const isBaseOrStage =
          rec.meta.role === 'wafer' ||
          rec.meta.role === 'stage_moving' ||
          rec.meta.material.toLowerCase().includes('granite') ||
          rec.meta.material.toLowerCase().includes('rubber');
        const applyXray =
          rec.meta.is_metal_housing &&
          rec.meta.role !== 'wafer' &&
          (st.xray || (autoCloseXray && !isBaseOrStage));

        for (const mEntry of rec.materials) {
          mEntry.mat.clippingPlanes = st.cutaway && rec.meta.is_metal_housing ? [hdl.clipPlane] : [];
          if (applyXray) {
            mEntry.mat.transparent = true;
            mEntry.mat.opacity = Math.min(mEntry.baseOpacity, rec.meta.role === 'hood' ? 0.06 : 0.18);
            mEntry.mat.depthWrite = false;
          } else {
            mEntry.mat.transparent = mEntry.baseTransparent;
            mEntry.mat.opacity = mEntry.baseOpacity;
            mEntry.mat.depthWrite = !mEntry.baseTransparent;
          }
        }
      }

      if (hdl.alignLaser) {
        const alignActive = st.showRays && t >= 0.08 && t < 0.25;
        hdl.alignLaser.visible = alignActive;
        if (alignActive) {
          const mat = hdl.alignLaser.material as THREE.LineBasicMaterial;
          mat.opacity = 0.65 + 0.30 * Math.sin(elapsedS * 8.0);
        }
      }

      if (hdl.dmdMaskPlane) {
        const dmdActive = t >= 0.22 && t < 0.85;
        hdl.dmdMaskPlane.visible = dmdActive;
        if (dmdActive) {
          const mat = hdl.dmdMaskPlane.material as THREE.MeshBasicMaterial;
          const ramp = t < 0.38 ? Math.min(1, (t - 0.22) / 0.12) : 0.88 + 0.12 * Math.sin(elapsedS * 10);
          mat.opacity = ramp * 0.94;
        }
      }

      const exposing = t >= 0.37 && t < 0.85;
      const idleBeam = t < 0.01 || t >= 0.94;
      hdl.beamGroup.visible = st.showRays && (exposing || idleBeam || t >= 0.22);

      const wlCol = wavelengthHex(st.wavelengthNm);
      for (const cone of hdl.beamCones) {
        const cMat = cone.material as THREE.MeshBasicMaterial;
        cMat.color.setHex(wlCol);
        cone.visible = st.showRays && exposing;
        cMat.opacity = exposing ? 0.16 + 0.06 * Math.sin(elapsedS * 14.0) : 0.0;
      }
      for (const ln of hdl.beamLines) {
        const lMat = ln.material as THREE.LineBasicMaterial;
        lMat.color.setHex(wlCol);
        lMat.opacity = exposing ? 0.92 : 0.34;
      }

      if (hdl.particlesPoints && hdl.particleRoutes.length > 0) {
        hdl.particlesPoints.visible = st.showRays && exposing;
        if (exposing) {
          const attr = hdl.particlesPoints.geometry.getAttribute('position') as THREE.BufferAttribute;
          const count = attr.count;
          for (let i = 0; i < count; i++) {
            const route = hdl.particleRoutes[i % hdl.particleRoutes.length];
            const phase = (elapsedS * 1.15 + i / count) % 1.0;
            const u = 1.0 - phase;
            const segF = u * (route.length - 1);
            const segIdx = Math.min(route.length - 2, Math.floor(segF));
            const alpha = segF - segIdx;
            const pA = route[segIdx];
            const pB = route[segIdx + 1];
            attr.setXYZ(
              i,
              THREE.MathUtils.lerp(pA.x, pB.x, alpha),
              THREE.MathUtils.lerp(pA.y, pB.y, alpha),
              THREE.MathUtils.lerp(pA.z, pB.z, alpha)
            );
          }
          attr.needsUpdate = true;
        }
      }

      if (hdl.focalGlow) {
        hdl.focalGlow.visible = st.showRays && exposing;
        if (exposing) {
          const gMat = hdl.focalGlow.material as THREE.MeshBasicMaterial;
          gMat.color.setHex(wlCol);
          const pulse = 1.0 + 0.28 * Math.sin(elapsedS * 20.0);
          hdl.focalGlow.scale.set(pulse, pulse, 1);
        }
      }

      if (hdl.waferPrintOverlay && hdl.waferCtx && hdl.waferTex && meta) {
        const waferRec = hdl.nodes.find((n) => n.meta.role === 'wafer') || hdl.nodes.find((n) => n.meta.role === 'stage_moving');
        if (waferRec) {
          const wox = waferRec.meta.exploded_offset_mm[0] * expFrac;
          const woy = waferRec.meta.exploded_offset_mm[1] * expFrac;
          const woz = waferRec.meta.exploded_offset_mm[2] * expFrac;
          hdl.waferPrintOverlay.position.set(
            scanDx + waferExtraDx + wox,
            scanDy + waferExtraDy + woy,
            0.25 + stageLoadDz + waferExtraDz + woz
          );
        }
        const exposureFrac = t < 0.38 ? 0 : t >= 0.84 ? 1 : (t - 0.38) / 0.46;
        const devGlow = t >= 0.84 && t < 0.94 ? (t - 0.84) / 0.10 : t >= 0.94 ? 1.0 : 0.0;
        const quant = Math.round(exposureFrac * 80) + Math.round(devGlow * 20) * 100;
        if (quant !== hdl.lastDieDrawFrac) {
          hdl.lastDieDrawFrac = quant;
          const ctx = hdl.waferCtx;
          const S = 512;
          ctx.clearRect(0, 0, S, S);
          const cols = 6;
          const rows = 6;
          const margin = 52;
          const step = (S - 2 * margin) / cols;
          const wlColorStr = `#${wlCol.toString(16).padStart(6, '0')}`;
          const activeFieldR = waferR * 0.78;
          const diePitchMm = (2 * activeFieldR) / cols;

          for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
              const dxC = margin + (c + 0.5) * step - S / 2;
              const dyC = margin + (r + 0.5) * step - S / 2;
              if (Math.hypot(dxC, dyC) > S * 0.43) continue;

              // Physical wafer coordinates of this die (mm) relative to wafer center
              const dieXmm = ((c + 0.5) / cols - 0.5) * (2 * activeFieldR);
              const dieYmm = (0.5 - (r + 0.5) / rows) * (2 * activeFieldR);

              // Find earliest scan fraction s where the fixed beam (-scanDx, -scanDy) reaches this die
              let visitS = 1.05;
              const nSteps = 64;
              for (let k = 0; k <= nSteps; k++) {
                const sTest = k / nSteps;
                const pTest = scanAt(sTest);
                const beamX = -pTest.dx;
                const beamY = -pTest.dy;
                if (Math.hypot(dieXmm - beamX, dieYmm - beamY) <= diePitchMm * 0.88) {
                  visitS = sTest;
                  break;
                }
              }

              const x = margin + c * step + 3;
              const y = margin + r * step + 3;
              const dSize = step - 6;

              if (exposureFrac >= visitS && exposureFrac > 0) {
                const dieAlpha = Math.min(1, (exposureFrac - visitS) / 0.045 + 0.15);
                const justPrinted = exposureFrac - visitS < 0.055 && exposureFrac < 0.999;
                ctx.save();
                ctx.globalAlpha = 0.42 + 0.56 * dieAlpha;
                if (hdl.waferDieImg) {
                  ctx.drawImage(hdl.waferDieImg, x, y, dSize, dSize);
                }
                ctx.fillStyle = devGlow > 0.2 ? 'rgba(16, 185, 129, 0.28)' : `${wlColorStr}38`;
                ctx.fillRect(x, y, dSize, dSize);
                ctx.strokeStyle = justPrinted ? '#ffffff' : devGlow > 0.5 ? '#10b981' : wlColorStr;
                ctx.lineWidth = justPrinted ? 2.6 : 1.1;
                ctx.strokeRect(x, y, dSize, dSize);
                ctx.restore();
              } else {
                ctx.strokeStyle = 'rgba(148, 163, 184, 0.26)';
                ctx.lineWidth = 0.8;
                ctx.strokeRect(x, y, dSize, dSize);
              }
            }
          }
          hdl.waferTex.needsUpdate = true;
        }
      }

      hdl.controls.update();
      hdl.renderer.render(hdl.scene, hdl.camera);
    };

    rafId = requestAnimationFrame(tick);

    return () => {
      canvasReadyCbRef.current?.(null);
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.removeEventListener('start', cancelAutoCam);
      controls.dispose();
      envTex.dispose();
      pmrem.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      sceneHandlesRef.current = null;
    };
  }, []);

  useEffect(() => {
    const hdl = sceneHandlesRef.current;
    if (!hdl) return;
    const isLight = theme === 'light';
    hdl.scene.background = new THREE.Color(isLight ? 0xeef2f7 : 0x07090d);
    hdl.floorLight.visible = isLight;
    hdl.floorDark.visible = !isLight;
  }, [theme]);

  // 2. Load binary GLB, attach industrial bench/table & crisp CAD edge highlights
  useEffect(() => {
    const hdl = sceneHandlesRef.current;
    if (!hdl || !glbBuffer || !metadata) return;
    hdl.metadata = metadata;
    hdl.lastDieDrawFrac = -1;

    for (const r of hdl.nodes) {
      hdl.cadWorldGroup.remove(r.object);
    }
    hdl.nodes = [];
    while (hdl.benchGroup.children.length > 0) {
      hdl.benchGroup.remove(hdl.benchGroup.children[0]);
    }
    while (hdl.beamGroup.children.length > 0) {
      hdl.beamGroup.remove(hdl.beamGroup.children[0]);
    }
    hdl.beamCones = [];
    hdl.beamLines = [];
    hdl.particlesPoints = null;
    hdl.particleRoutes = [];
    if (hdl.waferPrintOverlay) hdl.cadWorldGroup.remove(hdl.waferPrintOverlay);
    if (hdl.dmdMaskPlane) hdl.cadWorldGroup.remove(hdl.dmdMaskPlane);
    if (hdl.alignLaser) hdl.cadWorldGroup.remove(hdl.alignLaser);
    if (hdl.focalGlow) hdl.cadWorldGroup.remove(hdl.focalGlow);

    // Place machine on its tier-appropriate industrial optical table / ESD bench / fab plinth
    const { group: benchBuilt, floorY } = buildMachineBenchGroup(metadata);
    hdl.benchGroup.add(benchBuilt);

    const maxSpan = Math.max(...metadata.bounding_box_mm, 500);
    const scaleF = Math.max(1.0, maxSpan / 1100);
    hdl.floorLight.position.set(0, floorY - 1.5, 0);
    hdl.floorLight.scale.set(scaleF, 1, scaleF);
    hdl.floorDark.position.set(0, floorY - 1.5, 0);
    hdl.floorDark.scale.set(scaleF, 1, scaleF);

    const loader = new GLTFLoader();
    loader.parse(glbBuffer.slice(0), '', (gltf) => {
      if (!sceneHandlesRef.current) return;
      const metaByName = new Map(metadata.parts.map((p) => [p.node_name, p]));
      const loadedNodes: NodeRecord[] = [];

      const rootChildren = [...gltf.scene.children];
      for (const child of rootChildren) {
        const partMeta =
          metaByName.get(child.name) ||
          metadata.parts.find((p) => child.name.startsWith(p.node_name)) || {
            node_name: child.name,
            name: child.name,
            subsystem: 'Structure',
            material: 'Al-6061',
            role: 'structure' as const,
            is_metal_housing: true,
            mass_kg: 1,
            cg_mm: [0, 0, 0] as [number, number, number],
            exploded_offset_mm: [0, 0, 0] as [number, number, number],
          };

        const matEntries: NodeRecord['materials'] = [];
        child.traverse((obj) => {
          const mesh = obj as THREE.Mesh;
          if (mesh.isMesh) {
            const origMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
            const stdMat =
              origMat instanceof THREE.MeshStandardMaterial
                ? origMat.clone()
                : new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.75, roughness: 0.3 });
            stdMat.side = THREE.DoubleSide;
            mesh.material = stdMat;
            matEntries.push({
              mat: stdMat,
              baseOpacity: stdMat.opacity ?? 1.0,
              baseTransparent: Boolean(stdMat.transparent || stdMat.opacity < 0.99),
            });

            // Subtle crisp CAD edge highlights on solid structural / stage / mount parts
            if (partMeta.is_metal_housing && partMeta.role !== 'hood' && mesh.geometry) {
              const edgesGeo = new THREE.EdgesGeometry(mesh.geometry, 35);
              const edgeMat = new THREE.LineBasicMaterial({
                color: 0x0f172a,
                transparent: true,
                opacity: 0.16,
              });
              const edgeLines = new THREE.LineSegments(edgesGeo, edgeMat);
              mesh.add(edgeLines);
            }
          }
        });

        hdl.cadWorldGroup.add(child);
        loadedNodes.push({
          object: child,
          meta: partMeta,
          basePos: child.position.clone(),
          materials: matEntries,
        });
      }
      hdl.nodes = loadedNodes;

      const wlCol = wavelengthHex(metadata.wavelength_nm);
      const routes: THREE.Vector3[][] = [];
      for (const poly of metadata.ray_polylines_mm) {
        if (poly.length < 2) continue;
        const vecs = poly.map(([x, y, z]) => new THREE.Vector3(x, y, z));
        routes.push(vecs);
        const geo = new THREE.BufferGeometry().setFromPoints(vecs);
        const lMat = new THREE.LineBasicMaterial({ color: wlCol, transparent: true, opacity: 0.72 });
        const line = new THREE.Line(geo, lMat);
        hdl.beamGroup.add(line);
        hdl.beamLines.push(line);
      }
      hdl.particleRoutes = routes;

      if (routes.length >= 3) {
        const nVerts = routes[0].length;
        for (let s = 0; s < nVerts - 1; s++) {
          const pA = new THREE.Vector3();
          const pB = new THREE.Vector3();
          for (const r of routes) {
            pA.add(r[Math.min(s, r.length - 1)]);
            pB.add(r[Math.min(s + 1, r.length - 1)]);
          }
          pA.divideScalar(routes.length);
          pB.divideScalar(routes.length);
          const segVec = new THREE.Vector3().subVectors(pB, pA);
          const len = segVec.length();
          if (len > 1.0) {
            let rA = 0.5;
            let rB = 0.5;
            for (const r of routes) {
              rA = Math.max(rA, r[Math.min(s, r.length - 1)].distanceTo(pA));
              rB = Math.max(rB, r[Math.min(s + 1, r.length - 1)].distanceTo(pB));
            }
            const cylGeo = new THREE.CylinderGeometry(Math.max(1.2, rB), Math.max(1.2, rA), len, 20, 1, true);
            const cylMat = new THREE.MeshBasicMaterial({
              color: wlCol,
              transparent: true,
              opacity: 0.16,
              depthWrite: false,
              side: THREE.DoubleSide,
            });
            const cyl = new THREE.Mesh(cylGeo, cylMat);
            const mid = new THREE.Vector3().addVectors(pA, pB).multiplyScalar(0.5);
            cyl.position.copy(mid);
            cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), segVec.clone().normalize());
            hdl.beamGroup.add(cyl);
            hdl.beamCones.push(cyl);
          }
        }
      }

      const nParticles = Math.max(48, routes.length * 6);
      const posArr = new Float32Array(nParticles * 3);
      const pGeo = new THREE.BufferGeometry();
      pGeo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
      const pMat = new THREE.PointsMaterial({
        color: 0x38bdf8,
        size: Math.max(4.0, Math.max(...metadata.bounding_box_mm) * 0.0085),
        transparent: true,
        opacity: 0.95,
        depthWrite: false,
      });
      const pts = new THREE.Points(pGeo, pMat);
      hdl.beamGroup.add(pts);
      hdl.particlesPoints = pts;

      const spotGeo = new THREE.CircleGeometry(Math.max(3.0, metadata.wafer_radius_mm * 0.12), 28);
      const spotMat = new THREE.MeshBasicMaterial({
        color: wlCol,
        transparent: true,
        opacity: 0.88,
        depthWrite: false,
      });
      const focalGlow = new THREE.Mesh(spotGeo, spotMat);
      focalGlow.position.set(0, 0, 0.45);
      hdl.cadWorldGroup.add(focalGlow);
      hdl.focalGlow = focalGlow;

      const optC = metadata.option_c_center_mm || [0, -35, 35];
      const alignPts = [
        new THREE.Vector3(optC[0], optC[1], Math.max(25, optC[2])),
        new THREE.Vector3(0, 0, 0.4),
      ];
      const alignLine = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(alignPts),
        new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.85 })
      );
      alignLine.visible = false;
      hdl.cadWorldGroup.add(alignLine);
      hdl.alignLaser = alignLine;

      const wCanvas = document.createElement('canvas');
      wCanvas.width = 512;
      wCanvas.height = 512;
      const wCtx = wCanvas.getContext('2d');
      const wTex = new THREE.CanvasTexture(wCanvas);
      wTex.colorSpace = THREE.SRGBColorSpace;
      const wGeo = new THREE.CircleGeometry(metadata.wafer_radius_mm * 0.96, 48);
      const wMat = new THREE.MeshBasicMaterial({
        map: wTex,
        transparent: true,
        opacity: 0.98,
        depthWrite: false,
      });
      const waferDisk = new THREE.Mesh(wGeo, wMat);
      waferDisk.position.set(0, 0, 0.25);
      hdl.cadWorldGroup.add(waferDisk);
      hdl.waferPrintOverlay = waferDisk;
      hdl.waferCanvas = wCanvas;
      hdl.waferCtx = wCtx;
      hdl.waferTex = wTex;

      const dmdPos = metadata.dmd_center_mm || [0, 0, 220];
      const dmdSpan = Math.max(24, Math.min(95, Math.max(...metadata.bounding_box_mm) * 0.085));
      const dGeo = new THREE.PlaneGeometry(dmdSpan, dmdSpan);
      const dMat = new THREE.MeshBasicMaterial({
        color: 0x7dd3fc,
        transparent: true,
        opacity: 0.0,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const dmdPlane = new THREE.Mesh(dGeo, dMat);
      dmdPlane.position.set(dmdPos[0], dmdPos[1], dmdPos[2] - 12);
      dmdPlane.visible = false;
      hdl.cadWorldGroup.add(dmdPlane);
      hdl.dmdMaskPlane = dmdPlane;

      const span = Math.max(...metadata.bounding_box_mm, 450);
      const c = metadata.center_mm;
      const worldTarget = new THREE.Vector3(c[0], c[2] - span * 0.06, -c[1]);
      hdl.controls.target.copy(worldTarget);
      hdl.camera.position.set(worldTarget.x + span * 1.15, worldTarget.y + span * 0.44, worldTarget.z + span * 1.15);
      hdl.controls.update();
    });
  }, [glbBuffer, metadata]);

  // 3. Apply Manual Camera Preset Lerp (Hero / Side / Back / Wafer / Optics / DMD)
  useEffect(() => {
    const hdl = sceneHandlesRef.current;
    const meta = hdl?.metadata;
    if (!hdl || !meta || cinematicCam) return;

    const span = Math.max(...meta.bounding_box_mm, 450);
    const c = meta.center_mm;
    const centerWorld = new THREE.Vector3(c[0], c[2] - span * 0.06, -c[1]);
    const waferWorld = new THREE.Vector3(0, 0, 0);
    const dmdC = meta.dmd_center_mm || [0, 0, 250];
    const dmdWorld = new THREE.Vector3(dmdC[0], dmdC[2], -dmdC[1]);

    if (cameraPreset === 'overview') {
      hdl.cameraLerpTarget = {
        pos: new THREE.Vector3(centerWorld.x + span * 1.12, centerWorld.y + span * 0.44, centerWorld.z + span * 1.12),
        target: centerWorld,
      };
    } else if (cameraPreset === 'side') {
      hdl.cameraLerpTarget = {
        pos: new THREE.Vector3(centerWorld.x + span * 1.35, centerWorld.y + span * 0.22, centerWorld.z),
        target: centerWorld,
      };
    } else if (cameraPreset === 'back') {
      hdl.cameraLerpTarget = {
        pos: new THREE.Vector3(centerWorld.x - span * 1.05, centerWorld.y + span * 0.42, centerWorld.z - span * 1.05),
        target: centerWorld,
      };
    } else if (cameraPreset === 'wafer') {
      const r = Math.max(25, meta.wafer_radius_mm);
      hdl.cameraLerpTarget = {
        pos: new THREE.Vector3(r * 2.5, r * 2.1, r * 2.6),
        target: waferWorld,
      };
    } else if (cameraPreset === 'optics') {
      hdl.cameraLerpTarget = {
        pos: new THREE.Vector3(span * 0.58, centerWorld.y + span * 0.14, span * 0.36),
        target: new THREE.Vector3(0, dmdWorld.y * 0.45, 0),
      };
    } else if (cameraPreset === 'dmd') {
      hdl.cameraLerpTarget = {
        pos: new THREE.Vector3(dmdWorld.x + span * 0.28, dmdWorld.y - span * 0.12, dmdWorld.z + span * 0.32),
        target: dmdWorld,
      };
    }
  }, [cameraPreset, cinematicCam]);

  // 4. Bind simulated design textures onto DMD Mask Plane & Wafer Die Array
  useEffect(() => {
    const hdl = sceneHandlesRef.current;
    if (!hdl || !audit) return;

    const maskB64 = runDilt && audit.images.dilt_mask_png ? audit.images.dilt_mask_png : audit.images.target_mask_png;
    const dieB64 = runDilt && audit.images.dilt_sem_png ? audit.images.dilt_sem_png : audit.images.raw_sem_png;

    if (maskB64 && hdl.dmdMaskPlane) {
      const img = new Image();
      img.onload = () => {
        if (!sceneHandlesRef.current?.dmdMaskPlane) return;
        const tex = new THREE.Texture(img);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.needsUpdate = true;
        const mat = sceneHandlesRef.current.dmdMaskPlane.material as THREE.MeshBasicMaterial;
        if (sceneHandlesRef.current.dmdTex) sceneHandlesRef.current.dmdTex.dispose();
        sceneHandlesRef.current.dmdTex = tex;
        mat.map = tex;
        mat.color.setHex(0xffffff);
        mat.needsUpdate = true;
      };
      img.src = `data:image/png;base64,${maskB64}`;
    }

    if (dieB64) {
      const dImg = new Image();
      dImg.onload = () => {
        if (!sceneHandlesRef.current) return;
        sceneHandlesRef.current.waferDieImg = dImg;
        sceneHandlesRef.current.lastDieDrawFrac = -1;
      };
      dImg.src = `data:image/png;base64,${dieB64}`;
    }
  }, [audit, runDilt]);

  return (
    <div className="relative h-full w-full">
      <div ref={containerRef} className="relative h-full w-full cursor-grab active:cursor-grabbing" />
    </div>
  );
};
