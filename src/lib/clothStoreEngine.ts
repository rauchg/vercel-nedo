import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import {
  createWorld,
  type BodyReadbackStream,
  type ClothBody,
  type GrabHandle,
  type World,
} from 'nedo-web-sim';
import {
  createGeometryFromCloth,
  createThreeBinding,
  createThreeSyncGroup,
  getWebGPUDevice,
  type ThreeBinding,
  type ThreeSyncGroup,
} from 'nedo-web-sim/three';
import { STORE_PRODUCTS, type StoreProduct } from './products';
import { buildSewnGarmentMesh, type SewnGarmentMesh } from './garmentBuilder';
import { createGarmentTextures } from './textileTextures';
import { createDarkStudioEnvironment } from './studioEnvironment';
import { getDeviceProfile } from './deviceProfile';
import { installSafariWebGpuPatch } from './safariWebGpuPatch';

interface GarmentInstance {
  readonly product: StoreProduct;
  readonly slotEl: HTMLElement;
  readonly body: ClothBody;
  readonly mesh: THREE.Mesh;
  readonly hanger: THREE.Mesh;
  readonly binding: ThreeBinding;
  readonly readback: BodyReadbackStream;
  readonly pinnedVertices: Uint32Array;
  readonly simTriangles: Uint32Array;
  readonly restPinPositions: Float32Array;
  readonly livePinPositions: Float32Array;
  readonly restSimPositions: Float32Array;
  readonly liveSimPositions: Float32Array;
  readonly forceBuffer: Float32Array;
  readonly vertexMass: Float32Array;
  readonly restCenter: [number, number];
  readonly halfWidth: number;
  readonly halfHeight: number;
  isVisible: boolean;
  forcesActive: boolean;
  lastTouchedAt: number;
}

interface FrontPickResult {
  garment: GarmentInstance;
  vertices: number[];
  weights: number[];
  hitZ: number;
}

interface WakeSample {
  x: number;
  y: number;
  vx: number;
  vy: number;
  t: number;
}

export interface StoreEngineCallbacks {
  onReady?(): void;
  onFallback(message: string): void;
}

// Target SI meters per garment stage (garments are ~0.72-0.80 m; extra margin reserves caption & sway clearance)
const STAGE_WORLD_W = 0.94;
const STAGE_WORLD_H = 0.94;
const CAMERA_FOV_DEG = 27;
const EARTH_GRAVITY_Y = -9.81;
const AIR_DRAG_RATE = 1.25; // s^-1, in addition to each fabric's internal damping

// Match NeDO's area weighting without building the solver's full topology twice.
function computeVertexMass(mesh: SewnGarmentMesh, density: number): Float32Array {
  const { simPositions, simTriangles } = mesh;
  const mass = new Float32Array(mesh.simVertexCount);
  const face = new THREE.Triangle();
  for (let i = 0; i < simTriangles.length; i += 3) {
    const a = simTriangles[i];
    const b = simTriangles[i + 1];
    const c = simTriangles[i + 2];
    face.a.fromArray(simPositions, 3 * a);
    face.b.fromArray(simPositions, 3 * b);
    face.c.fromArray(simPositions, 3 * c);
    const share = face.getArea() * density / 3;
    mass[a] += share;
    mass[b] += share;
    mass[c] += share;
  }
  return mass;
}

function createHangerGeometry(bar: SewnGarmentMesh['hangerBar']): THREE.BufferGeometry {
  const arms = new THREE.CatmullRomCurve3(bar.map((point) => new THREE.Vector3(...point)));
  const crown = arms.getPoint(0.5);
  const stem = new THREE.LineCurve3(crown, new THREE.Vector3(0, crown.y + 0.018, 0));
  return mergeGeometries([
    new THREE.TubeGeometry(arms, 28, 0.0021, 8),
    new THREE.TubeGeometry(stem, 1, 0.0018, 8),
  ]);
}

export class VercelClothStoreEngine {
  private readonly canvas: HTMLCanvasElement;
  private readonly gridEl: HTMLElement;
  private readonly slotMap: Map<string, HTMLElement>;
  private readonly callbacks: StoreEngineCallbacks;

  private renderer: WebGPURenderer | null = null;
  private envMap: THREE.Texture | null = null;
  private scene!: THREE.Scene;
  private camera!: THREE.PerspectiveCamera;
  private keyLight!: THREE.DirectionalLight;
  private rimLight!: THREE.DirectionalLight;
  private fillLight!: THREE.DirectionalLight;
  private cursorLight!: THREE.PointLight;
  private world: World | null = null;
  private syncGroup: ThreeSyncGroup | null = null;
  private visibilityObserver: IntersectionObserver | null = null;
  private gridResizeObserver: ResizeObserver | null = null;

  private readonly garments: GarmentInstance[] = [];
  private readonly hangerMaterial = new THREE.MeshLambertMaterial({
    color: 0x343434,
    depthWrite: false,
  });
  private worldPerPx = 0.0022;
  private docWidth = 1440;
  private docHeight = 900;
  private layoutCols = 3;
  private camZ = 5.6;
  private resizeTimer: number | null = null;

  private pointerWorldX = 0;
  private pointerWorldY = 0;
  private pointerInside = false;
  private smoothVelX = 0;
  private smoothVelY = 0;
  private lastPointerMoveAt = 0;
  private readonly wakeTrail: WakeSample[] = [];

  private hoveredGarment: GarmentInstance | null = null;
  private activeGrab: {
    garment: GarmentInstance;
    handle: GrabHandle;
    startAt: number;
    startZ: number;
    targetX: number;
    targetY: number;
    targetZ: number;
    desiredX: number;
    desiredY: number;
    pointerId: number;
  } | null = null;

  private breezeState = {
    active: false,
    startAt: 0,
    durationSec: 1.5,
    strength: 0.72,
  };

  // Passive scroll / native rubber-band bounce spring driving coherent bounded forces
  // (never teleports shoulder pins, keeping front/back layers penetration-free under aggressive scrolling)
  private prevScrollY = 0;
  private scrollWaveY = 0; // normalized bounce displacement [-1, 1]
  private scrollWaveVel = 0; // normalized velocity [-8, 8]
  private scrollSign = 1;

  private prevFrameAt = 0;
  private frameCounter = 0;
  private needsRender = true;
  private shadowDirty = true;
  private wasSimulating = false;
  private reducedWorkload = false;
  private maxTextureDimension2D = 4096;
  private isDisposed = false;
  private eventsBound = false;
  private openingTimer: number | null = null;

  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private readonly zZeroPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
  private readonly rayHit = new THREE.Vector3();

  constructor(
    canvas: HTMLCanvasElement,
    gridEl: HTMLElement,
    slotMap: Map<string, HTMLElement>,
    callbacks: StoreEngineCallbacks,
  ) {
    this.canvas = canvas;
    this.gridEl = gridEl;
    this.slotMap = slotMap;
    this.callbacks = callbacks;
  }

  async init(): Promise<void> {
    if (this.isDisposed) return;

    if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
      this.callbacks.onFallback(
        'Open this page in a browser with WebGPU enabled (Chrome, Edge, or Safari 26+).',
      );
      return;
    }

    this.updateCameraMetrics();
    const { mobile, webKit, reduced } = getDeviceProfile(navigator);
    this.reducedWorkload = reduced;
    const isCompactViewport = this.layoutCols <= 2;

    const renderer = new WebGPURenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      // NeDO's reduction shader needs 256 lanes even on compatibility adapters.
      requiredLimits: { maxComputeWorkgroupSizeX: 256, maxComputeInvocationsPerWorkgroup: 256 },
      ...(reduced ? { outputBufferType: THREE.UnsignedByteType } : {}),
    });
    renderer.setClearColor(0x000000, 1);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer = renderer;

    // Kick off 227 KB cloth weights fetch immediately in parallel with WebGPU renderer init
    const weightsPromise = fetch('./nedo-cloth-f16.nedw').then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.arrayBuffer();
    });

    try {
      await renderer.init();
    } catch {
      if (!this.isDisposed) {
        this.callbacks.onFallback(
          'Open this page in a browser with WebGPU enabled (Chrome, Edge, or Safari 26+).',
        );
      }
      return;
    }

    if (this.isDisposed) return;

    const gpuDevice = getWebGPUDevice(renderer);
    if (!gpuDevice) {
      this.callbacks.onFallback(
        'Open this page in a browser with WebGPU enabled (Chrome, Edge, or Safari 26+).',
      );
      return;
    }
    this.maxTextureDimension2D = gpuDevice.limits.maxTextureDimension2D;
    this.resizeDrawingBuffer(renderer);
    if (webKit) installSafariWebGpuPatch(gpuDevice);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x000000);

    // Avoid the half-float reflection cubemap on mobile.
    if (!mobile) {
      this.envMap = createDarkStudioEnvironment();
      this.scene.environment = this.envMap;
      this.scene.environmentIntensity = 0.72;
    }

    this.camera = new THREE.PerspectiveCamera(
      CAMERA_FOV_DEG,
      this.docWidth / Math.max(1, this.docHeight),
      0.1,
      40,
    );
    // Create lights BEFORE syncing camera so initial shadows aim at the grid center
    this.setupLighting(isCompactViewport || reduced ? 1024 : 2048, mobile);
    this.syncCameraToDocument();

    const weightsBuffer = await weightsPromise;
    if (this.isDisposed) return;

    const world = await createWorld({
      device: gpuDevice,
      backend: 'webgpu',
      precision: 'auto',
      weights: weightsBuffer,
      gravity: [0, EARTH_GRAVITY_Y, 0],
      fixedDt: reduced ? 1 / 180 : 1 / 240,
      maxSubsteps: reduced ? 2 : 4,
      overloadPolicy: 'drop',
      solverIterations: reduced ? 4 : 5,
      initialization: 'adaptive',
      contact: {
        dat: true,
        datGamma: 0.85,
        selfContact: true,
        refreshMode: 'dat-exact',
        queryRadius: 0.018,
        clothContactRadius: 0.0035,
        clothContactStiffness: 900,
        bodyContactRadius: 0.0035,
        bodyContactStiffness: 1100,
        // Exclude only shared vertices. Nearby faces still collide in a tight fold.
        filterRings: 1,
        restExclusionRadius: 0,
      },
      sleeping: {
        enabled: true,
        speedThreshold: 0.04,
        quietTime: 0.4,
      },
    });
    if (this.isDisposed) {
      world.dispose();
      return;
    }
    this.world = world;
    world.on('deviceLost', () => {
      if (!this.isDisposed) {
        this.callbacks.onFallback('The graphics device was reset. Reload the page to resume.');
      }
    });

    // Overlap async WGSL pipeline pre-compilation with synchronous mesh & texture prep
    const warmPromise = world.warmPipelines(['cloth', 'selfContact', 'skinning']);

    const scrollY = window.scrollY;
    const docCenterX = this.docWidth * 0.5;
    const bindings: ThreeBinding[] = [];

    const prepared = STORE_PRODUCTS.map((product, index) => {
      const slotEl = this.slotMap.get(product.id);
      if (!slotEl) return null;

      const stage = this.measureSlotStageWorld(slotEl, scrollY, docCenterX);
      // Keep garments at true SI dimensions; updateCameraMetrics() fits every aspect ratio via worldPerPx
      const widthM = product.widthMeters;
      const heightM = product.heightMeters;

      const sewn = buildSewnGarmentMesh({
        kind: product.pattern,
        widthMeters: widthM,
        heightMeters: heightM,
        center: [stage.centerX, stage.centerY, 0],
        label: product.name,
        compact: mobile,
      });

      const textures = createGarmentTextures(product, isCompactViewport, mobile);
      return {
        product,
        index,
        slotEl,
        centerX: stage.centerX,
        centerY: stage.centerY,
        widthM,
        heightM,
        sewn,
        textures,
      };
    });

    await warmPromise;
    if (this.isDisposed) return;

    for (const item of prepared) {
      if (!item) continue;
      const { product, index, slotEl, centerX, centerY, widthM, heightM, sewn, textures } = item;

      const colBit = 1 << (index % 16);
      const clothBody = world.addCloth({
        positions: sewn.simPositions,
        triangles: sewn.simTriangles,
        pinnedVertices: sewn.pinnedVertices,
        material: {
          ...product.material,
          dampingRate: AIR_DRAG_RATE + (product.material.dampingRate ?? 0),
        },
        solverGroup: index,
        selfContact: true,
        collisionGroup: colBit,
        collisionMask: colBit,
        label: product.id,
      });

      const geometry = createGeometryFromCloth(
        sewn.renderPositions,
        sewn.renderTriangles,
        sewn.renderUvs,
      );

      // Skip the extra clearcoat shader variant on mobile.
      const material =
        !mobile && product.visual.clearcoat && product.visual.clearcoat > 0
          ? new THREE.MeshPhysicalMaterial({
              map: textures.map,
              normalMap: textures.normalMap,
              normalScale: new THREE.Vector2(0.85, 0.85),
              roughnessMap: textures.roughnessMap,
              roughness: 1.0,
              metalness: 0.0,
              clearcoat: product.visual.clearcoat,
              clearcoatRoughness: product.visual.clearcoatRoughness ?? 0.5,
              side: THREE.DoubleSide,
            })
          : new THREE.MeshStandardMaterial({
              map: textures.map,
              normalMap: textures.normalMap,
              normalScale: new THREE.Vector2(0.85, 0.85),
              roughnessMap: textures.roughnessMap,
              roughness: 1.0,
              metalness: 0.0,
              side: THREE.DoubleSide,
            });

      const mesh = new THREE.Mesh(geometry, material);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      const hanger = new THREE.Mesh(createHangerGeometry(sewn.hangerBar), this.hangerMaterial);
      hanger.position.set(centerX, centerY, 0);
      // Draw the wire first without writing depth so even a fold behind it covers it.
      hanger.renderOrder = -1;
      this.scene.add(hanger, mesh);

      const binding = createThreeBinding({
        renderer,
        world,
        body: clothBody,
        mesh,
        renderToSim: sewn.renderToSim,
        syncNormals: true,
      });
      bindings.push(binding);

      const readback = clothBody.createReadbackStream({
        includeNormals: false,
        includeVelocities: false,
        ringSize: 3,
      });

      const restPinPositions = new Float32Array(sewn.pinnedVertices.length * 3);
      for (let k = 0; k < sewn.pinnedVertices.length; k++) {
        const vi = sewn.pinnedVertices[k];
        restPinPositions[k * 3] = sewn.simPositions[vi * 3];
        restPinPositions[k * 3 + 1] = sewn.simPositions[vi * 3 + 1];
        restPinPositions[k * 3 + 2] = sewn.simPositions[vi * 3 + 2];
      }

      this.garments.push({
        product,
        slotEl,
        body: clothBody,
        mesh,
        hanger,
        binding,
        readback,
        pinnedVertices: sewn.pinnedVertices,
        simTriangles: sewn.simTriangles,
        restPinPositions,
        livePinPositions: new Float32Array(restPinPositions),
        restSimPositions: new Float32Array(sewn.simPositions),
        liveSimPositions: new Float32Array(sewn.simPositions),
        forceBuffer: new Float32Array(sewn.simVertexCount * 3),
        vertexMass: computeVertexMass(sewn, product.material.density),
        restCenter: [centerX, centerY],
        halfWidth: widthM * 0.52,
        halfHeight: heightM * 0.55,
        isVisible: true,
        forcesActive: false,
        lastTouchedAt: 0,
      });
    }

    this.fitShadowFrustumToGarments();

    this.syncGroup = createThreeSyncGroup({
      renderer,
      world,
      bindings,
    });

    // Immediate first paint: on single-column mobile, simulate only above-the-fold garments first
    const viewportH = window.innerHeight;
    for (const g of this.garments) {
      const r = g.slotEl.getBoundingClientRect();
      const inInitialView = r.top < viewportH + 140 && r.bottom > -140;
      g.isVisible = inInitialView;
      if (!inInitialView) {
        g.body.setEnabled(false);
      }
    }

    renderer.render(this.scene, this.camera);
    this.syncGroup.stepAndSync(mobile ? 1 : 2);
    this.keyLight.shadow.needsUpdate = true;
    renderer.render(this.scene, this.camera);
    this.callbacks.onReady?.();
    for (const g of this.garments) {
      if (g.body.isEnabled) {
        g.readback.scheduleReadback();
      }
    }

    this.setupVisibilityObserver();
    this.bindEvents();

    // Subtle single opening draft so light visibly ripples across the hanging garments once
    this.openingTimer = window.setTimeout(() => {
      if (!this.isDisposed) {
        const now = performance.now();
        for (const g of this.garments) {
          if (!g.isVisible) continue;
          g.body.setEnabled(true);
          g.lastTouchedAt = now;
        }
        this.breezeState = {
          active: true,
          startAt: now,
          durationSec: 1.4,
          strength: 0.72,
        };
        this.world?.wakeAll();
        this.needsRender = true;
      }
    }, 300);

    const initNow = performance.now();
    this.prevScrollY = window.scrollY;
    for (const g of this.garments) {
      g.lastTouchedAt = initNow;
    }
    this.prevFrameAt = initNow;
    this.needsRender = true;
    renderer.setAnimationLoop((now: number) => this.tick(now));
  }

  private setupVisibilityObserver(): void {
    if (typeof IntersectionObserver === 'undefined') return;
    this.visibilityObserver = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const id = (entry.target as HTMLElement).dataset.productId;
          const g = this.garments.find((item) => item.product.id === id);
          if (!g) continue;
          const wasVisible = g.isVisible;
          g.isVisible = entry.isIntersecting;
          if (!g.isVisible && this.activeGrab?.garment !== g && g.body.isEnabled) {
            g.body.setEnabled(false);
          } else if (g.isVisible && !wasVisible) {
            g.body.setEnabled(true);
            g.body.wake();
            g.lastTouchedAt = performance.now();
            g.readback.scheduleReadback();
            this.needsRender = true;
            this.shadowDirty = true;
          }
        }
      },
      { rootMargin: '120px 0px' },
    );
    for (const g of this.garments) {
      this.visibilityObserver.observe(g.slotEl);
    }
  }

  private releaseActiveGrab(pointerId?: number): void {
    if (!this.activeGrab) return;
    if (pointerId !== undefined && this.activeGrab.pointerId !== pointerId) return;
    const pid = this.activeGrab.pointerId;
    this.activeGrab.handle.release();
    this.activeGrab = null;
    this.canvas.classList.remove('is-dragging');
    try {
      if (this.canvas.hasPointerCapture(pid)) {
        this.canvas.releasePointerCapture(pid);
      }
    } catch {
      // Ignore if pointer capture already ended
    }
  }

  private resetSingleGarment(g: GarmentInstance, now: number): void {
    g.body.setEnabled(true);
    g.body.clearForces();
    g.livePinPositions.set(g.restPinPositions);
    g.body.setPinTargets(g.pinnedVertices, g.livePinPositions);
    // Always pass current g.restSimPositions so post-reflow resets match translated pins
    g.body.reset(g.restSimPositions);
    g.liveSimPositions.set(g.restSimPositions);
    g.forcesActive = false;
    g.lastTouchedAt = now;
    g.body.wake();
    this.needsRender = true;
    this.shadowDirty = true;
  }

  resetAllGarments(): void {
    const now = performance.now();
    this.releaseActiveGrab();
    this.scrollWaveY = 0;
    this.scrollWaveVel = 0;

    for (const g of this.garments) {
      this.resetSingleGarment(g, now);
    }
    if (this.syncGroup) {
      for (let i = 0; i < 3; i++) {
        this.syncGroup.stepAndSync(4);
      }
    }
    if (this.keyLight) {
      this.keyLight.shadow.needsUpdate = true;
    }
    this.needsRender = true;
  }

  private setupLighting(shadowSize: number, mobile: boolean): void {
    const hemi = new THREE.HemisphereLight(0xdbe4f0, 0x040406, mobile ? 0.56 : 0.28);
    this.scene.add(hemi);

    // Sculptural top-left key light with high-res rotated PCF soft shadows
    this.keyLight = new THREE.DirectionalLight(0xffffff, mobile ? 2.45 : 2.25);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(shadowSize, shadowSize);
    this.keyLight.shadow.radius = 3.2;
    this.keyLight.shadow.bias = -0.00025;
    this.keyLight.shadow.normalBias = 0.0028;
    this.keyLight.shadow.autoUpdate = false;
    this.keyLight.shadow.needsUpdate = true;
    this.keyLight.shadow.camera.near = 0.2;
    this.keyLight.shadow.camera.far = 9.0;
    this.scene.add(this.keyLight);
    this.scene.add(this.keyLight.target);

    // Rear-right rim light carves luminous edges & moving folds out of #000000
    this.rimLight = new THREE.DirectionalLight(0xe4eeff, mobile ? 2.1 : 1.85);
    this.scene.add(this.rimLight);
    this.scene.add(this.rimLight.target);

    // Restrained front-right fill
    this.fillLight = new THREE.DirectionalLight(0xc7d2e0, mobile ? 0.65 : 0.42);
    this.scene.add(this.fillLight);
    this.scene.add(this.fillLight.target);

    // Use a soft range cutoff without inverse-distance spikes as folds approach the light.
    this.cursorLight = new THREE.PointLight(0xf8fafc, 0, 0.9, 0);
    this.cursorLight.position.z = 0.42;
    this.scene.add(this.cursorLight);
  }

  /**
   * Measures the usable cloth stage inside a product slot, strictly above its caption.
   */
  private measureSlotStagePx(slotEl: HTMLElement): {
    rect: DOMRect;
    stageW: number;
    stageH: number;
    stageCenterOffsetY: number;
  } {
    const rect = slotEl.getBoundingClientRect();
    const captionEl = slotEl.querySelector('.product-caption');
    const captionTopOffset = captionEl
      ? Math.max(80, captionEl.getBoundingClientRect().top - rect.top)
      : Math.max(80, rect.height - 32);
    const topPad = 10;
    const botPad = 14;
    const stageH = Math.max(80, captionTopOffset - topPad - botPad);
    const stageW = Math.max(80, rect.width - 12);
    const stageCenterOffsetY = topPad + stageH * 0.5;
    return { rect, stageW, stageH, stageCenterOffsetY };
  }

  private measureSlotStageWorld(
    slotEl: HTMLElement,
    scrollY: number,
    docCenterX: number,
  ): { centerX: number; centerY: number } {
    const { rect, stageCenterOffsetY } = this.measureSlotStagePx(slotEl);
    const centerX = (rect.left + rect.width * 0.5 - docCenterX) * this.worldPerPx;
    const centerY = -(rect.top + scrollY + stageCenterOffsetY) * this.worldPerPx;
    return { centerX, centerY };
  }

  private resizeDrawingBuffer(renderer: WebGPURenderer): void {
    // The canvas spans the entire feed. Limit the backing texture, not the CSS layout.
    const ratio = Math.min(
      window.devicePixelRatio || 1,
      this.reducedWorkload ? 1.5 : 2,
      this.maxTextureDimension2D / Math.max(this.docWidth, this.docHeight),
    );
    renderer.setDrawingBufferSize(this.docWidth, this.docHeight, ratio);
  }

  private updateCameraMetrics(): void {
    const gridRect = this.gridEl.getBoundingClientRect();
    const gridW = Math.max(240, gridRect.width);
    this.layoutCols = window.innerWidth <= 600 ? 1 : window.innerWidth <= 960 ? 2 : 3;

    // Derive worldPerPx from the tightest slot stage dimension (width or height above caption)
    // so garments never collide horizontally on narrow screens or overlap captions on short screens.
    const firstSlot = this.slotMap.values().next().value;
    if (firstSlot) {
      const { stageW, stageH } = this.measureSlotStagePx(firstSlot);
      this.worldPerPx = Math.max(STAGE_WORLD_W / stageW, STAGE_WORLD_H / stageH);
    } else {
      this.worldPerPx = (this.layoutCols * STAGE_WORLD_W) / gridW;
    }

    this.docWidth = Math.max(320, document.documentElement.clientWidth);
    this.docHeight = Math.max(window.innerHeight, document.documentElement.scrollHeight);
    const fovRad = THREE.MathUtils.degToRad(CAMERA_FOV_DEG);
    const visibleHeight = this.docHeight * this.worldPerPx;
    this.camZ = visibleHeight / (2 * Math.tan(fovRad * 0.5));
  }

  /**
   * Computes a tight orthographic shadow frustum enclosing all garments' world bounds
   * to maximize shadow texel density and eliminate sawtooth sleeve shadow aliasing.
   */
  private fitShadowFrustumToGarments(): void {
    if (!this.keyLight || this.garments.length === 0) return;

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const g of this.garments) {
      minX = Math.min(minX, g.restCenter[0] - g.halfWidth);
      maxX = Math.max(maxX, g.restCenter[0] + g.halfWidth);
      minY = Math.min(minY, g.restCenter[1] - g.halfHeight);
      maxY = Math.max(maxY, g.restCenter[1] + g.halfHeight);
    }

    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const pad = 0.22;

    this.keyLight.position.set(cx - 2.4, cy + 2.2, 2.4);
    this.keyLight.target.position.set(cx, cy, 0);
    this.keyLight.updateMatrixWorld();
    this.keyLight.target.updateMatrixWorld();

    const shadowCam = this.keyLight.shadow.camera;
    shadowCam.position.copy(this.keyLight.position);
    shadowCam.lookAt(this.keyLight.target.position);
    shadowCam.updateMatrixWorld(true);
    const invLightMat = shadowCam.matrixWorldInverse;

    let lMinX = Infinity;
    let lMaxX = -Infinity;
    let lMinY = Infinity;
    let lMaxY = -Infinity;
    let lMinZ = Infinity;
    let lMaxZ = -Infinity;
    const corner = new THREE.Vector3();

    for (const x of [minX - pad, maxX + pad]) {
      for (const y of [minY - pad, maxY + pad]) {
        for (const z of [-0.35, 0.35]) {
          corner.set(x, y, z).applyMatrix4(invLightMat);
          if (corner.x < lMinX) lMinX = corner.x;
          if (corner.x > lMaxX) lMaxX = corner.x;
          if (corner.y < lMinY) lMinY = corner.y;
          if (corner.y > lMaxY) lMaxY = corner.y;
          if (corner.z < lMinZ) lMinZ = corner.z;
          if (corner.z > lMaxZ) lMaxZ = corner.z;
        }
      }
    }

    shadowCam.left = lMinX;
    shadowCam.right = lMaxX;
    shadowCam.bottom = lMinY;
    shadowCam.top = lMaxY;
    shadowCam.near = Math.max(0.2, -lMaxZ - 0.5);
    shadowCam.far = Math.max(shadowCam.near + 1.0, -lMinZ + 0.5);
    shadowCam.updateProjectionMatrix();
    this.keyLight.shadow.needsUpdate = true;
    this.shadowDirty = true;
  }

  private syncCameraToDocument(): void {
    const camY = -this.docHeight * 0.5 * this.worldPerPx;
    this.camera.position.set(0, camY, this.camZ);
    this.camera.lookAt(0, camY, 0);
    this.camera.updateMatrixWorld();

    if (this.keyLight) {
      if (this.garments.length > 0) {
        this.fitShadowFrustumToGarments();
      } else {
        this.keyLight.position.set(-2.4, camY + 2.2, 2.4);
        this.keyLight.target.position.set(0, camY, 0);
        this.keyLight.target.updateMatrixWorld();
      }
    }
    if (this.rimLight) {
      this.rimLight.position.set(3.0, camY + 1.4, -1.65);
      this.rimLight.target.position.set(0, camY, 0);
      this.rimLight.target.updateMatrixWorld();
    }
    if (this.fillLight) {
      this.fillLight.position.set(2.2, camY - 1.2, 2.0);
      this.fillLight.target.position.set(0, camY, 0);
      this.fillLight.target.updateMatrixWorld();
    }
    this.needsRender = true;
  }

  private screenToStudioPlane(clientX: number, clientY: number): [number, number] {
    const rect = this.canvas.getBoundingClientRect();
    this.pointerNdc.x = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    this.pointerNdc.y = -((clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const hit = this.raycaster.ray.intersectPlane(this.zZeroPlane, this.rayHit);
    if (hit) return [hit.x, hit.y];
    return [this.pointerWorldX, this.pointerWorldY];
  }

  /**
   * Picks a single front-facing cloth triangle (`normal.z > 0`) and returns its 3-vertex
   * barycentric anchor so `body.grab()` never pinches both front and back skins together.
   */
  private pickFrontTriangleAnchor(
    wx: number,
    wy: number,
    maxDist: number,
  ): FrontPickResult | null {
    let bestHit: FrontPickResult | null = null;
    let bestHitZ = -Infinity;

    let fallbackHit: FrontPickResult | null = null;
    let fallbackDistSq = maxDist * maxDist;

    for (const g of this.garments) {
      if (
        Math.abs(wx - g.restCenter[0]) > g.halfWidth + 0.45 ||
        Math.abs(wy - g.restCenter[1]) > g.halfHeight + 0.45
      ) {
        continue;
      }

      const pos = g.liveSimPositions;
      const tris = g.simTriangles;
      const triCount = tris.length / 3;

      for (let t = 0; t < triCount; t++) {
        const i0 = tris[t * 3];
        const i1 = tris[t * 3 + 1];
        const i2 = tris[t * 3 + 2];

        const x0 = pos[i0 * 3];
        const y0 = pos[i0 * 3 + 1];
        const x1 = pos[i1 * 3];
        const y1 = pos[i1 * 3 + 1];
        const x2 = pos[i2 * 3];
        const y2 = pos[i2 * 3 + 1];

        // 2D signed area (= cross.z): strictly positive means front-facing (+Z normal)
        const area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (area2 <= 1e-7) continue;

        const invA = 1 / area2;
        const w0 = ((x1 - wx) * (y2 - wy) - (y1 - wy) * (x2 - wx)) * invA;
        const w1 = ((x2 - wx) * (y0 - wy) - (y2 - wy) * (x0 - wx)) * invA;
        const w2 = 1 - w0 - w1;

        const z0 = pos[i0 * 3 + 2];
        const z1 = pos[i1 * 3 + 2];
        const z2 = pos[i2 * 3 + 2];

        if (w0 >= -0.02 && w1 >= -0.02 && w2 >= -0.02) {
          const cw0 = Math.max(0, w0);
          const cw1 = Math.max(0, w1);
          const cw2 = Math.max(0, w2);
          const sum = cw0 + cw1 + cw2 || 1;
          const nw0 = cw0 / sum;
          const nw1 = cw1 / sum;
          const nw2 = cw2 / sum;
          const hitZ = nw0 * z0 + nw1 * z1 + nw2 * z2;
          if (hitZ > bestHitZ) {
            bestHitZ = hitZ;
            bestHit = {
              garment: g,
              vertices: [i0, i1, i2],
              weights: [nw0, nw1, nw2],
              hitZ,
            };
          }
        } else if (!bestHit) {
          const cx = (x0 + x1 + x2) / 3;
          const cy = (y0 + y1 + y2) / 3;
          const dSq = (cx - wx) * (cx - wx) + (cy - wy) * (cy - wy);
          if (dSq < fallbackDistSq) {
            fallbackDistSq = dSq;
            fallbackHit = {
              garment: g,
              vertices: [i0, i1, i2],
              weights: [1 / 3, 1 / 3, 1 / 3],
              hitZ: (z0 + z1 + z2) / 3,
            };
          }
        }
      }
    }

    const base = bestHit ?? fallbackHit;
    if (!base) return null;

    // Expand the 3-vertex front triangle to a 4-vertex front-layer patch (when a nearby
    // front-layer neighbor exists) so grab force spreads softly instead of spiking one triangle.
    const pos = base.garment.liveSimPositions;
    const tris = base.garment.simTriangles;
    const [a, b, c] = base.vertices;
    let extraVert = -1;
    let bestExtraDistSq = 0.08 * 0.08;
    const triCount = tris.length / 3;
    for (let t = 0; t < triCount; t++) {
      const i0 = tris[t * 3];
      const i1 = tris[t * 3 + 1];
      const i2 = tris[t * 3 + 2];
      const shared =
        (i0 === a || i0 === b || i0 === c ? 1 : 0) +
        (i1 === a || i1 === b || i1 === c ? 1 : 0) +
        (i2 === a || i2 === b || i2 === c ? 1 : 0);
      if (shared !== 2) continue;
      const cand =
        i0 !== a && i0 !== b && i0 !== c
          ? i0
          : i1 !== a && i1 !== b && i1 !== c
            ? i1
            : i2;
      // Only accept a vertex on the same front layer (never across the back skin)
      if (pos[cand * 3 + 2] < base.hitZ - 0.008) continue;
      const dx = pos[cand * 3] - wx;
      const dy = pos[cand * 3 + 1] - wy;
      const dSq = dx * dx + dy * dy;
      if (dSq < bestExtraDistSq) {
        bestExtraDistSq = dSq;
        extraVert = cand;
      }
    }

    if (extraVert !== -1) {
      return {
        garment: base.garment,
        vertices: [a, b, c, extraVert],
        weights: [
          base.weights[0] * 0.78,
          base.weights[1] * 0.78,
          base.weights[2] * 0.78,
          0.22,
        ],
        hitZ: base.hitZ,
      };
    }

    return base;
  }

  private setHoveredGarment(next: GarmentInstance | null): void {
    if (this.hoveredGarment === next) return;
    if (this.hoveredGarment) {
      this.hoveredGarment.slotEl.classList.remove('is-active');
    }
    this.hoveredGarment = next;
    if (next) {
      next.slotEl.classList.add('is-active');
      this.canvas.classList.add('is-hovering');
    } else {
      this.canvas.classList.remove('is-hovering');
    }
  }

  private bindEvents(): void {
    if (this.eventsBound) return;
    this.eventsBound = true;

    // Strictly passive scroll/wheel listeners so browser owns 100% of native scroll & rubber-band
    window.addEventListener('scroll', this.onScroll, { passive: true });
    window.addEventListener('wheel', this.onWheelPassive, { passive: true });
    window.addEventListener('resize', this.onResize, { passive: true });
    if (typeof ResizeObserver !== 'undefined') {
      this.gridResizeObserver = new ResizeObserver(() => this.onResize());
      this.gridResizeObserver.observe(this.gridEl);
    }
    this.canvas.addEventListener('pointermove', this.onPointerMove);
    this.canvas.addEventListener('pointerdown', this.onPointerDown);
    // Prevent touch-scrolling only while actively grabbing a garment
    this.canvas.addEventListener('touchmove', this.onCanvasTouchMove, { passive: false });
    this.canvas.addEventListener('lostpointercapture', this.onLostPointerCapture);
    window.addEventListener('pointerup', this.onPointerUp);
    window.addEventListener('pointercancel', this.onPointerUp);
    this.canvas.addEventListener('pointerleave', this.onPointerLeave);
    this.canvas.addEventListener('dblclick', this.onDoubleClick);
  }

  private readonly onCanvasTouchMove = (e: TouchEvent): void => {
    if (this.activeGrab) {
      e.preventDefault();
    }
  };

  private wakeGarmentsForScroll(now: number): void {
    for (const g of this.garments) {
      if (!g.isVisible) continue;
      if (!g.body.isEnabled) g.body.setEnabled(true);
      g.body.wake();
      g.lastTouchedAt = now;
    }
    this.needsRender = true;
  }

  private readonly onScroll = (): void => {
    const curY = window.scrollY;
    const dyPx = curY - this.prevScrollY;
    this.prevScrollY = curY;
    if (Math.abs(dyPx) < 0.5) return;

    const kick = Math.max(-2.6, Math.min(2.6, dyPx * 0.045));
    this.scrollWaveVel = Math.max(-7.5, Math.min(7.5, this.scrollWaveVel + kick));
    this.scrollSign = Math.sign(dyPx) || this.scrollSign;
    this.wakeGarmentsForScroll(performance.now());
  };

  private readonly onWheelPassive = (e: WheelEvent): void => {
    if (Math.abs(e.deltaY) < 1.5) return;
    const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
    const atTopOverscroll = window.scrollY <= 0 && e.deltaY < 0;
    const atBotOverscroll = window.scrollY >= maxScroll - 1 && e.deltaY > 0;
    if (!atTopOverscroll && !atBotOverscroll) return;

    // Immediate bounded energy injection into the scroll wave oscillator (never moves pins)
    const rawPx = e.deltaMode === 1 ? e.deltaY * 24 : e.deltaY;
    const absPx = Math.abs(rawPx);
    const dir = Math.sign(rawPx);
    const gain = Math.min(1.6, 0.7 + absPx / 50);
    const kick = dir * Math.min(75, absPx) * 0.036 * gain;

    this.scrollWaveVel = Math.max(-7.5, Math.min(7.5, this.scrollWaveVel + kick));
    this.scrollSign = dir;
    this.wakeGarmentsForScroll(performance.now());
  };

  private readonly onResize = (): void => {
    if (!this.renderer) return;
    this.updateCameraMetrics();
    this.resizeDrawingBuffer(this.renderer);
    this.camera.aspect = this.docWidth / Math.max(1, this.docHeight);
    this.camera.updateProjectionMatrix();
    this.syncCameraToDocument();

    // Always realign garments on any viewport width, height, or column change
    if (this.resizeTimer !== null) window.clearTimeout(this.resizeTimer);
    this.resizeTimer = window.setTimeout(() => {
      this.resizeTimer = null;
      if (!this.isDisposed) this.realignGarmentsToGrid();
    }, 90);
  };

  /**
   * Translates each garment's rest & live positions to its new DOM slot stage center
   * after any window width, height, or column-breakpoint resize.
   */
  private realignGarmentsToGrid(): void {
    this.releaseActiveGrab();
    this.updateCameraMetrics();
    if (this.renderer) {
      this.resizeDrawingBuffer(this.renderer);
      this.camera.aspect = this.docWidth / Math.max(1, this.docHeight);
      this.camera.updateProjectionMatrix();
    }
    const scrollY = window.scrollY;
    const docCenterX = this.docWidth * 0.5;
    const now = performance.now();

    for (const g of this.garments) {
      const { centerX: targetX, centerY: targetY } = this.measureSlotStageWorld(
        g.slotEl,
        scrollY,
        docCenterX,
      );
      const dx = targetX - g.restCenter[0];
      const dy = targetY - g.restCenter[1];
      if (Math.abs(dx) < 1e-4 && Math.abs(dy) < 1e-4) continue;

      g.restCenter[0] = targetX;
      g.restCenter[1] = targetY;
      g.hanger.position.set(targetX, targetY, 0);

      for (let i = 0; i < g.restSimPositions.length; i += 3) {
        g.restSimPositions[i] += dx;
        g.restSimPositions[i + 1] += dy;
      }
      for (let k = 0; k < g.restPinPositions.length; k += 3) {
        g.restPinPositions[k] += dx;
        g.restPinPositions[k + 1] += dy;
      }

      this.resetSingleGarment(g, now);
    }

    this.syncCameraToDocument();
    if (this.syncGroup) {
      this.syncGroup.stepAndSync(2);
    }
    this.needsRender = true;
  }

  /**
   * Clamps a grab target within a physically safe reach of the garment so dragging far
   * across the viewport cannot stretch triangles past NeDO's stable strain regime.
   */
  private clampGrabXY(g: GarmentInstance, wx: number, wy: number): [number, number] {
    const maxDx = g.halfWidth + 0.24;
    const maxDy = g.halfHeight + 0.24;
    const cx = Math.max(g.restCenter[0] - maxDx, Math.min(g.restCenter[0] + maxDx, wx));
    const cy = Math.max(g.restCenter[1] - maxDy, Math.min(g.restCenter[1] + maxDy, wy));
    return [cx, cy];
  }

  private readonly onPointerMove = (e: PointerEvent): void => {
    const now = performance.now();
    const [wx, wy] = this.screenToStudioPlane(e.clientX, e.clientY);

    if (this.activeGrab) {
      // Enforce single-pointer ownership so a second finger cannot hijack the active grab
      if (e.pointerId !== this.activeGrab.pointerId) return;
      const [cx, cy] = this.clampGrabXY(this.activeGrab.garment, wx, wy);
      this.activeGrab.desiredX = cx;
      this.activeGrab.desiredY = cy;
      this.activeGrab.garment.lastTouchedAt = now;
      this.activeGrab.garment.body.wake();
      this.pointerWorldX = wx;
      this.pointerWorldY = wy;
      this.pointerInside = true;
      this.needsRender = true;
      return;
    }

    if (this.pointerInside) {
      const dt = Math.max(0.004, Math.min(0.05, (now - this.lastPointerMoveAt) / 1000));
      const instVx = (wx - this.pointerWorldX) / dt;
      const instVy = (wy - this.pointerWorldY) / dt;
      this.smoothVelX = this.smoothVelX * 0.6 + instVx * 0.4;
      this.smoothVelY = this.smoothVelY * 0.6 + instVy * 0.4;
    } else {
      this.smoothVelX = 0;
      this.smoothVelY = 0;
    }

    this.pointerWorldX = wx;
    this.pointerWorldY = wy;
    this.pointerInside = true;
    this.lastPointerMoveAt = now;
    this.needsRender = true;

    this.wakeTrail.push({
      x: wx,
      y: wy,
      vx: this.smoothVelX,
      vy: this.smoothVelY,
      t: now,
    });
    if (this.wakeTrail.length > 5) {
      this.wakeTrail.shift();
    }

    const pick = this.pickFrontTriangleAnchor(wx, wy, 0.10);
    this.setHoveredGarment(pick ? pick.garment : null);
  };

  private readonly onPointerDown = (e: PointerEvent): void => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    if (this.activeGrab) return; // Single-pointer ownership

    const [wx, wy] = this.screenToStudioPlane(e.clientX, e.clientY);
    this.pointerWorldX = wx;
    this.pointerWorldY = wy;
    this.pointerInside = true;

    const pickRadius = e.pointerType === 'touch' ? 0.14 : 0.11;
    const pick = this.pickFrontTriangleAnchor(wx, wy, pickRadius);
    if (!pick) return;

    this.canvas.setPointerCapture(e.pointerId);
    this.canvas.classList.add('is-dragging');
    this.setHoveredGarment(pick.garment);

    pick.garment.body.setEnabled(true);
    pick.garment.body.clearForces();
    pick.garment.forcesActive = false;
    pick.garment.lastTouchedAt = performance.now();
    pick.garment.body.wake();

    const [cx, cy] = this.clampGrabXY(pick.garment, wx, wy);

    // Gentle front-layer patch grab (maxForce 2.6 N easily lifts 75% of garment without spiking triangles)
    const handle = pick.garment.body.grab(
      { vertices: pick.vertices, weights: pick.weights },
      [cx, cy, pick.hitZ],
      {
        stiffness: 85,
        maxForce: 2.6,
        damping: 1.4,
      },
    );

    this.activeGrab = {
      garment: pick.garment,
      handle,
      startAt: performance.now(),
      startZ: pick.hitZ,
      targetX: cx,
      targetY: cy,
      targetZ: pick.hitZ,
      desiredX: cx,
      desiredY: cy,
      pointerId: e.pointerId,
    };
    this.needsRender = true;
  };

  private readonly onPointerUp = (e: PointerEvent): void => {
    this.releaseActiveGrab(e.pointerId);
  };

  private readonly onLostPointerCapture = (e: PointerEvent): void => {
    this.releaseActiveGrab(e.pointerId);
  };

  private readonly onPointerLeave = (): void => {
    this.pointerInside = false;
    this.smoothVelX = 0;
    this.smoothVelY = 0;
    this.needsRender = true;
    if (!this.activeGrab) {
      this.setHoveredGarment(null);
    }
  };

  private readonly onDoubleClick = (e: MouseEvent): void => {
    const [wx, wy] = this.screenToStudioPlane(e.clientX, e.clientY);
    const pick = this.pickFrontTriangleAnchor(wx, wy, 0.15);
    if (!pick) return;
    this.resetSingleGarment(pick.garment, performance.now());
  };

  /**
   * Detects non-finite coordinates, runaway spikes, or extreme triangle-edge strain (> 2.6x rest)
   * on the latest CPU readback snapshot and cleanly resets the affected garment if corrupted.
   */
  private checkFiniteAndRecover(g: GarmentInstance, now: number): void {
    const pos = g.liveSimPositions;
    const rest = g.restSimPositions;
    const maxDx = g.halfWidth + 0.65;
    const maxDy = g.halfHeight + 0.65;
    const cx = g.restCenter[0];
    const cy = g.restCenter[1];

    // 1. Finite & bounding-box sanity pass across all vertices
    for (let i = 0; i < pos.length; i += 3) {
      const x = pos[i];
      const y = pos[i + 1];
      const z = pos[i + 2];
      if (
        !Number.isFinite(x) ||
        !Number.isFinite(y) ||
        !Number.isFinite(z) ||
        Math.abs(x - cx) > maxDx ||
        Math.abs(y - cy) > maxDy ||
        Math.abs(z) > 0.72
      ) {
        if (this.activeGrab?.garment === g) this.releaseActiveGrab();
        this.resetSingleGarment(g, now);
        return;
      }
    }

    // 2. Strided triangle edge-strain check: woven cloth cannot physically stretch > 2.6x rest
    const tris = g.simTriangles;
    const triCount = tris.length / 3;
    const stride = Math.max(1, Math.floor(triCount / 90));
    const maxStrainSq = 2.6 * 2.6;
    for (let t = 0; t < triCount; t += stride) {
      const i0 = tris[t * 3] * 3;
      const i1 = tris[t * 3 + 1] * 3;
      const rdx = rest[i1] - rest[i0];
      const rdy = rest[i1 + 1] - rest[i0 + 1];
      const rdz = rest[i1 + 2] - rest[i0 + 2];
      const restSq = rdx * rdx + rdy * rdy + rdz * rdz;
      if (restSq < 1e-6) continue;

      const ldx = pos[i1] - pos[i0];
      const ldy = pos[i1 + 1] - pos[i0 + 1];
      const ldz = pos[i1 + 2] - pos[i0 + 2];
      const liveSq = ldx * ldx + ldy * ldy + ldz * ldz;
      if (liveSq > restSq * maxStrainSq) {
        if (this.activeGrab?.garment === g) this.releaseActiveGrab();
        this.resetSingleGarment(g, now);
        return;
      }
    }
  }

  private applyPerturbationForces(now: number): void {
    while (this.wakeTrail.length > 0 && now - this.wakeTrail[0].t > 140) {
      this.wakeTrail.shift();
    }

    const idleMs = now - this.lastPointerMoveAt;
    const hoverActive =
      this.pointerInside && !this.activeGrab && idleMs < 240 && this.wakeTrail.length > 0;
    const hoverFade = hoverActive ? Math.max(0, 1 - Math.max(0, idleMs - 60) / 180) : 0;

    let breezeProgress = -1;
    if (this.breezeState.active) {
      const elapsed = (now - this.breezeState.startAt) / 1000;
      if (elapsed >= this.breezeState.durationSec) {
        this.breezeState.active = false;
      } else {
        breezeProgress = elapsed / this.breezeState.durationSec;
      }
    }

    const sigma = 0.095;
    const invTwoSigmaSq = 1 / (2 * sigma * sigma);
    const outerRadiusSq = (sigma * 3.0) ** 2;
    const breezeFront = breezeProgress >= 0 ? -2.0 + breezeProgress * 5.2 : 0;
    const hasScrollWave =
      Math.abs(this.scrollWaveY) > 0.015 || Math.abs(this.scrollWaveVel) > 0.08;
    // Let a flick billow the fabric, but keep at least half its weight pulling down.
    const lift = -3.5 * this.scrollWaveY - 0.9 * this.scrollWaveVel;
    const vertWave = THREE.MathUtils.clamp(lift, -8.5, -EARTH_GRAVITY_Y * 0.5);
    const depthWave = THREE.MathUtils.clamp(1.8 * this.scrollWaveVel + 2 * this.scrollWaveY, -9, 9);

    for (let gIdx = 0; gIdx < this.garments.length; gIdx++) {
      const g = this.garments[gIdx];
      if (!g.isVisible || (this.activeGrab && this.activeGrab.garment === g)) {
        continue;
      }

      const nearCursor =
        hoverActive &&
        Math.abs(this.pointerWorldX - g.restCenter[0]) <= g.halfWidth + 0.35 &&
        Math.abs(this.pointerWorldY - g.restCenter[1]) <= g.halfHeight + 0.35;

      const hasBreeze = breezeProgress >= 0;

      if (!nearCursor && !hasBreeze && !hasScrollWave) {
        if (g.forcesActive) {
          g.body.clearForces();
          g.forcesActive = false;
        }
        continue;
      }

      const pos = g.liveSimPositions;
      const forces = g.forceBuffer;
      const vCount = g.body.vertexCount;
      const response = g.product.hoverResponse;
      const topY = g.restCenter[1] + g.halfHeight;
      const invH = 1 / Math.max(0.1, g.halfHeight * 2);
      const swayPhase = (gIdx % 3 - 1) * 0.55 + (gIdx >= 3 ? 0.35 : -0.2);
      const swayWave = depthWave * 0.45 * (swayPhase + this.scrollSign * 0.35);
      let anyForce = false;

      for (let i = 0; i < vCount; i++) {
        const i3 = i * 3;
        const vx = pos[i3];
        const vy = pos[i3 + 1];
        let ax = 0;
        let ay = 0;
        let az = 0;

        if (nearCursor) {
          const sampleCount = this.wakeTrail.length;
          for (let s = 0; s < sampleCount; s++) {
            const sample = this.wakeTrail[s];
            const ageWeight = (1 - (now - sample.t) / 145) * hoverFade;
            if (ageWeight <= 0) continue;

            const dx = vx - sample.x;
            const dy = vy - sample.y;
            const dSq = dx * dx + dy * dy;
            if (dSq > outerRadiusSq) continue;

            const speed = Math.hypot(sample.vx, sample.vy);
            if (speed < 0.02) continue;
            const speedGain = Math.min(1.25, 0.14 + speed * 0.36);
            const gauss = Math.exp(-dSq * invTwoSigmaSq);
            const w = (ageWeight / sampleCount) * speedGain;

            const r2 = dSq * invTwoSigmaSq;
            az += (-9.5 + 3.5 * r2) * gauss * w;

            const invS = 1 / speed;
            const brush = Math.min(7.5, speed * 2.5) * gauss * (ageWeight / sampleCount);
            ax += sample.vx * invS * brush;
            ay += sample.vy * invS * brush * 0.45;
          }
        }

        if (hasBreeze) {
          const distFront = vx - breezeFront;
          const env = Math.exp(-(distFront * distFront) / (2 * 0.36 * 0.36));
          if (env > 0.01) {
            const fade = Math.sin(breezeProgress * Math.PI);
            const swirl = Math.sin(vy * 5.5 + breezeProgress * 7.0);
            const amp = this.breezeState.strength * env * fade;
            ax += (9.0 + 2.8 * swirl) * amp;
            az += 11.5 * Math.cos(vy * 4.2 + distFront * 3.5) * amp;
          }
        }

        ax *= response;
        ay *= response;
        az *= response;

        // Scroll is an acceleration of the whole support, independent of fabric weight.
        if (hasScrollWave) {
          const dropFrac = Math.max(0, Math.min(1, (topY - vy) * invH));
          // Smoothstep ramp keeps shoulder attachment completely stress-free
          const weight = dropFrac * dropFrac * (3 - 2 * dropFrac);
          const relX = Math.max(-1, Math.min(1, (vx - g.restCenter[0]) / Math.max(0.1, g.halfWidth)));

          ay += vertWave * weight;
          az += depthWave * (0.65 + 0.35 * Math.cos(relX * Math.PI * 0.85)) * weight;
          ax += (swayWave + relX * Math.abs(depthWave) * 0.28) * weight;
        }

        if (ax !== 0 || ay !== 0 || az !== 0) {
          const m = g.vertexMass[i];
          forces[i3] = ax * m;
          forces[i3 + 1] = ay * m;
          forces[i3 + 2] = az * m;
          anyForce = true;
        } else {
          forces[i3] = 0;
          forces[i3 + 1] = 0;
          forces[i3 + 2] = 0;
        }
      }

      if (anyForce) {
        if (!g.body.isEnabled) g.body.setEnabled(true);
        g.body.wake();
        g.body.setExternalForces(forces);
        g.forcesActive = true;
        g.lastTouchedAt = now;
      } else if (g.forcesActive) {
        g.body.clearForces();
        g.forcesActive = false;
      }
    }
  }

  /**
   * Advances the zero-delay damped scroll-bounce oscillator (strictly bounded, never teleports pins).
   */
  private updatePassiveBounceInertia(dt: number): void {
    const active = Math.abs(this.scrollWaveY) > 1e-3 || Math.abs(this.scrollWaveVel) > 1e-2;
    if (!active) return;

    const stiffness = 76;
    const damping = 7.8;
    const acc = -stiffness * this.scrollWaveY - damping * this.scrollWaveVel;
    this.scrollWaveVel = Math.max(-7.5, Math.min(7.5, this.scrollWaveVel + acc * dt));
    const nextY = this.scrollWaveY + this.scrollWaveVel * dt;
    this.scrollWaveY = THREE.MathUtils.clamp(nextY, -1, 1);
    // Momentum events at the end of travel must not keep driving a stationary support.
    if (this.scrollWaveY !== nextY) this.scrollWaveVel = 0;

    if (Math.abs(this.scrollWaveY) < 0.008 && Math.abs(this.scrollWaveVel) < 0.05) {
      this.scrollWaveY = 0;
      this.scrollWaveVel = 0;
    }
  }

  private updateCursorLight(dt: number): void {
    const light = this.cursorLight;
    // Match the previous hover brightness at the resting cloth plane, even during a grab.
    const intensity = this.pointerInside ? 5 : 0;
    if (!light.intensity && !intensity) return;
    if (!light.intensity) light.position.set(this.pointerWorldX, this.pointerWorldY, light.position.z);

    const dx = this.pointerWorldX - light.position.x;
    const dy = this.pointerWorldY - light.position.y;
    const settled = Math.abs(intensity - light.intensity) < 0.005 && Math.hypot(dx, dy) < 0.002;
    if (settled && light.intensity === intensity) return;
    const follow = 1 - Math.exp(-26 * dt);
    light.position.x += dx * follow;
    light.position.y += dy * follow;
    light.intensity = settled ? intensity : THREE.MathUtils.damp(light.intensity, intensity, 10, dt);
    this.needsRender = true;
  }

  private tick(now: number): void {
    if (this.isDisposed || !this.renderer || !this.syncGroup) return;

    const dt = Math.min(0.035, Math.max(0.001, (now - this.prevFrameAt) / 1000));
    this.prevFrameAt = now;
    this.frameCounter++;

    this.updatePassiveBounceInertia(dt);

    // Smoothly slew-limit active grab target so rapid cursor flicks never shock the solver
    if (this.activeGrab) {
      const elapsed = (now - this.activeGrab.startAt) / 1000;
      const pullEase = Math.min(1, elapsed / 0.20);
      const desiredZ = this.activeGrab.startZ + pullEase * 0.14;
      const alpha = 1 - Math.exp(-20 * dt);
      this.activeGrab.targetX += (this.activeGrab.desiredX - this.activeGrab.targetX) * alpha;
      this.activeGrab.targetY += (this.activeGrab.desiredY - this.activeGrab.targetY) * alpha;
      this.activeGrab.targetZ += (desiredZ - this.activeGrab.targetZ) * alpha;
      this.activeGrab.handle.setTarget([
        this.activeGrab.targetX,
        this.activeGrab.targetY,
        this.activeGrab.targetZ,
      ]);
      this.activeGrab.garment.lastTouchedAt = now;
      this.activeGrab.garment.body.wake();
    }

    for (const g of this.garments) {
      if (g.body.isEnabled && g.readback.consumeLatest(g.liveSimPositions)) {
        this.checkFiniteAndRecover(g, now);
      }
    }

    this.updateCursorLight(dt);
    this.applyPerturbationForces(now);

    // A slow device can still be mid-swing after several wall-clock seconds.
    let enabledCount = 0;
    for (const g of this.garments) {
      const isGrabbed = this.activeGrab?.garment === g;
      if (isGrabbed) {
        g.lastTouchedAt = now;
      }
      const quietMs = now - g.lastTouchedAt;
      const shouldDisable =
        g.body.isEnabled &&
        !isGrabbed &&
        !g.forcesActive &&
        !this.breezeState.active &&
        (!g.isVisible || (g.body.isSleeping && quietMs > 600));
      if (shouldDisable) {
        g.body.setEnabled(false);
      }
      if (g.body.isEnabled) {
        enabledCount++;
      }
    }

    if (enabledCount > 0) {
      const substeps = this.syncGroup.advanceAndSync(dt);
      if (substeps > 0) {
        // Keep self-shadows aligned with the folds even after the pointer releases.
        this.shadowDirty = true;
        this.needsRender = true;
        this.wasSimulating = true;

        const throttleHit = this.frameCounter % 3 === 0;
        for (const g of this.garments) {
          if (!g.body.isEnabled) continue;
          const isGrabbed = this.activeGrab?.garment === g;
          if (isGrabbed || throttleHit) {
            g.readback.scheduleReadback();
          }
        }
      }
    } else if (this.wasSimulating) {
      // One final crisp shadow + frame pass right as garments settle to sleep
      this.shadowDirty = true;
      this.needsRender = true;
      this.wasSimulating = false;
    }

    // Render-on-demand: zero GPU render passes when settled & idle
    if (this.needsRender) {
      if (this.shadowDirty && this.keyLight) {
        this.keyLight.shadow.needsUpdate = true;
        this.shadowDirty = false;
      }
      this.renderer.render(this.scene, this.camera);
      this.needsRender = false;
    }
  }

  dispose(): void {
    this.isDisposed = true;
    if (this.openingTimer !== null) {
      window.clearTimeout(this.openingTimer);
      this.openingTimer = null;
    }
    if (this.resizeTimer !== null) {
      window.clearTimeout(this.resizeTimer);
      this.resizeTimer = null;
    }
    this.visibilityObserver?.disconnect();
    this.visibilityObserver = null;
    this.gridResizeObserver?.disconnect();
    this.gridResizeObserver = null;
    this.releaseActiveGrab();

    if (this.eventsBound) {
      window.removeEventListener('scroll', this.onScroll);
      window.removeEventListener('wheel', this.onWheelPassive);
      window.removeEventListener('resize', this.onResize);
      window.removeEventListener('pointerup', this.onPointerUp);
      window.removeEventListener('pointercancel', this.onPointerUp);
      this.canvas.removeEventListener('pointermove', this.onPointerMove);
      this.canvas.removeEventListener('pointerdown', this.onPointerDown);
      this.canvas.removeEventListener('touchmove', this.onCanvasTouchMove);
      this.canvas.removeEventListener('lostpointercapture', this.onLostPointerCapture);
      this.canvas.removeEventListener('pointerleave', this.onPointerLeave);
      this.canvas.removeEventListener('dblclick', this.onDoubleClick);
      this.eventsBound = false;
    }

    if (this.renderer) {
      this.renderer.setAnimationLoop(null);
    }
    for (const g of this.garments) {
      g.readback.dispose();
      g.binding.dispose();
      g.hanger.geometry.dispose();
    }
    this.hangerMaterial.dispose();
    this.garments.length = 0;
    this.syncGroup?.dispose();
    this.syncGroup = null;
    this.world?.dispose();
    this.world = null;
    this.envMap?.dispose();
    this.envMap = null;
  }
}
