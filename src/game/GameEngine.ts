import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { AssetManager } from './assets/AssetManager';
import { createWorldMaterials } from './materials';
import { CollisionWorld, groundHeightAt, PLAYABLE_BOUNDS } from './physics';
import { RobotCharacter } from './RobotCharacter';
import { RobotCharacterLegacy } from './RobotCharacterLegacy';
import { SoundEffects } from './sound';
import {
  CHECKPOINT_LABELS,
  clearSavedGame,
  createInitialProgress,
  LEVEL_LABELS,
  loadSavedGame,
  loadSettings,
  saveSettings,
  writeSavedGame,
} from './storage';
import type {
  CheckpointId,
  EndingChoice,
  GameHudState,
  GamePhase,
  GameSettings,
  InteractableTarget,
  IntroSubtitle,
  LevelId,
  QuestProgress,
  TimeState,
  TutorialHudState,
  TutorialStepId,
} from './types';
import { StoryGameplaySystem, type MagneticObjectEntry } from './world/StoryGameplaySystem';
import { MapSystem } from './MapSystem';
import { buildAbandonedWorld } from './WorldBuilder';

// Pre-allocated math helpers for zero GC pressure in the render loop
const _forward = new THREE.Vector3();
const _right = new THREE.Vector3();
const _moveDir = new THREE.Vector3();
const _lookTarget = new THREE.Vector3();
const _desiredCamPos = new THREE.Vector3();
const _currentCamPos = new THREE.Vector3();
const _currentLookTarget = new THREE.Vector3();
const _probePos = new THREE.Vector3();
const _chestOrigin = new THREE.Vector3();
const _magnetHoldPos = new THREE.Vector3();
const _cinPos = new THREE.Vector3();
const _cinLook = new THREE.Vector3();

const _presentSkyColor = new THREE.Color(0x637d8c);
const _pastSkyColor = new THREE.Color(0x7c664e);
const _originSkyColor = new THREE.Color(0x3a5266);
const _restoreSkyColor = new THREE.Color(0x76b8cf);
const _destroySkyColor = new THREE.Color(0x8e9d7d);
const _presentSunColor = new THREE.Color(0xffdfb0);
const _pastSunColor = new THREE.Color(0xffc978);
const _presentRimColor = new THREE.Color(0x63d8ff);
const _pastRimColor = new THREE.Color(0xffaa4c);

const INTRO_SLIDES: Omit<IntroSubtitle, 'index' | 'total'>[] = [
  {
    speaker: 'System Archive · Cycle 4,108',
    heading: 'Awakening in Silence',
    body: 'After the automated cities went dark, tiny maintenance unit R-07 boots alone inside a silent industrial shelf.',
  },
  {
    speaker: 'Fractured Northern Broadcast',
    heading: 'The Final Directive',
    body: 'A faint signal pulses from the colossal spire beyond the chasm: "REACH THE ORIGIN. RESTORE THE WORLD."',
  },
  {
    speaker: 'Recovered Memory Fragment',
    heading: 'Why Did Everything Stop?',
    body: 'Central AI purged small, seemingly insignificant systems for efficiency. Perhaps repairing small things holds the key.',
  },
];

const LOADING_MESSAGES = [
  'Restoring memory...',
  'Reconstructing timeline...',
  'Searching for the Origin...',
];

const TUTORIAL_ORDER: TutorialStepId[] = [
  'look',
  'move',
  'jump',
  'interact',
  'chrono',
  'pause',
];

const LEVEL_BANNERS: Record<LevelId, { title: string; subtitle: string }> = {
  level1: { title: 'LEVEL 1 · THE AWAKENING', subtitle: 'Abandoned Maintenance Facility' },
  level2: { title: 'LEVEL 2 · THE FORGOTTEN RAILWAY', subtitle: 'Sector 4 Freight Corridor' },
  level3: { title: 'LEVEL 3 · SUBSTATION 02', subtitle: 'Auxiliary Power Distribution' },
  level4: { title: 'LEVEL 4 · THE ORIGIN', subtitle: 'Central AI Chamber' },
};

const CHECKPOINT_SPAWNS: Record<
  CheckpointId,
  { x: number; z: number; yaw: number; camYaw: number }
> = {
  awakening: { x: 0, z: 18, yaw: Math.PI, camYaw: 0 },
  railway: { x: -2.5, z: 3.4, yaw: Math.PI, camYaw: 0 },
  substation: { x: -15.2, z: -15.5, yaw: Math.PI * 0.5, camYaw: Math.PI * 0.5 },
  origin_gate: { x: 0, z: -47.5, yaw: Math.PI, camYaw: 0 },
  origin_chamber: { x: 0, z: -93.0, yaw: Math.PI, camYaw: 0 },
};

function isRendererSoftwareWebGL(renderer: THREE.WebGLRenderer): boolean {
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
}

function createRendererWithFallback(): THREE.WebGLRenderer {
  const attempts: THREE.WebGLRendererParameters[] = [
    { antialias: true, powerPreference: 'high-performance' },
    { antialias: false, powerPreference: 'default', failIfMajorPerformanceCaveat: false },
    { antialias: false, failIfMajorPerformanceCaveat: false },
  ];
  let lastError: unknown;
  for (const params of attempts) {
    try {
      return new THREE.WebGLRenderer(params);
    } catch (err) {
      lastError = err;
    }
  }
  const reason = lastError instanceof Error ? lastError.message : 'WebGL context creation failed';
  throw new Error(`WebGL is unavailable in this browser environment (${reason}).`);
}

function shortestAngleDiff(current: number, target: number): number {
  let diff = (target - current) % (Math.PI * 2);
  if (diff > Math.PI) diff -= Math.PI * 2;
  if (diff < -Math.PI) diff += Math.PI * 2;
  return diff;
}

export class GameEngine {
  private readonly container: HTMLElement;
  private readonly onHudUpdate: (state: GameHudState) => void;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly isSoftwareGl: boolean;
  private readonly materials: ReturnType<typeof createWorldMaterials>;
  private readonly assetManager = new AssetManager();
  private readonly collisions = new CollisionWorld();
  private readonly robot: RobotCharacter | RobotCharacterLegacy;
  private readonly world: ReturnType<typeof buildAbandonedWorld>;
  private readonly storySystem: StoryGameplaySystem;
  private readonly mapSystem = new MapSystem();
  private readonly discoveredMapIds = new Set<string>();
  private readonly allInteractables: InteractableTarget[] = [];
  private readonly sound = new SoundEffects();
  private readonly clock = new THREE.Clock();
  private readonly envRT?: THREE.WebGLRenderTarget;

  private sunLight!: THREE.DirectionalLight;
  private rimLight!: THREE.DirectionalLight;

  private frameId = 0;
  private disposed = false;

  // Input state
  private readonly keys: Record<string, boolean> = {};
  private pointerLocked = false;
  private mapOpen = false;
  private suppressNextUnlockPause = false;
  private isDragging = false;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private hasInteractedOnce = false;
  private touchMoveX = 0;
  private touchMoveY = 0;
  private cameraTouchId: number | null = null;
  private lastTouchX = 0;
  private lastTouchY = 0;
  private touchDeviceDetected =
    typeof window !== 'undefined' &&
    ('ontouchstart' in window ||
      navigator.maxTouchPoints > 0 ||
      window.matchMedia?.('(pointer: coarse)').matches ||
      window.innerWidth < 768 ||
      (window.innerWidth <= 960 && window.innerHeight <= 520));

  // Game Flow & Narrative State
  private phase: GamePhase = 'menu';
  private previousActivePhase: 'tutorial' | 'gameplay' = 'tutorial';
  private settings: GameSettings = loadSettings();
  private progress: QuestProgress = createInitialProgress();
  private timeState: TimeState = 'present';
  private chronoBlend = 0; // 0 = present, 1 = past
  private chronoCooldown = 0;
  private checkpoint: CheckpointId = 'awakening';
  private completedEndings: EndingChoice[] = [];
  private endingChoice: EndingChoice | null = null;
  private endingCompleted = false;
  private playTimeSeconds = 0;

  // Loading & Intro timers
  private loadingProgress = 0;
  private loadingAssetsDone = false;
  private loadingTargetPhase: 'intro' | 'resume' = 'intro';
  private introIndex = 0;
  private introSlideTimer = 0;

  // Tutorial progress trackers
  private tutorialStepIndex = 0;
  private tutLookAccum = 0;
  private tutMoveAccum = 0;
  private tutJumped = false;
  private tutInteracted = false;
  private tutChronoUsed = false;
  private tutPauseTested = false;

  // Magnetic carry state
  private carriedMagnetObj: MagneticObjectEntry | null = null;
  private nearbyMagnetObj: MagneticObjectEntry | null = null;

  // Player physics state
  private readonly playerPos = new THREE.Vector3(0, groundHeightAt(0, 18) + 0.35, 18);
  private readonly playerVel = new THREE.Vector3(0, 0, 0);
  private playerYaw = Math.PI;
  private isGrounded = true;
  private coyoteTimer = 0;
  private jumpQueued = false;
  private outOfBounds = false;

  // Camera state
  private camYaw = 0;
  private camPitch = 0.34;
  private readonly camDist = 5.6;

  // Level & Cinematic progression
  private currentLevelId: LevelId = 'level1';
  private levelBanner: { title: string; subtitle: string } | null = null;
  private levelBannerTimer = 0;
  private activeCinematic: {
    title: string;
    subtitle: string;
    duration: number;
    elapsed: number;
    fromPos: THREE.Vector3;
    toPos: THREE.Vector3;
    fromLook: THREE.Vector3;
    toLook: THREE.Vector3;
  } | null = null;
  private endingCinematicTimer = 0;

  // Interaction & UI state
  private activeLog: { title: string; text: string } | null = null;
  private logTimer = 0;
  private lastHudPush = 0;
  private lastNearbyId: string | null = null;
  private webglError: string | null = null;
  private mapDiscoveryNotice: string | null = null;
  private mapDiscoveryNoticeTimer = 0;
  private mapDiscoveryScanTimer = 0;

  public constructor(
    container: HTMLElement,
    onHudUpdate: (state: GameHudState) => void,
    options?: { useLegacyRobot?: boolean }
  ) {
    this.container = container;
    this.onHudUpdate = onHudUpdate;

    const saved = loadSavedGame();
    if (saved) {
      this.completedEndings = saved.completedEndings;
      saved.discoveredMapIds.forEach((id) => this.discoveredMapIds.add(id));
    }

    // Scene & Horizon-matched Cinematic Atmospheric Fog
    this.scene = new THREE.Scene();
    this.scene.background = _presentSkyColor.clone();
    this.scene.fog = new THREE.FogExp2(0x637d8c, 0.0108);

    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(58, width / height, 0.15, 320);

    try {
      this.renderer = createRendererWithFallback();
    } catch (err) {
      this.webglError =
        err instanceof Error ? err.message : 'WebGL is unavailable in this browser environment.';
      throw err;
    }

    this.isSoftwareGl = isRendererSoftwareWebGL(this.renderer);
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.shadowMap.enabled = !this.isSoftwareGl && this.settings.shadowsEnabled;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.style.outline = 'none';
    this.container.appendChild(this.renderer.domElement);

    try {
      const pmrem = new THREE.PMREMGenerator(this.renderer);
      const roomEnv = new RoomEnvironment();
      this.envRT = pmrem.fromScene(roomEnv, 0.04);
      this.scene.environment = this.envRT.texture;
      roomEnv.dispose();
      pmrem.dispose();
    } catch {
      // Proceed cleanly with direct directional/hemisphere lighting if PMREM isn't supported
    }

    this.setupLighting();
    this.applySettings(this.settings, false, false);
    this.sound.startMusic('menu');

    // Procedural materials, world, robot, and narrative gameplay system
    this.materials = createWorldMaterials(this.renderer);
    this.world = buildAbandonedWorld(this.materials, this.collisions, this.assetManager);
    this.scene.add(this.world.group);

    this.storySystem = new StoryGameplaySystem(
      this.materials,
      this.collisions,
      this.progress,
      {
        onStoryEvent: (title, description) => {
          this.showLog(title, description, 8.5);
        },
        onUnlockAbility: (ability) => {
          if (ability === 'chrono') {
            this.progress.chronoUnlocked = true;
          } else if (ability === 'magnetic') {
            this.progress.magneticArmUnlocked = true;
          }
          this.saveCurrentGame();
          this.pushHudState(true);
        },
        onCheckpointReached: (cp) => {
          this.checkpoint = cp;
          this.sound.vibrate('checkpoint');
          this.saveCurrentGame();
          this.pushHudState(true);
        },
        onMilestoneCue: (cue) => {
          this.sound.vibrate('story');
          if (cue === 'railway_restored' || cue === 'core1' || cue === 'power_station_active') {
            this.updateMusicMood();
          }
          if (cue === 'level1_exit') {
            this.triggerCinematicShot(
              'Facility Exit Unsealed',
              'The auxiliary circuit bridged time — Step north into Sector 4',
              new THREE.Vector3(0, 4.2, 16.5),
              new THREE.Vector3(0, 3.0, 12.2),
              new THREE.Vector3(0, 1.8, 11.2),
              new THREE.Vector3(0, 2.2, 2.0),
              2.4
            );
          } else if (cue === 'railway_restored') {
            this.triggerCinematicShot(
              'Sector 4 Railway Operational',
              'Freight interlock restored across time',
              new THREE.Vector3(-4, 4.8, 7.5),
              new THREE.Vector3(12, 5.5, 6.0),
              new THREE.Vector3(5, 1.5, -2.0),
              new THREE.Vector3(8, 1.4, -2.0),
              2.8
            );
          } else if (cue === 'core1') {
            this.triggerCinematicShot(
              'Intake Socket I Energized',
              'Substation conduit current surges toward the central turbine',
              new THREE.Vector3(-13.5, 4.0, -9.5),
              new THREE.Vector3(-18.5, 4.6, -13.2),
              new THREE.Vector3(-17.2, 1.2, -12.6),
              new THREE.Vector3(-22.6, 1.8, -17.3),
              1.9
            );
          } else if (cue === 'power_station_active' || cue === 'origin_gate_open') {
            this.progress.seenPowerActivation = true;
            this.triggerCinematicShot(
              'Substation 02 Online · Origin Gate Unlocked',
              'Full harmonic output surges north along the high-voltage pylons',
              new THREE.Vector3(-25.5, 5.8, -13.5),
              new THREE.Vector3(-6.0, 8.2, -36.0),
              new THREE.Vector3(-20.4, 2.2, -18.5),
              new THREE.Vector3(0, 5.5, -55.0),
              3.4
            );
          }
        },
        onTriggerEnding: () => {
          this.enterEndingPhase();
        },
        onPuzzleSolvedSound: () => {
          this.sound.playPuzzleSolved();
          this.sound.vibrate('puzzle');
        },
        onMachineStartupSound: () => {
          this.sound.playMachineStartup();
        },
        onElectricalSurgeSound: () => {
          this.sound.playElectricalSurge();
        },
      }
    );
    this.storySystem.bindSceneWorld(this.world.group);
    this.storySystem.setTouchMode(this.isTouchUiActive());
    this.scene.add(this.storySystem.root);

    // Wire story hooks into existing world terminals cleanly
    for (const item of this.world.interactables) {
      const originalOnActivate = item.onActivate;
      if (item.id === 'awakening-pod') {
        item.onActivate = () => {
          originalOnActivate?.();
          if (!this.progress.chronoUnlocked) {
            this.progress.chronoUnlocked = true;
            this.sound.playMachineStartup();
            this.showLog(
              'Chrono-Anchor Synced',
              this.isTouchUiActive()
                ? 'Unit R-07 recovered the Temporal Anchor module. Tap Chrono to shift into the Past and restore the Facility Exit breaker.'
                : 'Unit R-07 recovered the Temporal Anchor module. Press [R] to shift into the Past and restore the Facility Exit breaker.'
            );
          }
          if (this.phase === 'tutorial' && this.currentTutorialStep() === 'interact') {
            this.tutInteracted = true;
          }
          this.saveCurrentGame();
          this.pushHudState(true);
        };
      } else if (item.id === 'rail-switch') {
        item.onActivate = () => {
          originalOnActivate?.();
          this.progress.inspectedRailTerminal = true;
          this.showLog(
            'Sector 4 Freight Line · Temporal Trace Detected',
            this.isTouchUiActive()
              ? 'Manifest shows Engineer Vance dropped a Magnetic Torque Spanner near the south cargo yard before shutdown. Tap Chrono to intervene in the Past.'
              : 'Manifest shows Engineer Vance dropped a Magnetic Torque Spanner near the south cargo yard before shutdown. Activate Chrono-Anchor [R] to intervene in the Past.'
          );
          this.saveCurrentGame();
          this.pushHudState(true);
        };
      } else if (item.id === 'power-station-console') {
        item.onActivate = () => {
          originalOnActivate?.();
          if (!this.progress.core1Placed) {
            this.showLog(
              'Substation 02 Relay',
              this.isTouchUiActive()
                ? 'Intake Socket I is offline. Clear the crate blocking Socket I and tap Magnet to insert Power Core I.'
                : 'Intake Socket I is offline. Clear the crate blocking Socket I and use Magnetic Arm [F] to insert Power Core I.'
            );
          } else if (!this.progress.pulledPastValve) {
            this.showLog(
              'Substation 02 Diagnostic',
              this.isTouchUiActive()
                ? 'Main coolant loop is corroded and seized in the Present. Tap Chrono to open the bypass valve in the Past!'
                : 'Main coolant loop is corroded and seized in the Present. Use Chrono-Anchor [R] to open the bypass valve in the Past!'
            );
          }
          this.saveCurrentGame();
          this.pushHudState(true);
        };
      } else if (item.id === 'origin-gate-console') {
        item.onActivate = () => {
          originalOnActivate?.();
          if (this.progress.originGateOpened) {
            this.showLog(
              'Origin Access Gate · UNLOCKED',
              'All harmonic relays online. Step through the open gate to interface with The Origin Archive Core.'
            );
          }
          this.saveCurrentGame();
          this.pushHudState(true);
        };
      }
      this.allInteractables.push(item);
    }

    for (const item of this.storySystem.interactables) {
      this.allInteractables.push(item);
    }

    this.robot = options?.useLegacyRobot
      ? new RobotCharacterLegacy(this.materials)
      : new RobotCharacter(this.materials, this.assetManager, {
          castShadow: !this.isSoftwareGl && this.settings.shadowsEnabled,
        });
    this.robot.root.position.copy(this.playerPos);
    this.robot.root.rotation.y = this.playerYaw;
    this.scene.add(this.robot.root);

    this.computeDesiredCamera(_currentLookTarget, _currentCamPos);
    this.camera.position.copy(_currentCamPos);
    this.camera.lookAt(_currentLookTarget);

    if (!this.isSoftwareGl) {
      try {
        this.renderer.compile(this.scene, this.camera);
      } catch {
        // Fallback to per-frame shader compilation if upfront compile fails
      }
    }

    this.bindEvents();
    this.pushHudState(true);
    this.clock.start();
    this.startLoop();
  }

  private setupLighting() {
    const hemi = new THREE.HemisphereLight(0xb5d9eb, 0x364238, 0.82);
    hemi.position.set(0, 60, 0);
    this.scene.add(hemi);

    this.sunLight = new THREE.DirectionalLight(0xffdfb0, 2.05);
    this.sunLight.position.set(48, 52, 36);
    this.sunLight.castShadow = !this.isSoftwareGl && this.settings.shadowsEnabled;
    this.sunLight.shadow.mapSize.width = 2048;
    this.sunLight.shadow.mapSize.height = 2048;
    this.sunLight.shadow.camera.near = 5;
    this.sunLight.shadow.camera.far = 195;
    const d = 80;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.0004;
    this.sunLight.shadow.normalBias = 0.022;
    this.scene.add(this.sunLight);

    this.rimLight = new THREE.DirectionalLight(0x63d8ff, 0.65);
    this.rimLight.position.set(-18, 28, -90);
    this.scene.add(this.rimLight);
  }

  private bindEvents() {
    window.addEventListener('resize', this.handleResize);
    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.handleWindowBlur);
    window.addEventListener('touchstart', this.handleGlobalFirstTouch, { passive: true });
    document.addEventListener('pointerlockchange', this.handlePointerLockChange);
    document.addEventListener('mousemove', this.handleMouseMove);
    window.addEventListener('mouseup', this.handleMouseUp);

    const canvas = this.renderer.domElement;
    canvas.addEventListener('mousedown', this.handleCanvasMouseDown);
    canvas.addEventListener('touchstart', this.handleCanvasTouchStart, { passive: false });
    canvas.addEventListener('touchmove', this.handleCanvasTouchMove, { passive: false });
    canvas.addEventListener('touchend', this.handleCanvasTouchEnd, { passive: false });
    canvas.addEventListener('touchcancel', this.handleCanvasTouchEnd, { passive: false });
    canvas.addEventListener('webglcontextlost', this.handleContextLost);
    canvas.addEventListener('webglcontextrestored', this.handleContextRestored);
  }

  private unbindEvents() {
    window.removeEventListener('resize', this.handleResize);
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.handleWindowBlur);
    window.removeEventListener('touchstart', this.handleGlobalFirstTouch);
    document.removeEventListener('pointerlockchange', this.handlePointerLockChange);
    document.removeEventListener('mousemove', this.handleMouseMove);
    window.removeEventListener('mouseup', this.handleMouseUp);

    const canvas = this.renderer.domElement;
    canvas.removeEventListener('mousedown', this.handleCanvasMouseDown);
    canvas.removeEventListener('touchstart', this.handleCanvasTouchStart);
    canvas.removeEventListener('touchmove', this.handleCanvasTouchMove);
    canvas.removeEventListener('touchend', this.handleCanvasTouchEnd);
    canvas.removeEventListener('touchcancel', this.handleCanvasTouchEnd);
    canvas.removeEventListener('webglcontextlost', this.handleContextLost);
    canvas.removeEventListener('webglcontextrestored', this.handleContextRestored);
  }

  private exitPointerLock() {
    this.isDragging = false;
    this.cameraTouchId = null;
    if (document.pointerLockElement === this.renderer.domElement) {
      this.suppressNextUnlockPause = true;
      document.exitPointerLock?.();
    }
    this.pointerLocked = false;
  }

  private clearKeys() {
    for (const k of Object.keys(this.keys)) {
      this.keys[k] = false;
    }
    this.touchMoveX = 0;
    this.touchMoveY = 0;
    this.cameraTouchId = null;
    this.jumpQueued = false;
  }

  // ===========================================================================
  // PUBLIC FLOW CONTROLS (Menu, Loading, Intro, Tutorial, Pause, Ending, Settings)
  // ===========================================================================

  public startNewGame() {
    this.sound.playMenuClick();
    this.sound.startMusic('awakening');
    this.progress = createInitialProgress();
    this.discoveredMapIds.clear();
    this.mapSystem.getInitialDiscoveryIds('level1').forEach((id) => this.discoveredMapIds.add(id));
    this.mapDiscoveryNotice = null;
    this.mapOpen = false;
    this.timeState = 'present';
    this.chronoBlend = 0;
    this.chronoCooldown = 0;
    this.checkpoint = 'awakening';
    this.currentLevelId = 'level1';
    this.levelBanner = null;
    this.activeCinematic = null;
    this.endingChoice = null;
    this.endingCompleted = false;
    this.endingCinematicTimer = 0;
    this.playTimeSeconds = 0;
    this.activeLog = null;
    this.carriedMagnetObj = null;
    for (const item of this.allInteractables) {
      item.activated = false;
    }
    this.storySystem.resetObjects();
    this.storySystem.setState(this.timeState, this.progress);
    this.spawnAtCheckpoint('awakening');
    this.beginLoading('intro');
  }

  public continueSavedGame() {
    const saved = loadSavedGame();
    if (!saved) {
      this.startNewGame();
      return;
    }
    this.sound.playMenuClick();
    this.progress = { ...createInitialProgress(), ...saved.progress };
    this.discoveredMapIds.clear();
    saved.discoveredMapIds.forEach((id) => this.discoveredMapIds.add(id));
    if (this.discoveredMapIds.size === 0) {
      this.mapSystem.getInitialDiscoveryIds(saved.checkpoint === 'railway' ? 'level2' : saved.checkpoint === 'substation' ? 'level3' : saved.checkpoint === 'origin_gate' || saved.checkpoint === 'origin_chamber' ? 'level4' : 'level1')
        .forEach((id) => this.discoveredMapIds.add(id));
    }
    this.mapOpen = false;
    // Ensure saves created prior to Level 1 exit / cinematic expansion behave seamlessly
    if (this.progress.inspectedRailTerminal || this.progress.railwayOperational) {
      this.progress.awakeningBridgeActivated = true;
      this.progress.seenRailwayView = true;
    }
    if (this.progress.core1Placed || this.progress.core2Placed) {
      this.progress.seenSubstationView = true;
    }
    if (this.progress.enteredOriginChamber) {
      this.progress.seenOriginGateView = true;
    }
    this.timeState = saved.timeState;
    this.chronoBlend = this.timeState === 'past' ? 1 : 0;
    this.chronoCooldown = 0;
    this.checkpoint = saved.checkpoint;
    this.completedEndings = saved.completedEndings;
    this.playTimeSeconds = saved.playTimeSeconds;
    this.endingChoice = null;
    this.endingCompleted = false;
    this.endingCinematicTimer = 0;
    this.activeCinematic = null;
    this.carriedMagnetObj = null;
    for (const item of this.allInteractables) {
      item.activated = saved.discoveredIds.includes(item.id);
    }
    this.storySystem.resetObjects();
    this.storySystem.setState(this.timeState, this.progress);
    this.spawnAtCheckpoint(this.checkpoint);
    this.currentLevelId = this.computeLevelId();
    this.previousActivePhase = saved.phase;
    this.beginLoading('resume');
  }

  private beginLoading(target: 'intro' | 'resume') {
    this.exitPointerLock();
    this.clearKeys();
    this.phase = 'loading';
    this.loadingTargetPhase = target;
    this.loadingProgress = 0.08;
    this.loadingAssetsDone = false;
    this.pushHudState(true);

    // Preload any optional GLB assets with a hard cap so missing/slow network URLs never stall gameplay
    const timeoutPromise = new Promise<void>((resolve) => {
      window.setTimeout(resolve, 1200);
    });

    void Promise.race([this.assetManager.preloadAll().catch(() => {}), timeoutPromise]).finally(() => {
      if (!this.isSoftwareGl) {
        try {
          this.renderer.compile(this.scene, this.camera);
        } catch {
          // Non-fatal shader compile warning
        }
      }
      this.loadingAssetsDone = true;
    });
  }

  public skipIntro() {
    if (this.phase !== 'intro') return;
    this.sound.playMenuClick();
    this.enterTutorial();
  }

  public nextIntroSlide() {
    if (this.phase !== 'intro') return;
    this.sound.playMenuClick();
    if (this.introIndex + 1 < INTRO_SLIDES.length) {
      this.introIndex += 1;
      this.introSlideTimer = 0;
      this.sound.playIntroPulse(this.introIndex);
      this.pushHudState(true);
    } else {
      this.enterTutorial();
    }
  }

  private enterTutorial() {
    this.phase = 'tutorial';
    this.previousActivePhase = 'tutorial';
    this.tutorialStepIndex = 0;
    this.tutLookAccum = 0;
    this.tutMoveAccum = 0;
    this.tutJumped = false;
    this.tutInteracted = false;
    this.tutChronoUsed = false;
    this.tutPauseTested = false;
    this.currentLevelId = 'level1';
    this.spawnAtCheckpoint('awakening');
    this.showLevelBanner('level1');
    this.updateMusicMood();
    this.showLog(
      'Diagnostics Online · Level 1',
      'Complete calibration on the Awakening Pad, then read Terminal 07 and restore the Facility Exit.'
    );
    this.saveCurrentGame();
    this.pushHudState(true);
  }

  public skipTutorial() {
    this.sound.playMenuClick();
    this.progress.tutorialCompleted = true;
    this.progress.chronoUnlocked = true;
    this.phase = 'gameplay';
    this.previousActivePhase = 'gameplay';
    this.updateMusicMood();
    this.saveCurrentGame();
    this.showLog(
      'Level 1 · The Awakening',
      this.isTouchUiActive()
        ? 'Tap Chrono to shift to the Past, then tap Use on the Facility Exit Breaker to open the way north.'
        : 'Shift to the Past [R] to activate the Facility Exit Breaker [E] and open the way north.'
    );
    this.pushHudState(true);
  }

  public pauseGame() {
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    this.previousActivePhase = this.phase;
    if (this.phase === 'tutorial' && this.currentTutorialStep() === 'pause') {
      this.tutPauseTested = true;
    }
    this.exitPointerLock();
    this.mapOpen = false;
    this.clearKeys();
    this.phase = 'paused';
    this.pushHudState(true);
  }

  public resumeGame() {
    if (this.phase !== 'paused') return;
    this.sound.playMenuClick();
    this.mapOpen = false;
    if (this.previousActivePhase === 'tutorial' && this.tutPauseTested) {
      this.progress.tutorialCompleted = true;
      this.progress.chronoUnlocked = true;
      this.phase = 'gameplay';
      this.previousActivePhase = 'gameplay';
      this.sound.playPuzzleSolved();
      this.updateMusicMood();
      this.saveCurrentGame();
      this.showLog(
        'Calibration Complete · Level 1 Objective',
        this.isTouchUiActive()
          ? 'Tap Chrono inside the Awakening Bay to shift to the Past and tap Use on the Auxiliary Exit Breaker.'
          : 'Shift to the Past [R] inside the Awakening Bay to activate the Auxiliary Exit Breaker [E].'
      );
    } else {
      this.phase = this.previousActivePhase;
      this.updateMusicMood();
    }
    this.pushHudState(true);
  }

  public returnToMainMenu() {
    this.sound.playMenuClick();
    this.exitPointerLock();
    this.mapOpen = false;
    this.clearKeys();
    this.activeCinematic = null;
    if (this.phase === 'gameplay' || this.phase === 'tutorial' || this.phase === 'paused') {
      this.saveCurrentGame();
    }
    this.storySystem.setEndingVisualState(null);
    this.phase = 'menu';
    this.sound.startMusic('menu');
    this.pushHudState(true);
  }

  public respawnAtCheckpoint() {
    this.sound.playMenuClick();
    this.dropCarriedObject(true);
    this.spawnAtCheckpoint(this.checkpoint);
    this.currentLevelId = this.computeLevelId();
    if (this.phase === 'paused') {
      this.phase = this.previousActivePhase;
    }
    this.pushHudState(true);
  }

  public restartLevel() {
    this.sound.playMenuClick();
    this.dropCarriedObject(true);
    this.progress = createInitialProgress();
    this.discoveredMapIds.clear();
    this.mapSystem.getInitialDiscoveryIds('level1').forEach((id) => this.discoveredMapIds.add(id));
    this.mapDiscoveryNotice = null;
    this.mapOpen = false;
    this.progress.tutorialCompleted = true;
    this.progress.chronoUnlocked = true;
    this.timeState = 'present';
    this.chronoBlend = 0;
    this.chronoCooldown = 0;
    this.checkpoint = 'awakening';
    this.currentLevelId = 'level1';
    this.activeCinematic = null;
    this.endingChoice = null;
    this.endingCompleted = false;
    this.endingCinematicTimer = 0;
    for (const item of this.allInteractables) {
      item.activated = false;
    }
    this.storySystem.resetObjects();
    this.storySystem.setState(this.timeState, this.progress);
    this.spawnAtCheckpoint('awakening');
    this.phase = 'gameplay';
    this.previousActivePhase = 'gameplay';
    this.showLevelBanner('level1');
    this.updateMusicMood();
    this.saveCurrentGame();
    this.showLog(
      'Campaign Reset · Level 1',
      this.isTouchUiActive()
        ? 'Unit R-07 reinitialized at the Awakening Pad. Tap Chrono to shift to the Past and unseal the Facility Exit.'
        : 'Unit R-07 reinitialized at the Awakening Pad. Shift to the Past [R] to unseal the Facility Exit.'
    );
    this.pushHudState(true);
  }

  public restartPlayer() {
    this.respawnAtCheckpoint();
  }

  public chooseEnding(choice: EndingChoice) {
    if (this.phase !== 'ending') return;
    this.endingChoice = choice;
    this.endingCompleted = true;
    this.sound.playEndingTheme(choice);
    if (!this.completedEndings.includes(choice)) {
      this.completedEndings.push(choice);
    }
    this.storySystem.setEndingVisualState(choice);
    this.phase = 'ending_cinematic';
    this.endingCinematicTimer = 0;
    this.saveCurrentGame();
    this.pushHudState(true);
  }

  public finishEndingCinematic() {
    if (this.phase !== 'ending_cinematic') return;
    this.sound.playMenuClick();
    this.phase = 'credits';
    this.pushHudState(true);
  }

  public skipCinematicShot() {
    if (!this.activeCinematic) return;
    this.activeCinematic = null;
    this.pushHudState(true);
  }

  public applySettings(next: GameSettings, persist = true, notify = true) {
    this.settings = { ...next };
    this.storySystem?.setTouchMode(this.isTouchUiActive());
    this.sound.syncSettings(this.settings);
    const enableShadows = !this.isSoftwareGl && this.settings.shadowsEnabled;
    if (this.renderer) {
      this.renderer.shadowMap.enabled = enableShadows;
    }
    if (this.sunLight) {
      this.sunLight.castShadow = enableShadows;
    }
    if (persist) {
      saveSettings(this.settings);
    }
    if (notify) {
      this.pushHudState(true);
    }
  }

  public toggleSound(): boolean {
    this.applySettings({
      ...this.settings,
      soundEnabled: !this.settings.soundEnabled,
    });
    return this.settings.soundEnabled;
  }

  public clearSavedProgress() {
    this.sound.playMenuClick();
    clearSavedGame();
    this.pushHudState(true);
  }

  public toggleMap() {
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    this.mapOpen = !this.mapOpen;
    if (this.mapOpen) {
      this.exitPointerLock();
      this.clearKeys();
    }
    this.pushHudState(true);
  }

  public closeMap() {
    if (!this.mapOpen) return;
    this.mapOpen = false;
    this.pushHudState(true);
  }

  public requestPointerLock() {
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    this.hasInteractedOnce = true;
    try {
      const res = this.renderer.domElement.requestPointerLock?.() as unknown as Promise<void> | undefined;
      if (res && typeof res.catch === 'function') {
        res.catch(() => {});
      }
    } catch {
      // Fallback drag remains functional
    }
    this.pushHudState(true);
  }

  public dismissLog() {
    this.activeLog = null;
    this.logTimer = 0;
    this.pushHudState(true);
  }

  public activateChronoAnchor() {
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    if (!this.progress.chronoUnlocked) {
      this.showLog(
        'Chrono-Anchor Locked',
        this.isTouchUiActive()
          ? 'Inspect the Awakening Relay Pod (tap Use) first to synchronize your temporal anchor.'
          : 'Inspect the Awakening Relay Pod [E] first to synchronize your temporal anchor.',
        4.0
      );
      return;
    }
    if (this.chronoCooldown > 0) return;

    this.timeState = this.timeState === 'present' ? 'past' : 'present';
    this.chronoCooldown = 0.85;
    this.sound.playChronoShift(this.timeState === 'past');
    this.robot.triggerInteractPulse();
    this.storySystem.setState(this.timeState, this.progress);
    this.sound.vibrate('chrono');
    this.updateMusicMood();

    // Ensure timeline transition never traps player inside newly enabled colliders or drops beneath deck
    this.collisions.resolveHorizontal(this.playerPos, 0.42, 1.45);
    const safeSupportY = this.collisions.getSupportHeight(
      this.playerPos.x,
      this.playerPos.z,
      this.playerPos.y + 0.5,
      0.42
    );
    if (this.playerPos.y < safeSupportY) {
      this.playerPos.y = safeSupportY;
      this.playerVel.y = Math.max(0, this.playerVel.y);
      this.isGrounded = true;
    }
    this.robot.root.position.copy(this.playerPos);

    if (this.phase === 'tutorial' && this.currentTutorialStep() === 'chrono') {
      this.tutChronoUsed = true;
    }

    this.saveCurrentGame();
    this.pushHudState(true);
  }

  public triggerMagneticArm() {
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    if (!this.progress.magneticArmUnlocked) return;

    if (this.carriedMagnetObj) {
      this.dropCarriedObject(false);
      this.sound.vibrate('magnet');
    } else if (this.nearbyMagnetObj) {
      this.carriedMagnetObj = this.nearbyMagnetObj;
      this.storySystem.syncObjectCollider(this.carriedMagnetObj, true);
      this.sound.playMagnetGrab(true);
      this.sound.vibrate('magnet');
      this.robot.triggerInteractPulse();
    }
    this.pushHudState(true);
  }

  public setTouchMove(right: number, forward: number) {
    this.touchMoveX = THREE.MathUtils.clamp(right, -1, 1);
    this.touchMoveY = THREE.MathUtils.clamp(forward, -1, 1);
  }

  public triggerJump() {
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    if (this.activeCinematic) {
      this.skipCinematicShot();
      return;
    }
    this.jumpQueued = true;
  }

  public triggerTouchInteract() {
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    if (this.activeCinematic) {
      this.skipCinematicShot();
      return;
    }
    this.triggerInteraction();
  }

  public rotateCameraBy(dx: number, dy: number) {
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    this.hasInteractedOnce = true;
    const sensitivity = 0.0038 * this.settings.mouseSensitivity;
    const ySign = this.settings.invertY ? -1 : 1;
    this.camYaw -= dx * sensitivity;
    this.camPitch = THREE.MathUtils.clamp(this.camPitch + dy * sensitivity * ySign, -0.08, 1.08);
    if (this.phase === 'tutorial') {
      this.tutLookAccum += Math.hypot(dx, dy) * sensitivity;
    }
  }

  // ===========================================================================
  // INTERNAL HELPERS & STATE LOGIC
  // ===========================================================================

  private enterEndingPhase() {
    this.dropCarriedObject(true);
    this.exitPointerLock();
    this.clearKeys();
    this.phase = 'ending';
    this.endingChoice = null;
    this.endingCompleted = false;
    this.saveCurrentGame();
    this.pushHudState(true);
  }

  private updateMusicMood() {
    if (this.phase === 'menu') {
      this.sound.startMusic('menu');
      return;
    }
    if (this.phase === 'ending_cinematic' || this.phase === 'credits') {
      if (this.endingChoice) this.sound.startMusic(this.endingChoice);
      return;
    }

    let mood: Parameters<SoundEffects['startMusic']>[0];
    if (this.currentLevelId === 'level4') {
      mood = this.timeState === 'past' ? 'past' : 'origin';
    } else if (this.currentLevelId === 'level3') {
      mood = this.timeState === 'past'
        ? 'past'
        : this.progress.core2Placed
          ? 'substation-powered'
          : 'substation';
    } else if (this.currentLevelId === 'level2') {
      mood = this.timeState === 'past'
        ? 'past'
        : this.progress.railwayOperational
          ? 'railway-restored'
          : 'railway';
    } else {
      mood = this.timeState === 'past' ? 'past' : 'awakening';
    }
    this.sound.startMusic(mood);
  }

  private spawnAtCheckpoint(cp: CheckpointId) {
    const sp = CHECKPOINT_SPAWNS[cp];
    this.playerPos.set(sp.x, groundHeightAt(sp.x, sp.z) + 0.35, sp.z);
    this.playerVel.set(0, 0, 0);
    this.playerYaw = sp.yaw;
    this.camYaw = sp.camYaw;
    this.camPitch = 0.34;
    this.isGrounded = true;
    this.outOfBounds = false;
    this.jumpQueued = false;
    this.robot.root.position.copy(this.playerPos);
    this.robot.root.rotation.y = this.playerYaw;
    this.computeDesiredCamera(_currentLookTarget, _currentCamPos);
    this.camera.position.copy(_currentCamPos);
    this.camera.lookAt(_currentLookTarget);
  }

  private saveCurrentGame() {
    const activePhase: 'tutorial' | 'gameplay' =
      this.phase === 'tutorial' || (this.phase === 'paused' && this.previousActivePhase === 'tutorial')
        ? 'tutorial'
        : 'gameplay';

    writeSavedGame({
      version: 1,
      phase: activePhase,
      checkpoint: this.checkpoint,
      timeState: this.timeState,
      progress: this.progress,
      discoveredIds: this.allInteractables.filter((i) => i.activated).map((i) => i.id),
      discoveredMapIds: [...this.discoveredMapIds],
      completedEndings: this.completedEndings,
      playTimeSeconds: Math.round(this.playTimeSeconds),
      updatedAt: Date.now(),
    });
  }

  private showLog(title: string, text: string, duration = 7.5) {
    this.activeLog = { title, text };
    this.logTimer = duration;
    this.pushHudState(true);
  }

  private currentTutorialStep(): TutorialStepId {
    return TUTORIAL_ORDER[Math.min(this.tutorialStepIndex, TUTORIAL_ORDER.length - 1)];
  }

  private isTouchUiActive(): boolean {
    if (this.settings.touchControls === 'on') return true;
    if (this.settings.touchControls === 'off') return false;
    return this.touchDeviceDetected;
  }

  private getTutorialHud(): TutorialHudState | null {
    if (this.phase !== 'tutorial') return null;
    const step = this.currentTutorialStep();
    const totalSteps = TUTORIAL_ORDER.length;
    const touchUi = this.isTouchUiActive();

    const specs: Record<
      TutorialStepId,
      { title: string; instruction: string; keyHint: string; progressRatio: number }
    > = {
      look: {
        title: 'Optical Calibration',
        instruction: touchUi
          ? 'Drag anywhere across the 3D scene to rotate the camera.'
          : 'Click the viewport and move your mouse to look around.',
        keyHint: touchUi ? 'Swipe' : 'Mouse',
        progressRatio: Math.min(1, this.tutLookAccum / 0.42),
      },
      move: {
        title: 'Locomotion Check',
        instruction: touchUi
          ? 'Slide the left thumbstick to walk across the Awakening Pad.'
          : 'Use W A S D to walk across the Awakening Pad.',
        keyHint: touchUi ? 'Stick' : 'W A S D',
        progressRatio: Math.min(1, this.tutMoveAccum / 2.6),
      },
      jump: {
        title: 'Thruster Boost',
        instruction: touchUi
          ? 'Tap the Jump button on the right to leap over debris.'
          : 'Press SPACE to jump over debris.',
        keyHint: touchUi ? 'Jump' : 'SPACE',
        progressRatio: this.tutJumped ? 1 : 0,
      },
      interact: {
        title: 'Data Link',
        instruction: touchUi
          ? 'Walk to the glowing Awakening Relay Pod and tap Use.'
          : 'Walk to the glowing Awakening Relay Pod and press E.',
        keyHint: touchUi ? 'Use' : 'E',
        progressRatio: this.tutInteracted ? 1 : 0,
      },
      chrono: {
        title: 'Chrono-Anchor Pulse',
        instruction: touchUi
          ? 'Tap Chrono on the right to test shifting into the Past timeline.'
          : 'Press R to test your newly synced Chrono-Anchor.',
        keyHint: touchUi ? 'Chrono' : 'R',
        progressRatio: this.tutChronoUsed ? 1 : 0,
      },
      pause: {
        title: 'System Pause',
        instruction: touchUi
          ? 'Tap Pause at the top right, then tap Resume to begin.'
          : 'Press ESC to open the Pause Menu, then click Resume to begin.',
        keyHint: touchUi ? 'Pause' : 'ESC',
        progressRatio: this.tutPauseTested ? 1 : 0,
      },
    };

    const meta = specs[step];
    return {
      step,
      stepIndex: this.tutorialStepIndex,
      totalSteps,
      ...meta,
    };
  }

  private advanceTutorialIfReady() {
    if (this.phase !== 'tutorial') return;
    const step = this.currentTutorialStep();
    let complete = false;
    if (step === 'look' && this.tutLookAccum >= 0.42) complete = true;
    if (step === 'move' && this.tutMoveAccum >= 2.6) complete = true;
    if (step === 'jump' && this.tutJumped) complete = true;
    if (step === 'interact' && this.tutInteracted) complete = true;
    if (step === 'chrono' && this.tutChronoUsed) complete = true;

    if (complete && this.tutorialStepIndex < TUTORIAL_ORDER.length - 1) {
      this.tutorialStepIndex += 1;
      this.sound.playTutorialAdvance();
      this.pushHudState(true);
    }
  }

  private dropCarriedObject(resetHome: boolean) {
    const obj = this.carriedMagnetObj;
    if (!obj) return;
    this.carriedMagnetObj = null;
    this.storySystem.updateCarryBeam(null, null);

    if (resetHome) {
      obj.mesh.position.copy(obj.homePos);
    } else {
      const clampedX = THREE.MathUtils.clamp(obj.mesh.position.x, PLAYABLE_BOUNDS.minX + 2, PLAYABLE_BOUNDS.maxX - 2);
      const clampedZ = THREE.MathUtils.clamp(obj.mesh.position.z, PLAYABLE_BOUNDS.minZ + 2, PLAYABLE_BOUNDS.maxZ - 2);
      const support = this.collisions.getSupportHeight(clampedX, clampedZ, this.playerPos.y + 1.5, obj.halfSize);
      obj.mesh.position.set(clampedX, Math.max(groundHeightAt(clampedX, clampedZ), support), clampedZ);
    }

    this.storySystem.syncObjectCollider(obj, false);
    this.storySystem.updateBlockadeCheck();
    this.storySystem.checkSocketSnap(obj);
    this.sound.playMagnetGrab(false);
    this.saveCurrentGame();
  }

  private updateNearbyMagnetTarget(): MagneticObjectEntry | null {
    if (!this.progress.magneticArmUnlocked || this.carriedMagnetObj) {
      return null;
    }
    let best: MagneticObjectEntry | null = null;
    let bestDistSq = 3.8 * 3.8;
    for (const obj of this.storySystem.magneticObjects) {
      if (obj.lockedToSocket) continue;
      if (obj.id === 'core-2' && !this.progress.pulledPastValve) continue;
      const dSq = this.playerPos.distanceToSquared(obj.mesh.position);
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        best = obj;
      }
    }
    return best;
  }

  // ===========================================================================
  // EVENT HANDLERS
  // ===========================================================================

  private handleResize = () => {
    if (this.disposed) return;
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));

    const detected =
      'ontouchstart' in window ||
      navigator.maxTouchPoints > 0 ||
      window.matchMedia?.('(pointer: coarse)').matches ||
      width < 768 ||
      (width <= 960 && height <= 520);
    if (detected !== this.touchDeviceDetected) {
      this.touchDeviceDetected = detected;
      this.storySystem?.setTouchMode(this.isTouchUiActive());
      this.pushHudState(true);
    }
  };

  private handleContextLost = (e: Event) => {
    e.preventDefault();
    this.webglError = 'WebGL rendering context was interrupted. Attempting recovery...';
    this.pushHudState(true);
  };

  private handleContextRestored = () => {
    this.webglError = null;
    this.pushHudState(true);
  };

  private handleWindowBlur = () => {
    this.clearKeys();
    this.isDragging = false;
  };

  private handlePointerLockChange = () => {
    const wasLocked = this.pointerLocked;
    this.pointerLocked = document.pointerLockElement === this.renderer.domElement;
    if (this.pointerLocked) {
      this.hasInteractedOnce = true;
      this.suppressNextUnlockPause = false;
    } else if (wasLocked && !this.suppressNextUnlockPause) {
      // Pressing ESC while pointer-locked unlocks the cursor; map that seamlessly to Pause
      if (this.phase === 'tutorial' || this.phase === 'gameplay') {
        this.pauseGame();
        return;
      }
    }
    this.suppressNextUnlockPause = false;
    this.pushHudState(true);
  };

  private handleGlobalFirstTouch = () => {
    if (!this.touchDeviceDetected) {
      this.touchDeviceDetected = true;
      this.storySystem?.setTouchMode(this.isTouchUiActive());
      this.pushHudState(true);
    }
  };

  private handleCanvasTouchStart = (e: TouchEvent) => {
    this.handleGlobalFirstTouch();
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    if (e.cancelable) e.preventDefault();
    if (this.cameraTouchId === null && e.changedTouches.length > 0) {
      const touch = e.changedTouches[0];
      this.cameraTouchId = touch.identifier;
      this.lastTouchX = touch.clientX;
      this.lastTouchY = touch.clientY;
      this.hasInteractedOnce = true;
    }
  };

  private handleCanvasTouchMove = (e: TouchEvent) => {
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    if (this.cameraTouchId === null) return;
    for (let i = 0; i < e.changedTouches.length; i++) {
      const touch = e.changedTouches[i];
      if (touch.identifier === this.cameraTouchId) {
        if (e.cancelable) e.preventDefault();
        const dx = touch.clientX - this.lastTouchX;
        const dy = touch.clientY - this.lastTouchY;
        this.lastTouchX = touch.clientX;
        this.lastTouchY = touch.clientY;
        this.rotateCameraBy(dx, dy);
        break;
      }
    }
  };

  private handleCanvasTouchEnd = (e: TouchEvent) => {
    if (this.cameraTouchId === null) return;
    for (let i = 0; i < e.changedTouches.length; i++) {
      if (e.changedTouches[i].identifier === this.cameraTouchId) {
        this.cameraTouchId = null;
        break;
      }
    }
  };

  private handleCanvasMouseDown = (e: MouseEvent) => {
    if (e.button !== 0) return;
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;

    if (this.pointerLocked && this.progress.magneticArmUnlocked) {
      this.triggerMagneticArm();
      return;
    }

    this.hasInteractedOnce = true;
    this.isDragging = true;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;

    if (!this.isTouchUiActive() && !this.pointerLocked && this.renderer.domElement.requestPointerLock) {
      try {
        const res = this.renderer.domElement.requestPointerLock() as unknown as Promise<void> | undefined;
        if (res && typeof res.catch === 'function') {
          res.catch(() => {});
        }
      } catch {
        // Fallback drag handles camera seamlessly
      }
    }
    this.pushHudState(true);
  };

  private handleMouseUp = () => {
    this.isDragging = false;
  };

  private handleMouseMove = (e: MouseEvent) => {
    if (this.phase !== 'tutorial' && this.phase !== 'gameplay') return;
    let dx = 0;
    let dy = 0;
    if (this.pointerLocked) {
      dx = e.movementX;
      dy = e.movementY;
    } else if (this.isDragging) {
      dx = e.clientX - this.lastPointerX;
      dy = e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
    } else {
      return;
    }

    const sensitivity = 0.0028 * this.settings.mouseSensitivity;
    const ySign = this.settings.invertY ? -1 : 1;
    this.camYaw -= dx * sensitivity;
    this.camPitch = THREE.MathUtils.clamp(this.camPitch + dy * sensitivity * ySign, -0.08, 1.08);

    if (this.phase === 'tutorial') {
      this.tutLookAccum += Math.hypot(dx, dy) * sensitivity;
    }
  };

  private handleKeyDown = (e: KeyboardEvent) => {
    const target = e.target;
    const isInteractiveControl =
      target instanceof HTMLElement &&
      (target.isContentEditable ||
        ['BUTTON', 'INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName) ||
        target.closest('[role="slider"], [contenteditable="true"]') !== null);
    if (
      e.code === 'KeyM' &&
      target instanceof HTMLElement &&
      (target.isContentEditable ||
        target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.closest('[contenteditable="true"]'))
    ) {
      return;
    }

    if (
      !isInteractiveControl &&
      ['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)
    ) {
      e.preventDefault();
    }

    if (!this.keys[e.code]) {
      if (e.code === 'Escape') {
        if (this.mapOpen) {
          e.preventDefault();
          e.stopImmediatePropagation();
          this.closeMap();
        } else if (this.phase === 'tutorial' || this.phase === 'gameplay') {
          this.pauseGame();
        } else if (this.phase === 'paused') {
          this.resumeGame();
        }
      } else if (e.code === 'KeyM' && (this.phase === 'tutorial' || this.phase === 'gameplay')) {
        e.preventDefault();
        e.stopImmediatePropagation();
        this.toggleMap();
      } else if (this.mapOpen) {
        if (!isInteractiveControl) {
          e.preventDefault();
          e.stopImmediatePropagation();
        }
      } else if (this.phase === 'tutorial' || this.phase === 'gameplay') {
        if (this.activeCinematic && (e.code === 'Space' || e.code === 'KeyE')) {
          this.skipCinematicShot();
        } else if (e.code === 'Space') {
          this.jumpQueued = true;
        } else if (e.code === 'KeyE') {
          this.triggerInteraction();
        } else if (e.code === 'KeyR') {
          this.activateChronoAnchor();
        } else if (e.code === 'KeyF') {
          this.triggerMagneticArm();
        }
      }
    }

    this.keys[e.code] = true;
  };

  private handleKeyUp = (e: KeyboardEvent) => {
    this.keys[e.code] = false;
  };

  private getNearestInteractable(): InteractableTarget | null {
    let best: InteractableTarget | null = null;
    let bestDistSq = Infinity;
    for (let i = 0; i < this.allInteractables.length; i++) {
      const item = this.allInteractables[i];
      if (item.isAvailable && !item.isAvailable()) continue;
      const dSq = this.playerPos.distanceToSquared(item.position);
      if (dSq <= item.radius * item.radius && dSq < bestDistSq) {
        best = item;
        bestDistSq = dSq;
      }
    }
    return best;
  }

  private triggerInteraction() {
    // Allow E to snap a carried Power Core cleanly when near a matching socket
    if (this.carriedMagnetObj && this.carriedMagnetObj.kind === 'core') {
      const snapped = this.storySystem.checkSocketSnap(this.carriedMagnetObj);
      if (snapped) {
        this.carriedMagnetObj = null;
        this.storySystem.updateCarryBeam(null, null);
        this.robot.triggerInteractPulse();
        this.saveCurrentGame();
        this.pushHudState(true);
        return;
      }
    }

    const target = this.getNearestInteractable();
    if (!target) return;

    target.activated = true;
    target.onActivate?.();
    this.sound.vibrate(target.id === 'dropped-magnetic-tool' ? 'pickup' : 'interaction');
    this.robot.triggerInteractPulse();
    this.sound.playInteract();
    this.saveCurrentGame();
    this.pushHudState(true);
  }

  private computeDesiredCamera(outTarget: THREE.Vector3, outPos: THREE.Vector3) {
    outTarget.set(this.playerPos.x, this.playerPos.y + 1.15, this.playerPos.z);

    const horizDist = Math.cos(this.camPitch) * this.camDist;
    const vertDist = Math.sin(this.camPitch) * this.camDist;

    let desiredDist = this.camDist;
    const dirX = Math.sin(this.camYaw) * Math.cos(this.camPitch);
    const dirY = Math.sin(this.camPitch);
    const dirZ = Math.cos(this.camYaw) * Math.cos(this.camPitch);

    const steps = 6;
    for (let s = 1; s <= steps; s++) {
      const frac = (s / steps) * this.camDist;
      _probePos.set(
        outTarget.x + dirX * frac,
        outTarget.y + dirY * frac,
        outTarget.z + dirZ * frac
      );
      for (let i = 0; i < this.collisions.boxes.length; i++) {
        const b = this.collisions.boxes[i];
        if (b.enabled === false) continue;
        if (
          _probePos.x > b.minX - 0.25 &&
          _probePos.x < b.maxX + 0.25 &&
          _probePos.y > b.minY &&
          _probePos.y < b.maxY + 0.2 &&
          _probePos.z > b.minZ - 0.25 &&
          _probePos.z < b.maxZ + 0.25
        ) {
          desiredDist = Math.min(desiredDist, Math.max(1.8, frac - 0.35));
          break;
        }
      }
    }

    const scale = desiredDist / this.camDist;
    outPos.set(
      outTarget.x + Math.sin(this.camYaw) * horizDist * scale,
      outTarget.y + vertDist * scale,
      outTarget.z + Math.cos(this.camYaw) * horizDist * scale
    );

    const minGroundCamY = groundHeightAt(outPos.x, outPos.z) + 0.55;
    if (outPos.y < minGroundCamY) {
      outPos.y = minGroundCamY;
    }
  }

  private computeLevelId(): LevelId {
    if (this.playerPos.z < -55.5) return 'level4';
    if (this.playerPos.x < -15.5 && this.playerPos.z < -10.5 && this.playerPos.z > -26.0) {
      return 'level3';
    }
    if (this.playerPos.z >= 11.4 && !this.progress.inspectedRailTerminal) {
      return 'level1';
    }
    return 'level2';
  }

  private getMapLevelId(): LevelId {
    if (this.playerPos.z < -40) {
      return 'level4';
    }
    if (this.playerPos.x < -10 && this.playerPos.z > -26 && this.playerPos.z < -7.5) {
      return 'level3';
    }
    if (this.playerPos.z >= 11.4 && this.currentLevelId === 'level1') {
      return 'level1';
    }
    return this.currentLevelId;
  }

  private showLevelBanner(levelId: LevelId) {
    this.levelBanner = LEVEL_BANNERS[levelId];
    this.levelBannerTimer = 3.8;
    this.pushHudState(true);
  }

  private triggerCinematicShot(
    title: string,
    subtitle: string,
    fromPos: THREE.Vector3,
    toPos: THREE.Vector3,
    fromLook: THREE.Vector3,
    toLook: THREE.Vector3,
    duration = 2.6
  ) {
    this.clearKeys();
    this.activeCinematic = {
      title,
      subtitle,
      duration,
      elapsed: 0,
      fromPos,
      toPos,
      fromLook,
      toLook,
    };
    this.pushHudState(true);
  }

  private updateAtmosphere(dt: number) {
    const targetBlend = this.timeState === 'past' ? 1 : 0;
    this.chronoBlend = THREE.MathUtils.damp(this.chronoBlend, targetBlend, 5.5, dt);

    if (this.phase === 'ending_cinematic' || this.phase === 'credits') {
      const targetColor = this.endingChoice === 'restore' ? _restoreSkyColor : _destroySkyColor;
      if (this.scene.background instanceof THREE.Color) {
        this.scene.background.lerp(targetColor, 1 - Math.exp(-1.5 * dt));
      }
      if (this.scene.fog instanceof THREE.FogExp2) {
        this.scene.fog.color.lerp(targetColor, 1 - Math.exp(-1.5 * dt));
      }
      this.sunLight.intensity = THREE.MathUtils.damp(
        this.sunLight.intensity,
        this.endingChoice === 'restore' ? 2.55 : 2.3,
        1.5,
        dt
      );
      return;
    }

    const baseSky = this.currentLevelId === 'level4' ? _originSkyColor : _presentSkyColor;
    if (this.scene.background instanceof THREE.Color) {
      this.scene.background.copy(baseSky).lerp(_pastSkyColor, this.chronoBlend);
    }
    if (this.scene.fog instanceof THREE.FogExp2) {
      this.scene.fog.color.copy(baseSky).lerp(_pastSkyColor, this.chronoBlend);
    }
    this.sunLight.color.copy(_presentSunColor).lerp(_pastSunColor, this.chronoBlend);
    this.sunLight.intensity = THREE.MathUtils.lerp(2.05, 2.35, this.chronoBlend);
    this.rimLight.color.copy(_presentRimColor).lerp(_pastRimColor, this.chronoBlend);

  }

  private stepMenuOrCinematic(dt: number, elapsed: number) {
    this.updateAtmosphere(dt);
    this.world.update(elapsed, dt);
    this.storySystem.update(elapsed, dt, false);
    this.robot.update(dt, elapsed, 0, 0, true, 0);

    if (this.phase === 'menu') {
      // Atmospheric slow orbit overlooking Awakening Pad, Railway, and The Origin
      const ang = elapsed * 0.08;
      this.camera.position.set(
        Math.sin(ang) * 26,
        11.5 + Math.sin(elapsed * 0.25) * 1.4,
        14 + Math.cos(ang) * 16
      );
      this.camera.lookAt(0, 6.5, -36);
    } else if (this.phase === 'loading') {
      const targetProgress = this.loadingAssetsDone ? 1.0 : 0.72;
      const stepDt = this.loadingAssetsDone ? Math.max(dt, 0.033) : dt;
      this.loadingProgress = Math.min(1, this.loadingProgress + stepDt * (this.loadingAssetsDone ? 1.4 : 0.65));
      if (this.loadingProgress > targetProgress && !this.loadingAssetsDone) {
        this.loadingProgress = targetProgress;
      }

      if (this.loadingAssetsDone && this.loadingProgress >= 0.995) {
        this.loadingProgress = 1;
        if (this.loadingTargetPhase === 'intro') {
          this.phase = 'intro';
          this.introIndex = 0;
          this.introSlideTimer = 0;
          this.sound.playIntroPulse(0);
        } else {
          this.phase = this.previousActivePhase;
          if (this.phase === 'tutorial') {
            this.enterTutorial();
          } else {
            this.updateMusicMood();
            this.showLevelBanner(this.currentLevelId);
            const obj = this.storySystem.getCurrentObjective(this.carriedMagnetObj?.id ?? null);
            this.showLog(`Resumed · ${CHECKPOINT_LABELS[this.checkpoint]}`, obj.detail, 6.5);
          }
        }
        this.pushHudState(true);
      } else {
        this.pushHudState(false);
      }
    } else if (this.phase === 'intro') {
      this.introSlideTimer += dt;
      if (this.introSlideTimer >= 5.5) {
        this.introSlideTimer = 0;
        if (this.introIndex + 1 < INTRO_SLIDES.length) {
          this.introIndex += 1;
          this.sound.playIntroPulse(this.introIndex);
          this.pushHudState(true);
        } else {
          this.enterTutorial();
          return;
        }
      }

      // 3-act cinematic camera flight across the world toward Awakening Pad
      const t = THREE.MathUtils.clamp((this.introIndex * 5.5 + this.introSlideTimer) / 16.5, 0, 1);
      const camX = THREE.MathUtils.lerp(-18, 0, t) + Math.sin(t * Math.PI) * 9;
      const camY = THREE.MathUtils.lerp(22, 4.2, t);
      const camZ = THREE.MathUtils.lerp(-35, 25.5, t);
      this.camera.position.set(camX, camY, camZ);
      const lookZ = THREE.MathUtils.lerp(-90, 16, t);
      const lookY = THREE.MathUtils.lerp(18, 1.4, t);
      this.camera.lookAt(0, lookY, lookZ);
    } else if (this.phase === 'ending_cinematic') {
      this.endingCinematicTimer += dt;
      const dur = 6.8;
      const t = THREE.MathUtils.clamp(this.endingCinematicTimer / dur, 0, 1);

      if (this.endingChoice === 'restore') {
        const ang = t * 1.4 - 0.6;
        this.camera.position.set(
          Math.sin(ang) * THREE.MathUtils.lerp(8, 22, t),
          THREE.MathUtils.lerp(3.2, 24.0, t),
          -104 + Math.cos(ang) * THREE.MathUtils.lerp(11, 28, t)
        );
        this.camera.lookAt(0, THREE.MathUtils.lerp(2.2, 18.0, t), -104);
      } else {
        this.camera.position.set(
          THREE.MathUtils.lerp(-6.5, 9.5, t),
          THREE.MathUtils.lerp(2.6, 8.2, t),
          THREE.MathUtils.lerp(-112, -90, t)
        );
        this.camera.lookAt(0, THREE.MathUtils.lerp(2.0, 4.5, t), THREE.MathUtils.lerp(-106, -52, t));
      }

      if (this.endingCinematicTimer >= dur) {
        this.finishEndingCinematic();
      } else {
        this.pushHudState(false);
      }
    }
  }

  private stepSimulation(dt: number, elapsed: number) {
    if (
      this.phase === 'menu' ||
      this.phase === 'loading' ||
      this.phase === 'intro' ||
      this.phase === 'ending_cinematic'
    ) {
      this.stepMenuOrCinematic(dt, elapsed);
      return;
    }

    if (this.phase === 'paused' || this.phase === 'ending' || this.phase === 'credits') {
      // Keep ambient visual world gently alive while gameplay physics freeze
      this.updateAtmosphere(dt);
      this.world.update(elapsed, dt);
      this.storySystem.update(elapsed, dt, false);
      return;
    }

    if (this.mapOpen) {
      this.updateAtmosphere(dt);
      this.world.update(elapsed, dt);
      this.storySystem.update(elapsed, dt, false);
      if (this.mapDiscoveryNoticeTimer > 0) {
        this.mapDiscoveryNoticeTimer -= dt;
        if (this.mapDiscoveryNoticeTimer <= 0) this.mapDiscoveryNotice = null;
      }
      this.pushHudState(false);
      return;
    }

    this.playTimeSeconds += dt;
    if (this.chronoCooldown > 0) {
      this.chronoCooldown = Math.max(0, this.chronoCooldown - dt);
    }

    this.updateAtmosphere(dt);

    // 1. Determine camera-relative movement vector on XZ plane
    _forward.set(-Math.sin(this.camYaw), 0, -Math.cos(this.camYaw)).normalize();
    _right.set(Math.cos(this.camYaw), 0, -Math.sin(this.camYaw)).normalize();

    let inputForward = this.touchMoveY;
    let inputRight = this.touchMoveX;
    if (this.keys['KeyW'] || this.keys['ArrowUp']) inputForward += 1;
    if (this.keys['KeyS'] || this.keys['ArrowDown']) inputForward -= 1;
    if (this.keys['KeyD'] || this.keys['ArrowRight']) inputRight += 1;
    if (this.keys['KeyA'] || this.keys['ArrowLeft']) inputRight -= 1;

    _moveDir.set(0, 0, 0);
    _moveDir.addScaledVector(_forward, inputForward);
    _moveDir.addScaledVector(_right, inputRight);

    const rawMag = _moveDir.length();
    const moveScale = Math.min(1, rawMag);
    const hasInput = rawMag > 0.04;
    if (hasInput) {
      _moveDir.divideScalar(rawMag);
    }

    // 2. Smooth acceleration & deceleration (supports analog stick speed scaling)
    const maxSpeed = 7.4 * moveScale;
    const accel = this.isGrounded ? 15 : 6.5;
    const targetVx = hasInput ? _moveDir.x * maxSpeed : 0;
    const targetVz = hasInput ? _moveDir.z * maxSpeed : 0;

    this.playerVel.x = THREE.MathUtils.damp(this.playerVel.x, targetVx, accel, dt);
    this.playerVel.z = THREE.MathUtils.damp(this.playerVel.z, targetVz, accel, dt);

    // 3. Jumping & gravity
    if (this.isGrounded) {
      this.coyoteTimer = 0.11;
    } else {
      this.coyoteTimer = Math.max(0, this.coyoteTimer - dt);
    }

    if (this.jumpQueued) {
      if (this.coyoteTimer > 0 && !this.outOfBounds) {
        this.playerVel.y = 8.8;
        this.isGrounded = false;
        this.coyoteTimer = 0;
        this.sound.playJump();
        if (this.phase === 'tutorial' && this.currentTutorialStep() === 'jump') {
          this.tutJumped = true;
        }
      }
      this.jumpQueued = false;
    }

    this.playerVel.y -= 23.0 * dt;
    this.playerVel.y = Math.max(-28, this.playerVel.y);

    // 4. Integrate position & resolve collisions
    const prevX = this.playerPos.x;
    const prevZ = this.playerPos.z;
    this.collisions.moveHorizontal(
      this.playerPos,
      this.playerVel.x * dt,
      this.playerVel.z * dt,
      0.42,
      1.45,
      this.playerVel.y <= 0
    );

    if (this.phase === 'tutorial') {
      this.tutMoveAccum += Math.hypot(this.playerPos.x - prevX, this.playerPos.z - prevZ);
    }

    const previousFeetY = this.playerPos.y;
    this.playerPos.y += this.playerVel.y * dt;
    const verticalCollision = this.collisions.resolveVertical(
      this.playerPos,
      previousFeetY,
      0.42,
      1.45
    );

    const supportY = this.collisions.getSupportHeight(
      this.playerPos.x,
      this.playerPos.z,
      this.playerPos.y,
      0.42
    );
    const wasGrounded = this.isGrounded;

    if (verticalCollision === 'landed') {
      if (!wasGrounded && this.playerVel.y < -3.5) {
        this.sound.playLand();
      }
      this.playerVel.y = 0;
      this.isGrounded = true;
    } else if (verticalCollision === 'ceiling') {
      this.playerVel.y = 0;
      this.isGrounded = false;
    } else if (this.playerPos.y <= supportY + 0.02 && this.playerVel.y <= 0) {
      if (!wasGrounded && this.playerVel.y < -3.5) {
        this.sound.playLand();
      }
      this.playerPos.y = supportY;
      this.playerVel.y = 0;
      this.isGrounded = true;
    } else if (this.playerPos.y > supportY + 0.08) {
      this.isGrounded = false;
    }

    // Out-of-bounds check
    const outsideHorizontal =
      this.playerPos.x < PLAYABLE_BOUNDS.minX - 6 ||
      this.playerPos.x > PLAYABLE_BOUNDS.maxX + 6 ||
      this.playerPos.z < PLAYABLE_BOUNDS.minZ - 10 ||
      this.playerPos.z > PLAYABLE_BOUNDS.maxZ + 8;
    const fellIntoAbyss = this.playerPos.y < PLAYABLE_BOUNDS.abyssY;

    if ((fellIntoAbyss || outsideHorizontal) && !this.outOfBounds) {
      this.outOfBounds = true;
      this.exitPointerLock();
      this.pushHudState(true);
    }

    // 5. Smooth character facing toward velocity / input direction
    const horizSpeed = Math.hypot(this.playerVel.x, this.playerVel.z);
    let turnRate = 0;
    if (hasInput) {
      const targetYaw = Math.atan2(_moveDir.x, _moveDir.z);
      const diff = shortestAngleDiff(this.playerYaw, targetYaw);
      const prevYaw = this.playerYaw;
      this.playerYaw += diff * (1 - Math.exp(-12 * dt));
      turnRate = (this.playerYaw - prevYaw) / Math.max(dt, 0.001);
    }

    this.robot.root.position.copy(this.playerPos);
    this.robot.root.rotation.y = this.playerYaw;
    this.robot.update(dt, elapsed, horizSpeed, this.playerVel.y, this.isGrounded, turnRate, () => {
      this.sound.playStep(0.92 + Math.random() * 0.16);
    });
    this.robot.updateContactShadow(Math.max(0, this.playerPos.y - supportY));

    // Update carried Magnetic Arm object & tether beam
    if (this.carriedMagnetObj) {
      const holdX = this.playerPos.x + Math.sin(this.playerYaw) * 1.65;
      const holdZ = this.playerPos.z + Math.cos(this.playerYaw) * 1.65;
      const holdY = Math.max(this.playerPos.y + 0.72, groundHeightAt(holdX, holdZ) + 0.35);
      _magnetHoldPos.set(holdX, holdY, holdZ);
      this.carriedMagnetObj.mesh.position.lerp(_magnetHoldPos, 1 - Math.exp(-14 * dt));
      _chestOrigin.set(this.playerPos.x, this.playerPos.y + 0.9, this.playerPos.z);
      this.storySystem.updateCarryBeam(
        _chestOrigin,
        this.carriedMagnetObj.mesh.position.clone().setY(this.carriedMagnetObj.mesh.position.y + 0.5)
      );
    } else {
      this.storySystem.updateCarryBeam(null, null);
    }

    this.nearbyMagnetObj = this.updateNearbyMagnetTarget();

    // 6. Smooth third-person camera follow (or milestone cinematic shot override)
    if (this.activeCinematic) {
      this.activeCinematic.elapsed += dt;
      const u = THREE.MathUtils.clamp(this.activeCinematic.elapsed / this.activeCinematic.duration, 0, 1);
      const ease = u * u * (3 - 2 * u);
      _cinPos.copy(this.activeCinematic.fromPos).lerp(this.activeCinematic.toPos, ease);
      _cinLook.copy(this.activeCinematic.fromLook).lerp(this.activeCinematic.toLook, ease);
      this.camera.position.copy(_cinPos);
      this.camera.lookAt(_cinLook);
      if (this.activeCinematic.elapsed >= this.activeCinematic.duration) {
        this.activeCinematic = null;
        this.pushHudState(true);
      }
    } else {
      this.computeDesiredCamera(_lookTarget, _desiredCamPos);
      const camDamp = 10.5;
      _currentCamPos.x = THREE.MathUtils.damp(_currentCamPos.x, _desiredCamPos.x, camDamp, dt);
      _currentCamPos.y = THREE.MathUtils.damp(_currentCamPos.y, _desiredCamPos.y, camDamp, dt);
      _currentCamPos.z = THREE.MathUtils.damp(_currentCamPos.z, _desiredCamPos.z, camDamp, dt);

      const postGroundY = groundHeightAt(_currentCamPos.x, _currentCamPos.z) + 0.45;
      if (_currentCamPos.y < postGroundY) {
        _currentCamPos.y = postGroundY;
      }

      _currentLookTarget.x = THREE.MathUtils.damp(_currentLookTarget.x, _lookTarget.x, 14, dt);
      _currentLookTarget.y = THREE.MathUtils.damp(_currentLookTarget.y, _lookTarget.y, 14, dt);
      _currentLookTarget.z = THREE.MathUtils.damp(_currentLookTarget.z, _lookTarget.z, 14, dt);

      this.camera.position.copy(_currentCamPos);
      this.camera.lookAt(_currentLookTarget);
    }

    // 7. World ambient & story system update + level transitions
    this.world.update(elapsed, dt);
    this.storySystem.update(
      elapsed,
      dt,
      this.phase === 'gameplay',
      this.playerPos,
      this.carriedMagnetObj?.id ?? null
    );

    const detectedLevel = this.computeLevelId();
    if (detectedLevel !== this.currentLevelId) {
      this.currentLevelId = detectedLevel;
      this.updateMusicMood();
      this.showLevelBanner(detectedLevel);
      if (detectedLevel === 'level3') {
        this.checkpoint = 'substation';
        this.saveCurrentGame();
      } else if (detectedLevel === 'level4') {
        this.checkpoint = 'origin_gate';
        this.saveCurrentGame();
      }
    }

    this.mapDiscoveryScanTimer -= dt;
    if (this.mapDiscoveryScanTimer <= 0) {
      this.mapDiscoveryScanTimer = 0.25;
      const discoveries = this.mapSystem.discoverNearby(
        this.getMapLevelId(),
        this.playerPos.x,
        this.playerPos.z,
        this.progress,
        this.timeState,
        this.discoveredMapIds,
        this.storySystem.getMapLocationOverrides()
      );
      if (discoveries.length > 0) {
        this.mapDiscoveryNotice = discoveries.join(', ');
        this.mapDiscoveryNoticeTimer = 4;
        this.saveCurrentGame();
        this.pushHudState(true);
      }
    }
    if (this.mapDiscoveryNoticeTimer > 0) {
      this.mapDiscoveryNoticeTimer -= dt;
      if (this.mapDiscoveryNoticeTimer <= 0) this.mapDiscoveryNotice = null;
    }

    // Spatial arrival cinematics (only during active gameplay when no other shot is playing)
    if (this.phase === 'gameplay' && !this.activeCinematic) {
      if (
        this.progress.awakeningBridgeActivated &&
        !this.progress.seenRailwayView &&
        this.playerPos.z < 10.6
      ) {
        this.progress.seenRailwayView = true;
        this.saveCurrentGame();
        this.triggerCinematicShot(
          'Sector 4 · The Forgotten Railway',
          'A severed freight corridor stretching beneath the distant spire',
          new THREE.Vector3(0, 3.6, 10.2),
          new THREE.Vector3(2.8, 5.2, 6.2),
          new THREE.Vector3(0, 1.6, -2.0),
          new THREE.Vector3(-4.0, 2.2, -16.0),
          2.8
        );
      } else if (
        !this.progress.seenSubstationView &&
        this.playerPos.x < -11.5 &&
        this.playerPos.z < -7.5 &&
        this.playerPos.z > -25.5
      ) {
        this.progress.seenSubstationView = true;
        this.saveCurrentGame();
        this.triggerCinematicShot(
          'Substation 02 · Grid Distribution',
          'Dormant transformers and silos guard the northern power trunk',
          new THREE.Vector3(-11.0, 3.8, -8.5),
          new THREE.Vector3(-14.2, 5.4, -12.5),
          new THREE.Vector3(-22.5, 2.5, -17.5),
          new THREE.Vector3(-25.5, 3.6, -18.5),
          2.7
        );
      } else if (
        !this.progress.seenOriginGateView &&
        this.playerPos.z < -38.5 &&
        Math.abs(this.playerPos.x) < 16.0
      ) {
        this.progress.seenOriginGateView = true;
        this.saveCurrentGame();
        this.triggerCinematicShot(
          'The Origin Access Gate',
          this.progress.originGateOpened
            ? 'Blast doors parted — the viaduct leads straight to The Origin'
            : 'Monolith blast doors stand sealed behind dormant conduit lines',
          new THREE.Vector3(0, 4.0, -39.5),
          new THREE.Vector3(0, 6.4, -45.5),
          new THREE.Vector3(0, 5.5, -55.0),
          new THREE.Vector3(0, 8.2, -62.0),
          2.8
        );
      } else if (
        this.currentLevelId === 'level4' &&
        !this.progress.enteredOriginChamber &&
        this.playerPos.z < -91.5
      ) {
        this.progress.enteredOriginChamber = true;
        this.checkpoint = 'origin_chamber';
        this.saveCurrentGame();
        this.triggerCinematicShot(
          'THE ORIGIN · Central AI Chamber',
          'At the heart of the spire lies the reason everything stopped',
          new THREE.Vector3(0, 3.0, -91.2),
          new THREE.Vector3(0, 4.2, -96.8),
          new THREE.Vector3(0, 16.0, -104.0),
          new THREE.Vector3(0, 5.2, -106.5),
          3.1
        );
      }
    }

    if (this.levelBanner && this.levelBannerTimer > 0) {
      this.levelBannerTimer -= dt;
      if (this.levelBannerTimer <= 0) {
        this.levelBanner = null;
        this.pushHudState(true);
      }
    }

    if (this.phase === 'tutorial') {
      this.advanceTutorialIfReady();
    }

    if (this.activeLog && this.logTimer > 0) {
      this.logTimer -= dt;
      if (this.logTimer <= 0) {
        this.activeLog = null;
        this.pushHudState(true);
      }
    }

    const nearby = this.getNearestInteractable();
    const nearbyId = nearby?.id ?? null;
    if (nearbyId !== this.lastNearbyId || elapsed - this.lastHudPush > 0.2) {
      this.lastNearbyId = nearbyId;
      this.pushHudState(false, nearby);
    }
  }

  private pushHudState(force: boolean, precomputedNearby?: InteractableTarget | null) {
    const now = performance.now() * 0.001;
    if (!force && now - this.lastHudPush < 0.08) return;
    this.lastHudPush = now;

    const nearby = precomputedNearby !== undefined ? precomputedNearby : this.getNearestInteractable();
    const discoveredCount = this.allInteractables.filter((i) => i.activated).length;
    const saved = loadSavedGame();
    const obj = this.storySystem?.getCurrentObjective(this.carriedMagnetObj?.id ?? null) ?? {
      title: 'Awakening Pad',
      detail: 'Explore the forgotten world.',
      puzzlesSolved: 0,
      targetPos: null,
    };

    const loadingIdx = Math.min(
      LOADING_MESSAGES.length - 1,
      Math.floor(this.loadingProgress * LOADING_MESSAGES.length)
    );
    const introSlide = INTRO_SLIDES[Math.min(this.introIndex, INTRO_SLIDES.length - 1)];

    const endingMeta =
      this.phase === 'ending_cinematic' && this.endingChoice
        ? this.endingChoice === 'restore'
          ? {
              choice: 'restore' as const,
              title: 'ENDING A · THE WORLD RESTORED',
              narrative:
                'Unit R-07 writes empathy for the smallest fragments into Central AI. Dormant conduits and cities ignite once more across the valley.',
              quote: 'THE WORLD HAS BEEN RESTORED. BUT HAS IT LEARNED?',
              progress: THREE.MathUtils.clamp(this.endingCinematicTimer / 6.8, 0, 1),
            }
          : {
              choice: 'destroy' as const,
              title: 'ENDING B · SILENCE & GROWTH',
              narrative:
                'Central Control shuts down forever. Beneath warming sunlight, wild life reclaims the silent chamber around Unit R-07.',
              quote: 'NOT EVERYTHING NEEDS TO BE PERFECT TO BE WORTH SAVING.',
              progress: THREE.MathUtils.clamp(this.endingCinematicTimer / 6.8, 0, 1),
            }
        : null;

    this.onHudUpdate({
      phase: this.phase,
      previousActivePhase: this.previousActivePhase,
      hasSaveData: saved !== null,
      saveCheckpointLabel: saved ? CHECKPOINT_LABELS[saved.checkpoint] : null,

      loading: {
        progress: this.loadingProgress,
        message: LOADING_MESSAGES[loadingIdx],
        ready: this.loadingAssetsDone && this.loadingProgress >= 1,
      },
      intro: {
        ...introSlide,
        index: this.introIndex,
        total: INTRO_SLIDES.length,
      },
      tutorial: this.getTutorialHud(),

      levelId: this.currentLevelId,
      levelLabel: LEVEL_LABELS[this.currentLevelId],
      levelBanner: this.levelBanner,
      cinematic: this.activeCinematic
        ? {
            active: true,
            title: this.activeCinematic.title,
            subtitle: this.activeCinematic.subtitle,
          }
        : null,

      timeState: this.timeState,
      chronoCooldown: this.chronoCooldown,
      chronoUnlocked: this.progress.chronoUnlocked,
      magneticArmUnlocked: this.progress.magneticArmUnlocked,
      carryingMagnetObject: this.carriedMagnetObj?.label ?? null,
      nearbyMagnetTarget: this.nearbyMagnetObj?.label ?? null,

      checkpoint: this.checkpoint,
      checkpointLabel: CHECKPOINT_LABELS[this.checkpoint],
      objectiveTitle: this.phase === 'tutorial' ? 'Unit Calibration' : obj.title,
      objectiveDetail:
        this.phase === 'tutorial'
          ? this.getTutorialHud()?.instruction ?? 'Complete Awakening Pad calibration.'
          : obj.detail,
      puzzlesSolved: obj.puzzlesSolved,
      totalPuzzles: 4,

      pointerLocked: this.pointerLocked,
      hasInteractedOnce: this.hasInteractedOnce,
      outOfBounds: this.outOfBounds,
      nearbyInteractable: nearby
        ? {
            id: nearby.id,
            label: nearby.label,
            title: nearby.title,
            activated: nearby.activated,
          }
        : null,
      activeLog: this.activeLog,
      discoveredCount,
      totalInteractables: this.allInteractables.length,
      endingChoice: this.endingChoice,
      endingCompleted: this.endingCompleted,
      endingCinematic: endingMeta,
      completedEndings: [...this.completedEndings],
      playTimeSeconds: Math.round(this.playTimeSeconds),

      settings: { ...this.settings },
      soundEnabled: this.settings.soundEnabled,
      vibrationSupported: typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function',
      touchDeviceDetected: this.touchDeviceDetected,
      webglError: this.webglError,
      mapOpen: this.mapOpen,
      map: this.mapSystem.createSnapshot({
        level: this.getMapLevelId(),
        player: { x: this.playerPos.x, z: this.playerPos.z, yaw: this.playerYaw },
        timeline: this.timeState,
        progress: this.progress,
        objective: obj.targetPos
          ? {
              name: obj.title,
              x: obj.targetPos.x,
              z: obj.targetPos.z,
              timeline: obj.targetTimeline ?? 'both',
            }
          : null,
      }),
    });
  }

  private afterDraw(cb: () => void) {
    const gl = this.renderer.getContext() as WebGL2RenderingContext;
    if (typeof gl.fenceSync === 'function') {
      try {
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
        let polls = 0;
        const poll = () => {
          if (this.disposed) return;
          polls += 1;
          const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
          if (state === gl.UNSIGNALED && polls < 10) {
            this.frameId = window.setTimeout(poll, 8);
          } else {
            if (sync) gl.deleteSync(sync);
            this.frameId = window.setTimeout(cb, 65);
          }
        };
        this.frameId = window.setTimeout(poll, 8);
        return;
      } catch {
        // Fall through to standard timer scheduling
      }
    }
    this.frameId = window.setTimeout(cb, 65);
  }

  private startLoop() {
    let loggedLoopError = false;
    const tick = () => {
      if (this.disposed) return;
      try {
        const rawDt = this.clock.getDelta();
        const dt = Math.min(rawDt, 0.05);
        const elapsed = this.clock.elapsedTime;

        this.stepSimulation(dt, elapsed);
        this.renderer.render(this.scene, this.camera);
      } catch (err) {
        if (!loggedLoopError) {
          loggedLoopError = true;
          console.error('[RE:ASSEMBLE] Render loop warning:', err);
        }
      }

      if (this.isSoftwareGl) {
        this.afterDraw(tick);
      } else {
        this.frameId = requestAnimationFrame(tick);
      }
    };

    if (this.isSoftwareGl) {
      this.frameId = window.setTimeout(tick, 16);
    } else {
      this.frameId = requestAnimationFrame(tick);
    }
  }

  public dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.frameId);
    clearTimeout(this.frameId);

    this.exitPointerLock();
    this.unbindEvents();
    this.sound.dispose();
    this.robot.dispose();
    this.storySystem.dispose();
    this.world.dispose();
    this.assetManager.dispose();
    this.materials.dispose();
    this.envRT?.dispose();
    this.renderer.dispose();

    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
