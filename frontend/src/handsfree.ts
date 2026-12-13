/**
 * Hands-Free Always-On Sign Capture State Machine.
 *
 * Watches live MediaPipe landmark frames from an always-on camera and
 * automatically detects when the user raises their hands to sign (`signing`),
 * pauses/lowers their hands (`settling`), and emits a cleanly trimmed gesture
 * clip (`committedFrames`) without requiring any start/stop buttons.
 */

export type Point3D = { x: number; y: number; z?: number };

export type LandmarksPayload = {
  pose?: Point3D[];
  face?: Point3D[];
  left_hand?: Point3D[];
  right_hand?: Point3D[];
};

export type CapturedFrame = {
  sequence: number;
  captured_at_ms: number;
  landmarks: LandmarksPayload;
};

export type HandsFreeState = 'idle' | 'signing' | 'settling';

export type HandsFreeConfig = {
  /** Pre-roll frames prepended when signing starts so gesture onset is preserved. */
  preRollFrames: number;
  /** Consecutive active frames required before leaving idle. */
  minStartFrames: number;
  /** Normalized hand speed (shoulder-widths / sec) to enter signing state. */
  startSpeed: number;
  /** Normalized hand speed to sustain signing state (hysteresis below startSpeed). */
  holdSpeed: number;
  /** Pause/rest duration (ms) after hands slow or drop before committing the gesture. */
  settlePauseMs: number;
  /** Minimum frames required in a trimmed clip to emit. */
  minCommitFrames: number;
  /** Minimum active gesture duration (ms) to emit. */
  minCommitMs: number;
  /** Safety ceiling (ms) for continuous signing without pause before auto-committing. */
  maxBurstMs: number;
};

export const DEFAULT_HANDSFREE_CONFIG: HandsFreeConfig = {
  preRollFrames: 4,
  minStartFrames: 2,
  startSpeed: 0.22,
  holdSpeed: 0.14,
  settlePauseMs: 650,
  minCommitFrames: 4,
  minCommitMs: 250,
  maxBurstMs: 5500,
};

export type HandsFreeStep = {
  state: HandsFreeState;
  hasHands: boolean;
  inSigningZone: boolean;
  /** Normalized 0..1 visual meter for live HUD feedback. */
  motionLevel: number;
  /** Non-null on the exact frame a gesture completes and should be sent to the backend. */
  committedFrames: CapturedFrame[] | null;
};

function isFinitePoint(p: Point3D | undefined): p is Point3D {
  return Boolean(p && Number.isFinite(p.x) && Number.isFinite(p.y));
}

function handPoints(hand: Point3D[] | undefined): Point3D[] | null {
  if (!Array.isArray(hand) || hand.length < 21) return null;
  if (!isFinitePoint(hand[0]) || !isFinitePoint(hand[9])) return null;
  return hand;
}

function shoulderMetrics(pose: Point3D[] | undefined): { scale: number; floorY: number } {
  if (Array.isArray(pose) && pose.length > 12 && isFinitePoint(pose[11]) && isFinitePoint(pose[12])) {
    const dx = pose[11].x - pose[12].x;
    const dy = pose[11].y - pose[12].y;
    const dist = Math.hypot(dx, dy);
    const scale = Number.isFinite(dist) && dist > 0.05 ? Math.min(2.0, Math.max(0.05, dist)) : 0.25;
    const shoulderY = (pose[11].y + pose[12].y) / 2;
    // Allow signs from head down to waist/upper lap, exclude resting hands at bottom edge
    const floorY = Math.min(0.93, shoulderY + scale * 1.75);
    return { scale, floorY };
  }
  return { scale: 0.25, floorY: 0.88 };
}

function meanHandDisplacement(prev: Point3D[] | null, curr: Point3D[] | null): number | null {
  if (!prev || !curr) return null;
  let sum = 0;
  let count = 0;
  const len = Math.min(21, prev.length, curr.length);
  for (let i = 0; i < len; i += 1) {
    const a = prev[i];
    const b = curr[i];
    if (isFinitePoint(a) && isFinitePoint(b)) {
      sum += Math.hypot(b.x - a.x, b.y - a.y);
      count += 1;
    }
  }
  return count > 0 ? sum / count : null;
}

export class HandsFreeDetector {
  private readonly cfg: HandsFreeConfig;
  private state: HandsFreeState = 'idle';
  private preRoll: CapturedFrame[] = [];
  private buffer: CapturedFrame[] = [];
  private consecutiveActive = 0;
  private lastActiveAtMs = 0;
  private lastActiveBufferIndex = -1;
  private gestureStartMs = 0;
  private prevTsMs: number | null = null;
  private prevLeft: Point3D[] | null = null;
  private prevRight: Point3D[] | null = null;
  private smoothedSpeed = 0;

  constructor(overrides: Partial<HandsFreeConfig> = {}) {
    this.cfg = { ...DEFAULT_HANDSFREE_CONFIG, ...overrides };
  }

  reset(): void {
    this.state = 'idle';
    this.preRoll = [];
    this.buffer = [];
    this.consecutiveActive = 0;
    this.lastActiveAtMs = 0;
    this.lastActiveBufferIndex = -1;
    this.gestureStartMs = 0;
    this.prevTsMs = null;
    this.prevLeft = null;
    this.prevRight = null;
    this.smoothedSpeed = 0;
  }

  push(frame: CapturedFrame): HandsFreeStep {
    const ts = frame.captured_at_ms;
    const left = handPoints(frame.landmarks?.left_hand);
    const right = handPoints(frame.landmarks?.right_hand);
    const hasHands = Boolean(left || right);
    const { scale, floorY } = shoulderMetrics(frame.landmarks?.pose);

    const leftRaised = Boolean(left && left[0].y <= floorY);
    const rightRaised = Boolean(right && right[0].y <= floorY);
    const inSigningZone = hasHands && (leftRaised || rightRaised);

    let rawSpeed = 0;
    if (this.prevTsMs !== null && ts > this.prevTsMs) {
      const dtSec = Math.max(0.02, (ts - this.prevTsMs) / 1000);
      const dl = meanHandDisplacement(this.prevLeft, left);
      const dr = meanHandDisplacement(this.prevRight, right);
      if (dl !== null && dr !== null) {
        rawSpeed = Math.max(dl, dr) / scale / dtSec;
      } else if (dl !== null) {
        rawSpeed = dl / scale / dtSec;
      } else if (dr !== null) {
        rawSpeed = dr / scale / dtSec;
      } else if (inSigningZone && !this.prevLeft && !this.prevRight) {
        // Hand just entered signing zone -> treat as onset movement
        rawSpeed = this.cfg.startSpeed * 1.1;
      }
    }

    this.smoothedSpeed = this.smoothedSpeed * 0.35 + rawSpeed * 0.65;
    this.prevTsMs = ts;
    this.prevLeft = left;
    this.prevRight = right;

    const motionLevel = Math.min(1, Math.max(0, this.smoothedSpeed / 1.2));

    if (this.state === 'idle') {
      this.preRoll.push(frame);
      if (this.preRoll.length > this.cfg.preRollFrames) {
        this.preRoll.shift();
      }
      const isStarting = inSigningZone && this.smoothedSpeed >= this.cfg.startSpeed;
      if (isStarting) {
        this.consecutiveActive += 1;
        if (this.consecutiveActive >= this.cfg.minStartFrames) {
          this.state = 'signing';
          this.buffer = [...this.preRoll];
          this.gestureStartMs = this.buffer[0]?.captured_at_ms ?? ts;
          this.lastActiveAtMs = ts;
          this.lastActiveBufferIndex = this.buffer.length - 1;
          this.preRoll = [];
        }
      } else {
        this.consecutiveActive = 0;
      }
      return { state: this.state, hasHands, inSigningZone, motionLevel, committedFrames: null };
    }

    // State is 'signing' or 'settling'
    this.buffer.push(frame);
    const isHolding = inSigningZone && this.smoothedSpeed >= this.cfg.holdSpeed;
    if (isHolding) {
      this.state = 'signing';
      this.lastActiveAtMs = ts;
      this.lastActiveBufferIndex = this.buffer.length - 1;
    } else {
      this.state = 'settling';
    }

    const idleMs = ts - this.lastActiveAtMs;
    const totalMs = ts - this.gestureStartMs;
    const shouldCommit = idleMs >= this.cfg.settlePauseMs || totalMs >= this.cfg.maxBurstMs;

    if (!shouldCommit) {
      return { state: this.state, hasHands, inSigningZone, motionLevel, committedFrames: null };
    }

    // Trim trailing idle settle frames (preserve up to 2 offset frames)
    const endIdx = Math.min(this.buffer.length, Math.max(1, this.lastActiveBufferIndex + 3));
    const trimmed = this.buffer.slice(0, endIdx);
    const durMs =
      trimmed.length >= 2
        ? trimmed[trimmed.length - 1].captured_at_ms - trimmed[0].captured_at_ms
        : 0;

    // Reset state cleanly for the next gesture
    this.state = 'idle';
    this.buffer = [];
    this.preRoll = [frame];
    this.consecutiveActive = 0;
    this.lastActiveAtMs = 0;
    this.lastActiveBufferIndex = -1;
    this.gestureStartMs = 0;

    if (trimmed.length >= this.cfg.minCommitFrames && durMs >= this.cfg.minCommitMs) {
      return { state: 'idle', hasHands, inSigningZone, motionLevel, committedFrames: trimmed };
    }
    return { state: 'idle', hasHands, inSigningZone, motionLevel, committedFrames: null };
  }

  /** Force-commit any buffered active gesture (e.g., when a replayed test clip ends). */
  flush(): CapturedFrame[] | null {
    if (this.state === 'idle' || this.buffer.length < this.cfg.minCommitFrames) {
      this.reset();
      return null;
    }
    const endIdx = Math.min(this.buffer.length, Math.max(1, this.lastActiveBufferIndex + 3));
    const trimmed = this.buffer.slice(0, endIdx);
    const durMs =
      trimmed.length >= 2
        ? trimmed[trimmed.length - 1].captured_at_ms - trimmed[0].captured_at_ms
        : 0;
    this.reset();
    if (trimmed.length >= this.cfg.minCommitFrames && durMs >= this.cfg.minCommitMs) {
      return trimmed;
    }
    return null;
  }
}
