import { describe, expect, test } from 'bun:test';
import { HandsFreeDetector, type CapturedFrame, type Point3D } from '../src/handsfree';

function makeHand(cx: number, cy: number): Point3D[] {
  return Array.from({ length: 21 }, (_, idx) => ({
    x: cx + idx * 0.002,
    y: cy - idx * 0.002,
    z: 0,
  }));
}

function makePose(): Point3D[] {
  const pose: Point3D[] = Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  pose[11] = { x: 0.4, y: 0.5, z: 0 };
  pose[12] = { x: 0.6, y: 0.5, z: 0 };
  return pose;
}

function frame(seq: number, ms: number, rightHand: Point3D[] | null): CapturedFrame {
  return {
    sequence: seq,
    captured_at_ms: ms,
    landmarks: {
      pose: makePose(),
      right_hand: rightHand ?? [],
      left_hand: [],
      face: [],
    },
  };
}

describe('HandsFreeDetector', () => {
  test('stays idle when hands are absent or resting still at lap level', () => {
    const det = new HandsFreeDetector();
    for (let i = 0; i < 12; i += 1) {
      const step = det.push(frame(i, i * 100, makeHand(0.5, 0.96)));
      expect(step.state).toBe('idle');
      expect(step.inSigningZone).toBe(false);
      expect(step.committedFrames).toBeNull();
    }
  });

  test('auto-captures a raised signing gesture and auto-commits after resting pause', () => {
    const det = new HandsFreeDetector();
    let committed: CapturedFrame[] | null = null;
    const states: string[] = [];

    // 0..3: idle (no hands)
    for (let i = 0; i < 4; i += 1) {
      states.push(det.push(frame(i, i * 100, null)).state);
    }
    // 4..12: active signing in chest/face zone (0.8s)
    for (let i = 4; i <= 12; i += 1) {
      const cx = 0.5 + 0.08 * Math.sin((i - 4) * 0.9);
      const cy = 0.42 + 0.05 * Math.cos((i - 4) * 0.9);
      const step = det.push(frame(i, i * 100, makeHand(cx, cy)));
      states.push(step.state);
      expect(step.committedFrames).toBeNull();
    }
    // 13..22: hands drop / rest for 900ms -> should auto-commit around 650-700ms pause
    for (let i = 13; i <= 22; i += 1) {
      const step = det.push(frame(i, i * 100, null));
      states.push(step.state);
      if (step.committedFrames) {
        committed = step.committedFrames;
      }
    }

    expect(states).toContain('signing');
    expect(states).toContain('settling');
    expect(committed).not.toBeNull();
    expect(committed!.length).toBeGreaterThanOrEqual(8);
    expect(committed!.length).toBeLessThanOrEqual(16);
  });

  test('auto-commits long continuous signing at maxBurstMs without waiting for a pause', () => {
    const det = new HandsFreeDetector({ maxBurstMs: 2000 });
    let committed: CapturedFrame[] | null = null;
    for (let i = 0; i < 28; i += 1) {
      const cx = 0.5 + 0.1 * Math.sin(i * 0.8);
      const step = det.push(frame(i, i * 100, makeHand(cx, 0.45)));
      if (step.committedFrames) {
        committed = step.committedFrames;
        break;
      }
    }
    expect(committed).not.toBeNull();
    expect(committed!.length).toBeGreaterThanOrEqual(15);
  });
});
