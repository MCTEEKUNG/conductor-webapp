/**
 * Pixel-exact MediaPipe Holistic Landmark Canvas Overlay.
 *
 * Renders upper-body pose, key face landmarks, and both 21-point hand skeletons
 * aligned to either `object-fit: cover` (mirrored live webcam) or
 * `object-fit: contain` (unmirrored test clip replay).
 */
import type { LandmarksPayload, Point3D } from './handsfree';

const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [9, 13], [13, 14], [14, 15], [15, 16],// Ring
  [13, 17], [17, 18], [18, 19], [19, 20], // Pinky
  [0, 17],                              // Palm base
];

const POSE_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [11, 12], // Shoulders
  [11, 13], [13, 15], // Left arm
  [12, 14], [14, 16], // Right arm
];

const POSE_JOINTS = [11, 12, 13, 14, 15, 16] as const;

// Subtle key facial landmarks (brows, eyes, nose tip, mouth corners/lips)
const FACE_KEY_INDICES = [1, 13, 14, 33, 61, 70, 105, 133, 263, 291, 300, 334, 362] as const;

type DrawOptions = {
  mirrored: boolean;
  fit: 'cover' | 'contain';
  signing: boolean;
};

function isValid(p: Point3D | undefined): p is Point3D {
  return Boolean(p && Number.isFinite(p.x) && Number.isFinite(p.y));
}

export function clearHolisticOverlay(canvas: HTMLCanvasElement | null): void {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
}

export function drawHolisticOverlay(
  canvas: HTMLCanvasElement | null,
  video: HTMLVideoElement | null,
  landmarks: LandmarksPayload | null,
  options: DrawOptions,
): void {
  if (!canvas || !video) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(rect.width * dpr);
  const targetH = Math.round(rect.height * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, targetW, targetH);
  if (!landmarks) return;

  const vw = video.videoWidth || rect.width;
  const vh = video.videoHeight || rect.height;
  const videoRatio = vw / vh;
  const boxRatio = rect.width / rect.height;

  let drawW = rect.width;
  let drawH = rect.height;
  let offsetX = 0;
  let offsetY = 0;

  if (options.fit === 'cover') {
    if (videoRatio > boxRatio) {
      drawH = rect.height;
      drawW = rect.height * videoRatio;
      offsetX = (rect.width - drawW) / 2;
    } else {
      drawW = rect.width;
      drawH = rect.width / videoRatio;
      offsetY = (rect.height - drawH) / 2;
    }
  } else {
    if (videoRatio > boxRatio) {
      drawW = rect.width;
      drawH = rect.width / videoRatio;
      offsetY = (rect.height - drawH) / 2;
    } else {
      drawH = rect.height;
      drawW = rect.height * videoRatio;
      offsetX = (rect.width - drawW) / 2;
    }
  }

  const mapPt = (p: Point3D): [number, number] => {
    const nx = options.mirrored ? 1 - p.x : p.x;
    return [(offsetX + nx * drawW) * dpr, (offsetY + p.y * drawH) * dpr];
  };

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // 1. Upper-body Pose skeleton
  const pose = landmarks.pose;
  if (Array.isArray(pose) && pose.length > 16) {
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.42)';
    ctx.lineWidth = 2.2 * dpr;
    ctx.beginPath();
    for (const [a, b] of POSE_CONNECTIONS) {
      if (isValid(pose[a]) && isValid(pose[b])) {
        const [ax, ay] = mapPt(pose[a]);
        const [bx, by] = mapPt(pose[b]);
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
      }
    }
    ctx.stroke();

    ctx.fillStyle = 'rgba(248, 250, 252, 0.65)';
    for (const idx of POSE_JOINTS) {
      if (isValid(pose[idx])) {
        const [x, y] = mapPt(pose[idx]);
        ctx.beginPath();
        ctx.arc(x, y, 3.2 * dpr, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // 2. Subtle Face keypoints
  const face = landmarks.face;
  if (Array.isArray(face) && face.length > 362) {
    ctx.fillStyle = 'rgba(251, 191, 36, 0.55)';
    for (const idx of FACE_KEY_INDICES) {
      if (isValid(face[idx])) {
        const [x, y] = mapPt(face[idx]);
        ctx.beginPath();
        ctx.arc(x, y, 2.0 * dpr, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // 3. Hand skeletons (Left = emerald, Right = sky-cyan)
  const drawHand = (pts: Point3D[] | undefined, strokeColor: string, glowColor: string) => {
    if (!Array.isArray(pts) || pts.length < 21) return;
    ctx.save();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = (options.signing ? 3.0 : 2.4) * dpr;
    if (options.signing) {
      ctx.shadowColor = glowColor;
      ctx.shadowBlur = 8 * dpr;
    }
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      if (isValid(pts[a]) && isValid(pts[b])) {
        const [ax, ay] = mapPt(pts[a]);
        const [bx, by] = mapPt(pts[b]);
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
      }
    }
    ctx.stroke();
    ctx.restore();

    for (let i = 0; i < 21; i += 1) {
      if (!isValid(pts[i])) continue;
      const [x, y] = mapPt(pts[i]);
      const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
      ctx.fillStyle = isTip ? '#ffffff' : strokeColor;
      ctx.beginPath();
      ctx.arc(x, y, (isTip ? 3.8 : 2.6) * dpr, 0, Math.PI * 2);
      ctx.fill();
    }
  };

  drawHand(landmarks.left_hand, '#34d399', 'rgba(16, 185, 129, 0.65)');
  drawHand(landmarks.right_hand, '#38bdf8', 'rgba(56, 189, 248, 0.65)');

  ctx.restore();
}
