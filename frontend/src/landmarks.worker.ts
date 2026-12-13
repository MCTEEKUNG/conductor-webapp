import { FilesetResolver, HandLandmarker, FaceLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';

let hands: HandLandmarker;
let face: FaceLandmarker;
let pose: PoseLandmarker;
let lastTimestamp = 0;
let frameCounter = 0;
let cachedFace: unknown[] = [];
let activeDelegate: 'GPU' | 'CPU' = 'CPU';

async function initModels(vision: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>, delegate: 'GPU' | 'CPU') {
  const options = { runningMode: 'VIDEO' as const };
  const [h, f, p] = await Promise.all([
    HandLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: {
        modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        delegate,
      },
      numHands: 2,
      // Lower thresholds keep fast-moving blurred signing hands locked on!
      minHandDetectionConfidence: 0.3,
      minHandPresenceConfidence: 0.3,
      minTrackingConfidence: 0.3,
    }),
    FaceLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: {
        modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
        delegate,
      },
      numFaces: 1,
      minFaceDetectionConfidence: 0.35,
      minFacePresenceConfidence: 0.35,
      minTrackingConfidence: 0.35,
    }),
    PoseLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: {
        modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
        delegate,
      },
      numPoses: 1,
      minPoseDetectionConfidence: 0.35,
      minPosePresenceConfidence: 0.35,
      minTrackingConfidence: 0.35,
    }),
  ]);
  hands = h;
  face = f;
  pose = p;
  activeDelegate = delegate;
}

self.onmessage = async (event: MessageEvent) => {
  const data = event.data;
  if (data.type === 'init') {
    try {
      const vision = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm', true);
      try {
        await initModels(vision, 'GPU');
      } catch {
        // Fallback to CPU WASM cleanly if WebGL is unavailable in Worker
        await initModels(vision, 'CPU');
      }
      self.postMessage({ type: 'ready', delegate: activeDelegate });
    } catch (error) {
      self.postMessage({ type: 'error', message: String(error) });
    }
  } else if (data.type === 'frame' && hands && face && pose) {
    const bitmap = data.bitmap as ImageBitmap;
    try {
      const started = performance.now();
      const time = Math.max(lastTimestamp + 1, data.timestamp);
      lastTimestamp = time;
      frameCounter += 1;

      const handResult = hands.detectForVideo(bitmap, time);
      const poseResult = pose.detectForVideo(bitmap, time);
      // Face moves slowly compared to hands: run FaceLandmarker every 3rd frame & reuse cached points
      if (frameCounter % 3 === 1 || cachedFace.length === 0) {
        const faceResult = face.detectForVideo(bitmap, time);
        cachedFace = faceResult.faceLandmarks[0] ?? [];
      }

      let left: unknown[] = [];
      let right: unknown[] = [];
      handResult.landmarks.forEach((points, index) => {
        const side = handResult.handednesses[index]?.[0]?.categoryName;
        if (side === 'Left') left = points;
        else if (side === 'Right') right = points;
      });
      self.postMessage({
        type: 'result',
        sequence: data.sequence,
        captured_at_ms: data.captured_at_ms,
        presentation: data.presentation,
        tracking_ms: performance.now() - started,
        delegate: activeDelegate,
        landmarks: {
          pose: poseResult.landmarks[0] ?? [],
          face: cachedFace,
          left_hand: left,
          right_hand: right,
        },
      });
    } catch (error) {
      self.postMessage({ type: 'frame-error', message: String(error) });
    } finally {
      bitmap.close();
    }
  }
};
