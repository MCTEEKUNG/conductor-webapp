import { test } from 'node:test';
import { strict as assert } from 'node:assert';
import { observePresentation, type Presentation } from '../src/presentation.ts';

function videoCallbacks() {
  const pending = new Map<number, VideoFrameRequestCallback>();
  const cancelled: number[] = [];
  let nextHandle = 0;
  const video = {
    requestVideoFrameCallback(callback: VideoFrameRequestCallback) {
      const handle = nextHandle++;
      pending.set(handle, callback);
      return handle;
    },
    cancelVideoFrameCallback(handle: number) {
      cancelled.push(handle);
      pending.delete(handle);
    },
  } as HTMLVideoElement;
  const fire = (now: number, presentedFrames: number, mediaTime: number, presentationTime: number) => {
    const request = pending.entries().next().value;
    assert.ok(request);
    const [handle, callback] = request;
    pending.delete(handle);
    callback(now, { presentedFrames, mediaTime, presentationTime } as VideoFrameCallbackMetadata);
  };
  return { video, pending, cancelled, fire };
}

test('uses the native presentation counter and clocks, preserving counter gaps', () => {
  const { video, pending, cancelled, fire } = videoCallbacks();
  const frames: [number, Presentation | null][] = [];
  const cancel = observePresentation(video, (now, frame) => frames.push([now, frame]));
  fire(120, 10, 1.25, 111);
  fire(190, 13, 1.375, 178);
  assert.deepEqual(frames, [
    [120, { presented_frame_index: 0, media_time_ms: 1250, presented_at_ms: 111 }],
    [190, { presented_frame_index: 3, media_time_ms: 1375, presented_at_ms: 178 }],
  ]);
  const stale = pending.get(2);
  assert.ok(stale);
  cancel();
  cancel();
  stale(230, { presentedFrames: 14, mediaTime: 1.5, presentationTime: 219 } as VideoFrameCallbackMetadata);
  assert.deepEqual(cancelled, [2]);
  assert.equal(frames.length, 2);
  assert.equal(pending.size, 0);
});

test('ignores malformed and regressing frame metadata and keeps observing', () => {
  const { video, fire } = videoCallbacks();
  const indexes: (number | undefined)[] = [];
  const cancel = observePresentation(video, (_now, frame) => indexes.push(frame?.presented_frame_index));
  fire(90, 3, NaN, 81);
  fire(100, 5, 0, 91);
  fire(110, 6, 0, 91);
  fire(120, 6, 0.02, 111);
  fire(130, 7, 0.03, 90);
  fire(140, 8.5, 0.1, 121);
  fire(150, 8, 0.1, 131);
  fire(160, 9, 0.05, 141);
  fire(170, 10, 0.12, 151);
  assert.deepEqual(indexes, [0, 1, 3, 5]);
  cancel();
});

test('cancelling from within a video callback leaves no new request', () => {
  const { video, pending, fire } = videoCallbacks();
  const cancel = observePresentation(video, () => cancel());
  fire(20, 1, 0, 10);
  assert.equal(pending.size, 0);
});

test('animation fallback passes no presentation data and cancels its own request', (t) => {
  const pending = new Map<number, FrameRequestCallback>();
  const cancelled: number[] = [];
  const originals = {
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
  };
  t.after(() => {
    for (const [name, original] of Object.entries(originals)) {
      if (original === undefined) Reflect.deleteProperty(globalThis, name);
      else Reflect.set(globalThis, name, original);
    }
  });
  let nextHandle = 0;
  globalThis.requestAnimationFrame = (callback) => {
    const handle = nextHandle++;
    pending.set(handle, callback);
    return handle;
  };
  globalThis.cancelAnimationFrame = (handle) => {
    cancelled.push(handle);
    pending.delete(handle);
  };
  const frames: [number, Presentation | null][] = [];
  const cancel = observePresentation({} as HTMLVideoElement, (now, frame) => frames.push([now, frame]));
  const first = pending.get(0);
  assert.ok(first);
  pending.delete(0);
  first(60);
  const stale = pending.get(1);
  assert.ok(stale);
  cancel();
  stale(76);
  assert.deepEqual(frames, [[60, null]]);
  assert.deepEqual(cancelled, [1]);
  assert.equal(pending.size, 0);
});
