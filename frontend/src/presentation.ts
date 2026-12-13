export type Presentation = {
  presented_frame_index: number;
  media_time_ms: number;
  presented_at_ms: number;
};

export function observePresentation(
  video: HTMLVideoElement,
  callback: (now: number, presentation: Presentation | null) => void,
): () => void {
  let active = true;
  let handle: number | null = null;

  if (typeof video.requestVideoFrameCallback === 'function' && typeof video.cancelVideoFrameCallback === 'function') {
    let firstFrame: number | undefined;
    let previousFrame = -1;
    let previousMedia = 0;
    let previousPresentation = 0;
    const onFrame: VideoFrameRequestCallback = (now, metadata) => {
      if (!active) return;
      handle = null;
      if (metadata && Number.isFinite(metadata.mediaTime)) {
        const { presentedFrames, presentationTime, mediaTime } = metadata;
        const mediaTimeMs = mediaTime * 1000;
        // A live stream may legitimately report the same media timestamp repeatedly.
        if (Number.isSafeInteger(presentedFrames) && presentedFrames > previousFrame &&
            Number.isFinite(mediaTimeMs) && mediaTimeMs >= previousMedia &&
            Number.isFinite(presentationTime) && presentationTime >= previousPresentation) {
          firstFrame ??= presentedFrames;
          previousFrame = presentedFrames;
          previousMedia = mediaTimeMs;
          previousPresentation = presentationTime;
          callback(now, { presented_frame_index: presentedFrames - firstFrame,
            media_time_ms: mediaTimeMs, presented_at_ms: presentationTime });
        }
      }
      if (active) handle = video.requestVideoFrameCallback(onFrame);
    };
    handle = video.requestVideoFrameCallback(onFrame);
    return () => {
      active = false;
      if (handle !== null) video.cancelVideoFrameCallback(handle);
      handle = null;
    };
  }

  const onAnimation: FrameRequestCallback = (now) => {
    if (!active) return;
    handle = null;
    callback(now, null);
    if (active) handle = requestAnimationFrame(onAnimation);
  };
  handle = requestAnimationFrame(onAnimation);
  return () => {
    active = false;
    if (handle !== null) cancelAnimationFrame(handle);
    handle = null;
  };
}
