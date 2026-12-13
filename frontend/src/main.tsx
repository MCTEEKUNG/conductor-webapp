import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Camera,
  CircleHelp,
  Eye,
  EyeOff,
  Film,
  Hand,
  Mic,
  MicOff,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Send,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { HandsFreeDetector, type CapturedFrame, type HandsFreeState } from './handsfree';
import { BottomNav, HistoryScreen, SettingsScreen, type Screen } from './navigation';
import { clearHolisticOverlay, drawHolisticOverlay } from './overlay';
import { observePresentation } from './presentation';
import { type Message } from './translation';
import './style.css';

type SignMatch = { label: string; similarity: number; confidence_pct: number; source?: string };
type ModePreference = 'auto' | 'word' | 'sentence';
type TeachSubMode = 'fewshot' | 'collector' | 'sentences';
type SentenceCollectorStatus = {
  total_clips: number;
  signers: Record<string, number>;
  distinct_sentences: number;
  recent_clips: { id: string; gloss: string; text: string; signer_id: string }[];
  can_export: boolean;
};
type CollectorChecklistItem = {
  label: string;
  display: string;
  group: string;
  count: number;
  target: number;
};
type CollectorStatus = {
  total_clips: number;
  total_classes: number;
  ready_classes: number;
  signers: string[];
  checklist: CollectorChecklistItem[];
  can_export: boolean;
};
type CustomSign = {
  label: string;
  sample_count: number;
  updated_at_utc?: string | null;
  encoder_id?: string;
  compatible?: boolean;
};

const AUTO_COMPOSE_MS = 1800;
const now = () => new Date().toLocaleTimeString('th-TH', { hour: '2-digit', minute: '2-digit' });
const formatThaiTimestamp = (iso?: string | null) => {
  if (!iso) return 'ไม่ระบุเวลา';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return 'ไม่ระบุเวลา';
  return d.toLocaleString('th-TH', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });
};
const uid = () => crypto.randomUUID();

function App() {
  const [screen, setScreen] = useState<Screen>('camera');
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');

  // Always-on camera & hands-free state
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [cameraStatus, setCameraStatus] = useState('กำลังเปิดกล้องและโหลดตัวตรวจจับมือ...');
  const [paused, setPaused] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [hfState, setHfState] = useState<HandsFreeState>('idle');
  const [motionLevel, setMotionLevel] = useState(0);
  const [translating, setTranslating] = useState(false);
  const [liveCaption, setLiveCaption] = useState('');
  const [liveRouteBadge, setLiveRouteBadge] = useState('');
  const [skipNotice, setSkipNotice] = useState('');
  const [replayClipName, setReplayClipName] = useState('');
  const [replayPhase, setReplayPhase] = useState<'idle' | 'loading' | 'playing' | 'analyzing' | 'done'>('idle');
  const [replayProgress, setReplayProgress] = useState<{ current: number; duration: number }>({ current: 0, duration: 0 });
  // Sentence translation is the product goal; the word classifier is an explicit test mode only.
  const [modePreference, setModePreference] = useState<ModePreference>('sentence');
  const [showOverlay, setShowOverlay] = useState(true);
  const [detectedHands, setDetectedHands] = useState<{ left: boolean; right: boolean; pose: boolean }>({
    left: false,
    right: false,
    pose: false,
  });
  const [trackingMs, setTrackingMs] = useState<number | null>(null);

  // Gloss tray & Top-3 interactive chips
  const [glossTray, setGlossTray] = useState<string[]>([]);
  const [lastMatches, setLastMatches] = useState<SignMatch[]>([]);
  const [refining, setRefining] = useState(false);
  const [composeDeadline, setComposeDeadline] = useState<number | null>(null);
  const [composeProgress, setComposeProgress] = useState(0);

  // Teach screen (Few-Shot instant teach + Bulk Fine-Tune Dataset Collector)
  const [teachSubMode, setTeachSubMode] = useState<TeachSubMode>('fewshot');
  const [teachLabel, setTeachLabel] = useState('');
  const [teachHint, setTeachHint] = useState('');
  const [signerId, setSignerId] = useState('me');
  const [collectorStatus, setCollectorStatus] = useState<CollectorStatus | null>(null);
  const [exportingZip, setExportingZip] = useState(false);
  const [exportInfo, setExportInfo] = useState('');
  // Everyday-sentence collector (gloss-annotated continuous sentences for Gloss-CTC fine-tuning)
  const [sentenceStatus, setSentenceStatus] = useState<SentenceCollectorStatus | null>(null);
  const [sentenceText, setSentenceText] = useState('');
  const sentenceTextRef = useRef('');
  useEffect(() => { sentenceTextRef.current = sentenceText; }, [sentenceText]);
  const [customSigns, setCustomSigns] = useState<CustomSign[]>([]);
  const [wordVocabSize, setWordVocabSize] = useState(0);

  // Backend capability flags & speech reply
  const [service, setService] = useState('กำลังเชื่อมต่อระบบ...');
  const [modelAvailable, setModelAvailable] = useState<boolean | null>(null);
  const [speechAvailable, setSpeechAvailable] = useState<boolean | null>(null);
  const [llmAvailable, setLlmAvailable] = useState<boolean | null>(null);
  const [micState, setMicState] = useState<'idle' | 'opening' | 'recording' | 'transcribing'>('idle');
  const [micStatus, setMicStatus] = useState('');
  const [help, setHelp] = useState(false);

  // Refs for real-time loops
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const workerRef = useRef<Worker | null>(null);
  const workerReadyRef = useRef(false);
  const replayRestartTimerRef = useRef<number | null>(null);
  const cancelPresentationRef = useRef<(() => void) | null>(null);
  const detectorRef = useRef(new HandsFreeDetector());
  const replayUrlRef = useRef<string | null>(null);
  const replayClipNameRef = useRef('');
  const replayFramesRef = useRef<CapturedFrame[]>([]);
  const modePreferenceRef = useRef<ModePreference>('sentence');
  const showOverlayRef = useRef(true);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const generationRef = useRef(0);
  const inFlightFrameRef = useRef(false);
  const sequenceRef = useRef(0);
  const pausedRef = useRef(false);
  const screenRef = useRef<Screen>('camera');
  const teachSubModeRef = useRef<TeachSubMode>('fewshot');
  const teachLabelRef = useRef('');
  const signerIdRef = useRef('me');
  const autoSpeakRef = useRef(false);
  const translatingRef = useRef(false);
  const glossTrayRef = useRef<string[]>([]);
  const messagesRef = useRef<Message[]>([]);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const audioStreamRef = useRef<MediaStream | null>(null);
  const speechRequestRef = useRef<AbortController | null>(null);
  const audioGenerationRef = useRef(0);
  const scrollRef = useRef<HTMLDivElement>(null);
  const helpDialogRef = useRef<HTMLDivElement>(null);
  const skipTimerRef = useRef<number | null>(null);

  useEffect(() => { pausedRef.current = paused; }, [paused]);
  useEffect(() => { screenRef.current = screen; }, [screen]);
  useEffect(() => { teachSubModeRef.current = teachSubMode; }, [teachSubMode]);
  useEffect(() => { teachLabelRef.current = teachLabel; }, [teachLabel]);
  useEffect(() => { signerIdRef.current = signerId; }, [signerId]);
  useEffect(() => { autoSpeakRef.current = autoSpeak; }, [autoSpeak]);
  useEffect(() => { glossTrayRef.current = glossTray; }, [glossTray]);
  useEffect(() => { messagesRef.current = messages; }, [messages]);
  useEffect(() => { replayClipNameRef.current = replayClipName; }, [replayClipName]);
  useEffect(() => { modePreferenceRef.current = modePreference; }, [modePreference]);
  useEffect(() => {
    showOverlayRef.current = showOverlay;
    if (!showOverlay) clearHolisticOverlay(overlayCanvasRef.current);
  }, [showOverlay]);

  const speak = useCallback((text: string) => {
    if (!text.trim() || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'th-TH';
    window.speechSynthesis.speak(utterance);
  }, []);

  const flashSkipNotice = useCallback((text: string) => {
    setSkipNotice(text);
    if (skipTimerRef.current !== null) window.clearTimeout(skipTimerRef.current);
    skipTimerRef.current = window.setTimeout(() => setSkipNotice(''), 1800);
  }, []);

  const appendSignMessage = useCallback(
    (text: string, badge: string) => {
      const clean = text.trim();
      if (!clean) return;
      setLiveCaption(clean);
      setLiveRouteBadge(badge);
      setMessages(prev => [
        ...prev,
        { id: uid(), who: 'sign', text: clean, status: 'final', time: now() },
      ]);
      if (autoSpeakRef.current) speak(clean);
    },
    [speak],
  );

  const refreshSigns = useCallback(() => {
    fetch('/api/signs')
      .then(r => (r.ok ? r.json() : Promise.reject()))
      .then(data => {
        if (Array.isArray(data.signs)) setCustomSigns(data.signs);
        if (Array.isArray(data.pretrained_words)) setWordVocabSize(data.pretrained_words.length);
      })
      .catch(() => {});
  }, []);

  const refreshCollector = useCallback(() => {
    fetch('/api/collector/status')
      .then(r => (r.ok ? r.json() : Promise.reject()))
      .then(data => setCollectorStatus(data))
      .catch(() => {});
  }, []);

  const refreshSentenceCollector = useCallback(() => {
    fetch('/api/sentence-collector/status')
      .then(r => (r.ok ? r.json() : Promise.reject()))
      .then(data => setSentenceStatus(data))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/status', { signal: controller.signal })
      .then(response => (response.ok ? response.json() : Promise.reject()))
      .then(data => {
        if (controller.signal.aborted) return;
        setService('เชื่อมต่อแล้ว');
        setModelAvailable(data.translation_available === true || data.word_model_available === true);
        setSpeechAvailable(data.speech_available === true);
        setLlmAvailable(data.llm_available === true);
        if (typeof data.word_model_vocab_size === 'number') setWordVocabSize(data.word_model_vocab_size);
      })
      .catch(() => {
        if (controller.signal.aborted) return;
        setService('ยังไม่เชื่อมต่อ Backend');
        setModelAvailable(false);
        setSpeechAvailable(false);
        setLlmAvailable(false);
      });
    refreshSigns();
    return () => controller.abort();
  }, [refreshSigns]);

  useEffect(() => {
    const thread = scrollRef.current;
    if (thread) thread.scrollTop = thread.scrollHeight;
  }, [messages, screen]);

  useEffect(() => {
    if (!help) return;
    const trigger = document.activeElement;
    helpDialogRef.current?.querySelector<HTMLButtonElement>('button')?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setHelp(false);
      }
    };
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('keydown', onKey);
      if (trigger instanceof HTMLElement) trigger.focus();
    };
  }, [help]);

  // Compose accumulated gloss tray into natural Thai (OpenAI TSL-grammar refiner)
  const commitGlossTray = useCallback(
    async (explicitGlosses?: string[]) => {
      const list = explicitGlosses ?? glossTrayRef.current;
      if (list.length === 0 || refining) return;
      setComposeDeadline(null);
      setComposeProgress(0);
      setGlossTray([]);
      setLastMatches([]);

      if (list.length === 1) {
        appendSignMessage(list[0], 'คำเดี่ยวอัตโนมัติ');
        return;
      }

      setRefining(true);
      try {
        const lastContext = messagesRef.current[messagesRef.current.length - 1]?.text;
        const res = await fetch('/api/refine', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ glosses: list, context: lastContext }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'เรียบเรียงไม่สำเร็จ');
        const badge = data.llm_used
          ? `เรียบเรียงประโยค (OpenAI · ${list.length} คำ)`
          : `รวมคำ (${list.length} คำ)`;
        appendSignMessage(data.text || list.join(' '), badge);
      } catch {
        appendSignMessage(list.join(' '), `รวมคำ (${list.length} คำ)`);
      } finally {
        setRefining(false);
      }
    },
    [appendSignMessage, refining],
  );

  // Auto-compose countdown whenever glossTray has words and user is idle
  useEffect(() => {
    if (glossTray.length === 0) {
      setComposeDeadline(null);
      setComposeProgress(0);
      return;
    }
    if (hfState !== 'idle' || translating) {
      setComposeDeadline(null);
      setComposeProgress(0);
      return;
    }
    const deadline = Date.now() + AUTO_COMPOSE_MS;
    setComposeDeadline(deadline);
    const interval = window.setInterval(() => {
      const remaining = Math.max(0, deadline - Date.now());
      const pct = Math.min(100, ((AUTO_COMPOSE_MS - remaining) / AUTO_COMPOSE_MS) * 100);
      setComposeProgress(pct);
      if (remaining <= 0) {
        window.clearInterval(interval);
        void commitGlossTray();
      }
    }, 60);
    return () => window.clearInterval(interval);
  }, [glossTray, hfState, translating, commitGlossTray]);

  // Process an auto-captured gesture clip from HandsFreeDetector
  const handleCommittedGesture = useCallback(
    async (frames: CapturedFrame[]) => {
      if (translatingRef.current || frames.length < 3) return;
      translatingRef.current = true;
      setTranslating(true);

      try {
        // When on the dedicated Teach tab, either enroll Few-Shot OR save Bulk Fine-Tune clip!
        if (screenRef.current === 'teach') {
          const cleanLabel = teachLabelRef.current.trim();
          if (!cleanLabel) {
            setTeachHint('กรุณาเลือกหรือพิมพ์ชื่อคำในช่องด้านขวาก่อนยกมือทำท่า');
            return;
          }
          if (teachSubModeRef.current === 'sentences') {
            setTeachHint(`กำลังเก็บประโยค "${cleanLabel}"...`);
            const res = await fetch('/api/sentence-collector/clip', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                gloss: cleanLabel,
                text: sentenceTextRef.current.trim(),
                signer_id: signerIdRef.current.trim() || 'me',
                frames,
              }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || 'เก็บประโยคไม่สำเร็จ');
            setTeachHint(`เก็บประโยค "${data.gloss}" แล้ว (รวม ${data.total_clips} คลิป)`);
            refreshSentenceCollector();
            return;
          }
          if (teachSubModeRef.current === 'collector') {
            setTeachHint(`กำลังเก็บคลิปฝึก "${cleanLabel}"...`);
            const res = await fetch('/api/collector/clip', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                label: cleanLabel,
                signer_id: signerIdRef.current.trim() || 'me',
                frames,
              }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || 'เก็บคลิปไม่สำเร็จ');
            setTeachHint(`เก็บคลิป "${data.label}" แล้ว (${data.label_count} คลิป, รวมทั้งหมด ${data.total_clips} คลิป)`);
            refreshCollector();
            return;
          }
          setTeachHint(`กำลังบันทึกท่า "${cleanLabel}"...`);
          const res = await fetch('/api/signs/enroll', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ label: cleanLabel, frames }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || 'บันทึกท่าไม่สำเร็จ');
          setTeachHint(`บันทึก "${data.label}" แล้ว (${data.sample_count} ตัวอย่าง) — แนะนำ 2-3 ตัวอย่างเพื่อให้แม่นยำ`);
          refreshSigns();
          return;
        }

        // Standard Hands-Free Auto-Translate
        const lastContext = messagesRef.current[messagesRef.current.length - 1]?.text;
        const res = await fetch('/api/auto-translate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            frames,
            context: lastContext,
            top_k: 3,
            min_confidence_pct: 35.0,
            allow_sentence_model: modePreferenceRef.current !== 'word',
            mode_preference: modePreferenceRef.current,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'แปลไม่สำเร็จ');

        if (data.ignored || !data.text) {
          const confText =
            typeof data.top_confidence_pct === 'number' && data.top_confidence_pct > 0
              ? ` (${Math.round(data.top_confidence_pct)}%)`
              : '';
          const honestFailure = ['sentence_model_unavailable', 'ignored_no_glosses', 'ignored_ungrounded'].includes(data.route);
          flashSkipNotice(honestFailure && data.route_label ? data.route_label : `ข้ามท่าที่ไม่ชัด${confText}`);
          return;
        }

        const route = data.route as string;
        if (route === 'sentence_model' || route === 'word_sequence') {
          // If user already had words in tray before a multi-word burst, combine cleanly
          const pending = glossTrayRef.current;
          if (route === 'word_sequence' && pending.length > 0 && Array.isArray(data.glosses)) {
            setGlossTray([...pending, ...data.glosses]);
            return;
          }
          const badge = data.route_label || (route === 'sentence_model' ? 'ประโยคต่อเนื่อง (AI)' : 'ทีละคำ + เรียบเรียง');
          appendSignMessage(data.text, badge);
          if (Array.isArray(data.burst_matches) && data.burst_matches.length > 0) {
            setLastMatches(data.burst_matches[data.burst_matches.length - 1] ?? []);
          }
          return;
        }

        // Single confident word -> append to floating Gloss Tray (auto-composes after 1.8s pause)
        const topMatches: SignMatch[] =
          Array.isArray(data.burst_matches) && Array.isArray(data.burst_matches[0])
            ? data.burst_matches[0]
            : [];
        setLastMatches(topMatches);
        setLiveCaption(data.text);
        setLiveRouteBadge(
          typeof data.top_confidence_pct === 'number'
            ? `ตรวจพบคำ (${Math.round(data.top_confidence_pct)}%) · พักมือเพื่อส่ง`
            : 'ตรวจพบคำ · พักมือเพื่อส่ง',
        );
        setGlossTray(prev => [...prev, data.text]);
      } catch (err) {
        flashSkipNotice(err instanceof Error ? err.message : 'ส่งคำแปลไม่สำเร็จ');
      } finally {
        translatingRef.current = false;
        setTranslating(false);
      }
    },
    [appendSignMessage, flashSkipNotice, refreshSigns],
  );

  const stopVideoSource = useCallback((terminateWorker: boolean) => {
    generationRef.current += 1;
    cancelPresentationRef.current?.();
    cancelPresentationRef.current = null;
    if (replayRestartTimerRef.current !== null) {
      window.clearTimeout(replayRestartTimerRef.current);
      replayRestartTimerRef.current = null;
    }
    if (terminateWorker) {
      workerRef.current?.terminate();
      workerRef.current = null;
      workerReadyRef.current = false;
    }
    streamRef.current?.getTracks().forEach(track => track.stop());
    streamRef.current = null;
    if (replayUrlRef.current) {
      URL.revokeObjectURL(replayUrlRef.current);
      replayUrlRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.onended = null;
      videoRef.current.pause();
      videoRef.current.srcObject = null;
      videoRef.current.removeAttribute('src');
      videoRef.current.load();
    }
    inFlightFrameRef.current = false;
    replayFramesRef.current = [];
    detectorRef.current.reset();
    clearHolisticOverlay(overlayCanvasRef.current);
    setDetectedHands({ left: false, right: false, pose: false });
    setHfState('idle');
    setMotionLevel(0);
    setReplayPhase('idle');
    setReplayProgress({ current: 0, duration: 0 });
    if (terminateWorker) setCameraReady(false);
  }, []);

  const stopCameraPipeline = useCallback(() => {
    stopVideoSource(true);
  }, [stopVideoSource]);

  const attachWorkerAndLoop = useCallback(
    (runId: number, element: HTMLVideoElement, options?: { playOnReady?: boolean }) => {
      inFlightFrameRef.current = false;
      sequenceRef.current = 0;
      detectorRef.current.reset();

      const startFrameLoop = () => {
        cancelPresentationRef.current?.();
        cancelPresentationRef.current = observePresentation(element, () => {
          if (generationRef.current !== runId || !workerRef.current || inFlightFrameRef.current) return;
          if (element.readyState < 2 || element.videoWidth === 0 || element.videoHeight === 0) return;
          if (pausedRef.current || element.paused) return;
          inFlightFrameRef.current = true;
          const capturedAtMs = performance.now();
          // Downscale to 384px width (matches training extraction & speeds up MediaPipe 4-6x!).
          // createImageBitmap(element) captures unmirrored raw pixels even with CSS scaleX(-1).
          const resizeWidth = element.videoWidth > 384 ? 384 : element.videoWidth;
          createImageBitmap(element, { resizeWidth, resizeQuality: 'low' })
            .then(bitmap => {
              if (generationRef.current !== runId || !workerRef.current) {
                bitmap.close();
                return;
              }
              const seq = sequenceRef.current++;
              workerRef.current.postMessage(
                { type: 'frame', bitmap, sequence: seq, timestamp: Math.round(capturedAtMs), captured_at_ms: capturedAtMs },
                [bitmap],
              );
            })
            .catch(() => {
              inFlightFrameRef.current = false;
            });
        });
      };

      const activateReady = () => {
        if (generationRef.current !== runId) return;
        workerReadyRef.current = true;
        setCameraReady(true);
        setCameraError('');
        setCameraStatus('พร้อมรับท่า · ยกมือขึ้นเพื่อแปลอัตโนมัติ');
        if (options?.playOnReady) {
          // Ensure replay clips ALWAYS start cleanly from 0.00s ONLY AFTER MediaPipe is 100% ready!
          replayFramesRef.current = [];
          clearHolisticOverlay(overlayCanvasRef.current);
          element.currentTime = 0;
          setReplayPhase('playing');
          setReplayProgress({
            current: 0,
            duration: Number.isFinite(element.duration) ? element.duration : 0,
          });
          void element.play().then(() => {
            if (generationRef.current === runId) startFrameLoop();
          }).catch(() => {
            if (generationRef.current === runId) setCameraError('เล่นไฟล์วิดีโอนี้ไม่ได้ กรุณาลองไฟล์ .mp4 อื่น');
          });
        } else {
          startFrameLoop();
        }
      };

      const wireHandlers = (w: Worker) => {
        w.onmessage = (event: MessageEvent) => {
          if (generationRef.current !== runId) return;
          const msg = event.data;
          if (msg.type === 'ready') {
            activateReady();
            return;
          }
          if (msg.type === 'error') {
            workerReadyRef.current = false;
            setCameraError('โหลด MediaPipe ไม่สำเร็จ กรุณาตรวจสอบอินเทอร์เน็ตแล้วลองใหม่');
            return;
          }
          if (msg.type === 'frame-error') {
            inFlightFrameRef.current = false;
            return;
          }
          if (msg.type === 'result') {
            inFlightFrameRef.current = false;
            const isReplay = Boolean(replayClipNameRef.current);
            if (pausedRef.current || (isReplay && (element.ended || element.paused))) {
              clearHolisticOverlay(overlayCanvasRef.current);
              return;
            }
            if (typeof msg.tracking_ms === 'number' && Number.isFinite(msg.tracking_ms)) {
              setTrackingMs(Math.round(msg.tracking_ms));
            }
            const lms = msg.landmarks ?? {};
            const leftOk = Array.isArray(lms.left_hand) && lms.left_hand.length >= 21;
            const rightOk = Array.isArray(lms.right_hand) && lms.right_hand.length >= 21;
            const poseOk = Array.isArray(lms.pose) && lms.pose.length > 16;
            setDetectedHands(prev =>
              prev.left === leftOk && prev.right === rightOk && prev.pose === poseOk
                ? prev
                : { left: leftOk, right: rightOk, pose: poseOk },
            );

            // Dedicated Test Clip Mode: record exact full clip (0.00s -> clip end) without premature mid-clip splitting!
            if (isReplay) {
              replayFramesRef.current.push({
                sequence: msg.sequence,
                captured_at_ms: Math.round((element.currentTime || 0) * 1000),
                landmarks: lms,
              });
              setReplayProgress({
                current: element.currentTime || 0,
                duration: Number.isFinite(element.duration) ? element.duration : 0,
              });
              setHfState(leftOk || rightOk ? 'signing' : 'idle');
              if (showOverlayRef.current) {
                drawHolisticOverlay(overlayCanvasRef.current, element, lms, {
                  mirrored: false,
                  fit: 'contain',
                  signing: leftOk || rightOk,
                });
              }
              return;
            }

            // Live Webcam Mode: hands-free auto-capture state machine
            const step = detectorRef.current.push({
              sequence: msg.sequence,
              captured_at_ms: msg.captured_at_ms,
              landmarks: lms,
            });
            if (showOverlayRef.current) {
              drawHolisticOverlay(overlayCanvasRef.current, element, lms, {
                mirrored: true,
                fit: 'cover',
                signing: step.state === 'signing',
              });
            }
            setHfState(step.state);
            setMotionLevel(step.motionLevel);
            if (step.committedFrames) {
              void handleCommittedGesture(step.committedFrames);
            }
          }
        };

        w.onerror = () => {
          if (generationRef.current !== runId) return;
          workerReadyRef.current = false;
          setCameraError('ตัวตรวจจับมือหยุดทำงาน กรุณาลองรีเฟรชหน้าเว็บ');
        };
      };

      // Reuse already-warm MediaPipe worker so switching webcam <-> test clip has ZERO reload delay!
      if (workerRef.current && workerReadyRef.current) {
        wireHandlers(workerRef.current);
        activateReady();
        return;
      }

      workerRef.current?.terminate();
      workerReadyRef.current = false;
      const w = new Worker(new URL('./landmarks.worker.ts', import.meta.url), { type: 'module' });
      workerRef.current = w;
      wireHandlers(w);
      w.postMessage({ type: 'init' });
    },
    [handleCommittedGesture],
  );

  // Start live always-on webcam immediately
  const startLiveCamera = useCallback(async () => {
    stopVideoSource(false);
    const runId = generationRef.current;
    replayClipNameRef.current = '';
    setReplayClipName('');
    setReplayPhase('idle');
    setCameraError('');
    setCameraStatus('กำลังขอสิทธิ์เปิดกล้อง...');

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('เบราว์เซอร์นี้ไม่รองรับการเปิดกล้อง (สามารถใช้ปุ่ม "ทดสอบคลิป" ด้านบนแทนได้)');
      return;
    }

    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 960 }, height: { ideal: 720 } },
        audio: false,
      });
      if (generationRef.current !== runId) {
        media.getTracks().forEach(t => t.stop());
        return;
      }
      streamRef.current = media;
      const element = videoRef.current;
      if (!element) return;
      element.srcObject = media;
      element.loop = false;
      element.muted = true;
      await element.play();
      if (!workerReadyRef.current) {
        setCameraStatus('กำลังโหลดตัวตรวจจับมือ MediaPipe...');
      }
      attachWorkerAndLoop(runId, element, { playOnReady: false });
    } catch {
      if (generationRef.current !== runId) return;
      setCameraError('ไม่สามารถเปิดกล้องได้ กรุณาอนุญาตการใช้กล้อง หรือกด "ทดสอบคลิป" ด้านบนเพื่อลองด้วยไฟล์วิดีโอ');
    }
  }, [attachWorkerAndLoop, stopVideoSource]);

  // Play a local .mp4 test clip ONLY AFTER MediaPipe is 100% ready, starting cleanly at 0.00s!
  const startLoadedReplayClip = useCallback((element: HTMLVideoElement, runId: number) => {
    replayFramesRef.current = [];
    clearHolisticOverlay(overlayCanvasRef.current);
    setDetectedHands({ left: false, right: false, pose: false });
    setHfState('idle');
    setReplayPhase('playing');
    setReplayProgress({
      current: 0,
      duration: Number.isFinite(element.duration) ? element.duration : 0,
    });
    attachWorkerAndLoop(runId, element, { playOnReady: true });
  }, [attachWorkerAndLoop]);

  const handleReplayFile = useCallback(
    async (event: React.ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      event.target.value = '';
      if (!file) return;
      // Keep the warm MediaPipe worker alive — don't re-download WASM!
      stopVideoSource(false);
      const runId = generationRef.current;
      replayClipNameRef.current = file.name;
      setReplayClipName(file.name);
      setReplayPhase('loading');
      setCameraError('');
      setCameraStatus(
        workerReadyRef.current
          ? `กำลังเตรียมคลิป: ${file.name}`
          : `รอ MediaPipe พร้อมก่อนเริ่มเล่นคลิป: ${file.name}`,
      );
      const url = URL.createObjectURL(file);
      replayUrlRef.current = url;
      const element = videoRef.current;
      if (!element) return;
      element.srcObject = null;
      element.src = url;
      element.loop = false;
      element.muted = true;
      element.pause();

      // Wait for metadata/first frame to decode before starting playback
      await new Promise<void>(resolve => {
        if (element.readyState >= 2) { resolve(); return; }
        const done = () => {
          element.removeEventListener('loadeddata', done);
          element.removeEventListener('error', done);
          resolve();
        };
        element.addEventListener('loadeddata', done, { once: true });
        element.addEventListener('error', done, { once: true });
      });
      if (generationRef.current !== runId) return;

      element.onended = () => {
        if (generationRef.current !== runId) return;
        // Immediately clear frozen skeleton overlay & hand indicators when clip ends!
        clearHolisticOverlay(overlayCanvasRef.current);
        setDetectedHands({ left: false, right: false, pose: false });
        setHfState('idle');
        setMotionLevel(0);
        setReplayProgress(prev => ({ ...prev, current: prev.duration }));

        const clipFrames = [...replayFramesRef.current];
        replayFramesRef.current = [];
        if (clipFrames.length >= 3) {
          setReplayPhase('analyzing');
          void handleCommittedGesture(clipFrames).finally(() => {
            if (generationRef.current === runId) {
              setReplayPhase('done');
            }
          });
        } else {
          setReplayPhase('done');
          flashSkipNotice('จับจุดมือในคลิปไม่พอ ลองกดเล่นซ้ำ');
        }
      };

      // Starts element.play() from 0.00s ONLY ONCE MediaPipe is 100% ready!
      startLoadedReplayClip(element, runId);
    },
    [flashSkipNotice, handleCommittedGesture, startLoadedReplayClip, stopVideoSource],
  );

  const replayCurrentClipAgain = () => {
    const element = videoRef.current;
    if (!element || !replayClipNameRef.current) return;
    startLoadedReplayClip(element, generationRef.current);
  };

  // Auto-open live camera immediately when on camera OR teach screen (no flicker when switching!)
  const needsLiveCamera = screen === 'camera' || screen === 'teach';
  useEffect(() => {
    if (needsLiveCamera) {
      void startLiveCamera();
    } else {
      stopCameraPipeline();
    }
    return () => stopCameraPipeline();
  }, [needsLiveCamera, startLiveCamera, stopCameraPipeline]);

  // Reset gesture detector cleanly when switching between camera and teach tabs
  useEffect(() => {
    detectorRef.current.reset();
    setHfState('idle');
    if (screen === 'teach') {
      refreshSigns();
      refreshCollector();
    }
  }, [screen, refreshSigns, refreshCollector]);

  const handleExportSentenceZip = async () => {
    setExportingZip(true);
    setExportInfo('');
    try {
      const res = await fetch('/api/sentence-collector/export', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Export ไม่สำเร็จ');
      setExportInfo(
        `สร้างชุดประโยคสำเร็จ: ${data.total_clips} คลิป (${data.split_strategy}) -> data/cloud_exports/everyday_sentence_bundle.zip`,
      );
    } catch (err) {
      setExportInfo(err instanceof Error ? err.message : 'Export ไม่สำเร็จ');
    } finally {
      setExportingZip(false);
    }
  };

  const handleExportCollectorZip = async () => {
    setExportingZip(true);
    setExportInfo('');
    try {
      const res = await fetch('/api/collector/export', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Export ไม่สำเร็จ');
      setExportInfo(
        `สร้างชุดเทรนสำเร็จ: ${data.webcam_clips} คลิปจากกล้อง (${data.classes.length} คำรวม MIT) -> data/cloud_exports/custom_webcam_finetune_bundle.zip`,
      );
    } catch (err) {
      setExportInfo(err instanceof Error ? err.message : 'Export ไม่สำเร็จ');
    } finally {
      setExportingZip(false);
    }
  };

  // Swap last word in Gloss Tray with an alternative Top-3 chip
  const replaceLastGloss = (label: string) => {
    setGlossTray(prev => (prev.length === 0 ? [label] : [...prev.slice(0, -1), label]));
    setLiveCaption(label);
  };

  const deleteCustomSign = async (label: string) => {
    try {
      const res = await fetch(`/api/signs/${encodeURIComponent(label)}`, { method: 'DELETE' });
      if (res.ok) {
        setTeachHint(`ลบคำ "${label}" ออกจากคลังแล้ว`);
        refreshSigns();
      }
    } catch {}
  };

  const retrainCustomSign = async (label: string) => {
    await deleteCustomSign(label);
    setTeachLabel(label);
    setTeachHint(`ล้างตัวอย่างเก่าของ "${label}" แล้ว — ยกมือทำท่าใหม่ 2-3 ครั้งได้เลย`);
  };

  // Hearing-partner voice reply (optional faster-whisper)
  const stopAudio = useCallback(() => {
    audioGenerationRef.current += 1;
    speechRequestRef.current?.abort();
    speechRequestRef.current = null;
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.onstop = null;
      recorderRef.current.stop();
    }
    recorderRef.current = null;
    audioStreamRef.current?.getTracks().forEach(track => track.stop());
    audioStreamRef.current = null;
    setMicState('idle');
    setMicStatus('');
  }, []);

  useEffect(() => () => stopAudio(), [stopAudio]);

  const toggleMic = async () => {
    if (micState === 'recording') {
      recorderRef.current?.stop();
      setMicState('transcribing');
      setMicStatus('กำลังถอดเสียง...');
      return;
    }
    if (micState !== 'idle') return;
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setMicStatus('เบราว์เซอร์ไม่รองรับการอัดเสียง');
      return;
    }
    const run = ++audioGenerationRef.current;
    setMicState('opening');
    setMicStatus('กำลังเปิดไมค์...');
    try {
      const media = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (audioGenerationRef.current !== run) {
        media.getTracks().forEach(t => t.stop());
        return;
      }
      audioStreamRef.current = media;
      const chunks: BlobPart[] = [];
      const rec = new MediaRecorder(media);
      recorderRef.current = rec;
      rec.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
      rec.onstop = async () => {
        media.getTracks().forEach(t => t.stop());
        audioStreamRef.current = null;
        recorderRef.current = null;
        if (audioGenerationRef.current !== run) return;
        const form = new FormData();
        form.append('audio', new Blob(chunks, { type: rec.mimeType || 'audio/webm' }), 'speech.webm');
        const controller = new AbortController();
        speechRequestRef.current = controller;
        try {
          const response = await fetch('/api/transcribe', { method: 'POST', body: form, signal: controller.signal });
          const data = await response.json().catch(() => ({}));
          if (!response.ok || typeof data.text !== 'string' || !data.text.trim()) {
            throw new Error(data.detail || 'ถอดเสียงไม่สำเร็จ');
          }
          setInput(cur => (cur.trim() ? `${cur.trim()} ${data.text.trim()}` : data.text.trim()));
          setMicStatus('');
        } catch (err) {
          if (!controller.signal.aborted) {
            setMicStatus(err instanceof Error ? err.message : 'ถอดเสียงไม่สำเร็จ');
          }
        } finally {
          speechRequestRef.current = null;
          if (audioGenerationRef.current === run) setMicState('idle');
        }
      };
      rec.start();
      setMicState('recording');
      setMicStatus('กำลังฟัง... แตะอีกครั้งเพื่อหยุด');
    } catch {
      if (audioGenerationRef.current !== run) return;
      setMicState('idle');
      setMicStatus('เปิดไมโครโฟนไม่ได้');
    }
  };

  const sendReply = () => {
    const text = input.trim();
    if (!text) return;
    setMessages(prev => [...prev, { id: uid(), who: 'hearing', text, status: 'final', time: now() }]);
    setInput('');
  };

  const statusPillLabel = paused
    ? 'พักการจับท่าชั่วคราว'
    : replayClipName
      ? replayPhase === 'loading'
        ? 'โหมดคลิปทดสอบ · กำลังเตรียม MediaPipe...'
        : replayPhase === 'playing'
          ? `โหมดคลิปทดสอบ · กำลังเก็บจุด (${replayProgress.current.toFixed(1)}s / ${replayProgress.duration.toFixed(1)}s)`
          : replayPhase === 'analyzing' || translating
            ? 'จบคลิปแล้ว · กำลังแปลทั้งคลิป...'
            : 'จบคลิปทดสอบแล้ว · แปลเสร็จสมบูรณ์'
      : translating
        ? screen === 'teach' ? 'กำลังบันทึกท่า...' : 'กำลังแปลท่า...'
        : screen === 'teach'
          ? teachLabel.trim()
            ? `สอนคำ "${teachLabel.trim()}" · ยกมือทำท่าได้เลย`
            : 'พิมพ์ชื่อคำทางด้านขวา เพื่อเริ่มสอนท่าใหม่'
          : hfState === 'signing'
            ? 'กำลังจับท่า...'
            : hfState === 'settling'
              ? 'กำลังสรุปท่า...'
              : cameraReady
                ? 'พร้อมรับท่า · ยกมือเพื่อเริ่มแปล'
                : cameraStatus;

  const stageStateClass = paused
    ? 'is-paused'
    : replayClipName
      ? replayPhase === 'playing'
        ? 'is-signing'
        : replayPhase === 'analyzing' || translating
          ? 'is-translating'
          : 'is-idle'
      : translating
        ? 'is-translating'
        : hfState === 'signing'
          ? 'is-signing'
          : hfState === 'settling'
            ? 'is-settling'
            : 'is-idle';

  return (
    <div className="app-immersive handsfree-shell">
      <input
        ref={fileInputRef}
        type="file"
        accept="video/*"
        style={{ display: 'none' }}
        onChange={handleReplayFile}
      />

      {/* Top Glass HUD Bar */}
      <header className="glass-top-bar">
        <div className="brand-glass">
          <div className="brand-mark-glass" aria-hidden="true">ว</div>
          <div className="brand-stack">
            <h1 className="brand-name-glass">วาทยากร</h1>
            <span className="brand-sub">
              {service}
              {wordVocabSize > 0 ? ` · ${wordVocabSize} คำ` : ''}
              {llmAvailable ? ' · OpenAI' : ''}
            </span>
          </div>
        </div>

        <div className="top-controls-right">
          {needsLiveCamera && (
            <>
              <button
                type="button"
                className={paused ? 'glass-chip chip-warn' : 'glass-chip'}
                onClick={() => {
                  detectorRef.current.reset();
                  setHfState('idle');
                  setPaused(v => !v);
                }}
              >
                {paused ? <Play size={16} /> : <Pause size={16} />}
                <span>{paused ? 'เปิดจับท่า' : 'พักชั่วคราว'}</span>
              </button>

              <button
                type="button"
                className={showOverlay ? 'glass-chip chip-accent' : 'glass-chip'}
                onClick={() => setShowOverlay(v => !v)}
                title="แสดง/ซ่อนเส้นโครงมือ MediaPipe Holistic"
              >
                {showOverlay ? <Eye size={16} /> : <EyeOff size={16} />}
                <span>โครงมือ</span>
              </button>

              {screen === 'camera' && (
                <>
                  <div className="mode-pill-group" role="group" aria-label="เลือกโหมดแปล">
                    {([
                      { id: 'sentence', label: 'ประโยค AI' },
                      { id: 'word', label: 'คำ+คำ (ทดสอบ)' },
                    ] as const).map(item => (
                      <button
                        key={item.id}
                        type="button"
                        className={modePreference === item.id ? 'mode-pill on' : 'mode-pill'}
                        onClick={() => setModePreference(item.id)}
                      >
                        {item.label}
                      </button>
                    ))}
                  </div>

                  <button
                    type="button"
                    className={replayClipName ? 'glass-chip chip-accent' : 'glass-chip'}
                    onClick={() => {
                      if (replayClipName) {
                        void startLiveCamera();
                      } else {
                        fileInputRef.current?.click();
                      }
                    }}
                    title={replayClipName ? 'กลับไปใช้กล้องสด' : 'ทดสอบด้วยไฟล์วิดีโอ .mp4'}
                  >
                    {replayClipName ? <Camera size={16} /> : <Film size={16} />}
                    <span>{replayClipName ? 'กลับกล้องสด' : 'ทดสอบคลิป'}</span>
                  </button>

                  <button
                    type="button"
                    className={autoSpeak ? 'glass-chip chip-accent' : 'glass-chip'}
                    onClick={() => setAutoSpeak(v => !v)}
                    aria-label="อ่านออกเสียงอัตโนมัติ"
                    title="อ่านออกเสียงอัตโนมัติ"
                  >
                    {autoSpeak ? <Volume2 size={16} /> : <VolumeX size={16} />}
                  </button>
                </>
              )}
            </>
          )}

          <button type="button" className="glass-chip" aria-label="คู่มือ" onClick={() => setHelp(true)}>
            <CircleHelp size={16} />
          </button>
        </div>
      </header>

      {needsLiveCamera ? (
        <main className="handsfree-workspace">
          {/* Primary Full-Bleed Always-On Live Camera Stage */}
          <section className={`live-stage ${stageStateClass}`} aria-label="กล้องแปลภาษามืออัตโนมัติ">
            <video
              ref={videoRef}
              className={replayClipName ? 'live-video unmirrored' : 'live-video'}
              playsInline
              muted
            />
            <canvas ref={overlayCanvasRef} className="holistic-canvas" aria-hidden="true" />

            {/* Animated Hands-Free Capture Halo */}
            <div className="capture-halo" aria-hidden="true" />

            {/* Top-Center Live State Pill + Hand Detection Indicators + Motion Meter */}
            <div className="stage-hud-top">
              <div className={`state-pill ${stageStateClass}`} role="status" aria-live="polite">
                <span className="state-dot" aria-hidden="true" />
                <span>{statusPillLabel}</span>
              </div>
              {cameraReady && !paused && (
                <div className="holistic-indicators" aria-label="สถานะการตรวจจับจุด MediaPipe">
                  <span className={detectedHands.left ? 'hand-ind left on' : 'hand-ind'}>
                    มือซ้าย {detectedHands.left ? '✓' : '·'}
                  </span>
                  <span className={detectedHands.right ? 'hand-ind right on' : 'hand-ind'}>
                    มือขวา {detectedHands.right ? '✓' : '·'}
                  </span>
                  {trackingMs !== null && (
                    <span className="hand-ind">{trackingMs}ms</span>
                  )}
                  <div className="motion-meter" aria-hidden="true">
                    <div className="motion-meter-fill" style={{ width: `${Math.round(motionLevel * 100)}%` }} />
                  </div>
                </div>
              )}
              {skipNotice && <div className="skip-toast">{skipNotice}</div>}
              {replayClipName && (
                <div className="replay-badge">
                  <span>คลิปทดสอบ: {replayClipName}</span>
                  {replayPhase === 'playing' && replayProgress.duration > 0 && (
                    <div className="replay-progress" aria-hidden="true">
                      <div
                        className="replay-progress-fill"
                        style={{ width: `${Math.min(100, (replayProgress.current / replayProgress.duration) * 100)}%` }}
                      />
                    </div>
                  )}
                  {replayPhase === 'done' && (
                    <button type="button" className="replay-again-btn" onClick={replayCurrentClipAgain}>
                      <RotateCcw size={12} /> เล่นซ้ำ
                    </button>
                  )}
                </div>
              )}
            </div>

            {/* Camera Error Fallback */}
            {cameraError && (
              <div className="camera-error-overlay">
                <Camera size={38} aria-hidden="true" />
                <p>{cameraError}</p>
                <div className="error-actions">
                  <button type="button" className="primary-pill" onClick={() => void startLiveCamera()}>
                    ลองเปิดกล้องอีกครั้ง
                  </button>
                  <button type="button" className="glass-chip" onClick={() => fileInputRef.current?.click()}>
                    <Film size={16} /> เลือกไฟล์วิดีโอ (.mp4) ทดสอบ
                  </button>
                </div>
              </div>
            )}

            {/* Bottom Floating Live Subtitles + Gloss Tray Overlay (Camera screen only) */}
            {screen === 'camera' && (
              <div className="stage-hud-bottom">
                {/* Live Gloss Tray (only shown while accumulating words) */}
                {glossTray.length > 0 && (
                  <div className="floating-gloss-card">
                    {lastMatches.length > 1 && (
                      <div className="match-row">
                        <span className="gloss-label">เปลี่ยนคำล่าสุด:</span>
                        {lastMatches.map((m, i) => (
                          <button
                            key={m.label}
                            type="button"
                            className={i === 0 ? 'match-chip primary' : 'match-chip'}
                            onClick={() => replaceLastGloss(m.label)}
                          >
                            {m.label} <small>{Math.round(m.confidence_pct)}%</small>
                          </button>
                        ))}
                      </div>
                    )}

                    <div className="gloss-tray-bar">
                      <div className="gloss-tokens">
                        {glossTray.map((g, idx) => (
                          <button
                            key={`${g}-${idx}`}
                            type="button"
                            className="gloss-token"
                            onClick={() => setGlossTray(prev => prev.filter((_, i) => i !== idx))}
                            title="แตะเพื่อลบคำนี้"
                          >
                            {g} <X size={12} />
                          </button>
                        ))}
                      </div>
                      <div className="gloss-actions">
                        <button
                          type="button"
                          className="refine-button"
                          disabled={refining}
                          onClick={() => void commitGlossTray()}
                        >
                          <Sparkles size={14} />
                          {refining ? 'กำลังเรียบเรียง...' : glossTray.length > 1 ? 'เรียบเรียงเลย' : 'ส่งเลย'}
                        </button>
                        <button
                          type="button"
                          className="icon-clear"
                          onClick={() => { setGlossTray([]); setLastMatches([]); }}
                          aria-label="ล้างคำ"
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </div>

                    {composeDeadline !== null && (
                      <div className="compose-progress" aria-hidden="true">
                        <div className="compose-progress-fill" style={{ width: `${composeProgress}%` }} />
                      </div>
                    )}
                  </div>
                )}

                {/* Compact Translucent Live Caption Pill */}
                {liveCaption && (
                  <div className="live-caption-card">
                    <div className="live-caption-body">
                      {liveRouteBadge && <span className="caption-badge">{liveRouteBadge}</span>}
                      <p className="live-caption-text">{liveCaption}</p>
                    </div>
                    <button
                      type="button"
                      className="caption-speak-btn"
                      onClick={() => speak(liveCaption)}
                      aria-label="อ่านออกเสียงคำแปลล่าสุด"
                    >
                      <Volume2 size={15} />
                    </button>
                  </div>
                )}
              </div>
            )}
          </section>

          {screen === 'teach' ? (
            /* Dedicated Teach (Few-Shot) + Bulk Fine-Tune Dataset Collector Panel */
            <aside className="conversation-dock teach-manager" aria-label="สอนท่าใหม่และเก็บชุดฝึก">
              <div className="dock-head">
                <h2><Hand size={16} /> สอนท่า & ชุดฝึก</h2>
                <div className="mode-pill-group">
                  <button
                    type="button"
                    className={teachSubMode === 'fewshot' ? 'mode-pill on' : 'mode-pill'}
                    onClick={() => { setTeachSubMode('fewshot'); setTeachHint(''); }}
                  >
                    สอนทันที ({customSigns.length})
                  </button>
                  <button
                    type="button"
                    className={teachSubMode === 'collector' ? 'mode-pill on' : 'mode-pill'}
                    onClick={() => { setTeachSubMode('collector'); setTeachHint(''); refreshCollector(); }}
                  >
                    เก็บชุดฝึก ({collectorStatus?.total_clips ?? 0})
                  </button>
                  <button
                    type="button"
                    className={teachSubMode === 'sentences' ? 'mode-pill on' : 'mode-pill'}
                    onClick={() => {
                      setTeachSubMode('sentences');
                      setTeachLabel('');
                      setTeachHint('พิมพ์ลำดับคำภาษามือ (อย่างน้อย 2 คำ เช่น "ข้าว กิน แล้ว") แล้วทำท่าทั้งประโยคต่อเนื่องในรอบเดียว');
                      refreshSentenceCollector();
                    }}
                  >
                    เก็บประโยค ({sentenceStatus?.total_clips ?? 0})
                  </button>
                </div>
              </div>

              {teachSubMode === 'sentences' ? (
                <>
                  <div className="teach-composer">
                    <div className="collector-row">
                      <label className="teach-field-label" htmlFor="sentence-signer-input">ผู้ทำท่า:</label>
                      <input
                        id="sentence-signer-input"
                        type="text"
                        className="teach-input signer-input"
                        value={signerId}
                        onChange={e => setSignerId(e.target.value)}
                        placeholder="me / friend1"
                      />
                      <button
                        type="button"
                        className="refine-button"
                        disabled={exportingZip || !sentenceStatus?.can_export}
                        onClick={() => void handleExportSentenceZip()}
                      >
                        <Sparkles size={13} /> {exportingZip ? 'กำลังสร้าง ZIP...' : 'Export ชุดประโยค'}
                      </button>
                    </div>
                    <label className="teach-field-label" htmlFor="sentence-gloss-input">ลำดับคำภาษามือ (เรียงตามท่าที่ทำ)</label>
                    <input
                      id="sentence-gloss-input"
                      type="text"
                      className="teach-input"
                      value={teachLabel}
                      onChange={e => setTeachLabel(e.target.value)}
                      placeholder="เช่น สวัสดี ฉัน สบายดี"
                    />
                    <label className="teach-field-label" htmlFor="sentence-text-input">คำแปลภาษาไทย (ไม่บังคับ)</label>
                    <input
                      id="sentence-text-input"
                      type="text"
                      className="teach-input"
                      value={sentenceText}
                      onChange={e => setSentenceText(e.target.value)}
                      placeholder="เช่น สวัสดีครับ ผมสบายดี"
                    />
                    {teachHint && <p className="teach-hint">{teachHint}</p>}
                    {exportInfo && <p className="teach-hint">{exportInfo}</p>}
                  </div>
                  <div className="teach-history-list">
                    <div className="teach-list-head">
                      <span>ประโยคที่เก็บล่าสุด ({sentenceStatus?.distinct_sentences ?? 0} ประโยคไม่ซ้ำ)</span>
                      <small>ผู้ทำท่า {Object.keys(sentenceStatus?.signers ?? {}).length} คน — ยิ่งหลายคนยิ่งดี</small>
                    </div>
                    {(sentenceStatus?.recent_clips ?? []).map(clip => (
                      <div key={clip.id} className="collector-item">
                        <div className="collector-item-top">
                          <strong>{clip.gloss}</strong>
                          <span className="quality-badge ok">{clip.signer_id}</span>
                        </div>
                        {clip.text !== clip.gloss && <small>{clip.text}</small>}
                      </div>
                    ))}
                  </div>
                </>
              ) : teachSubMode === 'collector' ? (
                <>
                  <div className="teach-composer">
                    <div className="collector-row">
                      <label className="teach-field-label" htmlFor="signer-id-input">ผู้ทำท่า:</label>
                      <input
                        id="signer-id-input"
                        type="text"
                        className="teach-input signer-input"
                        value={signerId}
                        onChange={e => setSignerId(e.target.value)}
                        placeholder="me / friend1"
                      />
                      <button
                        type="button"
                        className="refine-button"
                        disabled={exportingZip || !collectorStatus?.can_export}
                        onClick={() => void handleExportCollectorZip()}
                      >
                        <Sparkles size={13} /> {exportingZip ? 'กำลังสร้าง ZIP...' : 'Export เทรน Colab'}
                      </button>
                    </div>
                    <input
                      type="text"
                      className="teach-input"
                      value={teachLabel}
                      onChange={e => setTeachLabel(e.target.value)}
                      placeholder="เลือกคำด้านล่าง หรือพิมพ์คำใหม่แล้วยกมือทำท่า 10 รอบ"
                    />
                    {teachHint && <p className="teach-hint">{teachHint}</p>}
                    {exportInfo && <p className="teach-hint">{exportInfo}</p>}
                  </div>

                  <div className="teach-history-list">
                    <div className="teach-list-head">
                      <span>รายการคำเดโม 35 คำ + Background</span>
                      <small>เป้า 10 คลิป/คำ + Linear Interp</small>
                    </div>
                    {(collectorStatus?.checklist ?? []).map(item => {
                      const pct = Math.min(100, Math.round((item.count / Math.max(1, item.target)) * 100));
                      const active = teachLabel === item.label;
                      return (
                        <button
                          key={item.label}
                          type="button"
                          className={active ? 'collector-item active' : 'collector-item'}
                          onClick={() => {
                            setTeachLabel(item.label);
                            setTeachHint(
                              item.label === '__background__'
                                ? 'โหมดเก็บท่าพัก/พูดคุยทั่วไป (ขยับมือตามธรรมชาติเพื่อสอนให้ AI ไม่หลอน)'
                                : `กำลังเก็บคลิปคำ "${item.display}" — ยกมือทำท่าทีละรอบได้เลย`,
                            );
                          }}
                        >
                          <div className="collector-item-top">
                            <strong>{item.display}</strong>
                            <span className={item.count >= item.target ? 'quality-badge ok' : 'quality-badge warn'}>
                              {item.count}/{item.target}
                            </span>
                          </div>
                          <div className="collector-bar" aria-hidden="true">
                            <div className="collector-bar-fill" style={{ width: `${pct}%` }} />
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </>
              ) : (
                <>
                  <div className="teach-composer">
                    <label className="teach-field-label" htmlFor="teach-word-input">
                      ชื่อคำที่ต้องการสอนทันที (พิมพ์แล้วยกมือทำท่าหน้ากล้องได้เลย)
                    </label>
                    <div className="teach-input-row">
                      <input
                        id="teach-word-input"
                        type="text"
                        className="teach-input"
                        value={teachLabel}
                        onChange={e => setTeachLabel(e.target.value)}
                        placeholder="เช่น ขอโทษ, ขอบคุณ, ห้องน้ำ..."
                      />
                      {teachLabel && (
                        <button
                          type="button"
                          className="icon-clear"
                          onClick={() => { setTeachLabel(''); setTeachHint(''); }}
                          aria-label="ล้างชื่อคำ"
                        >
                          <X size={14} />
                        </button>
                      )}
                    </div>
                    {teachHint && <p className="teach-hint">{teachHint}</p>}
                  </div>

                  <div className="teach-history-list">
                    <div className="teach-list-head">
                      <span>ท่าที่สอนไว้ทั้งหมด</span>
                      <small>แนะนำ 2-3 ตัวอย่างต่อคำ</small>
                    </div>

                    {customSigns.length === 0 ? (
                      <div className="dock-empty">
                        <p>ยังไม่มีท่าที่สอนเอง พิมพ์คำด้านบนแล้วยกมือทำท่าเพื่อเพิ่มเข้าคลังได้เลย</p>
                      </div>
                    ) : (
                      customSigns.map(sign => {
                        const isLegacy = sign.compatible === false;
                        const needsMore = !isLegacy && sign.sample_count < 2;
                        return (
                          <article className="teach-card" key={sign.label}>
                            <div className="teach-card-top">
                              <div className="teach-card-title">
                                <strong>{sign.label}</strong>
                                <span
                                  className={
                                    isLegacy
                                      ? 'quality-badge bad'
                                      : needsMore
                                        ? 'quality-badge warn'
                                        : 'quality-badge ok'
                                  }
                                >
                                  {isLegacy
                                    ? 'รุ่นเก่า · ควรสอนใหม่'
                                    : needsMore
                                      ? `${sign.sample_count} ตัวอย่าง · ควรเพิ่ม`
                                      : `${sign.sample_count} ตัวอย่าง · พร้อมใช้`}
                                </span>
                              </div>
                              <span className="teach-card-time">อัปเดต {formatThaiTimestamp(sign.updated_at_utc)}</span>
                            </div>

                            <div className="teach-card-actions">
                              <button
                                type="button"
                                className="teach-act-btn primary"
                                onClick={() => {
                                  setTeachLabel(sign.label);
                                  setTeachHint(`พร้อมเก็บตัวอย่างเพิ่มให้คำ "${sign.label}" — ยกมือทำท่าได้เลย`);
                                }}
                              >
                                <Plus size={13} /> เพิ่มตัวอย่าง
                              </button>
                              <button
                                type="button"
                                className="teach-act-btn"
                                onClick={() => void retrainCustomSign(sign.label)}
                                title="ลบตัวอย่างเดิมทั้งหมดแล้วสอนท่านี้ใหม่"
                              >
                                <RotateCcw size={13} /> สอนใหม่
                              </button>
                              <button
                                type="button"
                                className="teach-act-btn danger"
                                onClick={() => {
                                  if (window.confirm(`ลบคำ "${sign.label}" ออกจากคลังท่าที่สอน?`)) {
                                    void deleteCustomSign(sign.label);
                                  }
                                }}
                                aria-label={`ลบคำ ${sign.label}`}
                              >
                                <Trash2 size={13} /> ลบ
                              </button>
                            </div>
                          </article>
                        );
                      })
                    )}
                  </div>
                </>
              )}
            </aside>
          ) : (
            /* Compact Conversation & Hearing-Partner Reply Side/Bottom Dock */
            <aside className="conversation-dock" aria-label="บทสนทนาและช่องตอบกลับ">
            <div className="dock-head">
              <h2>บทสนทนา</h2>
              {messages.length > 0 && (
                <button type="button" className="dock-clear" onClick={() => { setMessages([]); setLiveCaption(''); }}>
                  ล้าง
                </button>
              )}
            </div>

            <div className="dock-messages" ref={scrollRef} aria-live="polite">
              {messages.length === 0 ? (
                <div className="dock-empty">
                  <p>ยกมือขึ้นหน้ากล้องเพื่อแปลภาษามือทันที ระบบจับจังหวะและแปลให้อัตโนมัติ</p>
                </div>
              ) : (
                messages.map(msg => (
                  <article className={`dock-bubble ${msg.who}`} key={msg.id}>
                    <p>{msg.text}</p>
                    <footer>
                      <span>{msg.who === 'sign' ? 'ภาษามือ' : 'คู่สนทนา'} · {msg.time}</span>
                      {msg.who === 'sign' && (
                        <button type="button" onClick={() => speak(msg.text)} aria-label="อ่านออกเสียง">
                          <Volume2 size={14} />
                        </button>
                      )}
                    </footer>
                  </article>
                ))
              )}
            </div>

            <form
              className="dock-reply"
              onSubmit={e => {
                e.preventDefault();
                sendReply();
              }}
            >
              <input
                type="text"
                className="dock-input"
                value={input}
                onChange={e => setInput(e.target.value)}
                placeholder="พิมพ์ข้อความตอบกลับ หรือกดไมค์..."
              />
              {speechAvailable && (
                <button
                  type="button"
                  className={micState === 'recording' ? 'dock-icon-btn rec' : 'dock-icon-btn'}
                  onClick={() => void toggleMic()}
                  aria-label="พูดตอบกลับ"
                  title={micStatus || 'พูดตอบกลับ'}
                >
                  {micState === 'recording' ? <MicOff size={18} /> : <Mic size={18} />}
                </button>
              )}
              <button type="submit" className="dock-send-btn" disabled={!input.trim()} aria-label="ส่งข้อความ">
                <Send size={17} />
              </button>
            </form>
            {micStatus && <p className="dock-mic-status">{micStatus}</p>}
          </aside>
          )}
        </main>
      ) : screen === 'history' ? (
        <main className="screen-main">
          <HistoryScreen
            messages={messages}
            onSpeak={speak}
            onClear={() => { setMessages([]); setLiveCaption(''); }}
          />
        </main>
      ) : (
        <main className="screen-main">
          <SettingsScreen
            modelAvailable={modelAvailable}
            speechAvailable={speechAvailable}
            service={service}
            onHelp={() => setHelp(true)}
          />
        </main>
      )}

      <BottomNav active={screen} onChange={setScreen} />

      {help && (
        <div className="dialog-backdrop" role="presentation" onClick={() => setHelp(false)}>
          <div
            className="dialog-card"
            ref={helpDialogRef}
            role="dialog"
            aria-modal="true"
            aria-labelledby="help-title"
            onClick={e => e.stopPropagation()}
          >
            <div className="dialog-head">
              <h2 id="help-title">วิธีใช้งานโหมดแฮนด์ฟรีอัตโนมัติ</h2>
              <button type="button" className="icon-close" onClick={() => setHelp(false)} aria-label="ปิด">
                <X size={18} />
              </button>
            </div>
            <ol className="help-steps">
              <li>เปิดเว็บมาแล้วกล้องจะเปิดทำงานและตรวจจับมือให้ทันที ไม่ต้องกดเริ่มหรือหยุดอัด</li>
              <li><strong>ยกมือขึ้นระดับอก/หน้าเพื่อทำท่า</strong> ขอบกล้องจะสว่างเป็นสีเขียวเมื่อกำลังจับท่า</li>
              <li><strong>ลดมือลงหรือหยุดพัก ~0.6 วิ</strong> ระบบจะแปลคำนั้นเข้าถาดคำอัตโนมัติ (ข้ามท่าพัก/ท่าไม่ชัดให้เอง)</li>
              <li>ถ้าทำท่าหลายคำต่อกัน พักมือ ~1.8 วิ ระบบจะส่งเข้าตัวเรียบเรียงภาษามือไทย (OpenAI) เป็นประโยคธรรมชาติให้อัตโนมัติ</li>
              <li>หากคำไหนสไตล์มือต่างจากฐานข้อมูล กด <strong>สอนท่าใหม่</strong> ด้านบน พิมพ์ชื่อคำ แล้วยกมือทำท่า 2-3 ครั้งได้เลย</li>
            </ol>
          </div>
        </div>
      )}
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<App />);
