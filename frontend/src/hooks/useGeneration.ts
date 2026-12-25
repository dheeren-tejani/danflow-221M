import { useCallback, useEffect, useRef, useState } from 'react';
import { streamGeneration } from '../api/inferenceClient';
import { runMockStream } from '../api/mockStream';
import {
  ASPECT_RATIOS,
  MAX_BASE_SEED,
  type ConnectionStatus,
  type GenerationParams,
  type GenerationState,
  type RunMetadata,
  type StreamCallbacks,
} from '../api/types';

function createRandomSeed(): number {
  return Math.floor(Math.random() * MAX_BASE_SEED);
}

const INITIAL_GENERATION_STATE: GenerationState = {
  phase: 'idle',
  statusMessage: '',
  step: 0,
  totalSteps: 50,
  t: 0,
  elapsedMs: 0,
  etaMs: 0,
  images: [null, null, null, null],
  isComplete: false,
  errorMessage: null,
  activeRunMeta: null,
};

interface CompletedSnapshot {
  images: (string | null)[];
  activeRunMeta: RunMetadata | null;
  elapsedMs: number;
  step: number;
  totalSteps: number;
  t: number;
}

function getInitialMockMode(): boolean {
  const flag = import.meta.env.VITE_MOCK_MODE;
  if (flag !== undefined) {
    return flag === 'true';
  }
  return !import.meta.env.VITE_API_BASE_URL;
}

export interface UseGenerationReturn {
  state: GenerationState;
  mockMode: boolean;
  connectionStatus: ConnectionStatus;
  isRunning: boolean;
  setMockMode: (enabled: boolean) => void;
  generate: (params: GenerationParams, onResolvedSeed: (seed: number) => void) => Promise<void>;
  cancel: () => void;
  clearError: () => void;
}

export function useGeneration(
  onNotify: (message: string, tone?: 'accent' | 'danger') => void
): UseGenerationReturn {
  const [state, setState] = useState<GenerationState>(INITIAL_GENERATION_STATE);
  const [mockMode, setMockModeState] = useState<boolean>(getInitialMockMode);
  const [backendOffline, setBackendOffline] = useState<boolean>(false);

  const abortRef = useRef<AbortController | null>(null);
  const stateRef = useRef<GenerationState>(state);
  const prevSnapshotRef = useRef<CompletedSnapshot | null>(null);

  stateRef.current = state;

  const isRunning =
    state.phase === 'encoding' || state.phase === 'denoising' || state.phase === 'decoding';

  const connectionStatus: ConnectionStatus = isRunning
    ? 'generating'
    : mockMode
      ? 'mock'
      : backendOffline
        ? 'offline'
        : 'ready';

  const setMockMode = useCallback((enabled: boolean) => {
    if (abortRef.current) return;
    setMockModeState(enabled);
    if (enabled) setBackendOffline(false);
  }, []);

  const clearError = useCallback(() => {
    setState((prev) => ({
      ...prev,
      errorMessage: null,
      phase: prev.phase === 'error' ? (prev.isComplete ? 'complete' : 'idle') : prev.phase,
    }));
  }, []);

  const cancel = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
    }
  }, []);

  const generate = useCallback(
    async (params: GenerationParams, onResolvedSeed: (seed: number) => void) => {
      if (abortRef.current) {
        abortRef.current.abort();
        return;
      }

      const trimmedPrompt = params.prompt.trim();
      if (!trimmedPrompt) {
        onNotify('Enter at least one Danbooru tag to generate', 'danger');
        return;
      }

      const controller = new AbortController();
      abortRef.current = controller;

      const bucket = ASPECT_RATIOS[params.aspectRatio];
      const clampedSeed = Math.max(0, Math.min(MAX_BASE_SEED, params.seed));
      const resolvedBaseSeed = params.seedLocked ? clampedSeed : createRandomSeed();
      const batchSeeds = [
        resolvedBaseSeed,
        resolvedBaseSeed + 1,
        resolvedBaseSeed + 2,
        resolvedBaseSeed + 3,
      ];

      onResolvedSeed(resolvedBaseSeed);

      // Snapshot previous completed batch so Cancel or transient Error never destroys it
      const current = stateRef.current;
      prevSnapshotRef.current = current.isComplete
        ? {
            images: [...current.images],
            activeRunMeta: current.activeRunMeta,
            elapsedMs: current.elapsedMs,
            step: current.step,
            totalSteps: current.totalSteps,
            t: current.t,
          }
        : null;

      const keepPrevImagesDuringLive =
        params.livePreview &&
        current.isComplete &&
        current.activeRunMeta?.width === bucket.width &&
        current.activeRunMeta?.height === bucket.height;

      setState((prev) => ({
        ...prev,
        phase: 'encoding',
        statusMessage: 'Encoding tags...',
        step: 0,
        totalSteps: params.steps,
        t: 0,
        elapsedMs: 0,
        etaMs: 0,
        images: keepPrevImagesDuringLive ? prev.images : [null, null, null, null],
        isComplete: false,
        errorMessage: null,
        activeRunMeta: {
          jobId: null,
          prompt: trimmedPrompt,
          negativePrompt: params.negativePrompt.trim(),
          aspectRatio: bucket.id,
          bucketId: bucket.bucketId,
          steps: params.steps,
          cfgScale: params.cfgScale,
          timeShift: params.timeShift,
          seeds: batchSeeds,
          width: bucket.width,
          height: bucket.height,
        },
      }));

      const callbacks: StreamCallbacks = {
        onStart: (data) => {
          setBackendOffline(false);
          setState((prev) => ({
            ...prev,
            totalSteps: data.total_steps,
            activeRunMeta: prev.activeRunMeta
              ? {
                  ...prev.activeRunMeta,
                  jobId: data.job_id,
                  seeds: data.seeds.length === 4 ? data.seeds : prev.activeRunMeta.seeds,
                  width: data.width || bucket.width,
                  height: data.height || bucket.height,
                }
              : prev.activeRunMeta,
          }));
        },
        onStatus: (data) => {
          setState((prev) => ({
            ...prev,
            phase: data.phase,
            statusMessage: data.message,
          }));
        },
        onProgress: (data) => {
          setState((prev) => ({
            ...prev,
            phase: 'denoising',
            step: data.step,
            totalSteps: data.total_steps,
            t: data.t,
            elapsedMs: data.elapsed_ms,
            etaMs: data.eta_ms,
          }));
        },
        onPreview: (data) => {
          setState((prev) => ({
            ...prev,
            step: data.step,
            totalSteps: data.total_steps,
            t: data.t,
            images: [
              data.images[0] ?? prev.images[0] ?? null,
              data.images[1] ?? prev.images[1] ?? null,
              data.images[2] ?? prev.images[2] ?? null,
              data.images[3] ?? prev.images[3] ?? null,
            ],
          }));
        },
        onComplete: (data) => {
          setBackendOffline(false);
          prevSnapshotRef.current = null;
          setState((prev) => ({
            ...prev,
            phase: 'complete',
            statusMessage: '',
            elapsedMs: data.elapsed_ms,
            isComplete: true,
            errorMessage: null,
            images: [
              data.images[0] ?? null,
              data.images[1] ?? null,
              data.images[2] ?? null,
              data.images[3] ?? null,
            ],
            activeRunMeta: prev.activeRunMeta
              ? {
                  ...prev.activeRunMeta,
                  seeds: data.seeds.length === 4 ? data.seeds : prev.activeRunMeta.seeds,
                }
              : prev.activeRunMeta,
          }));
        },
        onError: (data) => {
          const snap = prevSnapshotRef.current;
          setState((prev) => ({
            ...prev,
            phase: 'error',
            statusMessage: '',
            errorMessage: data.message || 'Inference failed on backend.',
            images: snap ? snap.images : [null, null, null, null],
            isComplete: Boolean(snap),
            activeRunMeta: snap ? snap.activeRunMeta : prev.activeRunMeta,
            elapsedMs: snap ? snap.elapsedMs : prev.elapsedMs,
          }));
          onNotify(data.message || 'Inference error', 'danger');
        },
      };

      const requestPayload = {
        prompt: trimmedPrompt,
        negative_prompt: params.negativePrompt.trim(),
        aspect_ratio: bucket.id,
        bucket_id: bucket.bucketId,
        width: bucket.width,
        height: bucket.height,
        num_images: 4 as const,
        steps: params.steps,
        cfg_scale: params.cfgScale,
        time_shift: params.timeShift,
        seed: resolvedBaseSeed,
        live_preview: params.livePreview,
        preview_every: params.livePreview ? params.previewEvery : 0,
      };

      try {
        if (mockMode) {
          await runMockStream(requestPayload, callbacks, controller.signal);
        } else {
          await streamGeneration(requestPayload, callbacks, controller.signal);
        }
      } catch (err) {
        const snap = prevSnapshotRef.current;
        if (err instanceof DOMException && err.name === 'AbortError') {
          setState({
            phase: snap ? 'complete' : 'idle',
            statusMessage: '',
            step: snap ? snap.step : 0,
            totalSteps: snap ? snap.totalSteps : params.steps,
            t: snap ? snap.t : 0,
            elapsedMs: snap ? snap.elapsedMs : 0,
            etaMs: 0,
            images: snap ? snap.images : [null, null, null, null],
            isComplete: Boolean(snap),
            errorMessage: null,
            activeRunMeta: snap ? snap.activeRunMeta : null,
          });
          onNotify('Generation cancelled');
        } else {
          const message = err instanceof Error ? err.message : 'Unexpected inference error.';
          if (!mockMode && message.toLowerCase().includes('reach inference backend')) {
            setBackendOffline(true);
          }
          setState((prev) => ({
            ...prev,
            phase: 'error',
            statusMessage: '',
            errorMessage: message,
            images: snap ? snap.images : [null, null, null, null],
            isComplete: Boolean(snap),
            activeRunMeta: snap ? snap.activeRunMeta : prev.activeRunMeta,
            elapsedMs: snap ? snap.elapsedMs : prev.elapsedMs,
          }));
          onNotify(message, 'danger');
        }
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
      }
    },
    [mockMode, onNotify]
  );

  // Abort active request cleanly on unmount
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  return {
    state,
    mockMode,
    connectionStatus,
    isRunning,
    setMockMode,
    generate,
    cancel,
    clearError,
  };
}
