export type AspectRatioId = '9:16' | '3:4' | '1:1' | '4:3' | '16:9';
export type BucketId = 0 | 1 | 2 | 3 | 4;

export interface AspectRatioConfig {
  id: AspectRatioId;
  bucketId: BucketId;
  label: string;
  width: number;
  height: number;
}

export const ASPECT_RATIOS: Record<AspectRatioId, AspectRatioConfig> = {
  '9:16': { id: '9:16', bucketId: 0, label: '9:16', width: 384, height: 704 },
  '3:4': { id: '3:4', bucketId: 1, label: '3:4', width: 448, height: 576 },
  '1:1': { id: '1:1', bucketId: 2, label: '1:1', width: 512, height: 512 },
  '4:3': { id: '4:3', bucketId: 3, label: '4:3', width: 576, height: 448 },
  '16:9': { id: '16:9', bucketId: 4, label: '16:9', width: 704, height: 384 },
};

export const ASPECT_RATIO_LIST: AspectRatioConfig[] = [
  ASPECT_RATIOS['9:16'],
  ASPECT_RATIOS['3:4'],
  ASPECT_RATIOS['1:1'],
  ASPECT_RATIOS['4:3'],
  ASPECT_RATIOS['16:9'],
];

export const DEFAULT_ASPECT_RATIO: AspectRatioId = '3:4';
export const NATIVE_WIDTH = ASPECT_RATIOS[DEFAULT_ASPECT_RATIO].width;
export const NATIVE_HEIGHT = ASPECT_RATIOS[DEFAULT_ASPECT_RATIO].height;
export const BATCH_SIZE = 4;
export const MAX_DANBOORU_TAGS = 96;
export const MAX_SEED = 4294967295; // 2^32 - 1
export const MAX_BASE_SEED = MAX_SEED - (BATCH_SIZE - 1);

export type PreviewCadence = 2 | 5;

export interface GenerationParams {
  prompt: string;
  negativePrompt: string;
  aspectRatio: AspectRatioId;
  steps: number;
  cfgScale: number;
  timeShift: number;
  seed: number;
  seedLocked: boolean;
  livePreview: boolean;
  previewEvery: PreviewCadence;
}

export interface GenerateStreamRequest {
  prompt: string;
  negative_prompt: string;
  aspect_ratio: AspectRatioId;
  bucket_id: BucketId;
  width: number;
  height: number;
  num_images: 4;
  steps: number;
  cfg_scale: number;
  time_shift: number;
  seed: number;
  live_preview: boolean;
  preview_every: number;
}

export type StreamPhase = 'encoding' | 'denoising' | 'decoding';
export type GenerationPhase = 'idle' | StreamPhase | 'complete' | 'error';
export type ConnectionStatus = 'ready' | 'generating' | 'offline' | 'mock';

export interface StartEventPayload {
  job_id: string;
  seeds: number[];
  total_steps: number;
  width: number;
  height: number;
}

export interface StatusEventPayload {
  phase: StreamPhase;
  message: string;
}

export interface ProgressEventPayload {
  step: number;
  total_steps: number;
  t: number;
  elapsed_ms: number;
  eta_ms: number;
}

export interface PreviewEventPayload {
  step: number;
  total_steps: number;
  t: number;
  format: 'jpeg' | 'webp' | 'png';
  images: string[];
}

export interface CompleteEventPayload {
  elapsed_ms: number;
  seeds: number[];
  format: 'png' | 'jpeg' | 'webp';
  images: string[];
}

export interface ErrorEventPayload {
  message: string;
}

export interface StreamCallbacks {
  onStart: (data: StartEventPayload) => void;
  onStatus: (data: StatusEventPayload) => void;
  onProgress: (data: ProgressEventPayload) => void;
  onPreview: (data: PreviewEventPayload) => void;
  onComplete: (data: CompleteEventPayload) => void;
  onError: (data: ErrorEventPayload) => void;
}

export interface RunMetadata {
  jobId: string | null;
  prompt: string;
  negativePrompt: string;
  aspectRatio: AspectRatioId;
  bucketId: BucketId;
  steps: number;
  cfgScale: number;
  timeShift: number;
  seeds: number[];
  width: number;
  height: number;
}

export interface GenerationState {
  phase: GenerationPhase;
  statusMessage: string;
  step: number;
  totalSteps: number;
  t: number;
  elapsedMs: number;
  etaMs: number;
  images: (string | null)[];
  isComplete: boolean;
  errorMessage: string | null;
  activeRunMeta: RunMetadata | null;
}

export interface ToastNotice {
  id: number;
  message: string;
  tone: 'accent' | 'danger';
}
