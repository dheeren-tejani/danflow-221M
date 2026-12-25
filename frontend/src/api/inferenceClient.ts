import type {
  CompleteEventPayload,
  ErrorEventPayload,
  GenerateStreamRequest,
  PreviewEventPayload,
  ProgressEventPayload,
  StartEventPayload,
  StatusEventPayload,
  StreamCallbacks,
} from './types';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '');

/**
 * Normalizes raw base64 payloads or already-prefixed data URLs into browser-displayable image URLs.
 */
export function normalizeImageDataUrl(raw: string, format: 'png' | 'jpeg' | 'webp'): string {
  if (raw.startsWith('data:') || raw.startsWith('blob:') || raw.startsWith('http')) {
    return raw;
  }
  const mime = format === 'png' ? 'image/png' : format === 'webp' ? 'image/webp' : 'image/jpeg';
  return `data:${mime};base64,${raw}`;
}

function dispatchSseBlock(rawBlock: string, callbacks: StreamCallbacks): void {
  const lines = rawBlock.split(/\r?\n/);
  let eventName = 'message';
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(':')) continue;
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trimStart());
    }
  }

  if (dataLines.length === 0) return;
  const jsonText = dataLines.join('\n');

  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch {
    return;
  }

  switch (eventName) {
    case 'start':
      callbacks.onStart(parsed as StartEventPayload);
      break;
    case 'status':
      callbacks.onStatus(parsed as StatusEventPayload);
      break;
    case 'progress':
      callbacks.onProgress(parsed as ProgressEventPayload);
      break;
    case 'preview': {
      const payload = parsed as PreviewEventPayload;
      callbacks.onPreview({
        ...payload,
        images: payload.images.map((img) => normalizeImageDataUrl(img, payload.format)),
      });
      break;
    }
    case 'complete': {
      const payload = parsed as CompleteEventPayload;
      callbacks.onComplete({
        ...payload,
        images: payload.images.map((img) => normalizeImageDataUrl(img, payload.format)),
      });
      break;
    }
    case 'error':
      callbacks.onError(parsed as ErrorEventPayload);
      break;
    default:
      break;
  }
}

/**
 * Streams real-time SSE events over POST using fetch() + ReadableStream + TextDecoder.
 * Gracefully falls back to a standard JSON response if the backend responds with application/json.
 */
export async function streamGeneration(
  request: GenerateStreamRequest,
  callbacks: StreamCallbacks,
  signal: AbortSignal
): Promise<void> {
  const endpoint = `${API_BASE_URL}/api/generate/stream`;

  let response: Response;
  try {
    response = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream, application/json',
      },
      body: JSON.stringify(request),
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new Error('Unable to reach inference backend. Check server status or switch to Mock mode.');
  }

  if (!response.ok) {
    let detail = `Inference request failed (HTTP ${response.status})`;
    try {
      const errJson = (await response.json()) as { detail?: string; message?: string };
      if (errJson.message) detail = errJson.message;
      else if (errJson.detail) detail = errJson.detail;
    } catch {
      const errText = await response.text().catch(() => '');
      if (errText) detail = errText.slice(0, 220);
    }
    throw new Error(detail);
  }

  const contentType = response.headers.get('content-type') ?? '';

  // Non-streaming JSON fallback matching the `complete` payload
  if (contentType.includes('application/json')) {
    const payload = (await response.json()) as CompleteEventPayload;
    callbacks.onComplete({
      ...payload,
      images: payload.images.map((img) => normalizeImageDataUrl(img, payload.format ?? 'png')),
    });
    return;
  }

  if (!response.body) {
    throw new Error('Backend returned an empty response stream.');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let receivedCompleteOrError = false;

  const trackedCallbacks: StreamCallbacks = {
    ...callbacks,
    onComplete: (data) => {
      receivedCompleteOrError = true;
      callbacks.onComplete(data);
    },
    onError: (data) => {
      receivedCompleteOrError = true;
      callbacks.onError(data);
    },
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // SSE events are separated by blank lines (\n\n or \r\n\r\n)
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? '';

      for (const block of blocks) {
        if (block.trim().length > 0) {
          dispatchSseBlock(block, trackedCallbacks);
        }
      }
    }

    // Flush trailing bytes & any final un-terminated SSE block
    buffer += decoder.decode();
    if (buffer.trim().length > 0) {
      dispatchSseBlock(buffer, trackedCallbacks);
    }

    if (!receivedCompleteOrError && !signal.aborted) {
      throw new Error('Inference stream closed unexpectedly before completion.');
    }
  } finally {
    reader.releaseLock();
  }
}