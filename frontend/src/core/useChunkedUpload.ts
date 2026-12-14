import axios from 'axios';
import { useCallback, useState } from 'react';

import config from './config';
import { getAuthHeaders, useAuth } from './useAuth';

/**
 * This hook slices the file into small parts sent as a sequence of
 * short requests — the proxy timeout applies per request, so the total
 * upload time is unbounded. Failed chunks are retried.
 */

// small enough that one chunk goes through well under a 60s proxy timeout
// even on a slow connection (~1 Mbps), base64 overhead included
const CHUNK_SIZE = 3 * 1024 * 1024;
const CHUNK_RETRIES = 3;

// retry transient failures (the GENES proxy kills connections mid-request);
// all upload endpoints are idempotent so a retry is safe
async function withRetry<T>(call: () => Promise<T>): Promise<T> {
  let attempt = 0;
  for (;;) {
    try {
      return await call();
    } catch (error) {
      attempt += 1;
      if (axios.isCancel(error) || attempt >= CHUNK_RETRIES) throw error;
      await new Promise((resolve) => setTimeout(resolve, 1000 * attempt));
    }
  }
}

// chunks are sent as base64 text: the GENES firewall blocks binary bodies
// (zip, parquet) as attacks
function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve((reader.result as string).split(',')[1] ?? '');
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

export interface StagedUpload {
  uploadId: string;
  // sanitized filename under which the server stores the file
  filename: string;
}

export function useChunkedUpload() {
  const { authenticatedUser } = useAuth();
  const [progression, setProgression] = useState<{ loaded?: number; total?: number }>({});
  const [controller, setController] = useState<AbortController | undefined>(undefined);

  const uploadChunked = useCallback(
    async (file: File): Promise<StagedUpload> => {
      const url = config.api.url.replace(/\/$/, '');
      const headers = getAuthHeaders(authenticatedUser)?.headers;
      const ctrl = new AbortController();
      setController(ctrl);
      let uploadId: string | undefined;
      try {
        const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
        const start = await withRetry(() =>
          axios.post(
            `${url}/upload/start`,
            { filename: file.name, total_size: file.size, total_chunks: totalChunks },
            { headers, signal: ctrl.signal },
          ),
        );
        uploadId = start.data.upload_id as string;

        for (let index = 0; index < totalChunks; index++) {
          const blob = file.slice(index * CHUNK_SIZE, (index + 1) * CHUNK_SIZE);
          const encoded = await blobToBase64(blob);
          await withRetry(() =>
            axios.postForm(
              `${url}/upload/chunk`,
              { file: new File([encoded], 'chunk.txt', { type: 'text/plain' }) },
              {
                params: { upload_id: uploadId, index, encoding: 'base64' },
                headers,
                signal: ctrl.signal,
                // loaded counts base64 bytes: scale back to file bytes
                onUploadProgress: ({ loaded }) =>
                  setProgression({
                    loaded: Math.min(index * CHUNK_SIZE + Math.floor(loaded * 0.75), file.size),
                    total: file.size,
                  }),
              },
            ),
          );
        }

        const finish = await withRetry(() =>
          axios.post(
            `${url}/upload/finish`,
            {},
            {
              params: { upload_id: uploadId },
              headers,
              signal: ctrl.signal,
            },
          ),
        );
        return { uploadId, filename: finish.data.filename as string };
      } catch (error) {
        // drop the server-side session; ignore failures (the server
        // garbage-collects stale sessions anyway)
        if (uploadId) {
          axios.delete(`${url}/upload/${uploadId}`, { headers, data: {} }).catch(() => undefined);
        }
        throw error;
      } finally {
        setProgression({});
        setController(undefined);
      }
    },
    [authenticatedUser],
  );

  return { uploadChunked, progression, cancel: controller };
}
