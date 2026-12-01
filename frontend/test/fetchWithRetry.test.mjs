import assert from 'node:assert/strict';
import { test } from 'node:test';

import { fetchWithRetry } from '../src/core/fetchWithRetry.mjs';

test('does not replay a POST when the response is lost after acceptance', async () => {
  let deliveries = 0;
  const networkError = new TypeError('The response connection was lost');
  const request = new Request('https://example.test/models/predict', {
    method: 'POST',
    body: JSON.stringify({ model_name: 'bert', dataset_type: 'all' }),
  });

  await assert.rejects(
    fetchWithRetry(request, undefined, async () => {
      deliveries += 1;
      throw networkError;
    }),
    (error) => error === networkError,
  );

  assert.equal(deliveries, 1);
});

test('retains a bounded retry for safe GET requests', async () => {
  let attempts = 0;
  const response = await fetchWithRetry(
    new Request('https://example.test/models/information'),
    undefined,
    async () => {
      attempts += 1;
      if (attempts === 1) throw new TypeError('Temporary network failure');
      return new Response('ok');
    },
  );

  assert.equal(response.status, 200);
  assert.equal(attempts, 2);
});

test('bounds failed GET requests to three deliveries and rethrows the network error', async () => {
  let attempts = 0;
  const networkError = new TypeError('Network remains unavailable');

  await assert.rejects(
    fetchWithRetry(new Request('https://example.test/models/information'), undefined, async () => {
      attempts += 1;
      throw networkError;
    }),
    (error) => error === networkError,
  );

  assert.equal(attempts, 3);
});

test('does not retry an aborted safe request', async () => {
  let attempts = 0;
  const abortError = new DOMException('Request was aborted', 'AbortError');

  await assert.rejects(
    fetchWithRetry(new Request('https://example.test/models/information'), undefined, async () => {
      attempts += 1;
      throw abortError;
    }),
    (error) => error === abortError,
  );

  assert.equal(attempts, 1);
});
