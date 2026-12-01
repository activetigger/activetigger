const RETRYABLE_METHODS = new Set(['GET', 'HEAD', 'OPTIONS']);

export async function fetchWithRetry(input, signal, fetchRequest = fetch) {
  let attempt = 0;
  for (;;) {
    try {
      return await fetchRequest(input.clone(), signal ? { signal } : undefined);
    } catch (error) {
      attempt += 1;
      if (error?.name === 'AbortError' || !RETRYABLE_METHODS.has(input.method) || attempt > 2) {
        throw error;
      }
      await new Promise((resolve) => setTimeout(resolve, 500 * attempt));
    }
  }
}
