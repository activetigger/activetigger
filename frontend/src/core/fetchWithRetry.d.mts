export declare function fetchWithRetry(
  input: Request,
  signal?: AbortSignal,
  fetchRequest?: typeof fetch,
): Promise<Response>;
