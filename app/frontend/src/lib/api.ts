const defaultApiBase = import.meta.env.DEV
  ? import.meta.env.VITE_LOCAL_API_BASE_URL
  : import.meta.env.VITE_HOSTED_API_BASE_URL
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || defaultApiBase || '').trim().replace(/\/+$/, '')

type ApiRequestOptions = Omit<RequestInit, 'body'> & { body?: unknown }

type Prediction = {
  label: string
  confidence: number
  threshold: number
  duration_seconds: number
  windows: { start_seconds: number; silent: boolean; probabilities: number[] | null }[]
}

export async function apiRequest<T>(path: string, options: ApiRequestOptions = {}): Promise<T> {
  if (!API_BASE_URL) throw new Error('SoundSense API URL is missing. Set VITE_API_BASE_URL.')
  const { body, headers: requestHeaders, ...init } = options
  const headers = new Headers(requestHeaders)
  let requestBody: BodyInit | undefined

  if (body instanceof FormData) {
    headers.delete('Content-Type')
    requestBody = body
  } else if (body !== undefined) {
    if (!headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
    requestBody = JSON.stringify(body)
  }

  let response: Response
  try {
    response = await fetch(API_BASE_URL + path, { ...init, headers, body: requestBody })
  } catch (reason) {
    if (init.signal?.aborted) throw reason
    throw new Error('Could not reach SoundSense. Check that the backend is running.', { cause: reason })
  }

  if (!response.ok) {
    const failure = await response.json().catch(() => null) as { error?: unknown } | null
    throw new Error(typeof failure?.error === 'string' ? failure.error : 'Request failed (' + response.status + ').')
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export async function analyzeAudio(file: File, signal: AbortSignal): Promise<Prediction> {
  if (file.size === 0) throw new Error('The audio file is empty.')
  if (file.size > 64 * 1024 * 1024) throw new Error('The maximum audio file size is 64 MiB.')

  await apiRequest<{ classes: string[] }>('/classes', { signal })
  const body = new FormData()
  body.append('file', file)
  return apiRequest<Prediction>('/predict', { method: 'POST', body, signal })
}
