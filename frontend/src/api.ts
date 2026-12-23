export interface Prediction {
  model: string; label: string | null; ms?: number; usd?: number; error?: string
  rule?: string | null; terms?: { term: string; weight: number }[]
  reason?: string; confidence?: number; tool_used?: boolean
  stage?: string; ml_confidence?: number
}
export interface ModelResult {
  model: string; accuracy: number; macro_f1: number; ms_per_item: number; p95_ms: number
  usd_per_1k: number; errors: number; n_test: number; confusion_matrix: number[][]
}
export interface Results {
  results: ModelResult[]
  hybrid: { threshold: number; route_percent: Record<string, number> }
  learning_curve: { labels: number; accuracy_mean: number; accuracy_std: number }[]
  top_features: Record<string, string[]>
}
export interface Dataset {
  total: number; page_size: number
  rows: { text: string; label: string; intent: string; predicted?: string }[]
}
export interface Health { llm_available: boolean; labels: string[] }

export async function api<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(`/api/${path}`, body ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  } : undefined).catch(() => { throw new Error('Cannot reach the API. Is uvicorn running on port 8000?') })
  if (!response.ok) {
    const detail = (await response.json().catch(() => null))?.detail
    throw new Error(typeof detail === 'string' ? detail : `Request failed (${response.status})`)
  }
  return response.json()
}

export const NAMES: Record<string, string> = {
  rules: 'Rules', tfidf_svm: 'TF-IDF + SVM', embeddingbag: 'EmbeddingBag',
  llm_agent: 'LLM agent', hybrid: 'Hybrid', hybrid_no_llm: 'Hybrid (no LLM)',
}
