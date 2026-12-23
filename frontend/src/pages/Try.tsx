import { useState, type FormEvent } from 'react'
import { api, NAMES, type Health, type Prediction } from '../api'
import { Card, ErrorNote, useApi } from '../ui'

const EXAMPLES = ['Why was I charged twice?', 'My card was declined at the shop', 'How do I change my PIN?', 'Why was money taken for a transfer?']

function why(p: Prediction) {
  if (p.error) return `Failed: ${p.error}`
  if (p.model === 'rules') return p.rule ? `Rule “${p.rule}” matched` : 'No rule matched, so the default was used'
  if (p.model === 'tfidf_svm') return p.terms?.length ? `Pushed by: ${p.terms.map((t) => t.term).join(', ')}` : 'No known words pushed this class'
  if (p.model === 'embeddingbag') return 'No per-word explanation for learned embeddings'
  if (p.model === 'llm_agent') return `${p.reason} (${p.tool_used ? 'looked up policy' : 'no tool used'})`
  const stage: Record<string, string> = { rules: 'Answered by the rules stage', ml: 'Answered by the SVM stage', agent: 'Escalated to the LLM', ml_fallback: 'Low confidence; no LLM answer, so the SVM was used' }
  return `${stage[p.stage ?? '']}${p.ml_confidence !== undefined ? ` (SVM confidence ${Math.round(p.ml_confidence * 100)}%)` : ''}`
}

export default function Try() {
  const health = useApi<Health>('health')
  const [text, setText] = useState('')
  const [useLlm, setUseLlm] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [answer, setAnswer] = useState<{ text: string; predictions: Prediction[] }>()

  async function run(message: string) {
    setText(message); setBusy(true); setError(''); setAnswer(undefined)
    try {
      const out = await api<{ predictions: Prediction[] }>('predict', { text: message, use_llm: useLlm })
      setAnswer({ text: message, predictions: out.predictions })
    } catch (e) { setError((e as Error).message) }
    setBusy(false)
  }
  const submit = (e: FormEvent) => { e.preventDefault(); if (text.trim()) run(text) }
  const agree = answer && new Set(answer.predictions.filter((p) => p.label).map((p) => p.label)).size === 1

  return (
    <div className="grid gap-4">
      {health.error && <ErrorNote message={health.error} />}
      <Card title="Classify a support message">
        <form onSubmit={submit} className="grid gap-3">
          <label className="sr-only" htmlFor="message">Support message</label>
          <textarea id="message" rows={3} maxLength={1000} value={text} onChange={(e) => setText(e.target.value)} placeholder="Type a customer message" />
          <div className="flex flex-wrap items-center gap-3">
            <button disabled={busy || !text.trim()} className="rounded-md bg-series px-4 py-2 font-semibold text-white disabled:opacity-50">{busy ? 'Classifying…' : 'Classify'}</button>
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={useLlm} disabled={!health.data?.llm_available} onChange={(e) => setUseLlm(e.target.checked)} />
              {health.data?.llm_available ? 'Include LLM agent (costs money)' : 'LLM agent unavailable: no API key on the server'}
            </label>
          </div>
          <div className="flex flex-wrap gap-2">
            {EXAMPLES.map((x) => <button type="button" key={x} disabled={busy} onClick={() => run(x)} className="rounded-full border border-line px-3 py-1 text-sm text-muted">{x}</button>)}
          </div>
        </form>
      </Card>
      {error && <ErrorNote message={error} />}
      {answer && (
        <Card title={agree ? 'All models agree' : 'The models disagree'}>
          <p className="mb-2 text-sm text-muted">“{answer.text}”</p>
          <div className="overflow-x-auto">
            <table>
              <thead><tr><th>Model</th><th>Category</th><th>Time</th><th>API cost</th><th>Why</th></tr></thead>
              <tbody>
                {answer.predictions.map((p) => (
                  <tr key={p.model}>
                    <td className="whitespace-nowrap">{NAMES[p.model]}</td>
                    <td className="whitespace-nowrap font-semibold">{p.label ?? '—'}</td>
                    <td className="whitespace-nowrap">{p.ms !== undefined ? `${p.ms.toFixed(2)} ms` : '—'}</td>
                    <td>{p.usd ? `$${p.usd.toFixed(6)}` : p.error ? '—' : '$0'}</td>
                    <td className="text-muted">{why(p)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  )
}
