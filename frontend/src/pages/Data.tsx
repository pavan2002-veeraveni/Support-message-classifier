import { useState } from 'react'
import { NAMES, type Dataset, type Results } from '../api'
import { Card, ErrorNote, useApi } from '../ui'

export default function Data() {
  const [split, setSplit] = useState('test')
  const [label, setLabel] = useState('')
  const [q, setQ] = useState('')
  const [errorsOf, setErrorsOf] = useState('')
  const [page, setPage] = useState(1)
  const models = useApi<Results>('results').data?.results ?? []
  const query = new URLSearchParams({ split, label, q, errors_of: errorsOf, page: String(page) })
  const { data, error } = useApi<Dataset>(`dataset?${query}`)
  const pages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1
  const change = (set: (v: string) => void) => (e: { target: { value: string } }) => { set(e.target.value); setPage(1) }

  return (
    <Card title="Dataset">
      <div className="mb-3 flex flex-wrap gap-2">
        <select aria-label="Split" value={split} onChange={(e) => { change(setSplit)(e); setErrorsOf('') }}><option value="test">Test set</option><option value="train">Training set</option></select>
        <select aria-label="Category" value={label} onChange={change(setLabel)}><option value="">All categories</option><option>billing</option><option>bug</option><option>how-to</option></select>
        <select aria-label="Mistakes" value={errorsOf} disabled={split !== 'test'} onChange={change(setErrorsOf)}><option value="">All messages</option>{models.map((m) => <option key={m.model} value={m.model}>Mistakes by {NAMES[m.model]}</option>)}</select>
        <input aria-label="Search messages" placeholder="Search messages" value={q} onChange={change(setQ)} />
      </div>
      {error && <ErrorNote message={error} />}
      {data && (
        <>
          <div className="overflow-x-auto">
            <table>
              <thead><tr><th>Message</th><th>Actual</th>{errorsOf && <th>Predicted</th>}<th>Source intent</th></tr></thead>
              <tbody>{data.rows.map((r) => <tr key={r.text}><td>{r.text}</td><td className="whitespace-nowrap">{r.label}</td>{errorsOf && <td className="whitespace-nowrap font-semibold">{r.predicted}</td>}<td className="text-muted">{r.intent}</td></tr>)}</tbody>
            </table>
          </div>
          {data.total === 0 && <p className="p-3 text-muted">No messages match these filters.</p>}
          <div className="mt-3 flex items-center gap-3 text-sm">
            <button className="rounded-md border border-line px-3 py-1 disabled:opacity-40" disabled={page <= 1} onClick={() => setPage(page - 1)}>Previous</button>
            <span>Page {page} of {pages} · {data.total} messages</span>
            <button className="rounded-md border border-line px-3 py-1 disabled:opacity-40" disabled={page >= pages} onClick={() => setPage(page + 1)}>Next</button>
          </div>
        </>
      )}
    </Card>
  )
}
