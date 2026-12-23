import { Bar, BarChart, CartesianGrid, LabelList, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { NAMES, type Health, type Results as Data } from '../api'
import { Card, ErrorNote, useApi } from '../ui'

const tick = { fill: 'var(--muted)', fontSize: 12 }
const tip = { contentStyle: { background: 'var(--surface)', border: '1px solid var(--line)', color: 'var(--ink)' }, itemStyle: { color: 'var(--ink)' }, cursor: { fill: 'var(--line)', opacity: 0.4 } }

function Bars({ title, rows, format }: { title: string; rows: { name: string; value: number }[]; format: (v: number) => string }) {
  return (
    <Card title={title}>
      <ResponsiveContainer width="100%" height={44 * rows.length + 10}>
        <BarChart data={rows} layout="vertical" margin={{ right: 70 }}>
          <XAxis type="number" hide domain={[0, 'dataMax']} />
          <YAxis type="category" dataKey="name" width={115} tick={tick} axisLine={{ stroke: 'var(--line)' }} tickLine={false} />
          <Tooltip {...tip} formatter={(v) => [format(Number(v)), title]} />
          <Bar dataKey="value" fill="var(--series)" barSize={18} radius={[0, 4, 4, 0]} isAnimationActive={false}>
            <LabelList dataKey="value" position="right" formatter={(v) => format(Number(v))} fill="var(--ink)" fontSize={12} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Card>
  )
}

function Matrix({ matrix, labels }: { matrix: number[][]; labels: string[] }) {
  const columns = matrix[0].length > labels.length ? [...labels, 'error'] : labels
  const peak = Math.max(...matrix.flat(), 1)
  return (
    <table className="text-sm">
      <thead><tr><th>actual ↓ predicted →</th>{columns.map((l) => <th key={l}>{l}</th>)}</tr></thead>
      <tbody>
        {labels.map((label, i) => (
          <tr key={label}>
            <th scope="row">{label}</th>
            {matrix[i].map((n, j) => (
              <td key={j} style={{ background: `rgba(var(--heat), ${n / peak})`, color: n / peak > 0.55 ? '#fff' : 'var(--ink)' }}>{n}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export default function Results() {
  const { data, error } = useApi<Data>('results')
  const labels = useApi<Health>('health').data?.labels
  if (error) return <ErrorNote message={error} />
  if (!data || !labels) return <p className="text-muted">Loading results…</p>
  const rows = data.results.map((r) => ({ ...r, name: NAMES[r.model] }))
  const pick = (key: 'accuracy' | 'macro_f1' | 'ms_per_item') => rows.map((r) => ({ name: r.name, value: r[key] }))
  const hasLlm = data.results.some((r) => r.model === 'llm_agent')
  const best = [...rows].sort((a, b) => b.macro_f1 - a.macro_f1)[0]

  return (
    <div className="grid gap-4">
      <p>Highest macro-F1 on {best.n_test} test messages: <strong>{best.name}</strong> ({best.macro_f1.toFixed(3)}).
        {!hasLlm && <span className="text-muted"> The LLM agent has not been run yet, so it is missing from every chart.</span>}</p>
      <div className="grid gap-4 md:grid-cols-2">
        <Bars title="Accuracy" rows={pick('accuracy')} format={(v) => `${(v * 100).toFixed(1)}%`} />
        <Bars title="Macro-F1" rows={pick('macro_f1')} format={(v) => v.toFixed(3)} />
        <Bars title="Mean latency per message" rows={pick('ms_per_item')} format={(v) => `${v.toFixed(2)} ms`} />
        <Card title="Learning curve (EmbeddingBag, mean of 5 seeds)">
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={data.learning_curve} margin={{ top: 8, right: 16 }}>
              <CartesianGrid stroke="var(--line)" vertical={false} />
              <XAxis dataKey="labels" type="number" domain={[100, 'dataMax']} ticks={data.learning_curve.map((p) => p.labels)} tick={tick} tickLine={false} />
              <YAxis domain={[0.8, 1]} tick={tick} tickFormatter={(v) => `${Math.round(v * 100)}%`} axisLine={false} tickLine={false} width={44} />
              <Tooltip {...tip} labelFormatter={(v) => `${v} labelled examples`} formatter={(v) => [`${(Number(v) * 100).toFixed(1)}%`, 'Accuracy']} />
              <Line dataKey="accuracy_mean" stroke="var(--series)" strokeWidth={2} dot={{ r: 4, fill: 'var(--series)' }} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
          <p className="text-sm text-muted">x: labelled examples. Accuracy axis starts at 80%.</p>
        </Card>
      </div>
      <Card title="All measures">
        <div className="overflow-x-auto">
          <table>
            <thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>Mean ms</th><th>p95 ms</th><th>API USD / 1k</th><th>Failed calls</th></tr></thead>
            <tbody>{rows.map((r) => <tr key={r.model}><td>{r.name}</td><td>{(r.accuracy * 100).toFixed(1)}%</td><td>{r.macro_f1.toFixed(3)}</td><td>{r.ms_per_item.toFixed(3)}</td><td>{r.p95_ms.toFixed(3)}</td><td>${r.usd_per_1k.toFixed(4)}</td><td>{r.errors}</td></tr>)}</tbody>
          </table>
        </div>
        <p className="mt-2 text-sm text-muted">Local models have no API fee; hosting still costs money.</p>
      </Card>
      <h2 className="font-semibold">Confusion matrices</h2>
      <div className="grid gap-4 md:grid-cols-2">
        {rows.map((r) => <Card key={r.model} title={r.name}><Matrix matrix={r.confusion_matrix} labels={labels} /></Card>)}
      </div>
      <Card title="Hybrid routing">
        <p>Share of test messages answered at each stage: {Object.entries(data.hybrid.route_percent).filter(([, v]) => v > 0).map(([k, v]) => `${k.replace('_', ' ')} ${v}%`).join(', ')}. SVM confidence threshold: {data.hybrid.threshold}.</p>
      </Card>
      <Card title="Top SVM features per class">
        <table><thead><tr>{Object.keys(data.top_features).map((k) => <th key={k}>{k}</th>)}</tr></thead>
          <tbody><tr>{Object.entries(data.top_features).map(([k, v]) => <td key={k}>{v.join(', ')}</td>)}</tr></tbody></table>
      </Card>
    </div>
  )
}
