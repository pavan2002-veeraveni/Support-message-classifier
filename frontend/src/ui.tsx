import { useEffect, useState, type ReactNode } from 'react'
import { api } from './api'

export function useApi<T>(path: string) {
  const [state, setState] = useState<{ data?: T; error?: string }>({})
  useEffect(() => {
    let live = true
    api<T>(path).then((data) => live && setState({ data }))
      .catch((e: Error) => live && setState({ error: e.message }))
    return () => { live = false }
  }, [path])
  return state
}

export const Card = ({ title, children }: { title?: string; children: ReactNode }) => (
  <section className="rounded-lg border border-line bg-surface p-4 min-w-0">
    {title && <h2 className="mb-3 font-semibold">{title}</h2>}
    {children}
  </section>
)

export const ErrorNote = ({ message }: { message: string }) => (
  <p role="alert" className="rounded-md border border-line bg-surface p-3">⚠ {message}</p>
)
