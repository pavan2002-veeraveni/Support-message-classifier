import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, NavLink, Route, Routes } from 'react-router-dom'
import './index.css'
import Data from './pages/Data'
import Results from './pages/Results'
import Try from './pages/Try'

const link = ({ isActive }: { isActive: boolean }) => `px-3 py-2 border-b-2 ${isActive ? 'border-series font-semibold' : 'border-transparent text-muted'}`

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <header className="border-b border-line bg-surface">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-2 px-4 pt-3">
          <h1 className="pb-2 text-lg font-bold">Support message classifier</h1>
          <nav className="flex"><NavLink to="/" end className={link}>Try it</NavLink><NavLink to="/results" className={link}>Results</NavLink><NavLink to="/data" className={link}>Data</NavLink></nav>
        </div>
      </header>
      <main className="mx-auto max-w-5xl p-4">
        <Routes><Route path="/results" element={<Results />} /><Route path="/data" element={<Data />} /><Route path="*" element={<Try />} /></Routes>
      </main>
    </BrowserRouter>
  </StrictMode>,
)
