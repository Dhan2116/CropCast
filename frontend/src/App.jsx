import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import Rail from './components/Rail'
import Forecast from './components/Forecast'
import Drivers from './components/Drivers'
import Season from './components/Season'
import Optimizer from './components/Optimizer'
import ModelCard from './components/ModelCard'

export default function App() {
  const [field, setField] = useState(null)
  const [weeks, setWeeks] = useState(null)
  const [res, setRes] = useState({ pred: null, path: null, expl: null })
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [model, setModel] = useState(null)
  const timer = useRef()
  const reqId = useRef(0)

  const loadDemo = useCallback(async (crop, seed) => {
    try {
      setErr('')
      const f = await api.demo(crop, seed)
      setField(f)
      setWeeks(f.weather.tmax.length)
    } catch (e) { setErr(e.message) }
  }, [])

  useEffect(() => {
    loadDemo('rice', 0)
    api.model().then(setModel).catch(() => {})
  }, [loadDemo])

  useEffect(() => {
    if (!field || !weeks) return
    clearTimeout(timer.current)
    timer.current = setTimeout(async () => {
      const id = ++reqId.current
      setBusy(true)
      try {
        const [pred, path, expl] = await Promise.all([api.predict(field, weeks), api.path(field, weeks), api.explain(field, weeks)])
        if (id === reqId.current) { setRes({ pred, path, expl }); setErr('') }
      } catch (e) {
        if (id === reqId.current) setErr(e.message)
      } finally {
        if (id === reqId.current) setBusy(false)
      }
    }, 300)
    return () => clearTimeout(timer.current)
  }, [field, weeks])

  return (
    <div className="app">
      <Rail field={field} setField={setField} weeks={weeks} setWeeks={setWeeks} loadDemo={loadDemo} setErr={setErr} />
      <main>
        <header className="masthead">
          <h1>CropCast</h1>
          <p>Yield forecasts that combine the season’s weather, the soil underfoot and satellite canopy readings, with an honest range around every number.</p>
        </header>
        {err && <div className="alert" role="alert">{err}</div>}
        {field && (
          <>
            <Forecast field={field} weeks={weeks} pred={res.pred} path={res.path} busy={busy} />
            <Drivers expl={res.expl} crop={field.crop} />
            <Season field={field} weeks={weeks} />
            <Optimizer field={field} weeks={weeks} />
          </>
        )}
        <ModelCard model={model} />
      </main>
    </div>
  )
}
