import { useEffect, useRef, useState } from 'react'
import { api } from '../api'

const inr = (v) => `₹${Math.round(v).toLocaleString('en-IN')}`
const nearest = (arr, v) => arr.reduce((b, x, i) => (Math.abs(x - v) < Math.abs(arr[b] - v) ? i : b), 0)

function Price({ label, value, onChange, unit }) {
  return (
    <label className="num"><span>{label}</span>
      <div><input type="number" value={value} min={0} onChange={(e) => onChange(parseFloat(e.target.value) || 0)} /><em>{unit}</em></div>
    </label>
  )
}

export default function Optimizer({ field, weeks }) {
  const [p, setP] = useState({ crop_price: 24000, n_cost: 14, irr_cost: 45 })
  const [out, setOut] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [hov, setHov] = useState(null)
  const ran = useRef(false)

  const run = async () => {
    setBusy(true); setErr(''); ran.current = true
    try { setOut(await api.optimize(field, p, weeks)) } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  useEffect(() => { if (ran.current) { const t = setTimeout(run, 400); return () => clearTimeout(t) } }, [field, weeks, p]) // eslint-disable-line

  let grid = null, summary = null
  if (out) {
    const flat = out.margin.flat(), lo = Math.min(...flat), hi = Math.max(...flat)
    const bi = nearest(out.irrigation_values, out.best.irrigation_mm), bn = nearest(out.n_values, out.best.n_applied)
    const ci = nearest(out.irrigation_values, out.current.irrigation_mm), cn = nearest(out.n_values, out.current.n_applied)
    const gain = out.best.margin - out.current.margin
    const cell = hov ?? { i: bi, n: bn }
    summary = (
      <>
        <p className="lead">
          {gain > 1 ? <>The best plan on this grid is <b>{Math.round(out.best.n_applied)} kg N/ha</b> and <b>{Math.round(out.best.irrigation_mm)} mm</b> of irrigation, forecasting <b>{out.best.yield_p50.toFixed(1)} t/ha</b> and a margin of <b>{inr(out.best.margin)}/ha</b>, which is {inr(gain)} more than your current plan.</>
            : <>Your current plan is already close to the best margin on this grid ({inr(out.current.margin)}/ha at {out.current.yield_p50.toFixed(1)} t/ha).</>}
        </p>
        <div className="readout">
          <span>{Math.round(out.n_values[cell.n])} kg N · {Math.round(out.irrigation_values[cell.i])} mm</span>
          <b>{out.yield_p50[cell.i][cell.n].toFixed(1)} t/ha</b>
          <span>range {out.yield_p10[cell.i][cell.n].toFixed(1)}–{out.yield_p90[cell.i][cell.n].toFixed(1)}</span>
          <b>{inr(out.margin[cell.i][cell.n])}/ha margin</b>
        </div>
      </>
    )
    grid = (
      <div className="heat-wrap">
        <div className="heat-y">Irrigation (mm)</div>
        <div>
          <div className="heat" style={{ gridTemplateColumns: `repeat(${out.n_values.length}, 1fr)` }} onMouseLeave={() => setHov(null)}>
            {[...out.irrigation_values.keys()].reverse().map((i) => out.n_values.map((nv, n) => {
              const pct = hi === lo ? 50 : ((out.margin[i][n] - lo) / (hi - lo)) * 100
              const cls = (i === bi && n === bn ? 'best ' : '') + (i === ci && n === cn ? 'cur' : '')
              return <button key={`${i}-${n}`} className={cls} style={{ background: `color-mix(in srgb, var(--leaf) ${pct}%, var(--chalk))` }}
                onMouseEnter={() => setHov({ i, n })} onFocus={() => setHov({ i, n })}
                aria-label={`${Math.round(nv)} kg N, ${Math.round(out.irrigation_values[i])} mm: ${inr(out.margin[i][n])} per hectare`} />
            }))}
          </div>
          <div className="heat-x">{out.n_values.map((v, k) => (k % 2 === 0 ? <span key={k}>{Math.round(v)}</span> : <span key={k} />))}</div>
          <div className="heat-xt">Fertiliser N (kg/ha)</div>
        </div>
      </div>
    )
  }

  return (
    <section>
      <h2>Fertiliser and water: what pays</h2>
      <p className="sub">Tries every combination of season-total nitrogen and irrigation, forecasts the yield for each, and subtracts what it costs.</p>
      <div className="pair three">
        <Price label="Crop price" unit="per tonne" value={p.crop_price} onChange={(v) => setP((x) => ({ ...x, crop_price: v }))} />
        <Price label="Nitrogen" unit="per kg" value={p.n_cost} onChange={(v) => setP((x) => ({ ...x, n_cost: v }))} />
        <Price label="Irrigation" unit="per mm/ha" value={p.irr_cost} onChange={(v) => setP((x) => ({ ...x, irr_cost: v }))} />
      </div>
      <button className="btn solid" onClick={run} disabled={busy}>{busy ? 'Working…' : out ? 'Recalculate' : 'Find the best plan'}</button>
      {err && <div className="alert" role="alert">{err}</div>}
      {summary}
      {grid}
      {out && <p className="hint">Darker green means a higher margin. The gold outline is the best cell; the dashed outline is where you are now. Costs are per hectare and editable. Response curves come from the trained model, so confirm big changes with local agronomy advice or trials.</p>}
    </section>
  )
}
