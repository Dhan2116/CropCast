import { Area, CartesianGrid, ComposedChart, Line, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

const f1 = (v) => (v == null ? '–' : v.toFixed(1))

function Ribbon({ field, weeks }) {
  const L = field.weather.tmax.length
  const sat = field.satellite?.ndvi ?? []
  const cells = Array.from({ length: L }, (_, i) => ({
    wx: i < weeks,
    sat: i >= weeks ? 'future' : sat[i] != null ? 'clear' : 'cloud',
  }))
  const clear = cells.filter((c) => c.sat === 'clear').length
  return (
    <div className="ribbon" aria-label="Data observed each week">
      <div className="ribbon-row"><span>Weather</span>
        <div>{cells.map((c, i) => <i key={i} className={c.wx ? 'wx on' : 'off'} title={`Week ${i + 1}`} />)}</div></div>
      <div className="ribbon-row"><span>Satellite</span>
        <div>{cells.map((c, i) => <i key={i} className={c.sat === 'clear' ? 'sat on' : c.sat === 'cloud' ? 'cloud' : 'off'} title={`Week ${i + 1}: ${c.sat === 'clear' ? 'clear image' : c.sat === 'cloud' ? 'cloudy, no usable image' : 'not yet observed'}`} />)}</div></div>
      <p className="hint">{weeks} of {L} weeks observed · {clear} clear satellite weeks · the rest of the season is unknown to the model and is why early forecasts carry wider ranges.</p>
    </div>
  )
}

function Tip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const d = payload[0].payload
  if (d.p50 == null) return null
  return <div className="tip"><b>Week {label}</b><br />{f1(d.p50)} t/ha<br /><span>{f1(d.band?.[0])} to {f1(d.band?.[1])}</span></div>
}

export default function Forecast({ field, weeks, pred, path, busy }) {
  if (!pred) return <section className="forecast"><p className="hint">Computing forecast…</p></section>
  const L = pred.season_weeks
  const data = Array.from({ length: L }, (_, i) => {
    const p = path?.find((x) => x.week === i + 1)
    return { week: i + 1, p50: p?.p50, band: p ? [p.p10, p.p90] : undefined }
  })
  const truth = field.true_yield
  const inside = truth != null && truth >= pred.p10 && truth <= pred.p90
  const diff = pred.models.deep - pred.models.gbm
  const agree = Math.abs(diff) < 0.25 ? 'The two models agree closely.' : `The two models differ by ${Math.abs(diff).toFixed(1)} t/ha, so treat the centre value with care.`
  const up = pred.vs_benchmark_pct >= 0

  return (
    <section className={`forecast ${busy ? 'busy' : ''}`} aria-live="polite">
      <div className="fc-text">
        <p className="crop-line">{pred.crop} · week {pred.weeks_observed} of {L}</p>
        <div className="big"><span>{f1(pred.p50)}</span><small>t/ha</small></div>
        <p className="lead">Eight in ten seasons like this one finish between <b>{f1(pred.p10)}</b> and <b>{f1(pred.p90)}</b> t/ha.</p>
        <ul className="facts">
          <li className={up ? 'up' : 'down'}>{up ? '+' : ''}{pred.vs_benchmark_pct.toFixed(0)}% against a typical {pred.crop} field ({f1(pred.benchmark.mean)} t/ha)</li>
          <li className={`conf ${pred.confidence}`}>Confidence: {pred.confidence}</li>
          <li>{agree}</li>
          {truth != null && <li className={inside ? 'up' : 'down'}>Simulated actual yield: <b>{f1(truth)} t/ha</b>, {inside ? 'inside' : 'outside'} the range</li>}
        </ul>
      </div>
      <div className="fc-chart">
        <h2>How the forecast firms up</h2>
        <ResponsiveContainer width="100%" height={300}>
          <ComposedChart data={data} margin={{ top: 10, right: 12, left: -8, bottom: 0 }}>
            <CartesianGrid stroke="var(--rule)" vertical={false} />
            <XAxis dataKey="week" tick={{ fontSize: 12 }} tickLine={false} />
            <YAxis domain={[0, (m) => Math.ceil(Math.max(m, pred.benchmark.p90) * 1.1)]} tick={{ fontSize: 12 }} tickLine={false} axisLine={false} unit=" t" />
            <Tooltip content={<Tip />} />
            {weeks < L && <ReferenceArea x1={weeks + 0.5} x2={L} fill="var(--ink)" fillOpacity={0.05} />}
            <ReferenceLine y={pred.benchmark.mean} stroke="var(--soil)" strokeDasharray="2 4" label={{ value: 'typical', position: 'insideTopLeft', fontSize: 11, fill: 'var(--soil)' }} />
            {truth != null && <ReferenceLine y={truth} stroke="var(--ink)" strokeDasharray="6 3" label={{ value: 'simulated actual', position: 'insideBottomRight', fontSize: 11, fill: 'var(--ink)' }} />}
            <Area dataKey="band" stroke="none" fill="var(--wheat)" fillOpacity={0.28} isAnimationActive={false} connectNulls />
            <Line dataKey="p50" stroke="var(--ink)" strokeWidth={2.5} dot={{ r: 2.5 }} isAnimationActive={false} connectNulls />
          </ComposedChart>
        </ResponsiveContainer>
        <Ribbon field={field} weeks={weeks} />
      </div>
    </section>
  )
}
