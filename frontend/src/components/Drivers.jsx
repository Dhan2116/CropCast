const KIND = { soil: 'Soil', management: 'Management', weather: 'Weather', timing: 'Timing', location: 'Place' }

export default function Drivers({ expl, crop }) {
  if (!expl) return null
  const rows = [...expl.drivers].sort((a, b) => Math.abs(b.effect) - Math.abs(a.effect)).slice(0, 10)
  const max = Math.max(0.3, ...rows.map((r) => Math.abs(r.effect)))
  return (
    <section>
      <h2>What is moving the forecast</h2>
      <p className="sub">Each bar shows how much higher or lower this field’s forecast is than it would be if that factor were typical for {crop}. Management items are the ones you can still change.</p>
      <div className="drivers">
        {rows.map((r) => {
          const w = (Math.abs(r.effect) / max) * 50
          const pos = r.effect >= 0
          return (
            <div className="drv" key={r.name}>
              <div className="drv-label"><b>{r.name}</b><span>{KIND[r.kind]} · now {r.value}, typical {r.typical}</span></div>
              <div className="drv-bar" role="img" aria-label={`${r.name}: ${pos ? '+' : ''}${r.effect.toFixed(2)} tonnes per hectare`}>
                <i className="axis" />
                <i className={`fill ${pos ? 'pos' : 'neg'}`} style={{ width: `${w}%`, [pos ? 'left' : 'right']: '50%' }} />
              </div>
              <div className={`drv-val ${pos ? 'pos' : 'neg'}`}>{pos ? '+' : '−'}{Math.abs(r.effect).toFixed(2)}</div>
            </div>
          )
        })}
      </div>
      <p className="hint">Units: t/ha. These are model-based what-ifs, not field trials.</p>
    </section>
  )
}
