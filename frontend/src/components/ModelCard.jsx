const pct = (v) => `${(v * 100).toFixed(0)}%`

export default function ModelCard({ model }) {
  if (!model) return null
  const m = model.metrics, info = m.info
  const abl = Object.entries(m.ablation)
  const comps = Object.entries(m.components)
  return (
    <section className="model">
      <h2>How far to trust it</h2>
      <p className="note">These scores come from <b>{info.data}</b> data: {info.n_train.toLocaleString()} training and {info.n_test.toLocaleString()} test field-seasons, with {info.split}. They show the pipeline works end to end. Before using forecasts for real decisions, retrain on your own yield records.</p>

      <h3>Accuracy as the season progresses</h3>
      <table>
        <thead><tr><th>Season elapsed</th><th>R²</th><th>Typical error</th><th>Error %</th><th>Range hit rate</th><th>Avg range</th></tr></thead>
        <tbody>
          {Object.entries(m.by_progress).map(([k, v]) => (
            <tr key={k}><td>{k}</td><td>{v.r2.toFixed(2)}</td><td>{v.mae.toFixed(2)} t/ha</td><td>{v.mape.toFixed(0)}%</td><td>{pct(v.coverage80)}</td><td>{v.width80.toFixed(1)} t/ha</td></tr>
          ))}
        </tbody>
      </table>
      <p className="hint">“Range hit rate” is how often the true yield fell inside the 80% range; calibration targets 80%.</p>

      <div className="two">
        <div>
          <h3>Why several data sources</h3>
          <div className="bars">
            {abl.map(([k, v]) => (
              <div key={k} className="bar-row"><span>{k}</span><div><i style={{ width: `${Math.max(2, v.r2 * 100)}%` }} /></div><b>{v.r2.toFixed(2)}</b></div>
            ))}
          </div>
          <p className="hint">R² at full season using the boosted-tree branch, one data source at a time. Higher is better; adding sources helps.</p>
        </div>
        <div>
          <h3>Models compared</h3>
          <div className="bars">
            {comps.map(([k, v]) => (
              <div key={k} className="bar-row"><span>{k}</span><div><i style={{ width: `${Math.max(2, v.r2 * 100)}%` }} /></div><b>{v.r2.toFixed(2)}</b></div>
            ))}
          </div>
          <p className="hint">R² at full season. The ensemble blends a Transformer that reads the weekly record with gradient-boosted trees on agronomic features.</p>
        </div>
      </div>
    </section>
  )
}
