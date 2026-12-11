import { useEffect, useRef, useState } from 'react'
import { api } from '../api'

const CROPS = ['rice', 'wheat', 'maize', 'cotton', 'soybean']
const DEF_MGMT = { rice: [110, 450], wheat: [120, 300], maize: [140, 120], cotton: [100, 160], soybean: [25, 40] }
const DEF_SOIL = { nitrogen: 0.9, phosphorus: 14, potassium: 150, ph: 7, organic_carbon: 1, clay: 28, sand: 35 }
const round = (v) => (Number.isFinite(v) ? Math.round(v * 100) / 100 : v)

function Num({ label, value, onChange, step = 1, unit }) {
  const [txt, setTxt] = useState(String(round(value)))
  const focused = useRef(false)
  useEffect(() => { if (!focused.current) setTxt(String(round(value))) }, [value])
  return (
    <label className="num">
      <span>{label}</span>
      <div>
        <input type="number" inputMode="decimal" step={step} value={txt}
          onFocus={() => (focused.current = true)} onBlur={() => { focused.current = false; setTxt(String(round(value))) }}
          onChange={(e) => { setTxt(e.target.value); const v = parseFloat(e.target.value); if (Number.isFinite(v)) onChange(v) }} />
        {unit && <em>{unit}</em>}
      </div>
    </label>
  )
}

export default function Rail({ field, setField, weeks, setWeeks, loadDemo, setErr }) {
  const [mode, setMode] = useState('demo')
  const [crop, setCrop] = useState('rice')
  const [seed, setSeed] = useState(0)
  const [live, setLive] = useState({ lat: 13.08, lon: 80.27, sowing: '' })
  const [note, setNote] = useState('')
  const [loading, setLoading] = useState(false)

  const edit = (group, k, v) => setField((f) => ({ ...f, true_yield: null, [group]: { ...f[group], [k]: v } }))
  const nWeeks = field?.weather.tmax.length ?? 1

  const pickCrop = (c) => { setCrop(c); if (mode === 'demo') { setSeed(0); loadDemo(c, 0) } }
  const nextField = () => { const s = seed + 1; setSeed(s); loadDemo(crop, s) }

  const fetchLive = async () => {
    if (!live.sowing) { setErr('Choose a sowing date first.'); return }
    setLoading(true); setErr(''); setNote('')
    try {
      const wx = await api.liveWeather({ crop, lat: +live.lat, lon: +live.lon, sowing_date: live.sowing })
      let soil = { ...DEF_SOIL }, msg = ''
      try { const s = await api.liveSoil({ lat: +live.lat, lon: +live.lon }); soil = s; msg = s.source } catch (e) { msg = `${e.message} Typical values are filled in.` }
      const [n, irr] = DEF_MGMT[crop]
      setField({
        crop, weather: wx, satellite: null, true_yield: null,
        static: { lat: +live.lat, lon: +live.lon, nitrogen: soil.nitrogen, phosphorus: soil.phosphorus, potassium: soil.potassium, ph: soil.ph,
          organic_carbon: soil.organic_carbon, clay: soil.clay, sand: soil.sand, n_applied: n, irrigation_mm: irr },
      })
      setWeeks(wx.tmax.length); setNote(`${wx.tmax.length} weeks of observed weather loaded. ${msg}`)
    } catch (e) { setErr(e.message) } finally { setLoading(false) }
  }

  const ndviText = (field?.satellite?.ndvi ?? []).map((v) => (v == null ? '' : v.toFixed(2))).join(', ')
  const setNdvi = (txt) => {
    const arr = txt.split(',').map((s) => { const v = parseFloat(s); return Number.isFinite(v) ? v : null })
    setField((f) => ({ ...f, true_yield: null, satellite: arr.some((v) => v != null) ? { ndvi: arr, evi: [], ndwi: [] } : null }))
  }
  const s = field?.static

  return (
    <aside className="rail">
      <div className="brand"><span aria-hidden>🌾</span> CropCast</div>

      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={mode === 'demo'} onClick={() => setMode('demo')}>Example field</button>
        <button role="tab" aria-selected={mode === 'live'} onClick={() => setMode('live')}>Your location</button>
      </div>

      <label className="sel"><span>Crop</span>
        <select value={crop} onChange={(e) => pickCrop(e.target.value)}>{CROPS.map((c) => <option key={c}>{c}</option>)}</select>
      </label>

      {mode === 'demo' ? (
        <div className="stack">
          <button className="btn" onClick={nextField}>Show another {crop} field</button>
          <p className="hint">Each example is a simulated field-season the model has never seen, so the true yield is known and you can judge the forecast yourself.</p>
        </div>
      ) : (
        <div className="stack">
          <div className="pair">
            <Num label="Latitude" value={live.lat} step={0.01} onChange={(v) => setLive((l) => ({ ...l, lat: v }))} />
            <Num label="Longitude" value={live.lon} step={0.01} onChange={(v) => setLive((l) => ({ ...l, lon: v }))} />
          </div>
          <label className="sel"><span>Sowing date</span>
            <input type="date" value={live.sowing} max={new Date().toISOString().slice(0, 10)} onChange={(e) => setLive((l) => ({ ...l, sowing: e.target.value }))} />
          </label>
          <button className="btn" onClick={fetchLive} disabled={loading}>{loading ? 'Fetching…' : 'Fetch weather and soil'}</button>
          {note && <p className="hint">{note}</p>}
        </div>
      )}

      {field && (
        <>
          <fieldset>
            <legend>Season so far</legend>
            <label className="range">
              <span>Weeks observed <b>{weeks}</b> of {nWeeks}</span>
              <input type="range" min={1} max={nWeeks} value={weeks ?? nWeeks} onChange={(e) => setWeeks(+e.target.value)} />
            </label>
            <p className="hint">Drag back in time to see what the forecast would have said earlier in the season.</p>
          </fieldset>

          <fieldset>
            <legend>Soil test</legend>
            <div className="pair">
              <Num label="Nitrogen" unit="g/kg" step={0.05} value={s.nitrogen} onChange={(v) => edit('static', 'nitrogen', v)} />
              <Num label="Organic C" unit="%" step={0.1} value={s.organic_carbon} onChange={(v) => edit('static', 'organic_carbon', v)} />
              <Num label="Phosphorus" unit="mg/kg" value={s.phosphorus} onChange={(v) => edit('static', 'phosphorus', v)} />
              <Num label="Potassium" unit="mg/kg" value={s.potassium} onChange={(v) => edit('static', 'potassium', v)} />
              <Num label="pH" step={0.1} value={s.ph} onChange={(v) => edit('static', 'ph', v)} />
              <Num label="Clay" unit="%" value={s.clay} onChange={(v) => edit('static', 'clay', v)} />
              <Num label="Sand" unit="%" value={s.sand} onChange={(v) => edit('static', 'sand', v)} />
            </div>
          </fieldset>

          <fieldset>
            <legend>Management</legend>
            <div className="pair">
              <Num label="Fertiliser N" unit="kg/ha" value={s.n_applied} onChange={(v) => edit('static', 'n_applied', v)} />
              <Num label="Irrigation" unit="mm" value={s.irrigation_mm} onChange={(v) => edit('static', 'irrigation_mm', v)} />
            </div>
          </fieldset>

          <fieldset>
            <legend>Satellite NDVI</legend>
            <textarea rows={3} value={ndviText} placeholder="One value per week, comma-separated. Leave a week empty if it was cloudy, e.g. 0.21, 0.30, , 0.52"
              onChange={(e) => setNdvi(e.target.value)} />
            <p className="hint">Optional. Without imagery the forecast relies on weather, soil and management alone and the range widens.</p>
          </fieldset>
        </>
      )}
    </aside>
  )
}
