import { Bar, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

export default function Season({ field, weeks }) {
  const w = field.weather, s = field.satellite
  const data = Array.from({ length: weeks }, (_, i) => ({
    week: i + 1, tmax: w.tmax[i], tmin: w.tmin[i], rain: w.rain[i],
    ndvi: s?.ndvi?.[i] ?? null, evi: s?.evi?.[i] ?? null, ndwi: s?.ndwi?.[i] ?? null,
  }))
  const hasSat = data.some((d) => d.ndvi != null)
  const tick = { fontSize: 12 }
  return (
    <section>
      <h2>The season so far</h2>
      <div className="two">
        <div>
          <h3>Rain and temperature</h3>
          <ResponsiveContainer width="100%" height={240}>
            <ComposedChart data={data} margin={{ top: 8, right: 4, left: -12, bottom: 0 }}>
              <CartesianGrid stroke="var(--rule)" vertical={false} />
              <XAxis dataKey="week" tick={tick} tickLine={false} />
              <YAxis yAxisId="r" tick={tick} tickLine={false} axisLine={false} unit=" mm" />
              <YAxis yAxisId="t" orientation="right" tick={tick} tickLine={false} axisLine={false} unit="°" domain={['dataMin - 4', 'dataMax + 2']} />
              <Tooltip /><Legend iconType="plainline" wrapperStyle={{ fontSize: 12 }} />
              <Bar yAxisId="r" dataKey="rain" name="Rain (mm/week)" fill="var(--rain)" fillOpacity={0.55} isAnimationActive={false} />
              <Line yAxisId="t" dataKey="tmax" name="Max temp" stroke="var(--heat)" dot={false} strokeWidth={2} isAnimationActive={false} />
              <Line yAxisId="t" dataKey="tmin" name="Min temp" stroke="var(--rain)" dot={false} strokeWidth={2} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <div>
          <h3>Canopy from satellite</h3>
          {hasSat ? (
            <ResponsiveContainer width="100%" height={240}>
              <ComposedChart data={data} margin={{ top: 8, right: 4, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="var(--rule)" vertical={false} />
                <XAxis dataKey="week" tick={tick} tickLine={false} />
                <YAxis domain={[-0.2, 1]} tick={tick} tickLine={false} axisLine={false} />
                <Tooltip formatter={(v) => (v == null ? 'cloudy' : v.toFixed(2))} /><Legend iconType="plainline" wrapperStyle={{ fontSize: 12 }} />
                <Line dataKey="ndvi" name="NDVI (greenness)" stroke="var(--leaf)" strokeWidth={2.5} dot={{ r: 3 }} isAnimationActive={false} />
                <Line dataKey="evi" name="EVI" stroke="var(--wheat)" strokeWidth={1.5} dot={false} isAnimationActive={false} />
                <Line dataKey="ndwi" name="NDWI (canopy water)" stroke="var(--rain)" strokeWidth={1.5} dot={false} isAnimationActive={false} />
              </ComposedChart>
            </ResponsiveContainer>
          ) : <p className="empty">No satellite readings for this field. Add weekly NDVI in the left panel to sharpen the forecast.</p>}
          <p className="hint">Gaps are cloudy weeks. The model treats a missing image as missing, not as zero.</p>
        </div>
      </div>
    </section>
  )
}
