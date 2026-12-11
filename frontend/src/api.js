const BASE = import.meta.env.VITE_API ?? '/api'

async function call(path, body, query = {}) {
  const qs = Object.entries(query).filter(([, v]) => v != null).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join('&')
  const res = await fetch(`${BASE}${path}${qs ? `?${qs}` : ''}`, {
    method: body ? 'POST' : 'GET',
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    const d = data.detail
    throw new Error(typeof d === 'string' ? d : Array.isArray(d) ? d.map((e) => `${e.loc?.slice(1).join('.')}: ${e.msg}`).join('; ') : `Request failed (${res.status})`)
  }
  return data
}

export const api = {
  model: () => call('/model'),
  demo: (crop, seed) => call('/demo', null, { crop, seed }),
  predict: (f, weeks) => call('/predict', f, { weeks }),
  path: (f, weeks) => call('/forecast-path', f, { weeks }),
  explain: (f, weeks) => call('/explain', f, { weeks }),
  optimize: (f, prices, weeks) => call('/optimize', { ...f, ...prices }, { weeks }),
  liveWeather: (b) => call('/live/weather', b),
  liveSoil: (b) => call('/live/soil', b),
}
