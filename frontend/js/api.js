// Thin fetch wrapper. Server errors (400 invalid_selection, 422 validation)
// are turned into readable messages for the UI.
async function handle(res) {
  if (res.ok) return res.json();
  let detail = `${res.status} ${res.statusText}`;
  try {
    const j = await res.json();
    if (typeof j.detail === 'string') detail = j.detail;
    else if (Array.isArray(j.detail)) detail = j.detail.map(d => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ');
  } catch { /* keep status text */ }
  throw new Error(detail);
}
export const api = {
  get: url => fetch(url).then(handle),
  post: (url, body) => fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }).then(handle),
};
