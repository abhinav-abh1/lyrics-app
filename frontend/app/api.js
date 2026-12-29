export const API = process.env.NEXT_PUBLIC_API || 'http://localhost:8000';

export async function call(path, body) {
  const token = localStorage.getItem('token');
  const res = await fetch(API + path, {
    method: body ? 'POST' : 'GET',
    headers: { 'Content-Type': 'application/json', ...(token && { Authorization: `Bearer ${token}` }) },
    body: body && JSON.stringify(body),
  }).catch(() => { throw new Error('Cannot reach the server. Check that the backend is running.'); });
  if (!res.ok) {
    const { detail } = await res.json().catch(() => ({}));
    const err = new Error(typeof detail === 'string' ? detail : 'Check your details. Passwords need 8 or more characters.');
    err.status = res.status;
    throw err;
  }
  return res;
}
