'use client';
import { useState } from 'react';
import { useRouter } from 'next/navigation';
import { call } from './api';

export default function Auth() {
  const [isNew, setNew] = useState(false);
  const [error, setError] = useState('');
  const router = useRouter();
  async function submit(e) {
    e.preventDefault();
    setError('');
    try {
      const data = Object.fromEntries(new FormData(e.target));
      const res = await call(isNew ? '/register' : '/login', data);
      localStorage.setItem('token', (await res.json()).token);
      router.push('/studio');
    } catch (err) { setError(err.message); }
  }
  return (
    <main className="auth">
      <section>
        <h1>Give it a mood. Watch a song appear.</h1>
        <p>Lyrics from a small model trained from scratch.</p>
      </section>
      <form onSubmit={submit}>
        <h2>{isNew ? 'Create account' : 'Log in'}</h2>
        <label>Email<input name="email" type="email" required /></label>
        <label>Password<input name="password" type="password" minLength={8} required /></label>
        {error && <p role="alert">{error}</p>}
        <button>{isNew ? 'Create account' : 'Log in'}</button>
        <button type="button" className="link" onClick={() => setNew(!isNew)}>
          {isNew ? 'I already have an account' : 'Create a new account'}
        </button>
      </form>
    </main>
  );
}
