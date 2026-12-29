'use client';
import { useEffect, useRef, useState } from 'react';
import { useRouter } from 'next/navigation';
import { call } from '../api';

export default function Studio() {
  const [options, setOptions] = useState({ genres: [], topics: [], eras: [] });
  const [shown, setShown] = useState('');
  const [busy, setBusy] = useState(false);
  const [draft, setDraft] = useState('');
  const [report, setReport] = useState(null);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState('');
  const full = useRef(''), sheet = useRef(null), follow = useRef(true);
  const router = useRouter();
  const logout = () => { localStorage.removeItem('token'); router.replace('/'); };

  useEffect(() => {
    if (!localStorage.getItem('token')) router.replace('/');
    call('/options').then(r => r.json()).then(setOptions).catch(e => setError(e.message));
    const timer = setInterval(() => setShown(s => full.current.slice(0, s.length + 2)), 25);
    return () => clearInterval(timer);
  }, [router]);

  useEffect(() => {
    if (follow.current && sheet.current) sheet.current.scrollTop = sheet.current.scrollHeight;
  }, [shown]);

  async function write(e) {
    e.preventDefault();
    const { mode, ...body } = Object.fromEntries(new FormData(e.target));
    setBusy(true); setError(''); setShown(''); setReport(null); setCopied(false);
    full.current = ''; follow.current = true;
    try {
      const res = await call({ live: '/generate', best: '/best', studio: '/studio' }[mode], body);
      const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
      let buffer = '';
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        if (mode === 'live') { full.current += value; continue; }
        const parts = (buffer + value).split('\n');
        buffer = parts.pop();
        for (const msg of parts.map(p => JSON.parse(p))) {
          if (msg.draft) setDraft(`Writing draft ${msg.draft} of 5`);
          if (msg.part) setDraft(`Writing the ${msg.part}`);
          if (msg.text) full.current += msg.text;
          if (msg.lyrics) full.current = msg.lyrics;
          if (msg.report) setReport(msg.report);
        }
      }
      if (mode === 'live') setReport(await (await call('/check', { lyrics: full.current, keywords: body.keywords })).json());
    } catch (err) {
      if (err.status === 401) logout();
      setError(err.message);
    }
    setBusy(false); setDraft('');
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(full.current);
      setCopied(true); setTimeout(() => setCopied(false), 2500);
    } catch { setError('Copy failed. Select the lyrics and copy them by hand.'); }
  }

  const writing = busy || shown.length < full.current.length;
  const lines = shown.split('\n');

  return (
    <div className="app">
      <header>
        <strong>Lyrics Studio</strong>
        <button type="button" onClick={logout} suppressHydrationWarning>Log out</button>
      </header>
      <form onSubmit={write}>
        <div className={writing ? 'reels spin' : 'reels'} aria-hidden="true"><i /><i /></div>
        <fieldset><legend>Genre</legend>
          {options.genres.map((g, i) => <label key={g} className="chip"><input type="radio" name="genre" value={g} defaultChecked={!i} suppressHydrationWarning />{g}</label>)}
        </fieldset>
        <label>Topic<select name="topic" suppressHydrationWarning>{options.topics.map(v => <option key={v}>{v}</option>)}</select></label>
        <label>Era<select name="era" suppressHydrationWarning><option value="">Any</option>{options.eras.filter(v => v !== 'unknown').map(v => <option key={v}>{v}</option>)}</select></label>
        <label>Title (optional)<input name="title" maxLength={60} suppressHydrationWarning /></label>
        <label>Keywords (optional)<input name="keywords" maxLength={100} placeholder="sky, waves, sun" suppressHydrationWarning /></label>
        <fieldset><legend>How to write</legend>
          <label className="chip"><input type="radio" name="mode" value="studio" defaultChecked suppressHydrationWarning />Studio quality</label>
          <label className="chip"><input type="radio" name="mode" value="live" suppressHydrationWarning />Live</label>
          <label className="chip"><input type="radio" name="mode" value="best" suppressHydrationWarning />Best of 5 (slower)</label>
        </fieldset>
        <button type="submit" disabled={writing || !options.genres.length} suppressHydrationWarning>{writing ? 'Writing…' : 'Write song'}</button>
      </form>
      <main>
        <div className="bar">
          <span role="status">{copied ? 'Lyrics copied to your clipboard' : draft ? draft : writing ? 'Writing your song' : shown ? 'Song ready' : 'No song yet'}</span>
          <button type="button" onClick={copy} disabled={writing || !shown} className={copied ? 'done' : ''} suppressHydrationWarning>{copied ? '✓ Copied' : 'Copy lyrics'}</button>
        </div>
        <article ref={sheet} aria-busy={writing}
          onScroll={e => { const s = e.target; follow.current = s.scrollHeight - s.scrollTop - s.clientHeight < 60; }}>
          {error && <p role="alert">{error}</p>}
          {!shown && !error && <p>{draft ? 'Your song will appear here.' : 'Pick a genre and press Write song.'}</p>}
          {shown && lines.map((line, i) => (
            <p key={i} className={line.startsWith('[') ? 'tag' : report?.copied.includes(line.trim()) ? 'seen' : ''}>
              {line}{writing && i === lines.length - 1 && <b className="caret" />}
            </p>
          ))}
        </article>
        {report && !writing && <footer>
          {!report.checked ? <span>Copy check is off. Run build_index.py once.</span> : <>
            <span className={report.copied.length ? 'warn' : ''}>{report.copied.length ? `${report.copied.length} line(s) match training songs (underlined)` : 'No long line matches a training song'}</span>
            <span className={report.broken.length ? 'warn' : ''}>{report.broken.length ? `Possible broken words: ${report.broken.slice(0, 6).join(', ')}` : 'No broken words found'}</span>
          </>}
          {report.wanted > 0 && <span>Keywords used: {report.used.length} of {report.wanted}</span>}
        </footer>}
      </main>
    </div>
  );
}
