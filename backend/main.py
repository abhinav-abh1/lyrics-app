import asyncio, hashlib, hmac, json, os, secrets, sqlite3, time
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import checks
import engine
import studio

db = sqlite3.connect('users.db', check_same_thread=False)
db.executescript('''CREATE TABLE IF NOT EXISTS users(email TEXT PRIMARY KEY, salt BLOB, hash BLOB);
CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, email TEXT, expires REAL);''')
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv('FRONTEND_ORIGIN', 'http://localhost:3000')],
                   allow_methods=['*'], allow_headers=['*'])
gpu = asyncio.Lock()


class Account(BaseModel):
    email: str = Field(pattern=r'^[^@\s]+@[^@\s]+\.[^@\s]+$', max_length=200)
    password: str = Field(min_length=8, max_length=100)


class SongRequest(BaseModel):
    genre: str
    topic: str
    era: str = ''
    title: str = Field('', max_length=60)
    keywords: str = Field('', max_length=100)


def scrypt(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def session(email):
    token = secrets.token_urlsafe(32)
    with db:
        db.execute('INSERT INTO sessions VALUES(?,?,?)', (token, email, time.time() + 7 * 86400))
    return {'token': token}


def user(authorization: str = Header('')):
    row = db.execute('SELECT email FROM sessions WHERE token=? AND expires>?',
                     (authorization.removeprefix('Bearer '), time.time())).fetchone()
    if not row:
        raise HTTPException(401, 'Please log in again.')
    return row[0]


@app.post('/register')
def register(a: Account):
    salt, email = secrets.token_bytes(16), a.email.lower()
    try:
        with db:
            db.execute('INSERT INTO users VALUES(?,?,?)', (email, salt, scrypt(a.password, salt)))
    except sqlite3.IntegrityError:
        raise HTTPException(409, 'That email is already registered. Log in instead.')
    return session(email)


@app.post('/login')
def login(a: Account):
    row = db.execute('SELECT salt, hash FROM users WHERE email=?', (a.email.lower(),)).fetchone()
    if not row or not hmac.compare_digest(row[1], scrypt(a.password, row[0])):
        raise HTTPException(401, 'Email or password is wrong.')
    return session(a.email.lower())


@app.get('/options')
def options():
    return {k: engine.meta[k] for k in ('genres', 'topics', 'eras')}


def clean(r):
    if r.genre not in engine.meta['genres'] or r.topic not in engine.meta['topics'] or r.era not in ['', *engine.meta['eras']]:
        raise HTTPException(422, 'Choose a genre, topic and era from the lists.')
    if gpu.locked():
        raise HTTPException(429, 'Another song is being written. Try again in a moment.')
    return {k: v.replace('|', ' ').replace('\n', ' ').strip() for k, v in r.model_dump().items()}


@app.post('/generate')
async def generate(r: SongRequest, _: str = Depends(user)):
    fields = clean(r)

    async def stream():
        async with gpu:
            pieces = engine.song(**fields)
            while (piece := await run_in_threadpool(next, pieces, None)) is not None:
                yield piece

    return StreamingResponse(stream(), media_type='text/plain; charset=utf-8')


@app.post('/best')
async def best(r: SongRequest, _: str = Depends(user)):
    fields = clean(r)

    async def stream():
        drafts = []
        async with gpu:
            for n in range(1, 6):
                yield json.dumps({'draft': n}) + '\n'
                text = ''
                pieces = engine.song(**fields)
                while (piece := await run_in_threadpool(next, pieces, None)) is not None:
                    text += piece
                drafts.append((text, checks.report(text, fields['keywords'])))
        text, rep = max(drafts, key=lambda d: checks.score(d[1]))
        yield json.dumps({'lyrics': text, 'report': rep}) + '\n'

    return StreamingResponse(stream(), media_type='application/x-ndjson')


class Lyrics(BaseModel):
    lyrics: str = Field(max_length=8000)
    keywords: str = Field('', max_length=100)


@app.post('/check')
def check(body: Lyrics, _: str = Depends(user)):
    return checks.report(body.lyrics, body.keywords)


@app.post('/studio')
async def studio_song(r: SongRequest, _: str = Depends(user)):
    fields = clean(r)

    async def stream():
        async with gpu:
            text, steps = '', studio.write(**fields)
            while (step := await run_in_threadpool(next, steps, None)) is not None:
                kind, value = step
                if kind == 'text':
                    text += value
                yield json.dumps({kind: value}) + '\n'
            yield json.dumps({'report': checks.report(text, fields['keywords'])}) + '\n'

    return StreamingResponse(stream(), media_type='application/x-ndjson')
