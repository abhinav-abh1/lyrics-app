
import argparse
import json
import re
import sys
from collections import Counter

import numpy as np
import tiktoken
import torch

from sampling_utils import DEFAULT_CKPT, final_sampler, load_model, make_header, token_tables

sys.stdout.reconfigure(encoding='utf-8')
TAG = re.compile(r'\[([^\]\n]*)\]')


def body_of(text):
    return text.split('\n\n', 1)[1] if '\n\n' in text else text


def lyric_lines(text):
    return [l.strip().lower() for l in body_of(text).split('\n') if l.strip() and not l.strip().startswith('[')]


def lyric_words(text):
    return re.findall(r"[a-z']+", ' '.join(lyric_lines(text)))


def song_metrics(text, valid_tags, vocab):
    body, lines = body_of(text), lyric_lines(text)
    bad = sum(1 for t in TAG.findall(body) if t not in valid_tags)
    if not lines:
        return dict(unique=0.0, top=0, streak=0, d3=0.0, bad=bad, unk=0.0, na=0)
    counts = Counter(lines)
    streak = best = 1
    for a, b in zip(lines, lines[1:]):
        streak = streak + 1 if a == b else 1
        best = max(best, streak)
    words = lyric_words(text)
    tri = list(zip(words, words[1:], words[2:]))
    return dict(unique=len(counts) / len(lines), top=max(counts.values()), streak=best,
                d3=len(set(tri)) / max(len(tri), 1), bad=bad,
                unk=sum(w not in vocab for w in words) / max(len(words), 1),
                na=sum(ord(ch) > 127 for ch in body))


p = argparse.ArgumentParser()
p.add_argument('--ckpt', default=DEFAULT_CKPT)
p.add_argument('--n', type=int, default=5, help='songs per prompt per setting')
p.add_argument('--tokens', type=int, default=400)
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
with open('meta.json', encoding='utf-8') as f:
    meta = json.load(f)
EOT = meta['eot_token']
enc = tiktoken.get_encoding('gpt2')
model, _ = load_model(args.ckpt, device)
tables = token_tables(enc)

d = np.memmap('val.bin', dtype=np.uint16, mode='r')
real_text, start = [], 0
for end in np.flatnonzero(d == EOT)[:1000]:
    real_text.append(enc.decode(d[start:end].tolist()))
    start = int(end) + 1
tag_counts = Counter(t for txt in real_text for t in TAG.findall(txt))
valid_tags = {t for t, c in tag_counts.items() if c >= 5}
word_counts = Counter(w for txt in real_text[200:] for w in lyric_words(txt))
vocab = {w for w, c in word_counts.items() if c >= 3}

PROMPTS = [('pop', 'love'), ('country', 'small town'), ('rock', 'death and war'), ('pop', 'nature')]
base = dict(top_k=50, top_p=0.95, eot=EOT, penalty_exempt=tables['exempt'])
SETTINGS = {
    'plain (temp 0.8)': dict(base, temperature=0.8),
    'temp 0.9 + penalty 1.1': dict(base, temperature=0.9, repetition_penalty=1.1),
    'FINAL sampler': final_sampler(tables, EOT),
}

print(f"{'setting':26} {'unique lines':>12} {'top line x':>10} {'max streak':>10} {'distinct 3-gram':>15} {'bad tags':>9} {'odd words':>10} {'non-ASCII':>10}")


def row(name, rows):
    a = lambda k: sum(r[k] for r in rows) / len(rows)
    print(f"{name:26} {a('unique'):12.2f} {a('top'):10.1f} {a('streak'):10.1f} {a('d3'):15.2f} {a('bad'):9.2f} {a('unk'):10.1%} {a('na'):10.2f}")


row('REAL songs', [song_metrics(t, valid_tags, vocab) for t in real_text[:200]])
samples = {}
for name, kw in SETTINGS.items():
    torch.manual_seed(0)
    rows = []
    for genre, topic in PROMPTS:
        prompt = make_header(genre=genre, topic=topic) + '[Verse 1]\n'
        for _ in range(args.n):
            idx = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
            text = enc.decode(model.generate(idx, args.tokens, **kw)[0].tolist()).replace('<|endoftext|>', '')
            rows.append(song_metrics(text, valid_tags, vocab))
            samples.setdefault(name, text)
    row(name, rows)

for name, text in samples.items():
    print(f"\n--- {name} ---\n{text.strip()}")