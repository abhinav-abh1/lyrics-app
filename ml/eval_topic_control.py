
import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from sampling_utils import (DEFAULT_CKPT, final_sampler, header_ids, load_model, make_header, parse_header,
                            token_tables)

sys.stdout.reconfigure(encoding='utf-8')

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default=DEFAULT_CKPT)
p.add_argument('--songs', type=int, default=400, help='validation songs for part A')
p.add_argument('--gen', type=int, default=10, help='songs per topic in part B')
p.add_argument('--kw_songs', type=int, default=60, help='songs in part C')
p.add_argument('--tokens', type=int, default=350)
p.add_argument('--train_songs', type=int, default=20000)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
rng = random.Random(args.seed)
torch.manual_seed(args.seed)
with open('meta.json', encoding='utf-8') as f:
    meta = json.load(f)
EOT = meta['eot_token']
enc = tiktoken.get_encoding('gpt2')
model, ck = load_model(args.ckpt, device)
block = ck['config']['block_size']


def read_songs(path, limit=None):
    d = np.memmap(path, dtype=np.uint16, mode='r')
    songs, start = [], 0
    for end in np.flatnonzero(d == EOT)[:limit]:
        songs.append(d[start:end].tolist())
        start = int(end) + 1
    return songs


def parse_song(ids):
    """-> (header fields, lyric token ids), or None."""
    text = enc.decode(ids[:96])
    h = parse_header(text)
    if not h or 'topic' not in h:
        return None
    head = header_ids(enc, text.split('\n\n', 1)[0] + '\n\n')
    return (h, ids[len(head):]) if ids[:len(head)] == head else None


def lyric_words(text):
    return re.findall(r"[a-z']+", ' '.join(l.lower() for l in text.split('\n') if not l.strip().startswith('[')))


def generate(header, sampler):
    idx = torch.tensor([enc.encode_ordinary(header + '[Verse 1]\n')], dtype=torch.long, device=device)
    text = enc.decode(model.generate(idx, args.tokens, **sampler)[0].tolist()).replace('<|endoftext|>', '')
    return text.split('\n\n', 1)[1]


@torch.no_grad()
def lyric_loss(head, lyrics):
    seq = torch.tensor((head + lyrics)[:block + 1], dtype=torch.long, device=device)[None]
    logits, _ = model(seq[:, :-1], targets=seq[:, 1:])
    ce = F.cross_entropy(logits[0], seq[0, 1:], reduction='none')
    return float(ce[len(head):len(head) + 400].mean())


val = [x for x in map(parse_song, read_songs('val.bin')) if x]
if not val:
    sys.exit("No validation header could be read. Check val.bin and meta.json.")
genres, topics = meta['genres'], meta['topics']
diffs = defaultdict(list)
for h, lyrics in rng.sample(val, min(args.songs, len(val))):
    if len(lyrics) < 20:
        continue
    g, t = h['genre'], h['topic']
    loss = lambda **kw: lyric_loss(header_ids(enc, make_header(**kw)), lyrics)
    true = loss(genre=g, topic=t)
    diffs['wrong topic'].append(loss(genre=g, topic=rng.choice([x for x in topics if x != t])) - true)
    diffs['wrong genre'].append(loss(genre=rng.choice([x for x in genres if x != g]), topic=t) - true)
    diffs['no header'].append(lyric_loss([], lyrics) - true)
    if h.get('keywords'):
        other = rng.choice(val)[0].get('keywords', '')
        diffs['wrong keywords'].append(loss(genre=g, topic=t, keywords=other) - loss(genre=g, topic=t, keywords=h['keywords']))

print(f"A. extra loss compared with the true header ({len(diffs['wrong topic'])} songs)")
for name, values in diffs.items():
    v = np.array(values)
    print(f"  {name:16} {v.mean():+.4f} +-{v.std(ddof=1) / math.sqrt(len(v)):.4f}   true header better in {(v > 0).mean():.0%}")

docs, count = defaultdict(Counter), Counter()
for h, lyr in filter(None, map(parse_song, read_songs('train.bin', args.train_songs))):
    docs[h['topic']].update(set(lyric_words(enc.decode(lyr))))
    count[h['topic']] += 1
total = Counter()
for c in docs.values():
    total.update(c)
kw_sets = {}
for t in topics:
    rest = sum(count.values()) - count[t]
    scores = {}
    for w, k in docs[t].items():
        p_t, p_rest = k / count[t], (total[w] - k + 0.5) / (rest + 1)
        if len(w) > 2 and p_t >= 0.03 and p_t / p_rest >= 1.5:
            scores[w] = p_t * math.log(p_t / p_rest)
    kw_sets[t] = set(sorted(scores, key=scores.get, reverse=True)[:30])

sampler = final_sampler(token_tables(enc), EOT)
songs = {t: [generate(make_header(genre='pop', topic=t), sampler) for _ in range(args.gen)] for t in topics}
rates = {t: [{k: sum(w in kw_sets[k] for w in lyric_words(s)) / max(len(lyric_words(s)), 1) for k in topics}
             for s in songs[t]] for t in topics}
mean = {k: max(np.mean([r[k] for t in topics for r in rates[t]]), 1e-9) for k in topics}
print("\nB. use of each topic's typical words in songs generated for that topic (1.0 = average)")
correct = 0
for t in topics:
    print(f"  {t:18} {np.mean([r[t] for r in rates[t]]) / mean[t]:.2f}")
    correct += sum(max(topics, key=lambda k: r[k] / mean[k]) == t for r in rates[t])
n = len(topics) * args.gen
print(f"  songs pointing to their own topic: {correct} of {n} ({correct / n:.0%}); chance is {1 / len(topics):.0%}")

with_kw = [h for h, _ in val if h.get('keywords')]
picked = rng.sample(with_kw, min(args.kw_songs, len(with_kw)))
hit, chance = [], []
for i, h in enumerate(picked):
    words = set(lyric_words(generate(make_header(genre=h['genre'], topic=h['topic'], keywords=h['keywords']), sampler)))
    share = lambda kws: np.mean([k in words or k + 's' in words for k in kws.split(', ')])
    hit.append(share(h['keywords']))
    chance.append(share(picked[i - 1]['keywords']))         
print(f"\nC. requested keywords found in the song: {np.mean(hit):.0%}   (keywords from another song: {np.mean(chance):.0%})")

print("\nfirst lines of one song per topic")
for t in topics:
    print(f"\n--- {t} ---")
    print('\n'.join(songs[t][0].strip().split('\n')[:8]))