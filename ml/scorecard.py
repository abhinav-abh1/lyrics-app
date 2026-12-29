
import argparse
import csv
import json

import numpy as np
import tiktoken
import torch

from sampling_utils import DEFAULT_CKPT, final_sampler, load_model, make_header, token_tables

p = argparse.ArgumentParser()
p.add_argument('--name', default='before')
p.add_argument('--ckpt', default=DEFAULT_CKPT)
p.add_argument('--tokens', type=int, default=460, help='header + song stay within the 512-token context')
p.add_argument('--skip_copy_check', action='store_true')
args = p.parse_args()

PROMPTS = [
    ('pop', 'love', 'heart, night, dance'), ('pop', 'nature', 'sky, waves, sun'),
    ('pop', 'life', 'road, dreams, home'), ('pop', 'desire and dance', 'body, floor, tonight'),
    ('pop', 'faith', 'lord, grace, light'), ('rock', 'death and war', 'soldier, fire, grave'),
    ('rock', 'storytelling', 'train, stranger, town'), ('rock', 'life', 'city, years, alone'),
    ('rock', 'love', 'goodbye, letter, rain'), ('rock', 'nature', 'river, mountain, wind'),
    ('country', 'small town', 'truck, dirt, road'), ('country', 'faith', 'church, mama, pray'),
    ('country', 'love', 'whiskey, porch, moon'), ('country', 'storytelling', 'daddy, farm, letter'),
    ('country', 'death and war', 'brother, flag, home'), ('rb', 'love', 'baby, kiss, forever'),
    ('rb', 'desire and dance', 'club, slow, touch'), ('rb', 'life', 'money, mother, struggle'),
    ('rb', 'nature', 'summer, ocean, breeze'), ('rb', 'small town', 'street, summer, friends'),
]

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
with open('meta.json', encoding='utf-8') as f:
    EOT = json.load(f)['eot_token']
enc = tiktoken.get_encoding('gpt2')
model, _ = load_model(args.ckpt, device)
sampler = final_sampler(token_tables(enc), EOT)


def lines_of(text):
    return [l.strip().lower() for l in text.split('\n') if l.strip() and not l.strip().startswith('[')]


songs, rows = [], []
for i, (genre, topic, kws) in enumerate(PROMPTS, 1):
    prompt = make_header(genre=genre, topic=topic, keywords=kws) + '[Verse 1]\n'
    idx = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, args.tokens, **sampler)[0].tolist()
    ended = out[-1] == EOT
    body = enc.decode(out).replace('<|endoftext|>', '').split('\n\n', 1)[1]
    lines = lines_of(body)
    words = set(' '.join(lines).replace(',', ' ').replace('.', ' ').split())
    hits = sum(k in words or k + 's' in words for k in kws.split(', '))
    songs.append((prompt, body, lines))
    rows.append({'id': i, 'genre': genre, 'topic': topic, 'keywords': kws, 'ended': int(ended),
                 'new_tokens': len(out) - idx.shape[1], 'unique_lines': round(len(set(lines)) / max(len(lines), 1), 2),
                 'keyword_hits': hits, 'copied_long_lines': '',
                 'meaning_1to5': '', 'grammar_1to5': '', 'progression_1to5': '', 'topic_1to5': ''})
    print(f"song {i}/20 done")

if not args.skip_copy_check:
    print("checking for lines copied from the training songs...")
    wanted = {l for _, _, lines in songs for l in lines if len(l.split()) >= 7}
    found = set()
    d = np.memmap('train.bin', dtype=np.uint16, mode='r')
    start = 0
    while start < len(d):
        chunk = np.array(d[start:start + 2_000_000])
        ends = np.flatnonzero(chunk == EOT)
        cut = int(ends[-1]) + 1 if len(ends) and start + len(chunk) < len(d) else len(chunk)
        text = enc.decode(chunk[:cut].tolist()).replace('<|endoftext|>', '\n')
        found |= wanted.intersection(l.strip().lower() for l in text.split('\n'))
        start += cut
    for row, (_, _, lines) in zip(rows, songs):
        long_lines = [l for l in lines if len(l.split()) >= 7]
        row['copied_long_lines'] = round(sum(l in found for l in long_lines) / max(len(long_lines), 1), 2)

with open(f'scorecard_{args.name}.txt', 'w', encoding='utf-8') as f:
    for i, (prompt, body, _) in enumerate(songs, 1):
        f.write(f"===== song {i} =====\n{prompt.split(chr(10))[0]}\n\n{body.strip()}\n\n")
with open(f'scorecard_{args.name}.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

mean = lambda k: sum(float(r[k]) for r in rows) / len(rows)
print(f"\nended by itself: {mean('ended'):.0%} | unique lines: {mean('unique_lines'):.2f} | keywords per song: {mean('keyword_hits'):.2f} of 3")
if not args.skip_copy_check:
    print(f"long lines also found in training songs: {mean('copied_long_lines'):.0%}")