# Generate a song from the trained model.
#   python generate_song.py --genre pop --topic nature --keywords "sky, waves, sun"
#   python generate_song.py --genre country --topic "small town" --era 1990s --title "Dirt Road" --n 3 --out songs.txt
import argparse
import json
import sys

import tiktoken
import torch

from sampling_utils import DEFAULT_CKPT, final_sampler, load_model, make_header, token_tables

sys.stdout.reconfigure(encoding='utf-8')

p = argparse.ArgumentParser()
p.add_argument('--genre', default='pop')
p.add_argument('--topic', default='love')
p.add_argument('--era', default='', help='for example 1990s')
p.add_argument('--title', default='')
p.add_argument('--keywords', default='', help='comma separated, for example "sky, waves, sun"')
p.add_argument('--start', default='[Verse 1]\n')
p.add_argument('--tokens', type=int, default=450)
p.add_argument('--temperature', type=float, default=0.9)
p.add_argument('--n', type=int, default=1)
p.add_argument('--ckpt', default=DEFAULT_CKPT)
p.add_argument('--seed', type=int, default=None)
p.add_argument('--out', default=None)
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if args.seed is not None:
    torch.manual_seed(args.seed)
with open('meta.json', encoding='utf-8') as f:
    meta = json.load(f)
for name, value, known in [('genre', args.genre, meta['genres']), ('topic', args.topic, meta['topics']), ('era', args.era, meta['eras'])]:
    if value and value not in known:
        print(f"note: {name} '{value}' was not in the training data. Known: {known}")

model, _ = load_model(args.ckpt, device)
enc = tiktoken.get_encoding('gpt2')
sampler = final_sampler(token_tables(enc), meta['eot_token'], args.temperature)
prompt = make_header(args.genre, args.era, args.topic, args.title, args.keywords) + args.start
print("prompt:", repr(prompt), "\n")

songs = []
for i in range(args.n):
    idx = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, args.tokens, **sampler)
    songs.append(enc.decode(out[0].tolist()).replace('<|endoftext|>', '').strip())
    print(f"----- song {i + 1} -----\n{songs[-1]}\n")

if args.out:
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write('\n\n=====\n\n'.join(songs))
    print(f"[saved to {args.out}]")