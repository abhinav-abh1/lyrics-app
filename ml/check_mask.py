
import ast
import json

import numpy as np
import tiktoken


src = open('train_lyrics_v2.py', encoding='utf-8').read()
found = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'score_mask']
if not found:
    raise SystemExit("train_lyrics_v2.py has no score_mask function: it is the OLD script. Save the new one first.")
exec(ast.get_source_segment(src, found[0]))

with open('meta.json', encoding='utf-8') as f:
    meta = json.load(f)
EOT = meta['eot_token']
enc = tiktoken.get_encoding('gpt2')
NL = enc.encode_ordinary('\n')[0]

d = np.memmap('train.bin', dtype=np.uint16, mode='r')
starts = np.concatenate(([0], np.flatnonzero(d == EOT) + 1))[:-1]
sample = np.random.default_rng(0).choice(starts, min(5000, len(starts)), replace=False)

results, no_blank, odd = [], 0, 0
for s in sample:
    w = d[s:s + 513].astype(np.int64)
    j = int(np.argmax(score_mask(w, True, EOT, NL)))    
    header = enc.decode(w[:j + 1].tolist())
    lyrics = enc.decode(w[j + 1:j + 30].tolist())
    first = w[:96]
    no_blank += not np.any((first[:-1] == NL) & (first[1:] == NL))
    odd += not header.startswith('genre:')
    results.append((header, lyrics))

print(f"checked {len(sample)} songs")
print(f"no blank line found after the header: {no_blank}")
print(f"header does not start with 'genre:': {odd}")

longest = max(results, key=lambda r: len(r[0]))
for header, lyrics in results[:3] + [longest]:
    print('\n--- HEADER (hidden) ---', repr(header))
    print('--- LYRICS START (counted) ---', repr(lyrics))