# Run once from lyrics-app: builds the files used to spot copied lines and broken words.
import collections, pathlib, re, sys
import numpy as np, tiktoken
here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here / 'backend'))
from checks import fingerprint, words_of

enc = tiktoken.get_encoding('gpt2')
data = np.memmap(here / 'ml' / 'train.bin', dtype=np.uint16, mode='r')
lines, words = set(), collections.Counter()
for i in range(0, len(data), 2_000_000):
    text = enc.decode(data[i:i + 2_000_000].tolist()).replace('<|endoftext|>', '\n')
    for line in text.split('\n'):
        words.update(w.lower() for w in words_of(line))
        h = fingerprint(line)
        if h:
            lines.add(h)
    print(f'{min(i + 2_000_000, len(data)) / len(data):.0%}', end='\r')
core = here / 'backend' / 'core'
np.save(core / 'lines.npy', np.sort(np.fromiter(lines, np.uint64, len(lines))))
(core / 'words.txt').write_text('\n'.join(w for w, c in words.items() if c >= 5), encoding='utf-8')
print(f'\nindexed {len(lines):,} lines')
