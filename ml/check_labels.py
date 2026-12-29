
import argparse
import re
from collections import Counter

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--inp', default='lyrics_labeled.parquet')
args = p.parse_args()

LAB = r"(intro|verse|pre-?chorus|post-?chorus|chorus|hook|bridge|outro|refrain|interlude|instrumental|breakdown|solo)"
EXACT = re.compile(rf"^[\(\[]?\s*{LAB}\s*\d*\s*[\)\]]?\s*:?[ \t]*$", re.I)
START = re.compile(rf"^[\(\[]?\s*{LAB}\b", re.I)
INLINE = re.compile(rf"^[\(\[]?\s*{LAB}\s*\d*\s*[\)\]]?\s*:\s*\S", re.I)
META = re.compile(r"\b(lyrics|snippet|instrumental|remix|transcribed|unreleased)\b", re.I)

df = pd.read_parquet(args.inp)
n = len(df)
has = Counter()
variant, inline, meta = Counter(), Counter(), Counter()
short_songs = 0
for text in df['lyrics']:
    flags = set()
    words = 0
    for line in text.split('\n'):
        s = line.strip()
        if not s:
            continue
        if s.startswith('['):
            flags.add('bracket')
            continue
        if EXACT.match(s):
            flags.add('exact')
            continue
        if INLINE.match(s):
            flags.add('inline')
            inline[re.sub(r'\d+', '#', s.lower())[:22]] += 1
        elif START.match(s) and len(s) <= 50:
            flags.add('variant')
            variant[re.sub(r'\d+', '#', s.lower())] += 1
        elif META.search(s) and len(s.split()) <= 8:
            flags.add('meta')
            meta[re.sub(r'\d+', '#', s.lower())] += 1
        words += len(s.split())
    short_songs += words < 40
    has.update(flags)

print(f"{n:,} songs")
for k, label in [('bracket', 'bracketed labels like [Chorus]'), ('exact', 'plain label lines like Chorus: or (Verse 2)'),
                 ('variant', 'variant labels like Chorus x2 (not handled yet)'), ('inline', 'inline labels like Hook: text (not handled yet)'),
                 ('meta', 'meta lines like (*Lyrics from snippet) (not handled yet)')]:
    print(f"  songs with {label}: {has[k] / n:.1%}")
print(f"  songs with fewer than 40 lyric words: {short_songs / n:.2%}")
for name, c in [('variant label lines', variant), ('inline label lines', inline), ('meta lines', meta)]:
    print(f"\nmost common {name}:")
    for pat, cnt in c.most_common(12):
        print(f"  {cnt:7,}  {pat}")

# does the first line of the lyrics just repeat the song title?
def norm(s):
    return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()


first = Counter()
shown = []
for title, text in zip(df['title'], df['lyrics']):
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    f, t = (norm(lines[0]) if lines else ''), norm(str(title))
    if not f or not t:
        continue
    if f == t:
        first['first line equals the title'] += 1
    elif f == t + ' lyrics':
        first['first line is the title + Lyrics'] += 1
    elif f.startswith(t + ' ') and len(f.split()) <= len(t.split()) + 3:
        first['first line starts with the title'] += 1
        if len(shown) < 6:
            shown.append(f"{title}  |  {lines[0][:60]}")
    elif f.endswith(' lyrics'):
        first['first line ends with Lyrics'] += 1
print("\nfirst line of the lyrics against the song title:")
for k in ['first line equals the title', 'first line is the title + Lyrics', 'first line starts with the title', 'first line ends with Lyrics']:
    print(f"  {k}: {first[k] / n:.1%}")
if shown:
    print("  examples (title | first line):")
    for s in shown:
        print("    " + s)