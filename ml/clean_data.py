
import argparse
import hashlib
import itertools
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--inp', default='lyrics_labeled.parquet')
p.add_argument('--out', default='lyrics_clean.parquet')
p.add_argument('--max_profane_share', type=float, default=0.01, help='drop a song if bad words are at least this share of its words ...')
p.add_argument('--min_profane_count', type=int, default=3, help='... and it has at least this many bad words')
p.add_argument('--bad_words_file', default=None, help='optional text file with extra bad words, one per line')
p.add_argument('--min_unique', type=float, default=0.4, help='drop songs (8+ lines) where fewer lines than this share are unique')
p.add_argument('--max_copies', type=int, default=3, help='keep at most this many copies of an identical line per song')
p.add_argument('--min_chars', type=int, default=300, help='drop songs shorter than this after trimming')
p.add_argument('--dup_threshold', type=float, default=0.8, help='word 5-gram similarity at which two songs count as copies')
p.add_argument('--val_artist_pct', type=float, default=5.0, help='percent of artists held out for validation')
p.add_argument('--max_val_artist_songs', type=int, default=40, help='artists with more songs than this always go to training, so a few prolific artists cannot dominate validation')
p.add_argument('--seed', type=int, default=42)
p.add_argument('--no_tokens', action='store_true', help='skip the token statistics')
args = p.parse_args()

report = []


def say(*parts):
    msg = ' '.join(str(x) for x in parts)
    print(msg)
    report.append(msg)


# ---------------- text helpers ----------------
WORD = re.compile(r"[a-z']+")
LABEL_LINE = re.compile(r'^[\(\[]?\s*(intro|verse|pre-?chorus|chorus|hook|bridge|outro|refrain)\s*(\d+)?\s*[\)\]]?\s*:?[ \t]*$',
                        re.IGNORECASE)
BAD_STEMS = (r"fuck\w*|motherfuck\w*|shit\w*|bullshit|bitch\w*|nigg\w+|cunt\w*|pussy|pussies|dicks?|dickhead\w*|cocks?|"
             r"cocksuck\w*|whor\w*|slut\w*|ass|asses|asshole\w*|bastards?|fag|fags|faggot\w*|hoes?|tits?|titties|jizz|cum|twat\w*|wank\w*")
BAD = re.compile(rf"^(?:{BAD_STEMS})$")
extra_bad = set()
if args.bad_words_file:
    with open(args.bad_words_file, encoding='utf-8') as f:
        extra_bad = {w.strip().lower() for w in f if w.strip()}
_bad_cache = {}


def is_bad(word):
    r = _bad_cache.get(word)
    if r is None:
        r = _bad_cache[word] = bool(BAD.match(word)) or word in extra_bad
    return r


def is_tag(line):
    s = line.strip()
    return s.startswith('[') or bool(LABEL_LINE.match(s))


def norm_line(line):
    return re.sub(r'\s+', ' ', re.sub(r"[^a-z0-9' ]+", ' ', line.lower())).strip()


def cap_lines(text, max_copies):
    """Keep at most max_copies of every identical line; drop section tags left without any lines."""
    seen, kept, removed = Counter(), [], 0
    for line in text.split('\n'):
        if is_tag(line) or not line.strip():
            kept.append(line)
            continue
        key = norm_line(line)
        seen[key] += 1
        if key and seen[key] > max_copies:
            removed += 1
            continue
        kept.append(line)
    out = []
    for i, line in enumerate(kept):
        if is_tag(line):
            j = i + 1
            while j < len(kept) and not kept[j].strip():
                j += 1
            if j >= len(kept) or is_tag(kept[j]):
                continue                                  # a tag with nothing under it
        out.append(line)
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(out)).strip(), removed


# ---------------- near-duplicate detection (MinHash + banding, verified with exact similarity) ----------------
N_PERM, N_BANDS = 64, 16
ROWS = N_PERM // N_BANDS


def shingle_set(text, k=5):
    words = WORD.findall(text.lower())
    if len(words) < k:
        return None
    hashes = np.fromiter((hash(' '.join(words[i:i + k])) for i in range(len(words) - k + 1)), dtype=np.int64)
    return np.unique(hashes.view(np.uint64))


def find_duplicates(texts, threshold, seed):
    """Indices of songs that are near-copies of an earlier song, plus a few (kept, removed) example pairs."""
    rng = np.random.default_rng(seed)
    A = rng.integers(1, 2 ** 62, size=N_PERM, dtype=np.uint64) * np.uint64(2) + np.uint64(1)   # odd multipliers
    B = rng.integers(0, 2 ** 62, size=N_PERM, dtype=np.uint64)
    sets, buckets = [], [defaultdict(list) for _ in range(N_BANDS)]
    for i, t in enumerate(texts):
        sh = shingle_set(t)
        sets.append(sh)
        if sh is None:
            continue
        with np.errstate(over='ignore'):
            sig = (sh[:, None] * A[None, :] + B[None, :]).min(axis=0)
        for b in range(N_BANDS):
            buckets[b][sig[b * ROWS:(b + 1) * ROWS].tobytes()].append(i)
    parent = list(range(len(texts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    checked = set()
    for band in buckets:
        for members in band.values():
            if len(members) < 2:
                continue
            members = members[:40]
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    pair = (members[x], members[y])
                    if pair in checked:
                        continue
                    checked.add(pair)
                    a, b = sets[pair[0]], sets[pair[1]]
                    inter = np.intersect1d(a, b, assume_unique=True).size
                    if inter / (a.size + b.size - inter) >= threshold:
                        ra, rb = find(pair[0]), find(pair[1])
                        if ra != rb:
                            parent[max(ra, rb)] = min(ra, rb)       # the earliest song becomes the group's root
    dup = [i for i in range(len(texts)) if find(i) != i]
    examples = [(find(i), i) for i in dup[:3]]
    return dup, examples


# ---------------- token statistics ----------------
def token_stats(train_texts, val_texts):
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')

    def count(texts):
        counts = np.zeros(enc.n_vocab, dtype=np.int64)
        for i in range(0, len(texts), 2000):
            batch = enc.encode_ordinary_batch(texts[i:i + 2000], num_threads=8)
            counts += np.bincount(np.fromiter(itertools.chain.from_iterable(batch), dtype=np.int64), minlength=enc.n_vocab)
        return counts

    tr, va = count(train_texts), count(val_texts)
    total = tr.sum()
    order = np.sort(tr)[::-1]
    cum = np.cumsum(order) / total
    say(f"\nToken statistics (training songs, GPT-2 tokenizer, vocabulary {enc.n_vocab:,})")
    say(f"  training tokens: {total / 1e6:.1f}M, average per song: {total / max(len(train_texts), 1):.0f}")
    say(f"  distinct tokens used: {(tr > 0).sum():,} ({(tr > 0).mean():.0%} of the vocabulary), never used: {(tr == 0).sum():,}")
    for k in [10000, 20000, 30000, 35000, 40000]:
        say(f"  the {k:,} most common tokens cover {cum[min(k, len(cum)) - 1]:.2%} of all tokens")
    unseen = va[tr == 0].sum() / max(va.sum(), 1)
    say(f"  validation tokens never seen in training: {unseen:.3%}")
    say("  (if about 35,000 distinct tokens or fewer are used, a compact vocabulary can shrink the output layer; decided in step 5)")


# ================= run =================
df = pd.read_parquet(args.inp).reset_index(drop=True)
df['lyrics'] = df['lyrics'].fillna('').astype(str)
has_topic = 'topic' in df.columns
n0 = len(df)
say(f"loaded {n0:,} songs from {args.inp}")
topic_start = df['topic'].value_counts() if has_topic else None

prof_count, prof_share, uniq, n_lines = [], [], [], []
for text in df['lyrics']:
    words = WORD.findall(text.lower())
    c = sum(1 for w in words if is_bad(w))
    prof_count.append(c)
    prof_share.append(c / max(len(words), 1))
    lines = [norm_line(l) for l in text.split('\n') if l.strip() and not is_tag(l)]
    lines = [l for l in lines if l]
    n_lines.append(len(lines))
    uniq.append(len(set(lines)) / len(lines) if lines else 0.0)
df['profane_count'], df['profane_share'], df['unique_ratio'], df['n_lines'] = prof_count, prof_share, uniq, n_lines

say(f"\nWhat each profanity setting would remove (at least {args.min_profane_count} bad words and a share of at least S):")
for s in [0.005, 0.01, 0.02, 0.05]:
    m = (df['profane_count'] >= args.min_profane_count) & (df['profane_share'] >= s)
    say(f"  S = {s:.1%}: {m.sum():6,} songs ({m.mean():.1%}){'   <- current' if abs(s - args.max_profane_share) < 1e-9 else ''}")
say("\nWhat each repetition setting would remove (songs with 8+ lines and a unique-line share below U):")
for u in [0.3, 0.4, 0.5, 0.6]:
    m = (df['n_lines'] >= 8) & (df['unique_ratio'] < u)
    say(f"  U = {u:.1f}: {m.sum():6,} songs ({m.mean():.1%}){'   <- current' if abs(u - args.min_unique) < 1e-9 else ''}")

say("\nCleaning steps")
steps = []


def drop(mask, label):
    global df
    n = int(mask.sum())
    steps.append((label, n))
    say(f"  {label}: {n:,} songs removed")
    df = df[~mask].reset_index(drop=True)


drop(df['n_lines'] == 0, "no lyric lines")
drop((df['profane_count'] >= args.min_profane_count) & (df['profane_share'] >= args.max_profane_share), "too much profanity")
drop((df['n_lines'] >= 8) & (df['unique_ratio'] < args.min_unique), "mostly repeated lines")

capped, removed_lines, total_lines = [], 0, int(df['n_lines'].sum())
changed = 0
for text in df['lyrics']:
    new, r = cap_lines(text, args.max_copies)
    capped.append(new)
    removed_lines += r
    changed += r > 0
df['lyrics'] = capped
say(f"  repeated-line cap ({args.max_copies} copies): {changed:,} songs trimmed, {removed_lines:,} lines removed ({removed_lines / max(total_lines, 1):.1%} of all lines)")
drop(df['lyrics'].str.len() < args.min_chars, f"shorter than {args.min_chars} characters after trimming")

dup_idx, examples = find_duplicates(df['lyrics'].tolist(), args.dup_threshold, args.seed)
example_lines = [f"     example: kept '{df.loc[k, 'title']}' ({df.loc[k, 'artist']}); removed '{df.loc[r, 'title']}' ({df.loc[r, 'artist']})"
                 for k, r in examples]
mask = np.zeros(len(df), dtype=bool)
mask[dup_idx] = True
drop(mask, f"near-duplicate songs (similarity of {args.dup_threshold:.0%} or more)")
for line in example_lines:
    say(line)

say(f"\nsongs left: {len(df):,} of {n0:,} ({len(df) / n0:.1%})")

# ---------------- artist split ----------------
def artist_key(row):
    artist = re.sub(r'\s+', ' ', str(row['artist']).lower().strip())
    return f"__song__{row['title']}" if artist in ('', 'nan', 'none') else artist


df['_akey'] = df.apply(artist_key, axis=1)
akey_songs = df['_akey'].map(df['_akey'].value_counts())


def split_of(key, n_songs):
    if n_songs > args.max_val_artist_songs:
        return 'train'                                    # prolific artists stay in training
    h = int(hashlib.md5(f"{args.seed}|{key}".encode()).hexdigest()[:8], 16) % 10000
    return 'val' if h < args.val_artist_pct * 100 else 'train'


df['split'] = [split_of(k, n) for k, n in zip(df['_akey'], akey_songs)]
df = df.drop(columns=['_akey'])
n_val = int((df['split'] == 'val').sum())
say(f"\nArtist split: {df['artist'].nunique():,} artists; {n_val:,} songs ({n_val / len(df):.1%}) from held-out artists go to validation, {len(df) - n_val:,} to training")
big = df[df['split'] == 'val']['artist'].value_counts().head(3)
say("  genre mix, training vs validation: " + '; '.join(
    f"{g} {a:.0%} / {b:.0%}" for g, (a, b) in pd.crosstab(df['tag'], df['split'], normalize='columns')[['train', 'val']].iterrows()))
say("  largest validation artists: " + ', '.join(f"{a} ({c})" for a, c in big.items()))

if has_topic:
    after = df['topic'].value_counts()
    say("\nSongs per topic: before -> after cleaning (validation songs)")
    for t in sorted(topic_start.index):
        b, a = int(topic_start[t]), int(after.get(t, 0))
        v = int(((df['topic'] == t) & (df['split'] == 'val')).sum())
        warn = '   <- few validation songs' if v < 30 else ''
        say(f"  {t:14} {b:6,} -> {a:6,} ({a / b:5.0%} kept), validation {v}{warn}")
    some = (df['profane_count'] > 0).groupby(df['topic']).mean()
    say("\nShare of songs that still contain at least one strong bad word (below the removal threshold): " +
        ', '.join(f"{t} {v:.0%}" for t, v in some.items()))
    say("\nTopic by genre after cleaning:")
    say(pd.crosstab(df['topic'], df['tag']).to_string())

df.to_parquet(args.out, index=False)
say(f"\nsaved {len(df):,} songs to {args.out} (new columns: split, profane_share, unique_ratio)")

if not args.no_tokens:
    token_stats(df.loc[df['split'] == 'train', 'lyrics'].tolist(), df.loc[df['split'] == 'val', 'lyrics'].tolist())

with open('clean_report.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(report) + '\n')
print("\n(report saved to clean_report.txt)")