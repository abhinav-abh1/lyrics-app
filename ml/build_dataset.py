
import argparse
import json
import re
import unicodedata

import numpy as np
import pandas as pd
import tiktoken

from text_utils import fix_label_line, is_bad, WORD

p = argparse.ArgumentParser()
p.add_argument('--inp', default='lyrics_final.parquet')
p.add_argument('--variants', type=int, default=1, help='copies of every training song, each with its own random header dropout')
p.add_argument('--drop_era', type=float, default=0.25, help='chance that the era is left out of a training header')
p.add_argument('--drop_topic', type=float, default=0.20, help='chance that the topic is left out of a training header')
p.add_argument('--no_dropout', action='store_true', help='full headers everywhere')
p.add_argument('--seed', type=int, default=42)
args = p.parse_args()

# ---------------- tidy the lyrics ----------------
SECTION = re.compile(r'\[([^\]:]*)[^\]]*\]')   # "[Verse 1: Some Artist]" -> "[Verse 1]"
LABEL_LINE = re.compile(r'^[\(\[]?\s*(intro|verse|pre-?chorus|chorus|hook|bridge|outro|refrain)\s*(\d+)?\s*[\)\]]?\s*:?[ \t]*$',
                        re.IGNORECASE | re.MULTILINE)
CHAR_MAP = str.maketrans({'\u2019': "'", '\u2018': "'", '\u201c': '"', '\u201d': '"', '\u2013': '-', '\u2014': '-',
                          '\u200b': '', '\u200c': '', '\u200d': '', '\ufeff': ''})


def tidy(text):
    text = unicodedata.normalize('NFKC', text).translate(CHAR_MAP)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = '\n'.join(l2 for l in text.split('\n') for l2 in fix_label_line(l))   # Chorus x2, verse one, (chorus:) -> [Chorus] ...
    text = SECTION.sub(lambda m: f"[{m.group(1).strip()}]", text)
    text = LABEL_LINE.sub(lambda m: f"[{m.group(1).title()}{' ' + m.group(2) if m.group(2) else ''}]", text)
    text = re.sub(r'[ \t]+\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


df = pd.read_parquet(args.inp).reset_index(drop=True)
print(f"loaded {len(df):,} songs from {args.inp}")
for col, default in [('title_clean', ''), ('era', ''), ('keywords', '')]:
    if col not in df.columns:
        print(f"note: column '{col}' not found, that header field will be empty (run add_fields.py first)")
        df[col] = default
    df[col] = df[col].fillna('').astype(str)

with_newlines = df['lyrics'].str.contains('\n').mean()
print(f"songs that contain line breaks: {with_newlines:.0%}")
if with_newlines < 0.5:
    print("WARNING: most songs have no line breaks, so lines would not be separated. Stop and check the data.")

df['body'] = df['lyrics'].map(tidy)
before = len(df)
df = df[df['body'].str.len() > 100]
non_ascii = df['body'].map(lambda t: sum(ord(c) > 127 for c in t) / len(t))
print(f"songs with more than 2% non-ASCII characters (dropped): {(non_ascii > 0.02).sum():,}")
df = df[non_ascii <= 0.02]
df = df.drop_duplicates(subset='body').reset_index(drop=True)
print(f"after removing very short songs and duplicates: {len(df):,} (dropped {before - len(df):,})")

def prose_stats(text):
    lines = [len(l.split()) for l in text.split('\n') if l.strip()]
    total = sum(lines)
    return sum(n for n in lines if n > 25) / max(total, 1), total

stats = df['body'].map(prose_stats)
prose = (stats.str[0] > 0.25) | (stats.str[1] > 1500)
print(f"prose-like songs dropped: {prose.sum():,}")
print(df[prose]['tag'].value_counts().to_string())
with open('prose_dropped.txt', 'w', encoding='utf-8') as f:
    for t, b in df[prose][['title', 'body']].head(40).values:
        f.write(f"=== {t}\n{b[:400]}\n\n")
df = df[~prose].reset_index(drop=True)


def bad_share(text):
    words = WORD.findall(text.lower())
    return sum(map(is_bad, words)) / max(len(words), 1)

explicit = df['body'].map(bad_share) > 0.015
print(f"explicit songs dropped: {explicit.sum():,} ({explicit.mean():.1%})")
print(explicit.groupby(df['tag']).mean())
df = df[~explicit].reset_index(drop=True)


df['title_clean'] = df['title_clean'].str.replace('|', '-', regex=False).str.replace('\n', ' ', regex=False).str.strip()

# ---------------- headers ----------------
topics = sorted(df['topic'].unique())
genres = sorted(df['tag'].unique())
eras = ['unknown'] + sorted(e for e in df['era'].unique() if e)
tid, gid, eid = ({v: i for i, v in enumerate(vals)} for vals in (topics, genres, eras))
LEVELS = [0.45, 0.20, 0.15, 0.20]   # title+keywords, keywords only, title only, neither


def make_header(genre, era, topic, title, kw, rng, dropout, flags):
    if dropout:
        use_era = bool(era) and rng.random() >= args.drop_era
        use_topic = rng.random() >= args.drop_topic
        u = rng.random()
        use_kw = u < LEVELS[0] + LEVELS[1]
        use_title = u < LEVELS[0] or LEVELS[0] + LEVELS[1] <= u < LEVELS[0] + LEVELS[1] + LEVELS[2]
        if use_kw and kw:
            kw = ', '.join(rng.permutation(kw.split(', ')))          # the order of keywords carries no meaning
    else:
        use_era, use_topic, use_title, use_kw = bool(era), True, bool(title), bool(kw)
    parts = [f"genre: {genre}"]
    flags['genre'] += 1
    if use_era:
        parts.append(f"era: {era}")
        flags['era'] += 1
    if use_topic:
        parts.append(f"topic: {topic}")
        flags['topic'] += 1
    if use_title and title:
        parts.append(f"title: {title}")
        flags['title'] += 1
    if use_kw and kw:
        parts.append(f"keywords: {kw}")
        flags['keywords'] += 1
    return ' | '.join(parts) + '\n\n'


def build_docs(frame, variants, dropout, seed):
    docs, t_ids, g_ids, e_ids, flags = [], [], [], [], {k: 0 for k in ['genre', 'era', 'topic', 'title', 'keywords']}
    for v in range(variants):
        rng = np.random.default_rng(seed + v)
        for genre, era, topic, title, kw, body in zip(frame['tag'], frame['era'], frame['topic'], frame['title_clean'], frame['keywords'], frame['body']):
            docs.append(make_header(genre, era, topic, title, kw, rng, dropout, flags) + body)
            t_ids.append(tid[topic]); g_ids.append(gid[genre]); e_ids.append(eid.get(era, 0))
    return docs, np.array(t_ids, dtype=np.uint8), np.array(g_ids, dtype=np.uint8), np.array(e_ids, dtype=np.uint8), flags


dropout = not args.no_dropout
if 'split' in df.columns:
    tr, va = df[df['split'] != 'val'], df[df['split'] == 'val']
    print(f"split by artist (from the 'split' column): {len(tr):,} train songs, {len(va):,} validation songs")
else:
    rng0 = np.random.default_rng(args.seed)
    is_val = rng0.random(len(df)) < 0.05
    tr, va = df[~is_val], df[is_val]
    print("random split by song (no 'split' column found)")

train_docs, tr_t, tr_g, tr_e, tr_flags = build_docs(tr, args.variants, dropout, args.seed)
val_docs, va_t, va_g, va_e, _ = build_docs(va, 1, False, args.seed)
order = np.random.default_rng(args.seed).permutation(len(train_docs))      # mix topics and genres through the file
train_docs = [train_docs[i] for i in order]
tr_t, tr_g, tr_e = tr_t[order], tr_g[order], tr_e[order]

# ---------------- tokenize ----------------
enc = tiktoken.get_encoding('gpt2')
EOT = enc.eot_token  # <|endoftext|> marks the end of every song


def encode(doc_list):
    batches = enc.encode_ordinary_batch(doc_list, num_threads=8)
    lengths = np.array([len(b) + 1 for b in batches])
    out = np.empty(int(lengths.sum()), dtype=np.uint16)
    pos = 0
    for b in batches:
        out[pos:pos + len(b)] = b
        out[pos + len(b)] = EOT
        pos += len(b) + 1
    return out, lengths


train_ids, train_len = encode(train_docs)
val_ids, val_len = encode(val_docs)
train_ids.tofile('train.bin')
val_ids.tofile('val.bin')
# one entry per song, in the same order as the songs in train.bin / val.bin (used for topic-balanced sampling and per-topic loss)
for name, arr in [('train_song_topic', tr_t), ('train_song_genre', tr_g), ('train_song_era', tr_e),
                  ('val_song_topic', va_t), ('val_song_genre', va_g), ('val_song_era', va_e)]:
    np.save(f'{name}.npy', arr)

meta = {
    'tokenizer': 'gpt2', 'vocab_size': enc.n_vocab, 'eot_token': EOT,
    'header_format': "genre: {genre} | era: {era} | topic: {topic} | title: {title} | keywords: {keywords}\n\n  (fields can be missing)",
    'genres': genres, 'topics': topics, 'eras': eras,
    'train_songs': len(train_docs), 'val_songs': len(val_docs), 'train_tokens': int(len(train_ids)), 'val_tokens': int(len(val_ids)),
    'variants': args.variants, 'header_dropout': dropout, 'drop_era': args.drop_era, 'drop_topic': args.drop_topic, 'title_keyword_levels': LEVELS,
}
with open('meta.json', 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)

# ---------------- report ----------------
all_len = np.concatenate([train_len, val_len])
print(f"\ntrain: {len(train_docs):,} songs, {len(train_ids) / 1e6:.1f}M tokens  ->  train.bin")
print(f"val:   {len(val_docs):,} songs, {len(val_ids) / 1e6:.2f}M tokens  ->  val.bin")
print(f"average tokens per song: {all_len.mean():.0f}; songs longer than 512 tokens: {(all_len > 512).mean():.0%}")
sample = train_docs[:3000]
head_tokens = [len(enc.encode_ordinary(d.split('\n\n', 1)[0] + '\n\nx')) - 1 for d in sample]
print(f"average header length: {np.mean(head_tokens):.0f} tokens (full headers are longer, short ones start at about 6)")
n = len(train_docs)
print("share of training headers that contain each field: " + ', '.join(f"{k} {v / n:.0%}" for k, v in tr_flags.items()))
print("\ntopic shares in the training songs (natural, and with square-root weighting for balanced sampling):")
counts = np.bincount(tr_t, minlength=len(topics)).astype(float)
w = np.sqrt(counts) / np.sqrt(counts).sum()
for i, t in enumerate(topics):
    print(f"  {t:18} {counts[i] / counts.sum():6.1%}   {w[i]:6.1%}")
print("\nheader examples from the training file:")
for d in train_docs[:4]:
    print("  " + d.split('\n\n', 1)[0])
print("header example from the validation file (always complete):")
print("  " + val_docs[0].split('\n\n', 1)[0])
print("\nformat check (start of the first training song):")
print(repr(train_docs[0][:200]))