
import argparse
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from text_utils import FILLER, is_bad, lyric_text

p = argparse.ArgumentParser()
p.add_argument('--inp', default='lyrics_labeled.parquet')
p.add_argument('--out', default='lyrics_final.parquet')
p.add_argument('--n_keywords', type=int, default=5)
args = p.parse_args()

df = pd.read_parquet(args.inp).reset_index(drop=True)
print(f"loaded {len(df):,} songs from {args.inp}")


def clean_title(t):
    t = unicodedata.normalize('NFKC', str(t))
    t = re.sub(r'\s*[\(\[].*?[\)\]]', '', t)                                             # (Live), [Remastered]
    t = re.sub(r'\s+-\s+.*(remaster|live|version|mix|edit|demo|acoustic|mono|stereo|radio).*$', '', t, flags=re.I)
    t = re.sub(r'\s+', ' ', t).strip(' -')
    if not t or len(t) > 60 or any(ord(c) > 127 for c in t):
        return ''
    return t


def era_of(year):
    try:
        y = int(float(year))
    except (TypeError, ValueError):
        return ''
    return f"{y // 10 * 10}s" if 1960 <= y <= 2029 else ''


df['title_clean'] = df['title'].map(clean_title)
df['era'] = df['year'].map(era_of) if 'year' in df.columns else ''

# keywords: words that are frequent in this song but not in most songs
stop = list(ENGLISH_STOP_WORDS | FILLER)
texts = [lyric_text(t).lower() for t in df['lyrics']]
vec = TfidfVectorizer(stop_words=stop, token_pattern=r"[a-z]{3,}", min_df=30, max_df=0.15, sublinear_tf=True, dtype=np.float32)
X = vec.fit_transform(texts).tocsr()
terms = np.array(vec.get_feature_names_out())
usable = np.array([not is_bad(w) for w in terms])
keywords = []
for i in range(X.shape[0]):
    lo, hi = X.indptr[i], X.indptr[i + 1]
    idx, val = X.indices[lo:hi], X.data[lo:hi]
    keep = usable[idx]
    idx, val = idx[keep], val[keep]
    top = idx[np.argsort(-val)[:args.n_keywords]]
    keywords.append(', '.join(terms[top]))
df['keywords'] = keywords

print("\nera:")
print(df['era'].replace('', 'unknown').value_counts().sort_index().to_string())
print(f"\nsongs with a usable title: {(df['title_clean'] != '').mean():.1%}")
n_kw = df['keywords'].map(lambda s: len([k for k in s.split(', ') if k]))
print(f"songs with {args.n_keywords} keywords: {(n_kw == args.n_keywords).mean():.1%}, with fewer than 3: {(n_kw < 3).mean():.1%}")
print("\nexamples (title | era | topic | keywords):")
for _, r in df.sample(8, random_state=1).iterrows():
    print(f"  {r['title_clean'] or '(no title)':28} | {r['era'] or '-':6} | {r.get('topic', '-'):14} | {r['keywords']}")
common = pd.Series([k for s in df['keywords'] for k in s.split(', ') if k]).value_counts().head(25)
print("\nmost common keywords: " + ', '.join(f"{w} ({c})" for w, c in common.items()))

df.to_parquet(args.out, index=False)
print(f"\nsaved {len(df):,} songs to {args.out} (new columns: title_clean, era, keywords)")