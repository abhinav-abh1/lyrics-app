
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

p = argparse.ArgumentParser()
p.add_argument('--inp', default='lyrics_labeled.parquet')
p.add_argument('--n', type=int, default=3, help='example songs per topic')
p.add_argument('--chars', type=int, default=150, help='characters shown per example')
p.add_argument('--topic', default=None, help='show only this topic')
args = p.parse_args()

SECTION = re.compile(r'\[[^\]]*\]')
FILLER = {'oh', 'yeah', 'ooh', 'ayy', 'nah', 'hey', 'gonna', 'wanna', 'gotta', 'got', 'cause', 'don',
          'ain', 'ive', 'ill', 'youre', 'cant', 'dont', 'like', 'know', 'just', 'say', 'said', 'em',
          'la', 'na', 'uh', 'huh'}
clean = lambda t: re.sub(r'\s+', ' ', SECTION.sub(' ', t)).strip()

df = pd.read_parquet(args.inp).reset_index(drop=True)
texts = [clean(t)[:1500] for t in df['lyrics']]
vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | FILLER), max_features=30000, min_df=5,
                      max_df=0.5, token_pattern=r'[a-z]{3,}')
X = vec.fit_transform(texts)
terms = np.array(vec.get_feature_names_out())
overall = np.asarray(X.mean(axis=0)).ravel()
topics = df['topic'].values

for t in sorted(set(topics)):
    if args.topic and t != args.topic:
        continue
    m = topics == t
    diff = np.asarray(X[m].mean(axis=0)).ravel() - overall
    print(f"\n== {t}  ({m.sum():,} songs)")
    print("genres:", df.loc[m, 'tag'].value_counts().to_dict())
    print("words that set it apart:", ' '.join(terms[np.argsort(diff)[::-1][:15]]))
    for _, r in df[m].sample(min(args.n, int(m.sum())), random_state=1).iterrows():
        print(f"  - {r['title']} / {r['artist']} [{r['tag']}]: {clean(r['lyrics'])[:args.chars]}...")