
import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC

from text_utils import lyric_text

p = argparse.ArgumentParser()
p.add_argument('--inp', default='lyrics_labeled.parquet')
p.add_argument('--max_features', type=int, default=60000)
args = p.parse_args()

df = pd.read_parquet(args.inp).reset_index(drop=True)
assert {'topic', 'split', 'tag', 'lyrics'} <= set(df.columns), "needs the topic and split columns (run label_topics.py apply first)"
tr, va = df[df['split'] == 'train'], df[df['split'] == 'val']
print(f"{len(tr):,} training songs, {len(va):,} songs from held-out artists, {df['topic'].nunique()} topics")

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=args.max_features, sublinear_tf=True, dtype=np.float32)
Xtr = vec.fit_transform([lyric_text(t).lower() for t in tr['lyrics']])
Xva = vec.transform([lyric_text(t).lower() for t in va['lyrics']])
clf = LinearSVC(C=0.5).fit(Xtr, tr['topic'])
pred = clf.predict(Xva)
topics = sorted(df['topic'].unique())
chance = 1 / len(topics)


major = tr.groupby('tag')['topic'].agg(lambda s: s.value_counts().index[0])
base = va['tag'].map(major)
print(f"\naccuracy on held-out artists: {(pred == va['topic']).mean():.1%}   (guessing: {chance:.0%}, genre alone: {(base == va['topic']).mean():.1%})")
print(f"macro F1: {f1_score(va['topic'], pred, average='macro'):.2f}")

cm = confusion_matrix(va['topic'], pred, labels=topics)
norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
print(f"\n{'topic':22} {'songs':>6} {'recall':>7} {'precision':>10}   most often mistaken for")
for i, t in enumerate(topics):
    recall = norm[i, i]
    precision = cm[i, i] / max(cm[:, i].sum(), 1)
    order = [j for j in np.argsort(-norm[i]) if j != i][:2]
    mis = ', '.join(f"{topics[j]} {norm[i, j]:.0%}" for j in order)
    print(f"{t:22} {cm[i].sum():6d} {recall:7.0%} {precision:10.0%}   {mis}")

if 'cluster' in va.columns:
    rows = []
    for c, g in va.assign(pred=pred).groupby('cluster'):
        if len(g) < 30:
            continue
        topic = g['topic'].iloc[0]
        other = g.loc[g['pred'] != topic, 'pred'].value_counts()
        rows.append(((g['pred'] == topic).mean(), c, topic, len(g), other.index[0] if len(other) else '-',
                     other.iloc[0] / len(g) if len(other) else 0.0))
    print("\nper cluster: share of held-out songs that the classifier files under the cluster's own topic (lowest first)")
    for agree, c, topic, n, o, share in sorted(rows)[:12]:
        print(f"  {c:11} in '{topic}': {agree:4.0%} of {n:4d} songs, most often predicted as {o} ({share:.0%})")

pairs = [(norm[i, j], norm[j, i], topics[i], topics[j]) for i in range(len(topics)) for j in range(i + 1, len(topics))]
pairs = sorted(pairs, key=lambda x: -(x[0] + x[1]))[:5]
print("\nmost confused pairs (share of A predicted as B / share of B predicted as A):")
for a, b, ta, tb in pairs:
    print(f"  {ta} <-> {tb}: {a:.0%} / {b:.0%}{'   <- consider merging' if min(a, b) > 0.15 else ''}")

print("\nwords the classifier relies on most, per topic:")
terms = np.array(vec.get_feature_names_out())
for i, t in enumerate(clf.classes_):
    print(f"  {t:22} " + ' '.join(terms[np.argsort(-clf.coef_[i])[:10]]))