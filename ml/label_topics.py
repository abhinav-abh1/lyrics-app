
import argparse
import json
import re

import numpy as np
import pandas as pd

from text_utils import is_tag

SECTION = re.compile(r'\[[^\]]*\]')
FILLER = {
    'oh', 'yeah', 'ooh', 'ayy', 'nah', 'hey', 'gonna', 'wanna', 'gotta', 'got', 'cause',
    'don', 'ain', 'ive', 'ill', 'youre', 'cant', 'dont', 'didn', 'doesn', 'won', 'wouldn',
    'like', 'know', 'just', 'say', 'said', 'ima', 'tryna', 'em', 'la', 'na', 'uh', 'huh',
}


def clean(text):
    """The lyric lines only: section tags like [Chorus], (Verse) or a plain 'Chorus' line are removed, because songs
    that write their labels in different ways would otherwise be grouped by formatting instead of by subject."""
    return re.sub(r'\s+', ' ', ' '.join(l for l in text.split('\n') if not is_tag(l))).strip()


def cmd_embed(a):
    import torch
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

    df = pd.read_parquet(a.inp).reset_index(drop=True)
    texts = [clean(t)[:1200] for t in df['lyrics']]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    model.max_seq_length = 256
    emb = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    # cluster inside each genre, otherwise the clusters just recover the genres
    tags = df['tag'].values
    cluster = np.empty(len(df), dtype=object)
    centers = {}
    for tag in sorted(set(tags)):
        idx = np.where(tags == tag)[0]
        km = KMeans(n_clusters=a.k, n_init=3, random_state=42).fit(emb[idx])
        cluster[idx] = [f"{tag}-{l}" for l in km.labels_]
        centers[tag] = km.cluster_centers_
    np.save('embeddings.npy', emb.astype(np.float16))      # saved so new songs can be assigned to a cluster later
    np.savez('centroids.npz', **centers)
    df['cluster'] = cluster

    # distinctive words: how much more a cluster uses a word than its genre does
    stop = list(ENGLISH_STOP_WORDS | FILLER)
    vec = TfidfVectorizer(stop_words=stop, max_features=30000, min_df=5, max_df=0.4,
                          token_pattern=r'[a-z]{3,}')
    X = vec.fit_transform(texts)
    terms = np.array(vec.get_feature_names_out())

    summary = {}
    for tag in sorted(set(tags)):
        tmask = tags == tag
        tag_mean = np.asarray(X[tmask].mean(axis=0)).ravel()
        for key in sorted(set(cluster[tmask])):
            cmask = cluster == key
            diff = np.asarray(X[cmask].mean(axis=0)).ravel() - tag_mean
            top = ' '.join(terms[np.argsort(diff)[::-1][:12]])
            examples = [f"{t} - {ar}" for t, ar in df.loc[cmask, ['title', 'artist']].head(3).values]
            summary[key] = {'topic': '', 'size': int(cmask.sum()), 'top_terms': top, 'examples': examples}
            print(f"{key:12} size {int(cmask.sum()):5}  {top}")
            print(f"{'':12} e.g. " + '; '.join(examples))

    df.to_parquet('lyrics_clustered.parquet', index=False)
    with open('clusters.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nwrote clusters.json, lyrics_clustered.parquet, embeddings.npy and centroids.npz")
    print("next: type a topic name into each cluster in clusters.json, then run: python label_topics.py apply")


def cmd_apply(a):
    df = pd.read_parquet('lyrics_clustered.parquet')
    with open('clusters.json', encoding='utf-8') as f:
        mapping = {k: (v.get('topic') or '').strip().lower() for k, v in json.load(f).items()}
    df['topic'] = df['cluster'].map(mapping)
    kept = df[df['topic'].notna() & (df['topic'] != '')].reset_index(drop=True)
    kept.to_parquet(a.out, index=False)
    print(f"kept {len(kept):,} of {len(df):,} songs, saved to {a.out}\n")
    print(kept['topic'].value_counts().to_string())
    print("\ntopic by genre:")
    print(pd.crosstab(kept['topic'], kept['tag']).to_string())


p = argparse.ArgumentParser()
sub = p.add_subparsers(dest='cmd', required=True)
e = sub.add_parser('embed')
e.add_argument('--inp', default='lyrics_clean.parquet', help='the cleaned songs from clean_data.py')
e.add_argument('--k', type=int, default=8, help='clusters per genre')
e.set_defaults(fn=cmd_embed)
ap = sub.add_parser('apply')
ap.add_argument('--out', default='lyrics_labeled.parquet')
ap.set_defaults(fn=cmd_apply)
args = p.parse_args()
args.fn(args)