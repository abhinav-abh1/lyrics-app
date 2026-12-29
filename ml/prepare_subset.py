
import argparse
import pandas as pd
from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument('--sample', type=int, default=400_000,
               help='random rows to pull from the 3.18M-row dataset before filtering')
p.add_argument('--per_genre', type=int, default=3000, help='max songs kept per genre')
p.add_argument('--genres', nargs='*', default=None,
               help='keep only these genre tags (rap trap pop rb rock country metal folk jazz indie electronic reggae soul blues latin)')
p.add_argument('--min_chars', type=int, default=300)
p.add_argument('--max_chars', type=int, default=4000)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--out', default='lyrics_subset.parquet')
args = p.parse_args()


ds = load_dataset('theelderemo/genius-lyrics-cleaned', split='train')
print(ds)

ds = ds.shuffle(seed=args.seed).select(range(min(args.sample, len(ds))))
df = ds.to_pandas()

df = df.dropna(subset=['lyrics', 'tag'])
df = df[df['lyrics'].str.len().between(args.min_chars, args.max_chars)]
if args.genres:
    df = df[df['tag'].isin(args.genres)]

df = df.groupby('tag').head(args.per_genre).reset_index(drop=True)
df.to_parquet(args.out, index=False)

chars = df['lyrics'].str.len().sum()
print(f"\nsaved {len(df):,} songs to {args.out}")
print(df['tag'].value_counts().to_string())
print(f"\ntotal text: {chars / 1e6:.1f} MB, average song: {chars / len(df):.0f} chars")
print(f"estimated GPT-2 tokens: about {chars / 4 / 1e6:.1f}M")
print("\nfirst rows (metadata only):")
print(df[['title', 'artist', 'tag', 'year']].head().to_string())