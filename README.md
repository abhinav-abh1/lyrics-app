# Lyrics Studio

A song-lyrics language model written and trained from scratch in PyTorch, with a web app (FastAPI and Next.js) that writes songs from a genre, topic, era, title and keywords.

This is a small research and learning project. It writes well-formed songs, but lines often do not connect into one clear idea.

## Features
- Decoder-only transformer with SwiGLU and RoPE, 33.5M parameters
- Header control: `genre | era | topic | title | keywords`
- Three writing modes: **Studio quality** (fixed song plan, best of 5 drafts per part), **Live** and **Best of 5**
- Checks for bad or broken words and for lines copied from the training songs
- Email registration and login

## Project layout
```
backend/     FastAPI server (login, generation, checks)
frontend/    Next.js app
ml/          data preparation, model, training, evaluation
results/     training logs and test outputs
docs/        plans and architecture notes
setup.py     copies the model into backend/core
build_index.py  builds the copy and broken-word checks
```

## Model
| Setting | Value |
| --- | --- |
| Layers / heads / width | 8 / 6 / 384 |
| Context | 512 tokens |
| Feed-forward, positions | SwiGLU, RoPE |
| Tokenizer | GPT-2 BPE (50,257) |
| Parameters | 33.5M (about 19.3M in the token table) |
| Training | AdamW, cosine schedule, batch 64, fp32, loss on lyrics only |
| Hardware | GTX 1650 Ti (4 GB) |

## Data
Genius lyrics datasets, four genres (pop, rock, country, R&B) and eight topics.
Cleaning: section labels normalized, exact duplicates, prose and explicit songs removed, split by artist.
156,377 unique training songs, each stored twice with different header fields (107.4M tokens), and 6,853 validation songs.

The dataset and lyrics are not included: lyrics are copyrighted.

## Experiments
500-step runs on the same data. Lower bits per character (bpc) is better.

| Model | bpc |
| --- | --- |
| Baseline (mean of 2 seeds) | 1.708 |
| + SwiGLU | 1.659 |
| + RoPE | 1.598 |
| + both | 1.540 |

## Final model
Trained for 2,500 steps, then resumed to 5,000.

| Measure | 2,500 steps | 5,000 steps (frozen) |
| --- | --- | --- |
| Validation loss | 2.742 | 2.644 |
| Bits per character | 1.107 | 1.068 |
| Unique lines (real songs 0.80) | 0.82 | 0.84 |
| Songs matching their topic (chance 12%) | 34% | 36% |
| Requested keywords found, 5 asked | 15% | 17% |
| Scorecard: keywords used, of 3 | 1.50 | 1.45 |
| Scorecard: songs that end by themselves | 100% | 90% |
| Long lines copied from training songs | 1% | 1% |

The longer run clearly lowered the loss. Generated songs changed much less: most differences above are within what a small test can measure.

## Run the app
Needs Python with PyTorch, and Node.js. The weights (`ml/runs/long/best.pt`) are not in the repository.

```powershell
python setup.py
python build_index.py
cd backend
pip install -r requirements.txt
uvicorn main:app
```
In a second terminal:
```powershell
cd frontend
npm install
npm run dev
```
Open http://localhost:3000.

## API
| Endpoint | Purpose |
| --- | --- |
| `POST /register`, `POST /login` | returns a token |
| `GET /options` | genres, topics, eras |
| `POST /studio`, `/generate`, `/best` | write a song |
| `POST /check` | check lyrics |

## Train and evaluate
Run from `ml/`, with the data files built.
```powershell
python train_lyrics_v2.py --run long --max_steps 2500 --swiglu --rope
python train_lyrics_v2.py --run long --max_steps 5000 --swiglu --rope
python eval_repetition.py
python eval_topic_control.py
python scorecard.py --name test
python generate_song.py --genre pop --topic love --keywords "sky, waves, sun"
```

## What I learned
- Film scripts and prose had slipped into the data. Reading samples found them.
- Header tokens were counted in the loss. They are now masked.
- A repeated-phrase limit damaged choruses, so the app reuses the first chorus exactly.
- Lower loss did not mean much better control over topics or keywords.
- Selecting among drafts tidies songs but cannot add understanding.

## Limitations
- Weak meaning and progression; topic and keyword control is partial.
- Word filters and copy checks catch only listed words and exact long lines.
- The app has no email verification, password reset or login rate limit, so do not expose it publicly as it is.

## Next: version 2
More unique songs, a custom tokenizer, about 46M parameters trained on cloud GPUs, and better understanding of free-text requests.
