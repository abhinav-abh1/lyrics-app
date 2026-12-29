
import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig

p = argparse.ArgumentParser()
p.add_argument('--run', default='baseline', help='name of the run folder')
p.add_argument('--data_dir', default='.', help='folder with train.bin, val.bin, meta.json and the *_song_topic.npy files')
p.add_argument('--runs_dir', default='runs')
p.add_argument('--max_steps', type=int, default=2500, help='optimizer steps (the learning rate decays until this step)')
p.add_argument('--seqs_per_step', type=int, default=64, help='sequences per optimizer step (batch_size x gradient accumulation)')
p.add_argument('--batch_size', type=int, default=4, help='sequences per forward pass; use 2 if the GPU runs out of memory')
p.add_argument('--block_size', type=int, default=512)
p.add_argument('--n_layer', type=int, default=8)
p.add_argument('--n_head', type=int, default=6)
p.add_argument('--n_embd', type=int, default=384)
p.add_argument('--dropout', type=float, default=0.1)
p.add_argument('--swiglu', action='store_true', help='gated feed-forward layer')
p.add_argument('--rope', action='store_true', help='rotary positions')
p.add_argument('--lr', type=float, default=6e-4)
p.add_argument('--min_lr', type=float, default=6e-5)
p.add_argument('--warmup', type=int, default=100)
p.add_argument('--weight_decay', type=float, default=0.1)
p.add_argument('--grad_clip', type=float, default=1.0)
p.add_argument('--aligned_frac', type=float, default=0.8, help='share of training windows that start at the first token of a song')
p.add_argument('--sampling', choices=['natural', 'sqrt'], default='natural')
p.add_argument('--eval_interval', type=int, default=100)
p.add_argument('--val_songs', type=int, default=800, help='size of the fixed validation set (songs)')
p.add_argument('--preview_every', type=int, default=500, help='print a sample song every N steps (0 = never)')
p.add_argument('--seed', type=int, default=1337)
p.add_argument('--no_mask_header', action='store_true', help='also train on the header tokens (default: the loss counts lyrics only)')
p.add_argument('--fresh', action='store_true', help='ignore an existing last.pt in the run folder')
args = p.parse_args()


# ---------------- data helpers (no GPU needed) ----------------
def load_split(data_dir, name, eot, block):
    """memory-mapped tokens, the start of every song and each song's topic id"""
    d = np.memmap(os.path.join(data_dir, f'{name}.bin'), dtype=np.uint16, mode='r')
    topic = np.load(os.path.join(data_dir, f'{name}_song_topic.npy'))
    starts = np.concatenate(([0], np.flatnonzero(d == eot) + 1))[:-1]         
    assert len(starts) == len(topic), f"{name}: {len(starts)} songs in the .bin file but {len(topic)} topic entries"
    ok = starts < len(d) - block - 1                                          
    return d, starts[ok], topic[ok]


def sampling_cum(topic_ids, n_topics, mode):
    """cumulative probabilities for picking a song start"""
    if mode == 'sqrt':
        counts = np.bincount(topic_ids, minlength=n_topics).astype(float)
        w = 1.0 / np.sqrt(counts[topic_ids])                                   
    else:
        w = np.ones(len(topic_ids))
    return np.cumsum(w / w.sum())


def score_mask(w, first_is_start, eot, nl):
    """w: tokens of one window (block + 1). Returns a boolean array with one entry per target token: True = lyrics, False = header.
    A header runs from the start of a song to its first blank line (two newline tokens in a row)."""
    keep = np.ones(len(w) - 1, dtype=bool)
    starts = (np.flatnonzero(w[:-1] == eot) + 1).tolist()
    if first_is_start:
        starts = [0] + starts
    for s0 in starts:
        seg = w[s0:s0 + 96]
        hit = np.flatnonzero((seg[:-1] == nl) & (seg[1:] == nl))
        h_end = s0 + int(hit[0]) + 2 if len(hit) else min(s0 + 96, len(w))   
        keep[max(s0 - 1, 0):max(h_end - 1, 0)] = False                         
    return keep


def atomic_save(obj, path):
    torch.save(obj, path + '.tmp')               
    for _ in range(30):
        try:
            os.replace(path + '.tmp', path)
            return
        except PermissionError:                     
            time.sleep(1)
    print(f"warning: could not replace {path}, the new weights are in {path}.tmp")


# ---------------- setup ----------------
device = 'cuda' if torch.cuda.is_available() else 'cpu'
run_dir = os.path.join(args.runs_dir, args.run)
os.makedirs(run_dir, exist_ok=True)
with open(os.path.join(args.data_dir, 'meta.json'), encoding='utf-8') as f:
    meta = json.load(f)
topics, EOT = meta['topics'], meta['eot_token']
assert meta.get('tokenizer', 'gpt2') == 'gpt2', "this script version supports the GPT-2 tokenizer"
enc = tiktoken.get_encoding('gpt2')
block = args.block_size
grad_accum = args.seqs_per_step // args.batch_size

tr_data, tr_starts, tr_topic = load_split(args.data_dir, 'train', EOT, block)
va_data, va_starts, va_topic = load_split(args.data_dir, 'val', EOT, block)
print(f"train: {len(tr_data) / 1e6:.1f}M tokens, {len(tr_starts):,} songs | val: {len(va_data) / 1e6:.2f}M tokens, {len(va_starts):,} songs")
cum = sampling_cum(tr_topic, len(topics), args.sampling)
if args.sampling == 'sqrt':
    share = np.bincount(tr_topic[np.searchsorted(cum, np.random.default_rng(0).random(20000)).clip(0, len(tr_topic) - 1)], minlength=len(topics))
    print("balanced sampling, topic shares: " + ', '.join(f"{t} {s / share.sum():.0%}" for t, s in zip(topics, share)))

# the fixed validation set: the same songs and windows in every run
vrng = np.random.default_rng(1234)
sel = np.sort(vrng.choice(len(va_starts), size=min(args.val_songs, len(va_starts)), replace=False))
Xv = torch.stack([torch.from_numpy(va_data[i:i + block].astype(np.int64)) for i in va_starts[sel]])
Yv = torch.stack([torch.from_numpy(va_data[i + 1:i + block + 1].astype(np.int64)) for i in va_starts[sel]])
v_topic = va_topic[sel]
NL = enc.encode_ordinary('\n')[0]
Kv = torch.from_numpy(np.stack([score_mask(va_data[i:i + block + 1].astype(np.int64), True, EOT, NL) for i in va_starts[sel]]))
v_chars = np.array([len(enc.decode(y[k].tolist())) for y, k in zip(Yv, Kv)])           # characters covered by the scored (lyric) tokens
print(f"fixed validation set: {len(sel)} songs, {Kv.float().mean() * 100:.1f}% of the tokens are lyrics (the rest is header), "
      f"{v_chars.sum() / Kv.sum().item():.2f} characters per lyric token")

rng = np.random.default_rng(args.seed)


def get_train_batch():
    xs, ys = [], []
    for _ in range(args.batch_size):
        aligned = rng.random() < args.aligned_frac
        if aligned:
            i = int(tr_starts[min(int(np.searchsorted(cum, rng.random())), len(tr_starts) - 1)])
        else:
            i = int(rng.integers(0, len(tr_data) - block - 1))
        w = tr_data[i:i + block + 1].astype(np.int64)
        y = torch.from_numpy(w[1:]).clone()
        if not args.no_mask_header:
            y[~torch.from_numpy(score_mask(w, aligned, EOT, NL))] = -100              
        xs.append(torch.from_numpy(w[:-1]))
        ys.append(y)
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


cfg = GPTConfig(vocab_size=meta['vocab_size'], block_size=block, n_layer=args.n_layer, n_head=args.n_head,
                n_embd=args.n_embd, dropout=args.dropout, swiglu=args.swiglu, rope=args.rope)
torch.manual_seed(args.seed)         
model = GPT(cfg).to(device)
n_params = sum(q.numel() for q in model.parameters())
print(f"{n_params / 1e6:.1f}M parameters, device: {device}, run folder: {run_dir}")
decay = [q for q in model.parameters() if q.dim() >= 2]
no_decay = [q for q in model.parameters() if q.dim() < 2]
optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': args.weight_decay}, {'params': no_decay, 'weight_decay': 0.0}],
                              lr=args.lr, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate():
    model.eval()
    lyr, allv = [], []
    for i in range(0, len(Xv), args.batch_size):
        x, y, k = Xv[i:i + args.batch_size].to(device), Yv[i:i + args.batch_size].to(device), Kv[i:i + args.batch_size].to(device).float()
        logits, _ = model(x, y)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='none').view(x.size(0), -1)
        lyr.append(((ce * k).sum(1) / k.sum(1)).cpu())                              
        allv.append(ce.mean(1).cpu())                                           
    model.train()
    L, A = torch.cat(lyr).numpy(), torch.cat(allv).numpy()
    n_lyr = Kv.sum(1).numpy()
    out = {'val_loss': float((L * n_lyr).sum() / n_lyr.sum()), 'val_loss_all': float(A.mean()),
           'val_bpc': float((L * n_lyr).sum() / v_chars.sum() / math.log(2))}
    for k_, t in enumerate(topics):
        m = v_topic == k_
        out[f'val_{t}'] = float(L[m].mean()) if m.any() else float('nan')
    return out


def get_lr(step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    ratio = (step - args.warmup) / max(1, args.max_steps - args.warmup)
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (args.lr - args.min_lr)


def preview(n=150):
    model.eval()
    prompt = "genre: pop | era: 2010s | topic: nature | keywords: sky, waves, sun\n\n[Verse 1]\n"
    idx = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, n, temperature=0.8, top_k=50, eot=EOT)
    print("--- sample ---\n" + enc.decode(out[0].tolist()) + "\n--------------")
    model.train()


# ---------------- resume ----------------
start_step, best_val, history = 0, float('inf'), []
last_path = os.path.join(run_dir, 'last.pt')
if os.path.exists(last_path) and not args.fresh:
    ck = torch.load(last_path, map_location=device)
    model.load_state_dict(ck['model'])
    optimizer.load_state_dict(ck['optimizer'])
    start_step, best_val, history = ck['step'] + 1, ck['best_val'], ck['history']
    print(f"resumed from step {ck['step']} (best val loss so far {best_val:.4f})")
    rng = np.random.default_rng(args.seed + start_step)                          # a new random stream after a resume
    torch.manual_seed(args.seed + start_step)
else:
    random.seed(args.seed)
    torch.manual_seed(args.seed)

with open(os.path.join(run_dir, 'config.json'), 'w', encoding='utf-8') as f:
    json.dump({**vars(args), 'parameters': n_params, 'train_tokens': int(len(tr_data)), 'val_songs_in_fixed_set': int(len(sel)),
               'topics': topics}, f, indent=2)
csv_path = os.path.join(run_dir, 'log.csv')
columns = ['step', 'tokens_seen', 'train_loss', 'val_loss', 'val_loss_all', 'val_bpc', 'lr', 'minutes'] + [f'val_{t}' for t in topics]
if not os.path.exists(csv_path) or args.fresh or start_step == 0:
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(columns)


def save_last(step):
    atomic_save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'config': asdict(cfg),
                 'step': step, 'best_val': best_val, 'history': history}, last_path)


# ---------------- training ----------------
t0 = time.time()
tokens_seen = start_step * args.seqs_per_step * block
run_loss, run_n = 0.0, 0
step = start_step
try:
    for step in range(start_step, args.max_steps):
        lr = get_lr(step)
        for g in optimizer.param_groups:
            g['lr'] = lr

        if step % args.eval_interval == 0 or step == args.max_steps - 1:
            res = evaluate()
            history.append(res['val_loss'])
            train_loss = run_loss / run_n if run_n else float('nan')   # nan at step 0: no training step has happened yet
            print(f"== step {step}: train {train_loss:.4f}, val (lyrics) {res['val_loss']:.4f}, val (with header) {res['val_loss_all']:.4f}, "
                  f"bits per character {res['val_bpc']:.4f}, {(time.time() - t0) / 60:.1f} min")
            print("   per topic: " + ', '.join(f"{t} {res[f'val_{t}']:.3f}" for t in topics))
            with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow([step, tokens_seen, f"{train_loss:.4f}", f"{res['val_loss']:.4f}", f"{res['val_loss_all']:.4f}", f"{res['val_bpc']:.4f}",
                                        f"{lr:.2e}", f"{(time.time() - t0) / 60:.1f}"] + [f"{res[f'val_{t}']:.4f}" for t in topics])
            run_loss, run_n = 0.0, 0
            if res['val_loss'] < best_val:
                best_val = res['val_loss']
                atomic_save({'model': model.state_dict(), 'config': asdict(cfg), 'step': step, 'val_loss': best_val}, os.path.join(run_dir, 'best.pt'))
                print("   new best -> saved best.pt")
            save_last(step - 1)         
            if args.preview_every and (step % args.preview_every == 0 or step == args.max_steps - 1):
                preview()

        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(grad_accum):
            x, y = get_train_batch()
            _, loss = model(x, y)
            (loss / grad_accum).backward()
            loss_sum += loss.item() / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        tokens_seen += args.seqs_per_step * block
        run_loss += loss_sum
        run_n += 1

        if step % 10 == 0:
            dt = time.time() - t0
            mem = f" | peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if device == 'cuda' else ''
            print(f"step {step} | loss {loss_sum:.3f} | lr {lr:.2e} | {(tokens_seen - start_step * args.seqs_per_step * block) / dt:,.0f} tokens/s{mem}")
except KeyboardInterrupt:
    print("\nstopped by you, saving progress...")
    save_last(step - 1)
    print(f"saved {last_path}. Run the same command again to resume; best.pt holds the best weights so far.")
    raise SystemExit

# ---------------- summary ----------------
last3 = float(np.mean(history[-3:])) if history else float('nan')
summary = {'run': args.run, 'steps': args.max_steps, 'best_val_loss': best_val, 'final_val_loss': history[-1] if history else None,
           'last3_mean_val_loss': last3, 'parameters': n_params}
with open(os.path.join(run_dir, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)
print(f"\nfinished. best val loss {best_val:.4f}, final {history[-1]:.4f}, mean of the last 3 evaluations {last3:.4f}")
print("for short runs compare the FINAL value (bits per character in log.csv is the one to use across tokenizers)")