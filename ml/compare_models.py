
import argparse
import importlib.util
import json
import math
import re

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--old_model', required=True, help='model.py that belongs to the old checkpoint')
p.add_argument('--old_ckpt', required=True)
p.add_argument('--new_model', default='model.py')
p.add_argument('--new_ckpt', required=True)
p.add_argument('--data_dir', default='.')
p.add_argument('--songs', type=int, default=800)
p.add_argument('--scored', type=int, default=400, help='lyric tokens scored per song')
p.add_argument('--batch_size', type=int, default=4)
p.add_argument('--out', default='comparison.json')
args = p.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
with open(f'{args.data_dir}/meta.json', encoding='utf-8') as f:
    meta = json.load(f)
EOT, topics = meta['eot_token'], meta['topics']
enc = tiktoken.get_encoding('gpt2')
NL = enc.encode_ordinary('\n')[0]


# ---------------- helpers that need no GPU ----------------
def parse_header(text):
    fields = {}
    for part in text.strip().split(' | '):
        k, _, v = part.partition(': ')
        fields[k] = v
    return fields


def header_text(fields, keys):
    parts = [f"{k}: {fields[k]}" for k in keys if fields.get(k)]
    return ' | '.join(parts)


def build_variants(fields, other_fields, topics, rng):
    """header text (without the final blank line) for every test of the new model"""
    wrong_topic = rng.choice([t for t in topics if t != fields.get('topic')])
    v = {
        'full header': header_text(fields, ['genre', 'era', 'topic', 'title', 'keywords']),
        'genre only': header_text(fields, ['genre']),
        'genre + era + topic': header_text(fields, ['genre', 'era', 'topic']),
        'genre + keywords': header_text(fields, ['genre', 'keywords']),
        'genre + title': header_text(fields, ['genre', 'title']),
        'wrong topic': header_text({**fields, 'topic': wrong_topic}, ['genre', 'era', 'topic', 'title', 'keywords']),
        'keywords of another song': header_text({**fields, 'keywords': other_fields.get('keywords', '')}, ['genre', 'era', 'topic', 'title', 'keywords']),
        'no header': '',
    }
    return v


def header_ids(text):
    if not text:
        return []
    return enc.encode_ordinary(text + '\n\nx')[:-1]          # the in-song tokenization of the header and the blank line


# ---------------- load data ----------------
d = np.memmap(f'{args.data_dir}/val.bin', dtype=np.uint16, mode='r')
vtopic = np.load(f'{args.data_dir}/val_song_topic.npy')
starts = np.concatenate(([0], np.flatnonzero(d == EOT) + 1))[:-1]
ok = np.flatnonzero(starts + 4 * 512 < len(d))
rng = np.random.default_rng(1234)
sel = np.sort(rng.choice(ok, size=min(args.songs, len(ok)), replace=False))
songs = []
for j in sel:
    s = int(starts[j])
    seg = d[s:s + 4 * 512].astype(np.int64)
    hit = np.flatnonzero((seg[:-1] == NL) & (seg[1:] == NL))
    if not len(hit):
        continue
    h_end = int(hit[0]) + 2
    fields = parse_header(enc.decode(seg[:h_end].tolist()))
    lyr = seg[h_end:h_end + args.scored + 1].tolist()
    if len(lyr) < args.scored + 1:
        continue
    songs.append(dict(fields=fields, lyr=lyr, topic=int(vtopic[j]),
                      chars=len(enc.decode(lyr[1:]))))                              # characters of the scored tokens
print(f"{len(songs)} validation songs, {args.scored} lyric tokens scored in each, the same text for every model and header")


# ---------------- models ----------------
def load_model(model_py, ckpt_path):
    spec = importlib.util.spec_from_file_location(f"m_{abs(hash(model_py))}", model_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ck = torch.load(ckpt_path, map_location=device)
    model = mod.GPT(mod.GPTConfig(**ck['config'])).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    n = sum(q.numel() for q in model.parameters())
    print(f"loaded {ckpt_path}: {n / 1e6:.1f}M parameters, step {ck.get('step')}")
    return model, n


@torch.no_grad()
def evaluate(model, headers):
    """headers: header text per song ('' = none). Returns per-song mean loss over the scored lyric tokens."""
    losses = []
    for i in range(0, len(songs), args.batch_size):
        batch, seqs, hl = songs[i:i + args.batch_size], [], []
        for s, h in zip(batch, headers[i:i + args.batch_size]):
            hid = header_ids(h)
            assert len(hid) <= 100, "header too long"
            seqs.append(hid + s['lyr'])
            hl.append(len(hid))
        L = max(len(q) for q in seqs)
        x = torch.tensor([q[:-1] + [EOT] * (L - len(q)) for q in seqs], dtype=torch.long, device=device)
        y = torch.tensor([q[1:] + [EOT] * (L - len(q)) for q in seqs], dtype=torch.long, device=device)
        logits, _ = model(x, y)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='none').view(len(seqs), -1)
        for k in range(len(seqs)):
            losses.append(ce[k, hl[k]:hl[k] + args.scored].mean().item())          # the same 400 lyric tokens in every test
    return np.array(losses)


def summarize(name, variant, L):
    chars = np.array([s['chars'] for s in songs])
    return {'model': name, 'variant': variant, 'loss': float(L.mean()),
            'bpc': float(L.sum() * args.scored / chars.sum() / math.log(2))}


results, by_topic = [], {}
old, n_old = load_model(args.old_model, args.old_ckpt)
L = evaluate(old, [''] * len(songs))
results.append(summarize('old', 'no header', L))
print(f"old model, no header: loss {results[-1]['loss']:.4f}, bits per character {results[-1]['bpc']:.4f}")
del old
if device == 'cuda':
    torch.cuda.empty_cache()

new, n_new = load_model(args.new_model, args.new_ckpt)
vrng = np.random.default_rng(7)
variants = [build_variants(s['fields'], songs[int(vrng.integers(len(songs)))]['fields'], topics, vrng) for s in songs]
for name in variants[0]:
    L = evaluate(new, [v[name] for v in variants])
    results.append(summarize('new', name, L))
    print(f"new model, {name:26}: loss {results[-1]['loss']:.4f}, bits per character {results[-1]['bpc']:.4f}")
    if name in ('full header', 'no header'):
        by_topic[name] = {t: float(L[[s['topic'] == k for s in songs]].mean()) for k, t in enumerate(topics)
                          if any(s['topic'] == k for s in songs)}

out = {'songs': len(songs), 'scored_tokens': args.scored, 'old_parameters': n_old, 'new_parameters': n_new,
       'results': results, 'by_topic': by_topic}
with open(args.out, 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2)
no_old = next(r for r in results if r['model'] == 'old')
no_new = next(r for r in results if r['model'] == 'new' and r['variant'] == 'no header')
full = next(r for r in results if r['model'] == 'new' and r['variant'] == 'full header')
print(f"\nsame text, no header: new model is {100 * (1 - no_new['bpc'] / no_old['bpc']):.1f}% better than the old model in bits per character")
print(f"new model, full header against no header: {100 * (1 - full['bpc'] / no_new['bpc']):.1f}% better")
print(f"saved {args.out}: open the HTML report and paste its content into the comparison box")