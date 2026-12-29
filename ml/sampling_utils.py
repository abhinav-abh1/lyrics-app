
import re

import torch

from model import GPT, GPTConfig

DEFAULT_CKPT = 'runs/long/best.pt'


def load_model(path, device):
    ck = torch.load(path, map_location=device)
    model = GPT(GPTConfig(**ck['config'])).to(device)    
    model.load_state_dict(ck['model'])
    model.eval()
    print(f"loaded {path} (step {ck['step']}, val loss {ck.get('val_loss', float('nan')):.4f}, "
          f"swiglu {ck['config'].get('swiglu', False)}, rope {ck['config'].get('rope', False)})\n")
    return model, ck


def make_header(genre='', era='', topic='', title='', keywords=''):
    """Same field order as build_dataset.py. Empty fields are left out."""
    fields = [('genre', genre), ('era', era), ('topic', topic), ('title', title), ('keywords', keywords)]
    return ' | '.join(f"{k}: {v}" for k, v in fields if v) + '\n\n'


def parse_header(text):
    """-> dict of header fields, or None if the text does not start with a complete header."""
    if not text.startswith('genre: ') or '\n\n' not in text:
        return None
    return dict(part.split(': ', 1) for part in text.split('\n\n', 1)[0].split(' | ') if ': ' in part)


def header_ids(enc, header):
    """Token ids of a header as they appear inside a song (the dummy letter keeps the two newlines separate)."""
    return enc.encode_ordinary(header + 'x')[:-1]


def token_tables(enc):
    """Look through the whole GPT-2 vocabulary once and collect the token groups the sampler needs."""
    letters = re.compile(rb"^[A-Za-z']+$")
    bracket_ids, no_space_alpha, ends_letter, non_ascii_ids = [], set(), set(), []
    for t in range(enc.n_vocab):
        try:
            b = enc.decode_single_token_bytes(t)
        except KeyError:
            continue
        if b'[' in b or b']' in b:
            bracket_ids.append(t)
        if any(c >= 128 for c in b):
            non_ascii_ids.append(t)
        if letters.match(b):
            no_space_alpha.add(t)
        if b[-1:].isalpha() or b[-1:] == b"'":
            ends_letter.add(t)
    exempt = sorted({enc.encode_ordinary(s)[0] for s in ['\n', '\n\n', ',', '.', '?', '!', "'", '"', '-', '[', ']', ':', '(', ')']
                     if len(enc.encode_ordinary(s)) == 1})
    return dict(bracket_ids=bracket_ids, non_ascii_ids=non_ascii_ids, exempt=exempt,
                is_midword=lambda prev, tok: tok in no_space_alpha and prev in ends_letter)


def final_sampler(tables, eot, temperature=0.9):
    """Keyword arguments for model.generate()."""
    return dict(temperature=temperature, top_k=50, top_p=0.95, eot=eot,
                repetition_penalty=1.1, penalty_exempt=tables['exempt'],
                no_repeat_ngram=5, max_ngram_repeats=2,
                ngram_skip=tables['bracket_ids'], is_midword=tables['is_midword'],
                blocked_tokens=tables['non_ascii_ids'])