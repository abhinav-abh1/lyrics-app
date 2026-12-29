
import os
import shutil

MODEL = [
('''    dropout: float = 0.1
''', '''    dropout: float = 0.1
    swiglu: bool = False      # gated feed-forward layer
    rope: bool = False        # rotary positions instead of the learned position table
'''),
('''        self.resid_dropout = nn.Dropout(cfg.dropout)
''', '''        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.rope = cfg.rope
        if cfg.rope:
            head = cfg.n_embd // cfg.n_head
            freq = 1.0 / (10000 ** (torch.arange(0, head, 2).float() / head))
            angle = torch.outer(torch.arange(cfg.block_size).float(), freq)
            self.register_buffer('cos', angle.cos(), persistent=False)
            self.register_buffer('sin', angle.sin(), persistent=False)
'''),
('''        v = v.view(B, T, self.n_head, -1).transpose(1, 2)
''', '''        v = v.view(B, T, self.n_head, -1).transpose(1, 2)
        if self.rope:
            q = rotate(q, self.cos[:T], self.sin[:T])
            k = rotate(k, self.cos[:T], self.sin[:T])
'''),
('''class Block(nn.Module):''', '''def rotate(x, cos, sin):
    """RoPE: turn each pair of numbers by an angle that depends on the word's position."""
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    """Gated feed-forward layer, with about the same number of weights as the old one."""

    def __init__(self, cfg):
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3)
        self.up = nn.Linear(cfg.n_embd, 2 * hidden)
        self.proj = nn.Linear(hidden, cfg.n_embd)     # the name 'proj' keeps the scaled initialization
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        value, gate = self.up(x).chunk(2, dim=-1)
        return self.drop(self.proj(value * F.silu(gate)))


class Block(nn.Module):'''),
('''        self.mlp = MLP(cfg)
''', '''        self.mlp = SwiGLU(cfg) if cfg.swiglu else MLP(cfg)
'''),
('''        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
''', '''        self.pos_emb = None if cfg.rope else nn.Embedding(cfg.block_size, cfg.n_embd)
'''),
('''        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
''', '''        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(pos)
        x = self.drop(x)
'''),
]

TRAIN = [
('''p.add_argument('--dropout', type=float, default=0.1)
''', '''p.add_argument('--dropout', type=float, default=0.1)
p.add_argument('--swiglu', action='store_true', help='gated feed-forward layer')
p.add_argument('--rope', action='store_true', help='rotary positions')
'''),
('''dropout=args.dropout)''', '''dropout=args.dropout, swiglu=args.swiglu, rope=args.rope)'''),
('''model = GPT(cfg).to(device)
''', '''torch.manual_seed(args.seed)          # so the starting weights follow --seed too
model = GPT(cfg).to(device)
'''),
]


def patched(path, edits):
    text = open(path, encoding='utf-8').read()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{path}: expected this once, found it {text.count(old)} times. Nothing was changed.\n{old}")
        text = text.replace(old, new)
    compile(text, path, 'exec')
    return text


files = {'model.py': MODEL, 'train_lyrics_v2.py': TRAIN}
results = {path: patched(path, edits) for path, edits in files.items()}      # check both before writing either
for path, text in results.items():
    if not os.path.exists(path + '.bak'):
        shutil.copy(path, path + '.bak')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"updated {path} (old copy: {path}.bak)")