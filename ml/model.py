
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257   # GPT-2 tokenizer
    block_size: int = 512     # context length
    n_layer: int = 8
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    swiglu: bool = False      # gated feed-forward layer
    rope: bool = False        # rotary positions instead of the learned position table


class CausalSelfAttention(nn.Module):
    """All heads at once, using PyTorch's fused causal attention."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.rope = cfg.rope
        if cfg.rope:
            head = cfg.n_embd // cfg.n_head
            freq = 1.0 / (10000 ** (torch.arange(0, head, 2).float() / head))
            angle = torch.outer(torch.arange(cfg.block_size).float(), freq)
            self.register_buffer('cos', angle.cos(), persistent=False)
            self.register_buffer('sin', angle.sin(), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, -1).transpose(1, 2)   # (B, heads, T, head_size)
        k = k.view(B, T, self.n_head, -1).transpose(1, 2)
        v = v.view(B, T, self.n_head, -1).transpose(1, 2)
        if self.rope:
            q = rotate(q, self.cos[:T], self.sin[:T])
            k = rotate(k, self.cos[:T], self.sin[:T])
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.attn_dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


def rotate(x, cos, sin):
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


class Block(nn.Module):
    """LayerNorm -> attention -> residual, LayerNorm -> MLP -> residual."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg) if cfg.swiglu else MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = None if cfg.rope else nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight          # weight tying: saves ~19M parameters

        self.apply(self._init_weights)
        # GPT-2 trick: shrink the layers that write into the residual stream
        for name, p in self.named_parameters():
            if name.endswith('proj.weight') or name.endswith('mlp.net.2.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, "sequence longer than the context length"
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(pos)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        if targets is None:
            return self.lm_head(x[:, [-1], :]), None        # inference: only the last position is needed
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50, top_p=0.95, eot=None,
                 repetition_penalty=1.0, repetition_window=128, penalty_exempt=(),
                 no_repeat_ngram=0, max_ngram_repeats=2, ngram_skip=(), is_midword=None, blocked_tokens=()):
        """Sample new tokens one at a time (batch size 1). Stops early at the end-of-text token.

        repetition_penalty > 1 makes tokens that appeared in the last `repetition_window` tokens less likely
            (token ids in `penalty_exempt`, such as newline, are never penalized).
        no_repeat_ngram = n: an n-token sequence may appear at most `max_ngram_repeats` times in the text,
            which stops endless loops but still allows a chorus to repeat once or twice.
            N-grams that contain a token id in `ngram_skip` (e.g. "[" and "]") are never limited,
            so section tags like [Chorus] can repeat as often as a song needs.
            `is_midword(previous_token, token)` -> True marks a token that continues a word; such tokens are
            never banned, because banning them cuts words in half ("You'" or "donarlin'").
        blocked_tokens: token ids that can never be generated (used to forbid non-ASCII garbage characters).
        """
        exempt = torch.tensor(list(penalty_exempt), dtype=torch.long, device=idx.device) if penalty_exempt else None
        blocked = torch.tensor(list(blocked_tokens), dtype=torch.long, device=idx.device) if len(blocked_tokens) else None
        n = no_repeat_ngram
        skip = set(ngram_skip)
        history = idx[0].tolist()
        seen = defaultdict(Counter)          # (n-1 previous tokens) -> {next token: how often it followed}

        def count_ngram(tokens):
            if not skip.intersection(tokens):
                seen[tuple(tokens[:-1])][tokens[-1]] += 1

        if n > 1:
            for i in range(len(history) - n + 1):
                count_ngram(history[i:i + n])

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if blocked is not None:
                logits[:, blocked] = float('-inf')
            if repetition_penalty != 1.0:
                recent = torch.unique(idx[0, -repetition_window:])
                if exempt is not None:
                    recent = recent[~torch.isin(recent, exempt)]
                score = logits[0, recent]
                logits[0, recent] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if n > 1:
                banned = [t for t, c in seen[tuple(history[-(n - 1):])].items() if c >= max_ngram_repeats]
                if is_midword is not None:
                    banned = [t for t in banned if not is_midword(history[-1], t)]
                if banned:
                    masked = logits.clone()
                    masked[0, banned] = float('-inf')
                    if torch.isfinite(masked).any():      # never ban everything
                        logits = masked
            logits = logits / max(temperature, 1e-6)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                remove = (probs.cumsum(dim=-1) - probs) > top_p   # drop the unlikely tail
                sorted_logits[remove] = float('-inf')
                logits = torch.full_like(logits, float('-inf')).scatter(1, sorted_idx, sorted_logits)
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
            tok = nxt.item()
            history.append(tok)
            if n > 1 and len(history) >= n:
                count_ngram(history[-n:])
            if eot is not None and tok == eot:
                break
        return idx