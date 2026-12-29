import json, re, sys, pathlib
import tiktoken, torch

CORE = pathlib.Path(__file__).parent / 'core'
sys.path.insert(0, str(CORE))
from sampling_utils import final_sampler, load_model, make_header, token_tables

meta = json.loads((CORE / 'meta.json').read_text(encoding='utf-8'))
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model, _ = load_model(str(CORE / 'best.pt'), device)
enc = tiktoken.get_encoding('gpt2')
sampler = final_sampler(token_tables(enc), meta['eot_token'])
LIMIT = model.cfg.block_size          


def song(**fields):
    """Yields the lyrics piece by piece. The first chorus is reused word for word."""
    prompt = enc.encode_ordinary(make_header(**fields) + '[Verse 1]\n')
    idx = torch.tensor([prompt], dtype=torch.long, device=device)
    start = len(enc.decode(prompt)) - len('[Verse 1]\n')
    sent = 0
    while idx.shape[1] < LIMIT:
        idx = model.generate(idx, 1, **sampler)
        if idx[0, -1].item() == meta['eot_token']:
            break
        text = enc.decode(idx[0].tolist())[start:]
        yield text[sent:]
        sent = len(text)
        if re.search(r'\[Chorus\]\n+$', text):
            first = re.search(r'\[Chorus\]\n+(.*?)(?=\n+\[)', text, re.S)
            if first:
                ids = enc.encode_ordinary(first.group(1).rstrip() + '\n\n')
                if idx.shape[1] + len(ids) <= LIMIT:
                    idx = torch.cat((idx, torch.tensor([ids], device=device)), dim=1)
                    text = enc.decode(idx[0].tolist())[start:]
                    yield text[sent:]
                    sent = len(text)
