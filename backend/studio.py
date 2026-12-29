"""Studio quality: the app fixes the song plan, the model writes each part 5 times, the best one is kept."""
import re
import torch
import checks
import engine

PLAN = [('Verse 1', 8), ('Chorus', 6), ('Verse 2', 8), ('Chorus', 0), ('Bridge', 4), ('Chorus', 0), ('Outro', 4)]
BAD = re.compile(r"\b(fuck\w*|motherfuck\w*|shit\w*|bullshit|bitch\w*|nigg\w+|cunt\w*|puss(y|ies)|dicks?|cocks?|"
                 r"whor\w*|slut\w*|ass(es|hole\w*)?|bastards?|fag(got)?s?|hoes?|tits?|titties|jizz|cum|twat\w*|wank\w*)\b", re.I)
SAMPLER = dict(engine.sampler, temperature=0.85, top_p=0.9)
PART_TOKENS = 110
MIN_LINES = {'Verse 1': 6, 'Verse 2': 6, 'Chorus': 4, 'Bridge': 3, 'Outro': 2}
FILLER = re.compile(r"^(\W*(oh+|ooh+|no+|yeah|na|la|uh|baby)\b)+\W*$", re.I)


def next_token(ids, blocked=()):
    idx = torch.tensor([ids], device=engine.device)
    banned = list(SAMPLER.get('blocked_tokens', [])) + list(blocked)
    return engine.model.generate(idx, 1, **dict(SAMPLER, blocked_tokens=banned))[0, -1].item()


def context(header, parts, tag):
    """The header always stays; the oldest parts are dropped if the song gets too long."""
    enc, keep = engine.enc, list(parts)
    while True:
        ids = enc.encode_ordinary(header + ''.join(p + '\n\n' for p in keep) + f'[{tag}]\n')
        if len(ids) <= 512 - PART_TOKENS or not keep:
            return ids
        keep.pop(0)


def draft(ids, min_lines, max_lines):
    new, text = [], ''
    stop = [*SAMPLER.get('ngram_skip', []), engine.meta['eot_token']]      # section tags and end of song
    for _ in range(PART_TOKENS):
        short = len([l for l in text.split('\n')[:-1] if l.strip()]) < min_lines
        token = next_token(ids + new, stop if short else ())
        if token == engine.meta['eot_token']:
            break
        new.append(token)
        text = engine.enc.decode(new)
        if '\n[' in text or text.startswith('[') or len([l for l in text.split('\n')[:-1] if l.strip()]) >= max_lines:
            break
    else:
        text = text[:text.rfind('\n') + 1]                 # drop a half-written last line
    lines = [l.strip() for l in re.split(r'\n?\[', text)[0].split('\n') if l.strip()]
    return lines[:max_lines]


def score(lines, keywords, song_so_far):
    text = '\n'.join(lines)
    r = checks.report(text, keywords)
    fresh = [k for k in r['used'] if k not in song_so_far.lower()]
    return (2 * len(fresh) + 0.5 * len(lines) - sum(bool(FILLER.match(l)) for l in lines) - 5 * len(BAD.findall(text)) - 5 * len(r['copied']) - len(r['broken'])
            - 2 * len(re.findall(r'[a-z][A-Z]|\(repeat\)', text, re.I)) - 4 * (1 - r['unique'])
            - (5 if len(lines) < 2 else 0))


def write(**fields):
    """Yields ('part', name) before writing a part and ('text', lyrics) when it is chosen."""
    header = engine.make_header(**fields)
    parts, chorus = [], None
    for tag, max_lines in PLAN:
        yield 'part', tag
        if tag == 'Chorus' and chorus:
            block = chorus
        else:
            ids, drafts = context(header, parts, tag), []
            for _ in range(5):
                drafts.append(draft(ids, MIN_LINES[tag], max_lines))
                yield 'part', tag                          # lets the server breathe between drafts
            best = max(drafts, key=lambda d: score(d, fields['keywords'], '\n'.join(parts)))
            best = [l for l in best if not BAD.search(l) and '(repeat)' not in l.lower()]
            if not best:
                continue
            block = f'[{tag}]\n' + '\n'.join(best)
            if tag == 'Chorus':
                chorus = block
        parts.append(block)
        yield 'text', block + '\n\n'