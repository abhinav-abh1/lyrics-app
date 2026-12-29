import hashlib, pathlib, re
import numpy as np

CORE = pathlib.Path(__file__).parent / 'core'


def words_of(line):
    return [] if line.startswith('[') else re.findall(r"[A-Za-z']+", line)


def fingerprint(line):
    """A number for a lyric line of 6+ words, ignoring case and punctuation."""
    w = re.findall(r'[a-z0-9]+', line.lower().replace("'", ''))
    if len(w) < 6 or line.startswith('['):
        return None
    return int.from_bytes(hashlib.blake2b(' '.join(w).encode(), digest_size=8).digest(), 'big')


def load():
    if not (CORE / 'lines.npy').exists():
        return None, None
    return np.load(CORE / 'lines.npy'), set((CORE / 'words.txt').read_text(encoding='utf-8').split('\n'))


LINES, WORDS = load()


def report(lyrics, keywords=''):
    lines = [l.strip() for l in lyrics.split('\n') if l.strip() and not l.startswith('[')]
    said = {w.lower() for l in lines for w in words_of(l)}
    wanted = [k.strip().lower() for k in keywords.split(',') if k.strip()]
    used = [k for k in wanted if k in said or k + 's' in said]
    copied, broken = [], []
    if LINES is not None:
        for l in dict.fromkeys(lines):
            h = fingerprint(l)
            if h:
                i = np.searchsorted(LINES, np.uint64(h))
                if i < len(LINES) and LINES[i] == h:
                    copied.append(l)
        for l in lines:
            broken += [w for w in words_of(l) if w.lower() not in WORDS or re.search('[a-z][A-Z]', w)]
    return {'checked': LINES is not None, 'copied': copied, 'broken': sorted(set(broken)),
            'used': used, 'wanted': len(wanted), 'lines': len(lines),
            'unique': len(set(lines)) / max(len(lines), 1)}


def score(r):
    keywords = len(r['used']) / r['wanted'] if r['wanted'] else 0
    return (3 * keywords + min(r['unique'], 0.8) - 5 * len(r['copied']) / max(r['lines'], 1)
            - 0.3 * len(r['broken']) - (2 if r['lines'] < 8 else 0))
