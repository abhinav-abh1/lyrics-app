import re

WORD = re.compile(r"[a-z']+")
BAD_STEMS = (r"fuck\w*|motherfuck\w*|shit\w*|bullshit|bitch\w*|nigg\w+|cunt\w*|pussy|pussies|dicks?|dickhead\w*|cocks?|"
             r"cocksuck\w*|whor\w*|slut\w*|ass|asses|asshole\w*|bastards?|fag|fags|faggot\w*|hoes?|tits?|titties|jizz|cum|twat\w*|wank\w*")
BAD = re.compile(rf"^(?:{BAD_STEMS})$")
_cache = {}


def is_bad(word):
    r = _cache.get(word)
    if r is None:
        r = _cache[word] = bool(BAD.match(word))
    return r


FILLER = {'ooh', 'yeah', 'nah', 'hey', 'gonna', 'wanna', 'gotta', 'ayy', 'huh', 'mmm', 'whoa', 'woah', 'uh', 'oh', 'ah', 'la', 'na',
          'doo', 'yeah', 'yea', 'cause', 'em', 'tryna', 'ima', 'ain', 'don', 'won', 'didn', 'doesn', 'isn', 'wasn', 'couldn', 'wouldn',
          'chorus', 'verse', 'bridge', 'outro', 'intro', 'hook', 'repeat', 'ooo', 'oooh', 'aah', 'mm', 'hmm', 'ha', 'yo', 'lyrics', 'instrumental', 'remix', 'snippet', 'transcribed',

          'hmmm', 'yah', 'deh', 'dem', 'dey', 'gurl', 'yeh', 'yup', 'nuh', 'yuh', 'wah', 'dis', 'dat', 'cuz', 'mmmm', 'shh', 'bumpin',
          'shouldn', 'aren', 'haven', 'hasn', 'hadn', 'weren', 'mustn', 'needn'}

LABEL_LINE = re.compile(r'^[\(\[]?\s*(intro|verse|pre-?chorus|chorus|hook|bridge|outro|refrain)\s*(\d+)?\s*[\)\]]?\s*:?[ \t]*$',
                        re.IGNORECASE)


_LABELS = r"(?P<label>intro|verse|pre-?chorus|post-?chorus|chorus|hook|bridge|outro|refrain|interlude|breakdown|solo)"
_NUM = r"(?P<num>\d+|one|two|three|four|five|iv|v|i{1,3})\b"
_NUM2 = _NUM.replace("(?P<num>", "(?P<num2>")
_REP = r"(?:x\s*\d+|\d+\s*x|\(\s*x\s*\d+\s*\)|\(\s*\d+\s*x\s*\))"
_OPEN = r"[\(\[\{\*\-\s]*"
_CLOSE = r"[\)\]\}\*\-\s]*"
TAG_FULL = re.compile(rf"^{_OPEN}{_LABELS}\s*(?:{_NUM})?\s*(?:{_REP})?\s*{_CLOSE}(?::\s*(?:{_NUM2})?\s*(?:{_REP})?)?{_CLOSE}$", re.IGNORECASE)
TAG_TEXT = re.compile(rf"^{_OPEN}{_LABELS}\s*(?:{_NUM})?\s*:\s*(?P<rest>[^\n]+)$", re.IGNORECASE)
META_LINE = re.compile(r"^[\W_]*(instrumental(\s+(break|to fade|outro|solo|intro))?|lyrics(\s+from\s+snippet)?|(this\s+is|it'?s)\s+the\s+remix|remix)[\W_]*$",
                       re.IGNORECASE)
_NUMBERS = {'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'i': '1', 'ii': '2', 'iii': '3', 'iv': '4', 'v': '5'}


def _tag(label, num):
    num = _NUMBERS.get((num or '').lower(), num)
    return f"[{label.title()}{' ' + num if num else ''}]"


def is_meta_line(line):
    """Lines that are not lyrics: '--- instrumental ---', '(*Lyrics from snippet)', 'this is the remix'."""
    return bool(META_LINE.match(line.strip()))


def fix_label_line(line):
    """The normalized lines for one input line: a section label becomes '[Chorus]' / '[Verse 2]' (any repeat mark
    or short name is dropped), meta lines vanish, everything else stays as it is."""
    s = line.strip()
    if not s:
        return [line]
    if META_LINE.match(s):
        return []
    m = TAG_FULL.match(s)
    if m:
        return [_tag(m.group('label'), m.group('num') or m.group('num2'))]
    m = TAG_TEXT.match(s)
    if m:
        rest = re.sub(r"[\)\]\}\*\s]+$", '', m.group('rest')).strip()
        tag = _tag(m.group('label'), m.group('num'))
        if len(rest.split()) <= 2 or re.fullmatch(rf"(?:{_REP})", rest, re.IGNORECASE):
            return [tag]                     
        return [tag, rest]                  
    return [line]


def is_tag(line):
    s = line.strip()
    return s.startswith('[') or bool(LABEL_LINE.match(s)) or bool(TAG_FULL.match(s)) or bool(META_LINE.match(s))


def lyric_text(text):
    """The lyrics without section tags and meta lines, as one string of lines."""
    return '\n'.join(l for l in text.split('\n') if l.strip() and not is_tag(l))