from app.TextAnalysis import colored_text


class Token:
    def __init__(self, text, idx, lemma=None, is_punct=False, is_space=False):
        self.text = text
        self.lemma_ = lemma if lemma is not None else text.lower()
        self.idx = idx
        self.is_punct = is_punct
        self.is_space = is_space


def make_doc(text):
    tokens = []
    idx = 0
    words = text.split(" ")
    for w in words:
        tokens.append(Token(w, idx, lemma=w.lower()))
        idx += len(w) + 1
    return tokens


def test_full_match_returns_single_span(monkeypatch):
    t1 = "Alpha Beta Gamma"
    t2 = "Alpha Beta Gamma"

    docs = [make_doc(t1), make_doc(t2)]
    monkeypatch.setattr(colored_text, "load_pipeline", lambda model: docs.pop(0))

    coords1, coords2 = colored_text.colored_highlight(t1, t2, min_words=2, max_gap=0)

    assert len(coords1) == 1
    start, end, color_pair, num = coords1[0]
    assert start == 0
    assert end == len(t1)
    assert color_pair == colored_text.COLORS[0]
    assert num == 1
    assert coords2 == coords1


def test_no_common_lemmas_returns_empty(monkeypatch):
    t1 = "one two three"
    t2 = "four five six"

    docs = [make_doc(t1), make_doc(t2)]
    monkeypatch.setattr(colored_text, "load_pipeline", lambda model: docs.pop(0))

    coords1, coords2 = colored_text.colored_highlight(t1, t2, min_words=1, max_gap=0)

    assert coords1 == []
    assert coords2 == []
