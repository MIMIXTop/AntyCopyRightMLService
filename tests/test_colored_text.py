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

    def mock_nlp(text):
        return docs.pop(0)

    monkeypatch.setattr(colored_text, "load_pipeline", lambda *args, **kwargs: mock_nlp)

    # Функция возвращает готовый HTML, а не координаты
    html1, html2 = colored_text.colored_highlight(t1, t2, min_words=2, max_gap=0)

    # Проверяем, что текст обернут в HTML span
    assert "<span" in html1
    assert "</span>" in html1
    assert "Alpha Beta Gamma" in html1
    assert html1 == html2  # Оба текста должны получить одинаковую разметку


def test_no_common_lemmas_returns_empty(monkeypatch):
    t1 = "one two three"
    t2 = "four five six"

    docs = [make_doc(t1), make_doc(t2)]

    def mock_nlp(text):
        return docs.pop(0)

    monkeypatch.setattr(colored_text, "load_pipeline", lambda *args, **kwargs: mock_nlp)

    html1, html2 = colored_text.colored_highlight(t1, t2, min_words=1, max_gap=0)

    # Раз нет совпадений, функция должна вернуть оригинальный текст без HTML-тегов
    assert html1 == t1
    assert html2 == t2