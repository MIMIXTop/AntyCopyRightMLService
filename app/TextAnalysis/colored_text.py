import html
from app.TextAnalysis.vector_tree_distance import load_pipeline, DEFAULT_MODEL
from cdifflib import CSequenceMatcher

COLORS = [
    ("#e3f2fd", "#1565c0"),
    ("#e8f5e9", "#2e7d32"),
    ("#fff3e0", "#e65100"),
    ("#f3e5f5", "#6a1b9a"),
    ("#fff9c4", "#f57f17"),
    ("#ffebee", "#c62828"),
    ("#e0f7fa", "#00838f"),
]


def apply_html_tags(text, coords):

    coords_sorted = sorted(coords, key=lambda x: x[0])

    html_parts = []
    last_idx = 0

    for start, end, (bg_color, text_color), match_id in coords_sorted:
        # Добавляем кусок текста ДО совпадения (экранируем от XSS и поломки HTML)
        html_parts.append(html.escape(text[last_idx:start]))

        # Экранируем сам подсвечиваемый текст
        matched_text = html.escape(text[start:end])

        # Формируем тег span со стилями
        span = (
            f'<span style="background-color: {bg_color}; color: {text_color}; '
            f'padding: 2px 4px; border-radius: 4px;" title="Совпадение {match_id}">'
            f'{matched_text}</span>'
        )
        html_parts.append(span)

        last_idx = end

    # Добавляем оставшийся хвост текста
    html_parts.append(html.escape(text[last_idx:]))

    # Объединяем все части и заменяем переносы строк на <br> для правильного отображения в браузере
    final_html = "".join(html_parts).replace('\n', '<br>\n')
    return final_html


def colored_highlight(text1, text2, min_words=4, max_gap=2):
    nlp = load_pipeline('ru_core_news_md', list[str])

    doc1 = nlp(text1)
    doc2 = nlp(text2)

    def extract_words(doc):
        words = []
        for token in doc:
            if not token.is_punct and not token.is_space:
                words.append({
                    'text': token.text,
                    'lemma': token.lemma_.lower(),
                    'start_char': token.idx,
                    'end_char': token.idx + len(token.text)
                })
        return words

    words1 = extract_words(doc1)
    words2 = extract_words(doc2)

    lemmas1 = [w['lemma'] for w in words1]
    lemmas2 = [w['lemma'] for w in words2]

    matcher = CSequenceMatcher(None, lemmas1, lemmas2)
    raw_blocks = matcher.get_matching_blocks()

    merged_blocks = []
    curr = None

    for block in raw_blocks:
        if block.size == 0:
            continue

        if curr is None:
            curr = {
                'a_start': block.a, 'a_end': block.a + block.size,
                'b_start': block.b, 'b_end': block.b + block.size
            }
        else:
            gap_a = block.a - curr['a_end']
            gap_b = block.b - curr['b_end']

            if 0 <= gap_a <= max_gap and 0 <= gap_b <= max_gap:
                curr['a_end'] = block.a + block.size
                curr['b_end'] = block.b + block.size
            else:
                if (curr['a_end'] - curr['a_start']) >= min_words:
                    merged_blocks.append(curr)
                curr = {
                    'a_start': block.a, 'a_end': block.a + block.size,
                    'b_start': block.b, 'b_end': block.b + block.size
                }

    if curr and (curr['a_end'] - curr['a_start']) >= min_words:
        merged_blocks.append(curr)

    coords1 = []
    coords2 = []

    for i, mb in enumerate(merged_blocks):
        color_pair = COLORS[i % len(COLORS)]

        start_char1 = words1[mb['a_start']]['start_char']
        end_char1 = words1[mb['a_end'] - 1]['end_char']
        coords1.append((start_char1, end_char1, color_pair, i + 1))

        start_char2 = words2[mb['b_start']]['start_char']
        end_char2 = words2[mb['b_end'] - 1]['end_char']
        coords2.append((start_char2, end_char2, color_pair, i + 1))

    # --- ОПТИМИЗИРОВАННАЯ ФУНКЦИЯ ПРИМЕНЕНИЯ ТЕГОВ ---
    def apply_html_safe(text, coords):
        # Сортируем от начала к концу
        coords.sort(key=lambda x: x[0])

        parts = []
        last_idx = 0

        for start_char, end_char, (bg_color, border_color), block_id in coords:
            # 1. Текст ДО совпадения (экранируем)
            parts.append(html.escape(text[last_idx:start_char]))

            # 2. Формируем открывающий тег со стилями
            style = f"background-color: {bg_color}; color: {border_color}; border-bottom: 2px solid {border_color}; font-weight: bold; padding: 2px; border-radius: 3px;"
            tooltip = f"Блок #{block_id}"

            parts.append(f'<span style="{style}" title="{tooltip}">[{block_id}] ')

            # 3. Само совпадение (экранируем текст, но он внутри нашего span)
            parts.append(html.escape(text[start_char:end_char]))

            # 4. Закрывающий тег
            parts.append('</span>')

            last_idx = end_char

        # 5. Добавляем остаток текста после последнего совпадения
        parts.append(html.escape(text[last_idx:]))

        # Склеиваем массив в строку и меняем переносы
        return "".join(parts).replace('\n', '<br>\n')

    # ------------------------------------------------

    html1 = apply_html_safe(text1, coords1)
    html2 = apply_html_safe(text2, coords2)

    return html1, html2
