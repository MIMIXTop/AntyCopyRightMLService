from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from heapq import nlargest
from itertools import combinations
import os
from statistics import fmean
import time
from functools import wraps

import numpy as np
from zss import Node
from spacy.tokens import Doc

try:
    from binds import tree_wrapper
except ImportError:
    tree_wrapper = None

from app.RequestModels.requests import DocumentRequest
from app.TextAnalysis.analysis_dataclass import (
    DocumentComparison,
    DocumentInfo,
    DocumentPairSummary,
    Fragment,
    OverallSummary,
    SectionPairComparison,
    SectionSummary,
    TreeMetadata,
)
from app.TextAnalysis import vector_tree_distance
from app.TextAnalysis.vector_tree_distance import default_model_loaded, tree_to_arrays

DEFAULT_TOP_K_CANDIDATES = 3
TITLE_ALIASES = {
    "анализ исходных данных и постановка задачи": "анализ исходных данных и постановка задач",
    "проектирование приложения": "проектирование программы",
    "проектирование": "проектирование программы",
}

def doc_to_pyfragment_data(doc: Doc) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_vectors = []
    all_parents = []
    tree_sizes = []

    for sent in doc.sents:
        if not sent.text.strip():
            continue

        sent_tokens = []
        sent_parents = []

        def visit(token, parent_idx):
            curr_ind = len(sent_tokens)
            sent_tokens.append(token)
            sent_parents.append(parent_idx)

            for child in sorted(token.children, key=lambda c: c.i):
                if child.pos_ != "PUNCT":
                    visit(child, curr_ind)

        visit(sent.root, -1)

        if not sent_tokens:
            continue

        vecs = np.array([t.vector for t in sent_tokens], dtype=np.float32)
        all_vectors.append(vecs)
        all_parents.append(np.array(sent_parents, dtype=np.int32))
        tree_sizes.append(len(sent_tokens))

    if not all_vectors:
        return (
            np.empty((0, 300), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32)
        )

    stacked_vecs = np.vstack(all_vectors)

    norms = np.linalg.norm(stacked_vecs, axis=1, keepdims=True)
    np.divide(stacked_vecs, norms, out=stacked_vecs, where=norms > 0)

    concat_parent = np.concatenate(all_parents)
    sizes_array = np.array(tree_sizes, dtype=np.int32)

    return stacked_vecs, concat_parent, sizes_array
def normalize_title(title: str, strict_titles: bool = False) -> str:
    normalized = " ".join(title.strip().lower().split())
    if strict_titles:
        return normalized
    return TITLE_ALIASES.get(normalized, normalized)


def build_pyfragment_fast(
        documents: list[DocumentRequest],
        strict_title: bool = False,
        only_titles: set[str] | None = None,
        document_limit: int | None = 7,
        jobs: int = 0
) -> list[tree_wrapper.PyFragment]:
    raw_fragments: list[tuple[int, int, str, str, str, str]] = []
    source_documents = documents[:document_limit] if document_limit is not None else documents

    for doc_index, document in enumerate(source_documents, start=1):
        for section_index, section in enumerate(document.text, start=1):
            title = section.title.strip()
            norm_title = normalize_title(title, strict_title)
            if only_titles is not None and norm_title not in only_titles:
                continue

            raw_fragments.append(
                (doc_index, section_index, document.id, title, norm_title, section.text)
            )

    if not raw_fragments:
        return []

    worker_count = hardware_worker_count(jobs)

    docs = list(
        default_model_loaded.pipe(
            (fragment[5] for fragment in raw_fragments),
            batch_size=32,
            n_process=worker_count
        )
    )

    py_fragments: list[tree_wrapper.PyFragment] = []

    for raw_fragment, doc in zip(raw_fragments, docs):
        doc_index, section_index, document_id, title, norm_title, text = raw_fragment

        vecs, parents, sizes = doc_to_pyfragment_data(doc)

        py_fragments.append(
            tree_wrapper.PyFragment(
                f"D{doc_index:02}S{section_index:02}",
                title,
                norm_title,
                document_id,
                doc_index,
                section_index,
                vecs,
                parents,
                sizes
            )
        )

    return py_fragments


def hardware_worker_count(jobs: int | None = None) -> int:
    if jobs is None or jobs <= 0:
        return max(1, os.process_cpu_count() or 1)
    return max(1, jobs)


def similarity_band(value: float) -> str:
    if value >= 0.80:
        return "очень высокая"
    if value >= 0.65:
        return "высокая"
    if value >= 0.50:
        return "умеренная"
    if value >= 0.35:
        return "пониженная"
    return "низкая"


def describe_section(summary: SectionSummary) -> str:
    if summary.similarity >= 0.75:
        verdict = "раздел очень однородный"
    elif summary.similarity >= 0.60:
        verdict = "раздел достаточно однородный"
    elif summary.similarity >= 0.45:
        verdict = "раздел средней однородности"
    else:
        verdict = "раздел заметно неоднородный"

    return (
        f"{verdict}. "
        f"Векторно-структурная близость {similarity_band(summary.similarity)}."
    )


def describe_overall(summary: OverallSummary) -> str:
    if summary.similarity >= 0.70:
        verdict = "Корпус в целом достаточно однороден по разделам."
    elif summary.similarity >= 0.55:
        verdict = "Корпус показывает среднюю однородность по разделам."
    elif summary.similarity >= 0.40:
        verdict = "Корпус заметно различается между документами по разделам."
    else:
        verdict = "Корпус сильно неоднороден по разделам."

    return (
        f"{verdict} Наиболее однородный раздел: {summary.most_homogeneous_section.title!r}. "
        f"Наиболее вариативный раздел: {summary.most_diverse_section.title!r}."
    )


def build_fragments(
        documents: list[DocumentRequest],
        strict_titles: bool = False,
        only_titles: set[str] | None = None,
        document_limit: int | None = 7,
) -> list[Fragment]:
    raw_fragments: list[tuple[int, int, str, str, str, str]] = []

    source_documents = documents[:document_limit] if document_limit is not None else documents

    for doc_index, document in enumerate(source_documents, start=1):
        for section_index, section in enumerate(document.text, start=1):
            title = section.title.strip()
            normalized_title = normalize_title(title, strict_titles)
            if only_titles is not None and normalized_title not in only_titles:
                continue

            raw_fragments.append(
                (
                    doc_index,
                    section_index,
                    document.id,
                    title,
                    normalized_title,
                    section.text,
                )
            )

    if not raw_fragments:
        return []

    docs = list(default_model_loaded.pipe(fragment[5] for fragment in raw_fragments))
    fragments: list[Fragment] = []

    for raw_fragment, doc in zip(raw_fragments, docs, strict=False):
        doc_index, section_index, document_id, title, normalized_title, text = raw_fragment
        fragments.append(
            Fragment(
                label=f"D{doc_index:02}S{section_index:02}",
                title=title,
                normalized_title=normalized_title,
                doc_index=doc_index,
                section_index=section_index,
                document_id=document_id,
                text=text,
                vector_trees=vector_tree_distance.doc_to_sentence_trees(doc),
            )
        )

    return fragments


def build_document_infos(fragments: list[Fragment]) -> list[DocumentInfo]:
    by_doc: dict[int, DocumentInfo] = {}

    for fragment in fragments:
        current = by_doc.get(fragment.doc_index)
        if current is None:
            by_doc[fragment.doc_index] = DocumentInfo(
                doc_index=fragment.doc_index,
                document_id=fragment.document_id,
                fragment_count=1,
            )
            continue

        by_doc[fragment.doc_index] = DocumentInfo(
            doc_index=current.doc_index,
            document_id=current.document_id,
            fragment_count=current.fragment_count + 1,
        )

    return [by_doc[index] for index in sorted(by_doc)]


def group_fragments_by_title(fragments: list[Fragment]) -> dict[str, list[Fragment]]:
    grouped: dict[str, list[Fragment]] = defaultdict(list)
    for fragment in fragments:
        grouped[fragment.normalized_title].append(fragment)
    return dict(grouped)


def build_tree_metadata(trees: list[Node]) -> list[TreeMetadata]:
    metadata: list[TreeMetadata] = []

    for tree in trees:
        root_vector = np.asarray(tree.label, dtype=np.float64)
        metadata.append(
            TreeMetadata(
                root_vector=root_vector,
                root_norm=float(np.linalg.norm(root_vector)),
                size=vector_tree_distance.tree_size(tree),
            )
        )

    return metadata


def cheap_candidate_score(left_meta: TreeMetadata, right_meta: TreeMetadata) -> float:
    if left_meta.root_norm == 0.0 or right_meta.root_norm == 0.0:
        root_similarity = 0.0
    else:
        cos_sim = float(
            np.dot(left_meta.root_vector, right_meta.root_vector)
            / (left_meta.root_norm * right_meta.root_norm)
        )
        root_similarity = max(0.0, min(1.0, cos_sim))

    max_size = max(left_meta.size, right_meta.size)
    size_similarity = 1.0 if max_size == 0 else min(left_meta.size, right_meta.size) / max_size
    return 0.85 * root_similarity + 0.15 * size_similarity


def select_candidate_pairs(
        left_meta: list[TreeMetadata],
        right_meta: list[TreeMetadata],
        top_k: int | None,
) -> set[tuple[int, int]]:
    if not left_meta or not right_meta:
        return set()

    if top_k is None or top_k <= 0:
        return {
            (left_index, right_index)
            for left_index in range(len(left_meta))
            for right_index in range(len(right_meta))
        }

    left_width = min(top_k, len(right_meta))
    right_width = min(top_k, len(left_meta))
    if left_width == len(right_meta) and right_width == len(left_meta):
        return {
            (left_index, right_index)
            for left_index in range(len(left_meta))
            for right_index in range(len(right_meta))
        }

    candidate_pairs: set[tuple[int, int]] = set()

    for left_index, left_item in enumerate(left_meta):
        best_rights = nlargest(
            left_width,
            range(len(right_meta)),
            key=lambda right_index: cheap_candidate_score(left_item, right_meta[right_index]),
        )
        for right_index in best_rights:
            candidate_pairs.add((left_index, right_index))

    for right_index, right_item in enumerate(right_meta):
        best_lefts = nlargest(
            right_width,
            range(len(left_meta)),
            key=lambda left_index: cheap_candidate_score(left_meta[left_index], right_item),
        )
        for left_index in best_lefts:
            candidate_pairs.add((left_index, right_index))

    return candidate_pairs


def compare_tree_lists(left_trees: list[Node], right_trees: list[Node]) -> DocumentComparison:
    if not left_trees or not right_trees:
        return DocumentComparison(
            distance=0.0,
            similarity=0.0,
            best_left_sentence=0,
            best_right_sentence=0,
            best_similarity=0.0,
        )

    left_meta = build_tree_metadata(left_trees)
    right_meta = build_tree_metadata(right_trees)
    candidate_pairs = select_candidate_pairs(left_meta, right_meta, DEFAULT_TOP_K_CANDIDATES)

    comparison_cache: dict[tuple[int, int], object] = {}
    row_candidates: dict[int, list[int]] = defaultdict(list)
    col_candidates: dict[int, list[int]] = defaultdict(list)

    for left_index, right_index in sorted(candidate_pairs):
        row_candidates[left_index].append(right_index)
        col_candidates[right_index].append(left_index)

    def get_comparison(left_index: int, right_index: int) -> object:
        key = (left_index, right_index)
        if key not in comparison_cache:
            comparison_cache[key] = vector_tree_distance.compare_trees(
                left_trees[left_index],
                right_trees[right_index],
            )
        return comparison_cache[key]

    left_matches: list[tuple[int, int, object]] = []
    for left_index in range(len(left_trees)):
        candidates = row_candidates.get(left_index) or list(range(len(right_trees)))
        best_right_index = max(
            candidates,
            key=lambda right_index: get_comparison(left_index, right_index).similarity,
        )
        left_matches.append((left_index, best_right_index, get_comparison(left_index, best_right_index)))

    right_matches: list[tuple[int, int, object]] = []
    for right_index in range(len(right_trees)):
        candidates = col_candidates.get(right_index) or list(range(len(left_trees)))
        best_left_index = max(
            candidates,
            key=lambda left_index: get_comparison(left_index, right_index).similarity,
        )
        right_matches.append((best_left_index, right_index, get_comparison(best_left_index, right_index)))

    all_matches = left_matches + right_matches
    best_match = max(all_matches, key=lambda item: item[2].similarity)

    return DocumentComparison(
        distance=fmean(item[2].distance for item in all_matches),
        similarity=fmean(item[2].similarity for item in all_matches),
        best_left_sentence=best_match[0] + 1,
        best_right_sentence=best_match[1] + 1,
        best_similarity=best_match[2].similarity,
    )


def compare_fragment_pair(pair: tuple[Fragment, Fragment]) -> SectionPairComparison:
    left, right = pair
    return SectionPairComparison(
        left=left,
        right=right,
        comparison=compare_tree_lists(left.vector_trees, right.vector_trees),
    )


def compare_section_groups(
        section_groups: dict[str, list[Fragment]],
        max_workers: int,
) -> dict[str, list[SectionPairComparison]]:
    results = []

    all_pairs = [
        pair
        for fragments in section_groups.values()
        for pair in combinations(fragments, 2)
    ]

    if max_workers <= 1 or len(all_pairs) < 2:
        results = [compare_fragment_pair(pair) for pair in all_pairs]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(compare_fragment_pair, all_pairs))

    grouped_results: dict[str, list[SectionPairComparison]] = defaultdict(list)
    for result in results:
        grouped_results[result.left.normalized_title].append(result)

    return dict(grouped_results)


def total_sentence_pairs(fragments: list[Fragment]) -> int:
    return sum(
        len(left.vector_trees) * len(right.vector_trees)
        for left, right in combinations(fragments, 2)
    )


def build_section_summary(
        title: str,
        fragments: list[Fragment],
        results: list[SectionPairComparison],
) -> SectionSummary:
    if not results:
        raise ValueError(f"Section {title!r} does not contain comparable fragment pairs.")

    return SectionSummary(
        title=title,
        source_titles=tuple(sorted({fragment.title for fragment in fragments})),
        fragment_count=len(fragments),
        pair_count=len(results),
        total_sentence_pairs=total_sentence_pairs(fragments),
        similarity=fmean(result.comparison.similarity for result in results),
        distance=fmean(result.comparison.distance for result in results),
        best_pair=max(results, key=lambda result: result.comparison.similarity),
        worst_pair=min(results, key=lambda result: result.comparison.similarity),
    )


def build_overall_summary(section_summaries: list[SectionSummary]) -> OverallSummary:
    if not section_summaries:
        raise ValueError("No comparable sections were found.")

    return OverallSummary(
        section_count=len(section_summaries),
        fragment_count=sum(summary.fragment_count for summary in section_summaries),
        pair_count=sum(summary.pair_count for summary in section_summaries),
        total_sentence_pairs=sum(summary.total_sentence_pairs for summary in section_summaries),
        similarity=fmean(summary.similarity for summary in section_summaries),
        distance=fmean(summary.distance for summary in section_summaries),
        most_homogeneous_section=max(section_summaries, key=lambda summary: summary.similarity),
        most_diverse_section=min(section_summaries, key=lambda summary: summary.similarity),
    )


def build_document_pair_summaries(
        section_results: dict[str, list[SectionPairComparison]],
) -> list[DocumentPairSummary]:
    grouped: dict[tuple[int, int], list[SectionPairComparison]] = defaultdict(list)

    for results in section_results.values():
        for result in results:
            key = (result.left.doc_index, result.right.doc_index)
            grouped[key].append(result)

    summaries: list[DocumentPairSummary] = []
    for key in sorted(grouped):
        pair_results = grouped[key]
        left_doc_index, right_doc_index = key
        first = pair_results[0]
        summaries.append(
            DocumentPairSummary(
                left_doc_index=left_doc_index,
                right_doc_index=right_doc_index,
                left_document_id=first.left.document_id,
                right_document_id=first.right.document_id,
                section_count=len(pair_results),
                total_sentence_pairs=sum(
                    len(result.left.vector_trees) * len(result.right.vector_trees)
                    for result in pair_results
                ),
                similarity=fmean(result.comparison.similarity for result in pair_results),
                distance=fmean(result.comparison.distance for result in pair_results),
                best_section=max(pair_results, key=lambda result: result.comparison.similarity),
                worst_section=min(pair_results, key=lambda result: result.comparison.similarity),
                sections=tuple(
                    sorted(
                        pair_results,
                        key=lambda result: (
                            result.left.normalized_title,
                            result.left.section_index,
                            result.right.section_index,
                        ),
                    )
                ),
            )
        )

    return summaries


def section_pair_to_dict(result: SectionPairComparison) -> dict[str, object]:
    return {
        "left": {
            "label": result.left.label,
            "document_id": result.left.document_id,
            "doc_index": result.left.doc_index,
            "section_index": result.left.section_index,
            "title": result.left.title,
            "normalized_title": result.left.normalized_title,
        },
        "right": {
            "label": result.right.label,
            "document_id": result.right.document_id,
            "doc_index": result.right.doc_index,
            "section_index": result.right.section_index,
            "title": result.right.title,
            "normalized_title": result.right.normalized_title,
        },
        "comparison": asdict(result.comparison),
    }


def section_summary_to_dict(summary: SectionSummary) -> dict[str, object]:
    return {
        "title": summary.title,
        "source_titles": list(summary.source_titles),
        "fragment_count": summary.fragment_count,
        "pair_count": summary.pair_count,
        "total_sentence_pairs": summary.total_sentence_pairs,
        "similarity": summary.similarity,
        "distance": summary.distance,
        "description": describe_section(summary),
        "best_pair": section_pair_to_dict(summary.best_pair),
        "worst_pair": section_pair_to_dict(summary.worst_pair),
    }


def document_pair_summary_to_dict(summary: DocumentPairSummary) -> dict[str, object]:
    return {
        "left_doc_index": summary.left_doc_index,
        "right_doc_index": summary.right_doc_index,
        "left_document_id": summary.left_document_id,
        "right_document_id": summary.right_document_id,
        "section_count": summary.section_count,
        "total_sentence_pairs": summary.total_sentence_pairs,
        "similarity": summary.similarity,
        "distance": summary.distance,
        "best_section": section_pair_to_dict(summary.best_section),
        "worst_section": section_pair_to_dict(summary.worst_section),
        "sections": [section_pair_to_dict(section) for section in summary.sections],
    }


def overall_summary_to_dict(summary: OverallSummary) -> dict[str, object]:
    return {
        "section_count": summary.section_count,
        "fragment_count": summary.fragment_count,
        "pair_count": summary.pair_count,
        "total_sentence_pairs": summary.total_sentence_pairs,
        "similarity": summary.similarity,
        "distance": summary.distance,
        "description": describe_overall(summary),
        "most_homogeneous_section": section_summary_to_dict(summary.most_homogeneous_section),
        "most_diverse_section": section_summary_to_dict(summary.most_diverse_section),
    }


def analyze_documents(
        documents: list[DocumentRequest],
        strict_titles: bool = False,
        titles: list[str] | None = None,
        document_limit: int | None = 7,
        jobs: int = 0,
) -> dict[str, object]:
    selected_titles = None
    if titles:
        selected_titles = {normalize_title(title, strict_titles) for title in titles}
    fragments = build_fragments(
        documents=documents,
        strict_titles=strict_titles,
        only_titles=selected_titles,
        document_limit=document_limit,
    )
    if not fragments:
        return {
            "documents": len(documents),
            "source_documents": len(documents[:document_limit]) if document_limit is not None else len(documents),
            "fragments": 0,
            "sections": 0,
            "comparable_sections": 0,
            "document_inventory": [],
            "section_inventory": [],
            "skipped_sections": [],
            "section_summaries": [],
            "document_pair_summaries": [],
            "overall_summary": None,
            "message": "Не найдено разделов для анализа.",
        }

    document_infos = build_document_infos(fragments)
    section_groups = group_fragments_by_title(fragments)
    comparable_sections = {
        title: group
        for title, group in section_groups.items()
        if len(group) >= 2
    }
    skipped_sections = {
        title: group
        for title, group in section_groups.items()
        if len(group) < 2
    }

    response: dict[str, object] = {
        "documents": len(document_infos),
        "source_documents": len(documents[:document_limit]) if document_limit is not None else len(documents),
        "fragments": len(fragments),
        "sections": len(section_groups),
        "comparable_sections": len(comparable_sections),
        "top_k_candidates": DEFAULT_TOP_K_CANDIDATES,
        "document_limit": document_limit,
        "worker_count": hardware_worker_count(jobs),
        "document_inventory": [asdict(info) for info in document_infos],
        "section_inventory": [
            {
                "title": title,
                "documents": len(group),
                "sentence_count": sum(len(fragment.vector_trees) for fragment in group),
                "source_titles": sorted({fragment.title for fragment in group}),
            }
            for title, group in sorted(section_groups.items())
        ],
        "skipped_sections": [
            {
                "title": title,
                "label": group[0].label,
                "document_id": group[0].document_id,
            }
            for title, group in sorted(skipped_sections.items())
        ],
    }

    if not comparable_sections:
        response.update(
            {
                "section_summaries": [],
                "document_pair_summaries": [],
                "overall_summary": None,
                "message": "Недостаточно повторяющихся разделов для попарного сравнения.",
            }
        )
        return response

    max_workers = hardware_worker_count(jobs)
    section_results = compare_section_groups(comparable_sections, max_workers=max_workers)
    section_summaries = [
        build_section_summary(title, comparable_sections[title], section_results.get(title, []))
        for title in sorted(comparable_sections)
    ]
    document_pair_summaries = build_document_pair_summaries(section_results)
    overall_summary = build_overall_summary(section_summaries)

    response.update(
        {
            "section_summaries": [section_summary_to_dict(summary) for summary in section_summaries],
            "document_pair_summaries": [
                document_pair_summary_to_dict(summary)
                for summary in document_pair_summaries
            ],
            "overall_summary": overall_summary_to_dict(overall_summary),
            "message": "Анализ завершен.",
        }
    )
    return response

import sys

def analyze_documents_fast(
        documents: list[DocumentRequest],
        strict_titles: bool = False,
        titles: list[str] | None = None,
        document_limit: int | None = 7,
        jobs: int = 0,
) -> str:
    selected_titles = None
    if titles:
        selected_titles = {normalize_title(title, strict_titles) for title in titles}

    py_fragments = build_pyfragment_fast(
        documents=documents,
        strict_title=strict_titles,
        only_titles=selected_titles,
        document_limit=document_limit,
        jobs=jobs
    )

    if not py_fragments:
        return json.dumps({
            "documents": len(documents),
            "source_documents": len(documents[:document_limit]) if document_limit is not None else len(documents),
            "fragments": 0,
            "sections": 0,
            "comparable_sections": 0,
            "document_inventory": [],
            "section_inventory": [],
            "skipped_sections": [],
            "section_summaries": [],
            "document_pair_summaries": [],
            "overall_summary": None,
            "message": "Не найдено разделов для анализа.",
        }, ensure_ascii=False)

    top_k = DEFAULT_TOP_K_CANDIDATES if DEFAULT_TOP_K_CANDIDATES is not None else -1

    json_result_str = str('')
    try:

        json_result_str = tree_wrapper.analyze_documents_opt(
            py_fragments,
            hardware_worker_count(jobs),
            strict_titles,
            list(selected_titles) if selected_titles else [],
            top_k
        )
    except OSError as err:
        print("OS error:", err)
    except ValueError:
        print("Could not convert data to an integer.")
    except Exception as err:
        print(f"Unexpected {err=}, {type(err)=}")

    return json_result_str
