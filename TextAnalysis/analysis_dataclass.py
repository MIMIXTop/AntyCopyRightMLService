from dataclasses import dataclass
from zss import Node

import numpy as np

@dataclass(frozen=True)
class Fragment:
    label: str
    title: str
    normalized_title: str
    doc_index: int
    section_index: int
    document_id: str
    text: str
    vector_trees: list[Node]


@dataclass(frozen=True)
class DocumentInfo:
    doc_index: int
    document_id: str
    fragment_count: int


@dataclass(frozen=True)
class DocumentComparison:
    distance: float
    similarity: float
    best_left_sentence: int
    best_right_sentence: int
    best_similarity: float


@dataclass(frozen=True)
class SectionPairComparison:
    left: Fragment
    right: Fragment
    comparison: DocumentComparison


@dataclass(frozen=True)
class SectionSummary:
    title: str
    source_titles: tuple[str, ...]
    fragment_count: int
    pair_count: int
    total_sentence_pairs: int
    similarity: float
    distance: float
    best_pair: SectionPairComparison
    worst_pair: SectionPairComparison


@dataclass(frozen=True)
class OverallSummary:
    section_count: int
    fragment_count: int
    pair_count: int
    total_sentence_pairs: int
    similarity: float
    distance: float
    most_homogeneous_section: SectionSummary
    most_diverse_section: SectionSummary


@dataclass(frozen=True)
class DocumentPairSummary:
    left_doc_index: int
    right_doc_index: int
    left_document_id: str
    right_document_id: str
    section_count: int
    total_sentence_pairs: int
    similarity: float
    distance: float
    best_section: SectionPairComparison
    worst_section: SectionPairComparison
    sections: tuple[SectionPairComparison, ...]


@dataclass(frozen=True)
class TreeMetadata:
    root_vector: np.ndarray
    root_norm: float
    size: int