from __future__ import annotations

from dataclasses import dataclass

from functools import lru_cache
import numpy as np
import spacy
from spacy.language import Language
from spacy.tokens import Doc, Token
from zss import Node, distance


try:
    from binds import tree_wrapper
except ImportError:
    tree_wrapper = None


DEFAULT_MODEL = "ru_core_news_sm"


@dataclass(frozen=True)
class TreeDistanceResult:
    distance: float
    similarity: float
    left_size: int
    right_size: int


@lru_cache(maxsize=2)
def load_pipeline(model_name: str, exclude=None) -> Language:
    if exclude is None:
        exclude = ["ner", "lemmatizer", "attribute_ruler"]
    try:
        return spacy.load(
            model_name,
            exclude= exclude
        )
    except OSError as error:    
        raise RuntimeError(
            f"Не удалось загрузить модель spaCy '{model_name}'. "
            f"Установите ее командой: python -m spacy download {model_name}"
        ) from error

default_model_loaded = load_pipeline(DEFAULT_MODEL)

def token_vector(token: Token) -> np.ndarray:
    vec = np.asarray(token.vector, dtype=np.float64)
    norm = np.linalg.norm(vec)

    if norm > 0:
        return vec / norm
    return vec


def spacy_to_vector_tree(token: Token) -> Node:
    node = Node(token_vector(token))

    for child in sorted(token.children, key=lambda child_token: child_token.i):
        if child.pos_ != "PUNCT":
            node.addkid(spacy_to_vector_tree(child))

    return node


def doc_to_sentence_trees(doc: Doc) -> list[Node]:
    return [
        spacy_to_vector_tree(sentence.root)
        for sentence in doc.sents
        if sentence.text.strip()
    ]


def get_children(node: Node) -> list[Node]:
    return node.children


def insert_cost(node: Node) -> float:
    return 1.0


def remove_cost(node: Node) -> float:
    return 1.0


def update_cost(node1: Node, node2: Node) -> float:
    vec1 = node1.label
    vec2 = node2.label

    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    cos_sim = float(np.dot(vec1, vec2) / (norm1 * norm2))
    cos_sim = min(1.0, max(-1.0, cos_sim))
    return max(0.0, 1.0 - cos_sim)


def tree_size(tree: Node) -> int:
    return 1 + sum(tree_size(child) for child in tree.children)

def tree_to_arrays(tree: Node) -> tuple[np.ndarray, np.ndarray]:
    vectors: list[np.ndarray] = []
    parents: list[int] = []

    def visit(node: Node, parent_index: int) -> None:
        current_index = len(vectors)
        vectors.append(np.asarray(node.label, dtype=np.float32))
        parents.append(parent_index)

        for child in node.children:
            visit(child, current_index)

    visit(tree, -1)

    return (
        np.vstack(vectors).astype(np.float32, copy=False),
        np.asarray(parents, dtype=np.int32)
    )

def compare_trees(left_tree: Node, right_tree: Node) -> TreeDistanceResult:
    if tree_wrapper is not None and hasattr(tree_wrapper, "compute_apted_distance"):
        left_vec, left_parent = tree_to_arrays(left_tree)
        right_vec, right_parent = tree_to_arrays(right_tree)

        dist = float(
            tree_wrapper.compute_apted_distance(
                left_vec,
                left_parent,
                right_vec,
                right_parent,
            )
        )

    else:
        dist = float(
            distance(
                left_tree,
                right_tree,
                get_children,
                insert_cost,
                remove_cost,
                update_cost,
            )
        )
    left_size = tree_size(left_tree)
    right_size = tree_size(right_tree)
    max_size = max(left_size, right_size)
    similarity = 1.0 - dist / max_size if max_size else 1.0

    return TreeDistanceResult(
        distance=dist,
        similarity=max(0.0, similarity),
        left_size=left_size,
        right_size=right_size,
    )
