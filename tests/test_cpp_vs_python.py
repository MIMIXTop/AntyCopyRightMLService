import json
import dataclasses
import pytest
import numpy as np
from zss import Node

from app.TextAnalysis import text_operations
from app.TextAnalysis.analysis_dataclass import Fragment
from binds import tree_wrapper

def build_zss_tree(vectors: np.ndarray, parents: np.ndarray) -> Node:
    nodes = [Node(vec) for vec in vectors]
    for i, p in enumerate(parents):
        if p != -1:
            nodes[p].addkid(nodes[i])
    return nodes[0]

def generate_mock_data(doc_index: int, title: str, seed: int) -> tuple[Fragment, tree_wrapper.PyFragment] :

    np.random.seed(seed)

    num_trees = 3
    trees = []
    all_vec = []
    all_parents = []
    all_sizes = []

    for _ in range(num_trees):
        num_nodes = 4

        vecs = np.random.rand(num_nodes, 300).astype(np.float32)

        norm = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = np.where(norm > 0, vecs / norm, vecs)

        parents = np.array([-1, 0, 1, 1], dtype=np.int32)
        trees.append(build_zss_tree(vecs, parents))

        all_vec.append(vecs)
        all_parents.append(parents)
        all_sizes.append(num_nodes)

    pyth_frag = Fragment(
        label=f"D{doc_index:02}S01",
        title=title,
        normalized_title=title.lower(),
        doc_index=doc_index,
        section_index=1,
        document_id=f"doc_{doc_index}",
        text="dummy text",
        vector_trees=trees
    )

    cpp_frag = tree_wrapper.PyFragment(
        f"D{doc_index:02}S01",
        title,
        title.lower(),
        f"doc_{doc_index}",
        doc_index,
        1,
        np.vstack(all_vec),
        np.concatenate(all_parents),
        np.array(all_sizes, dtype=np.int32)
    )

    return pyth_frag, cpp_frag

def test_cpp_and_python_produce_identical_metrics():
    text_operations.DEFAULT_TOP_K_CANDIDATES = None

    pyth_f1, cpp_f1 = generate_mock_data(doc_index=1, title="Введение", seed=42)
    pyth_f2, cpp_f2 = generate_mock_data(doc_index=2, title="Введение", seed=43)

    python_comparison = text_operations.compare_tree_lists(pyth_f1.vector_trees, pyth_f2.vector_trees)

    top_k = text_operations.DEFAULT_TOP_K_CANDIDATES if text_operations.DEFAULT_TOP_K_CANDIDATES is not None else -1

    cpp_json_str = tree_wrapper.analyze_documents_opt(
        [cpp_f1, cpp_f2],
        1,
        False,
        [],
        top_k
    )

    cpp_result = json.loads(cpp_json_str)

    cpp_comparison = cpp_result["section_summaries"][0]["best_pair"]["comparison"]

    assert cpp_comparison["distance"] == pytest.approx(python_comparison.distance, rel=1e-5), \
        f"Distance mismatch! C++: {cpp_comparison['distance']}, Python: {python_comparison.distance}"

    assert cpp_comparison["similarity"] == pytest.approx(python_comparison.similarity, rel=1e-5), \
        f"Similarity mismatch! C++: {cpp_comparison['similarity']}, Python: {python_comparison.similarity}"

    assert cpp_comparison["best_similarity"] == pytest.approx(python_comparison.best_similarity, rel=1e-5), \
        f"Best Similarity mismatch!"

    assert cpp_comparison["best_left_sentence"] == python_comparison.best_left_sentence, \
        f"Best Left Sentence mismatch!"

    assert cpp_comparison["best_right_sentence"] == python_comparison.best_right_sentence, \
        f"Best Right Sentence mismatch!"