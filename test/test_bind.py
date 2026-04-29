import pytest
import numpy as np

from binds import tree_wrapper


def test_same_single_node_distance_is_zero():
    vectors = np.array([[1.0, 0.0]], dtype=np.float32)
    parents = np.array([-1], dtype=np.int32)

    distance = tree_wrapper.compute_apted_distance(
        vectors,
        parents,
        vectors,
        parents,
    )

    assert distance == pytest.approx(0.0)


def test_orthogonal_single_node_rename_cost_is_one():
    left_vectors = np.array([[1.0, 0.0]], dtype=np.float32)
    right_vectors = np.array([[0.0, 1.0]], dtype=np.float32)
    parents = np.array([-1], dtype=np.int32)

    distance = tree_wrapper.compute_apted_distance(
        left_vectors,
        parents,
        right_vectors,
        parents,
    )

    assert distance == pytest.approx(1.0)


def test_one_child_insert_cost_is_one():
    left_vectors = np.array([[1.0, 0.0]], dtype=np.float32)
    left_parents = np.array([-1], dtype=np.int32)

    right_vectors = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    right_parents = np.array([-1, 0], dtype=np.int32)

    distance = tree_wrapper.compute_apted_distance(
        left_vectors,
        left_parents,
        right_vectors,
        right_parents,
    )

    assert distance == pytest.approx(1.0)


def test_invalid_parent_index_is_rejected():
    vectors = np.array([[1.0, 0.0]], dtype=np.float32)
    parents = np.array([3], dtype=np.int32)

    with pytest.raises(RuntimeError, match="parent index is out of bounds"):
        tree_wrapper.compute_apted_distance(
            vectors,
            parents,
            vectors,
            parents,
        )
