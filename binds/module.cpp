#include "VectorLabel.hpp"
#include "VectorCostModel.hpp"
#include "Structures.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <node/node.h>

#include "node/tree_indexer.h"
#include "ted/apted_tree_index.h"

namespace py = pybind11;

node::Node<VectorLabel> build_tree(
    const py::array_t<int, py::array::c_style | py::array::forcecast> &parents,
    int tree_id
) {
    auto p_buf = parents.request();

    if (p_buf.ndim != 1) {
        throw std::runtime_error("parents must be a 1D array");
    }

    int size = static_cast<int>(p_buf.shape[0]);
    const int *p_ptr = static_cast<const int *>(p_buf.ptr);

    std::vector<std::vector<int> > children_map(size);
    int root_id = -1;

    for (int i = 0; i < size; ++i) {
        int parent = p_ptr[i];

        if (parent == -1) {
            if (root_id != -1) {
                throw std::runtime_error("parents must contain exactly one root");
            }
            root_id = i;
            continue;
        }

        if (parent < 0 || parent >= size) {
            throw std::runtime_error("parent index is out of bounds");
        }

        children_map[parent].push_back(i);
    }

    if (root_id == -1) {
        throw std::runtime_error("parents must contain a root marked as -1");
    }

    std::function<node::Node<VectorLabel>(int)> build_subtree =
            [&](int id) {
        node::Node current_node(VectorLabel{tree_id, id});

        for (int child_id: children_map[id]) {
            current_node.add_child(build_subtree(child_id));
        }

        return current_node;
    };

    return build_subtree(root_id);
}

double compute_apted_distance(
    const py::array_t<float, py::array::c_style | py::array::forcecast> &vec1,
    const py::array_t<int, py::array::c_style | py::array::forcecast> &parents1,
    const py::array_t<float, py::array::c_style | py::array::forcecast> &vec2,
    const py::array_t<int, py::array::c_style | py::array::forcecast> &parents2
) {
    auto v1_buf = vec1.request();
    auto v2_buf = vec2.request();

    if (v1_buf.ndim != 2 || v2_buf.ndim != 2) {
        throw std::runtime_error("vecs1 and vecs2 must be 2D arrays");
    }

    if (v1_buf.shape[1] != v2_buf.shape[1]) {
        throw std::runtime_error("vecs1 and vecs2 must have the same vector dimension");
    }

    auto p1_buf = parents1.request();
    auto p2_buf = parents2.request();

    if (p1_buf.shape[0] != v1_buf.shape[0]) {
        throw std::runtime_error("parents1 length must match vecs1 rows");
    }

    if (p2_buf.shape[0] != v2_buf.shape[0]) {
        throw std::runtime_error("parents2 length must match vecs2 rows");
    }

    int dim = static_cast<int>(v1_buf.shape[1]);

    const float *ptr1 = static_cast<const float *>(v1_buf.ptr);
    const float *ptr2 = static_cast<const float *>(v2_buf.ptr);

    auto tree1 = build_tree(parents1, 0);
    auto tree2 = build_tree(parents2, 1);

    label::LabelDictionary<VectorLabel> labels;
    VectorCostModel cost_model(labels, ptr1, ptr2, dim);

    node::TreeIndexAPTED t1;
    node::TreeIndexAPTED t2;

    node::index_tree(t1, tree1, labels, cost_model);
    node::index_tree(t2, tree2, labels, cost_model);

    ted::APTEDTreeIndex<VectorCostModel> apted(cost_model);
    return apted.ted(t1, t2);
}

DocumentAnalysisResult analysis_documents(

);

PYBIND11_MODULE(tree_wrapper, m) {
    m.doc() = "APTED tree distance bindings";

    m.def(
        "compute_apted_distance",
        &compute_apted_distance);
}
