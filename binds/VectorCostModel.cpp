#include "VectorCostModel.hpp"

VectorCostModel::VectorCostModel(const label::LabelDictionary<VectorLabel> &labels, const float *vecs1, const float *vecs2, int dim) :
    labels_(labels), vecs1_(vecs1), vecs2_(vecs2), dim_(dim)
{

}

double VectorCostModel::ren(int label_id_1, int label_id_2) const {
    const VectorLabel &left = labels_.get(label_id_1);
    const VectorLabel &right = labels_.get(label_id_2);

    const float *left_vec = left.tree_id == 0
                                    ? vecs1_ + left.node_id * dim_
                                    : vecs2_ + left.node_id * dim_;

    const float *right_vec = right.tree_id == 0
                                 ? vecs1_ + right.node_id * dim_
                                 : vecs2_ + right.node_id * dim_;

    double dot = 0.0;

    for (int i = 0; i < dim_; ++i) {
        dot += left_vec[i] * right_vec[i];
    }

    dot = std::max(-1.0, std::min(1.0, dot));
    return std::max(0.0, 1.0 - dot);
}
