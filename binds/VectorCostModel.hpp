#pragma once
#include "VectorLabel.hpp"

#include <vector>
#include <functional>

template<>
struct std::hash<VectorLabel> {
    size_t operator()(const VectorLabel &label) const noexcept {
        size_t h1 = std::hash<int>{}(label.tree_id);
        size_t h2 = std::hash<int>{}(label.node_id);
        return h1 ^ (h2 << 1);
    }
};

#include "label/label_dictionary.h"

class VectorCostModel {
public:
    VectorCostModel(
        const label::LabelDictionary<VectorLabel> &labels,
        const float *vecs1,
        const float *vecs2,
        int dim
    );

    [[nodiscard]] float del(int) const {
        return 1.0f;
    }

    [[nodiscard]] float ins(int) const {
        return 1.0f;
    }

    [[nodiscard]] double ren(int label_id_1, int label_id_2) const;

private:
    const label::LabelDictionary<VectorLabel> &labels_;
    const float *vecs1_;
    const float *vecs2_;
    const int dim_;
};

