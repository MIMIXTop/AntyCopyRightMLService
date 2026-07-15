#pragma once

struct VectorLabel {
    int tree_id;
    int node_id;

    unsigned int get_type() const {
        return 0;
    }

    bool operator==(const VectorLabel& other) const {
        return tree_id == other.tree_id && node_id == other.node_id;
    }
};