#pragma once

#include "Structures.hpp"
#include "VectorLabel.hpp"

#include <vector>
#include <string>
#include <node/node.h>

using SectionGroup = std::unordered_map<std::string_view, std::vector<const NativeFragment *>>;
using SectionComparisonGroup = std::unordered_map<std::string_view, std::vector<SectionPairComparison>>;

std::string analyze_documents(
    std::vector<PyFragment> pyFragments,
    int workerCount,
    bool strictTitles,
    std::vector<std::string> selectedTitles,
    int top_k
);

double compute_apted_prebuild(
    std::span<const float> v1, const node::Node<VectorLabel> &tree1,
    std::span<const float> v2, const node::Node<VectorLabel> &tree2,
    int dim
) ;

std::span<const float> get_tree_vectors(const NativeFragment *fragment, int tree_idx, int dim = 300);

std::span<const int> get_tree_parents(const NativeFragment *fragment, int tree_idx);

SectionGroup group_fragments_by_title(std::span<NativeFragment> fragments);

SectionComparisonGroup compare_section_groups(SectionGroup groups, size_t worker_size, int top_k);

SectionPairComparison compare_fragment_pair(const NativeFragment *frag1, const NativeFragment *frag2, int top_k);

DocumentComparison compare_tree_list(const NativeFragment* left_tree,const NativeFragment* right_tree, int top_k);

node::Node<VectorLabel> build_tree_internal(std::span<const int> parents, int tree_id);

double compute_apted_distance_internal(
    std::span<const float> v1, std::span<const int> p1,
    std::span<const float> v2, std::span<const int> p2,
    int dim
);

std::vector<TreeMetaData> build_tree_metadata_cpp(const NativeFragment *fragment, int dim = 300);

double cheap_candidate_score(const TreeMetaData& left, const TreeMetaData& right);

std::vector<std::pair<int, int>> select_candidate_pairs_cpp(const std::span<TreeMetaData> left_meta, const std::span<TreeMetaData> right_meta, int top_k);