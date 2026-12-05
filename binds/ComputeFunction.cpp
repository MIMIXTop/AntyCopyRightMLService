#include "ComputeFunction.hpp"
#include "Structures.hpp"

#include <nlohmann/json.hpp>

#include <unordered_map>
#include <execution>
#include <ranges>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <future>

#include "VectorCostModel.hpp"
#include "node/tree_indexer.h"
#include "ted/apted_tree_index.h"

using json = nlohmann::json;

namespace {
    json serialize_fragment(const NativeFragment* fr) {
        return {
            {"label", fr->label},
            {"document_id", fr->document_id},
            {"doc_index",fr->doc_index},
            {"section_index",fr->section_index},
            {"title",fr->title},
            {"normalized_title",fr->normalized_title},
        };
    }

    json serialize_pair(const SectionPairComparison& pair) {
        return {
            {"left", serialize_fragment(pair.left)},
            {"right", serialize_fragment(pair.right)},
            {"comparison", {
                {"distance", pair.comp.distance},
                {"similarity", pair.comp.similarity},
                {"best_left_sentence", pair.comp.best_left_sentence},
                {"best_right_sentence", pair.comp.best_right_sentence},
                {"best_similarity", pair.comp.best_similarity}
            }}
        };
    }
}

SectionGroup
group_fragments_by_title(const std::span<NativeFragment> fragments) {
    SectionGroup grouped;

    grouped.reserve(fragments.size());

    std::ranges::for_each(fragments, [&](auto &fragment) {
        grouped[fragment.normalized_title].push_back(&fragment);
    });

    return grouped;
}

SectionComparisonGroup compare_section_groups(SectionGroup groups, size_t worker_size, int top_k) {
    SectionComparisonGroup comparisons;

    std::vector<std::pair<const NativeFragment *, const NativeFragment *>> all_pairs;

    for (auto &value: groups | std::views::values) {
        // for (int i = 0; i < value.size(); i++) {
        //     for (int j = i + 1; j < value.size(); j++) {
        //         all_pairs.emplace_back(value[i], value[j]);
        //     }
        // }

        all_pairs.append_range(std::views::cartesian_product(value, value));
    }

    std::vector<std::future<SectionPairComparison>> futures;
    futures.reserve(all_pairs.size());

    for (const auto &[frag1, frag2] : all_pairs) {
        futures.push_back(std::async(std::launch::async | std::launch::deferred, [frag1, frag2, top_k] {
            return compare_fragment_pair(frag1, frag2, top_k);
        }));
    }

    for (auto&& future : futures) {
        auto item = future.get();
        comparisons[item.left->normalized_title].push_back(item);
    }

    return comparisons;
}

SectionPairComparison compare_fragment_pair(const NativeFragment *frag1, const NativeFragment *frag2, int top_k) {
    return SectionPairComparison{
        .left = frag1,
        .right = frag2,
        .comp = compare_tree_list(frag1, frag2, top_k)
    };
}

DocumentComparison compare_tree_list(const NativeFragment* left_tree, const NativeFragment* right_tree, int top_k) {
    int N = left_tree->tree_size.size();
    int M = right_tree->tree_size.size();

    if (N == 0 || M == 0) {
        return DocumentComparison{0.0, 0.0, 0.0, 0, 0};
    }

    auto left_meta = build_tree_metadata_cpp(left_tree);
    auto right_meta = build_tree_metadata_cpp(right_tree);
    auto candidate_pairs = select_candidate_pairs_cpp(left_meta, right_meta, top_k);

    std::vector<std::vector<int>> row_candidates(N);
    std::vector<std::vector<int>> col_candidates(M);
    for (const auto& pair : candidate_pairs) {
        row_candidates[pair.first].push_back(pair.second);
        col_candidates[pair.second].push_back(pair.first);
    }

    std::vector<node::Node<VectorLabel>> left_nodes;
    left_nodes.reserve(N);
    for (int i = 0; i < N; ++i) left_nodes.push_back(build_tree_internal(get_tree_parents(left_tree, i), 0));

    std::vector<node::Node<VectorLabel>> right_nodes;
    right_nodes.reserve(M);
    for (int j = 0; j < M; ++j) right_nodes.push_back(build_tree_internal(get_tree_parents(right_tree, j), 1));

    struct TreeDistanceResult { double dist = -1.0; double sim = -1.0; };
    std::vector<TreeDistanceResult> cache(N * M);

    auto get_comparison = [&](int i, int j) -> TreeDistanceResult {
        int idx = i * M + j;
        if (cache[idx].dist < 0.0) {
            auto v1 = get_tree_vectors(left_tree, i);
            auto v2 = get_tree_vectors(right_tree, j);
            double dist = compute_apted_prebuild(v1, left_nodes[i], v2, right_nodes[j], left_tree->dim);

            int max_size = std::max(left_tree->tree_size[i], right_tree->tree_size[j]);
            double sim = max_size == 0 ? 1.0 : std::max(0.0, 1.0 - (dist / max_size));
            cache[idx] = {dist, sim};
        }
        return cache[idx];
    };

    std::vector<int> all_M(M), all_N(N);
    std::iota(all_M.begin(), all_M.end(), 0);
    std::iota(all_N.begin(), all_N.end(), 0);

    double total_sim = 0.0, total_dist = 0.0, best_sim = -1.0;
    int best_left = 0, best_right = 0;

    for (int i = 0; i < N; ++i) {
        double max_s = -1.0; double match_d = 0.0;
        const auto& cands = row_candidates[i].empty() ? all_M : row_candidates[i];

        for (int j : cands) {
            auto res = get_comparison(i, j);
            if (res.sim > max_s) { max_s = res.sim; match_d = res.dist; }
        }
        total_sim += max_s; total_dist += match_d;
        if (max_s > best_sim) { best_sim = max_s; best_left = i; }
    }

    for (int j = 0; j < M; ++j) {
        double max_s = -1.0; double match_d = 0.0; int best_i_for_j = 0;
        const auto& cands = col_candidates[j].empty() ? all_N : col_candidates[j];

        for (int i : cands) {
            auto res = get_comparison(i, j);
            if (res.sim > max_s) { max_s = res.sim; match_d = res.dist; best_i_for_j = i; }
        }
        total_sim += max_s; total_dist += match_d;
        if (max_s > best_sim) { best_sim = max_s; best_right = j; best_left = best_i_for_j; }
    }

    int total_matches = N + M;
    return DocumentComparison{
        total_dist / total_matches, total_sim / total_matches,
        best_sim, best_left + 1, best_right + 1
    };
}

node::Node<VectorLabel> build_tree_internal(std::span<const int> parents, int tree_id) {
    int size = static_cast<int>(parents.size());
    std::vector<std::vector<int>> children_map(size);
    int root_id = -1;

    for (int i = 0; i < size; ++i) {
        int parent = parents[i];
        if (parent == -1) {
            if (root_id != -1) throw std::runtime_error("Multiple roots found");
            root_id = i;
            continue;
        }
        if (parent < 0 || parent >= size) throw std::runtime_error("parent index is out of bounds");
        children_map[parent].push_back(i);
    }

    if (root_id == -1) throw std::runtime_error("No root found (-1)");

    std::function<node::Node<VectorLabel>(int)> build_subtree = [&](int id) {
        node::Node current_node(VectorLabel{tree_id, id});
        for (int child_id : children_map[id]) {
            current_node.add_child(build_subtree(child_id));
        }
        return current_node;
    };

    return build_subtree(root_id);
}

double compute_apted_prebuild(
    std::span<const float> v1, const node::Node<VectorLabel> &tree1,
    std::span<const float> v2, const node::Node<VectorLabel> &tree2,
    int dim
) {
    label::LabelDictionary<VectorLabel> label_dict;
    VectorCostModel cost_model(label_dict, v1.data(), v2.data(), dim);

    node::TreeIndexAPTED t1;
    node::TreeIndexAPTED t2;

    node::index_tree(t1, tree1, label_dict, cost_model);
    node::index_tree(t2, tree2, label_dict, cost_model);

    ted::APTEDTreeIndex<VectorCostModel> apted{cost_model};

    return apted.ted(t1, t2);
}

double compute_apted_distance_internal(std::span<const float> v1, std::span<const int> p1, std::span<const float> v2,
                                       std::span<const int> p2, int dim) {

    auto tree1 = build_tree_internal(p1, 0);
    auto tree2 = build_tree_internal(p2, 1);

    label::LabelDictionary<VectorLabel> label_dict;
    VectorCostModel cost_model(label_dict, v1.data(), v2.data(), dim);

    node::TreeIndexAPTED t1;
    node::TreeIndexAPTED t2;

    node::index_tree(t1, tree1, label_dict, cost_model);
    node::index_tree(t2, tree2, label_dict, cost_model);

    ted::APTEDTreeIndex<VectorCostModel> apted{cost_model};

    return apted.ted(t1, t2);
}

std::vector<TreeMetaData> build_tree_metadata_cpp(const NativeFragment *fragment) {
    int N = fragment->tree_size.size();
    int dim = fragment->dim;

    std::vector<TreeMetaData> metadata(N);

    for (int i = 0; i < N; ++i) {
        auto p = get_tree_parents(fragment, i);
        auto v = get_tree_vectors(fragment, i);

        if (p.empty() || v.empty()) {
            metadata[i].size = 0;
            metadata[i].root_norm = 0.0;
            metadata[i].root_vector = {};
            continue;
        }


        int id_rood = 0;

        for (std::size_t j = 0; j < p.size(); ++j) {
            if (p[j] == -1) {
                id_rood = j;
                break;
            }
        }

        metadata[i].size = p.size();
        size_t root_start = static_cast<size_t>(id_rood) * dim;
        if (root_start + dim <= v.size()) {
            metadata[i].root_vector = v.subspan(root_start, dim);
        } else {
            metadata[i].root_vector = v.subspan(0, std::min(static_cast<size_t>(dim), v.size()));
        }
        double norm_sq = 0;
        for (float val : metadata[i].root_vector) {
            norm_sq += std::pow(val, 2);
        }
        metadata[i].root_norm = std::sqrt(norm_sq);
    }

    return metadata;
}

double cheap_candidate_score(const TreeMetaData &left, const TreeMetaData &right) {
    double root_similarity = 0.0;
    if (left.root_norm > 0.0 && right.root_norm > 0.0) {
        double dot = 0.0;
        for (std::size_t i = 0; i < left.root_vector.size(); ++i) {
            dot += left.root_vector[i] * right.root_vector[i];
        }
        double cos_sim = dot / (left.root_norm * right.root_norm);
        root_similarity = std::max(0.0, std::min(1.0, cos_sim));
    }

    int max_size = std::max(left.size, right.size);
    double size_similarity = (max_size == 0) ? 1.0 : (double)std::min(left.size, right.size) / max_size;
    return 0.85 * root_similarity + 0.15 * size_similarity;
}

std::vector<std::pair<int, int>> select_candidate_pairs_cpp(const std::span<TreeMetaData> left_meta,
    const std::span<TreeMetaData> right_meta, int top_k) {

    std::size_t left_size = left_meta.size();
    std::size_t right_size = right_meta.size();
    if (left_size == 0 || right_size == 0) {
        return {};
    }

    std::vector<std::pair<int, int>> pairse;

    if (top_k <= 0 || (top_k >= right_size && top_k >= left_size)) {
        for (int i = 0; i < left_size; ++i) {
            for (int j = 0; j < right_size; ++j) {
                pairse.emplace_back(i, j);
            }
        }
        return pairse;
    }

    std::size_t left_width = std::min(static_cast<std::size_t>(top_k), right_size);
    std::size_t right_width = std::min(static_cast<std::size_t>(top_k), left_size);

    std::vector<bool> selected(left_size * right_size, false);

    for (int i = 0; i < left_size; ++i) {
        std::vector<std::pair<double, int>> scopes(right_size);

        for (int j = 0; j < right_size; ++j) {
            scopes[j] = {cheap_candidate_score(left_meta[i], right_meta[j]), j};
        }

        std::ranges::nth_element(scopes, scopes.begin() + left_width,
                                 [](const auto& a, const auto& b){ return a.first > b.first; });

        for (int k = 0; k < left_width; ++k) {
            int j = scopes[k].second;
            if (!selected[i * right_size + j]) {
                selected[i * right_size + j] = true;
                pairse.emplace_back(i, j);
            }
        }
    }

    for (int j = 0; j < right_size; ++j) {
        std::vector<std::pair<double, int>> scores(left_size);
        for (int i = 0; i < left_size; ++i) {
            scores[i] = {cheap_candidate_score(left_meta[i], right_meta[j]), i};
        }
        std::ranges::nth_element(scores, scores.begin() + right_width,
                                 [](const auto& a, const auto& b){ return a.first > b.first; });

        for (int k = 0; k < right_width; ++k) {
            int i = scores[k].second;
            if (!selected[i * right_size + j]) {
                selected[i * right_size + j] = true;
                pairse.emplace_back(i, j);
            }
        }
    }
    return pairse;
}

std::string analyze_documents(
    std::vector<PyFragment> pyFragments,
    int workerCount,
    bool strictTitles,
    std::vector<std::string> selectedTitles,
    int top_k
) {
    namespace py = pybind11;

    std::vector<NativeFragment> native_fragments;
    native_fragments.reserve(pyFragments.size());


    for (auto &&pyFragment: pyFragments) {
        native_fragments.emplace_back(pyFragment);
    }

    py::gil_scoped_release release;

    auto section_groups = group_fragments_by_title(native_fragments);

    SectionGroup comparable_sections;
    SectionGroup skipped_sections;

    for (const auto &[title, group]: section_groups) {
        if (group.size() >= 2) {
            comparable_sections[title] = group;
        } else {
            skipped_sections[title] = group;
        }
    }

    if (comparable_sections.empty()) {
        return "{\"message\": \"Не найдено разделов\"}"; // ! TODO
    }

    auto section_result = compare_section_groups(comparable_sections, workerCount, top_k);

    json response;

    response["documents"] = pyFragments.size();
    response["fragments"] = native_fragments.size();
    response["sections"] = section_groups.size();
    response["comparable_sections"] = comparable_sections.size();
    response["worker_count"] = workerCount;

    std::map<int, DocumentInfo> doc_info_map;
    for (const auto& nf : native_fragments) {
        doc_info_map[nf.doc_index].doc_index = nf.doc_index;
        doc_info_map[nf.doc_index].doc_id = nf.document_id;
        doc_info_map[nf.doc_index].fragment_count++;
    }

    response["document_inventory"] = json::array();
    for (const auto &[doc_id, doc_index, fragment_count]: doc_info_map | std::views::values) {
        response["document_inventory"].push_back({
            {"doc_index", doc_index},
            {"document_id", doc_id},
            {"fragment_count", fragment_count}
        });
    }

    std::map<std::string_view, const std::vector<const NativeFragment*>*> sorted_sec;
    for (const auto& [title, group] : section_groups) sorted_sec[title] = &group;

    response["section_inventory"] = json::array();
    for (const auto& [title, group_ptr] : sorted_sec) {
        int sent_count = 0;
        std::vector<std::string> s_titles;
        for (const auto* f : *group_ptr) {
            sent_count += f->tree_size.size();
            s_titles.push_back(f->title);
        }
        std::sort(s_titles.begin(), s_titles.end());
        s_titles.erase(std::unique(s_titles.begin(), s_titles.end()), s_titles.end());

        response["section_inventory"].push_back({
            {"title", title},
            {"documents", group_ptr->size()},
            {"sentence_count", sent_count},
            {"source_titles", s_titles}
        });
    }

    response["skipped_sections"] = json::array();
    for (const auto& [title, group] : skipped_sections) {
        response["skipped_sections"].push_back({
            {"title", title},
            {"label", group[0]->label},
            {"document_id", group[0]->document_id}
        });
    }

    response["section_summaries"] = json::array();

    double overall_dist_sum = 0.0;
    double overall_sim_sum = 0.0;
    int total_pairs = 0;
    int total_sentences_compared = 0;

    json best_section_json;
    json worst_section_json;
    double global_max_sim = -1.0;
    double global_min_sim = 2.0;

    for (const auto& [title, pairs] : section_result) {
        if (pairs.empty()) continue;

        double sec_sim_sum = 0.0;
        double sec_dist_sum = 0.0;

        const SectionPairComparison* best_pair = &pairs[0];
        const SectionPairComparison* worst_pair = &pairs[0];

        int sec_sentence_pairs = 0;

        for (const auto& p : pairs) {
            sec_sim_sum += p.comp.similarity;
            sec_dist_sum += p.comp.distance;
            sec_sentence_pairs += (p.left->tree_size.size() * p.right->tree_size.size());

            if (p.comp.similarity > best_pair->comp.similarity) best_pair = &p;
            if (p.comp.similarity < worst_pair->comp.similarity) worst_pair = &p;
        }

        double avg_sim = sec_sim_sum / pairs.size();
        double avg_dist = sec_dist_sum / pairs.size();

        overall_sim_sum += sec_sim_sum;
        overall_dist_sum += sec_dist_sum;
        total_pairs += pairs.size();
        total_sentences_compared += sec_sentence_pairs;

        std::vector<std::string> source_titles;
        for (const auto* frag : comparable_sections[title]) {
            source_titles.push_back(frag->title);
        }
        std::sort(source_titles.begin(), source_titles.end());
        source_titles.erase(std::unique(source_titles.begin(), source_titles.end()), source_titles.end());

        json sec_json = {
            {"title", title},
            {"source_titles", source_titles},
            {"fragment_count", comparable_sections[title].size()},
            {"pair_count", pairs.size()},
            {"total_sentence_pairs", sec_sentence_pairs},
            {"similarity", avg_sim},
            {"distance", avg_dist},
            {"description", avg_sim >= 0.75 ? "раздел очень однородный" : "раздел неоднородный"},
            {"best_pair", serialize_pair(*best_pair)},
            {"worst_pair", serialize_pair(*worst_pair)}
        };

        response["section_summaries"].push_back(sec_json);

        if (avg_sim > global_max_sim) { global_max_sim = avg_sim; best_section_json = sec_json; }
        if (avg_sim < global_min_sim) { global_min_sim = avg_sim; worst_section_json = sec_json; }
    }

    std::map<std::pair<int, int>, std::vector<const SectionPairComparison*>> doc_pair_groups;

    for (const auto& [title, pairs] : section_result) {
        for (const auto& p : pairs) {
            auto key = std::make_pair(p.left->doc_index, p.right->doc_index);
            doc_pair_groups[key].push_back(&p);
        }
    }

    response["document_pair_summaries"] = json::array();
    for (const auto& [key, pairs_ptr] : doc_pair_groups) {
        double dp_sim_sum = 0.0;
        double dp_dist_sum = 0.0;
        int dp_sentence_pairs = 0;

        const SectionPairComparison* best_dp = pairs_ptr[0];
        const SectionPairComparison* worst_dp = pairs_ptr[0];

        std::vector<json> sections_json;

        for (const auto* p : pairs_ptr) {
            dp_sim_sum += p->comp.similarity;
            dp_dist_sum += p->comp.distance;
            dp_sentence_pairs += (p->left->tree_size.size() * p->right->tree_size.size());

            if (p->comp.similarity > best_dp->comp.similarity) best_dp = p;
            if (p->comp.similarity < worst_dp->comp.similarity) worst_dp = p;

            sections_json.push_back(serialize_pair(*p));
        }

        // В Python была сортировка секций: по normalized_title, затем section_index
        std::sort(sections_json.begin(), sections_json.end(), [](const json& a, const json& b) {
            if (a["left"]["normalized_title"] != b["left"]["normalized_title"])
                return a["left"]["normalized_title"] < b["left"]["normalized_title"];
            if (a["left"]["section_index"] != b["left"]["section_index"])
                return a["left"]["section_index"] < b["left"]["section_index"];
            return a["right"]["section_index"] < b["right"]["section_index"];
        });

        response["document_pair_summaries"].push_back({
            {"left_doc_index", key.first},
            {"right_doc_index", key.second},
            {"left_document_id", pairs_ptr[0]->left->document_id},
            {"right_document_id", pairs_ptr[0]->right->document_id},
            {"section_count", pairs_ptr.size()},
            {"total_sentence_pairs", dp_sentence_pairs},
            {"similarity", dp_sim_sum / pairs_ptr.size()},
            {"distance", dp_dist_sum / pairs_ptr.size()},
            {"best_section", serialize_pair(*best_dp)},
            {"worst_section", serialize_pair(*worst_dp)},
            {"sections", sections_json}
        });
    }

    if (total_pairs > 0) {
        response["overall_summary"] = {
            {"section_count", comparable_sections.size()},
            {"fragment_count", native_fragments.size()},
            {"pair_count", total_pairs},
            {"total_sentence_pairs", total_sentences_compared},
            {"similarity", overall_sim_sum / total_pairs},
            {"distance", overall_dist_sum / total_pairs},
            {"description", "Анализ завершен"},
            {"most_homogeneous_section", best_section_json},
            {"most_diverse_section", worst_section_json}
        };
    } else {
        response["overall_summary"] = nullptr;
    }

    return response.dump();
}

std::span<const float> get_tree_vectors(const NativeFragment *fragment, int tree_idx) {
    size_t offset = 0;
    for (int i = 0; i < tree_idx; ++i) {
        offset += fragment->tree_size[i];
    }
    int dim = fragment->dim;
    size_t start_idx = offset * dim;
    size_t count = fragment->tree_size[tree_idx] * dim;

    if (start_idx + count > fragment->vectors.size()) {
        return {};
    }

    return fragment->vectors.subspan(start_idx, count);
}

std::span<const int> get_tree_parents(const NativeFragment *fragment, int tree_idx) {
    size_t offset = 0;
    for (int i = 0; i < tree_idx; ++i) {
        offset += fragment->tree_size[i];
    }
    return fragment->parents.subspan(offset, fragment->tree_size[tree_idx]);
}
