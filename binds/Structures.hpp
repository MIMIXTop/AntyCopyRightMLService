#pragma once

#include <vector>
#include <string>
#include <optional>
#include <span>

struct FlatTree {
    std::vector<std::vector<double>> vectors;
    std::vector<int> parents;
};

struct TreeMetaData {
    std::span<const float> root_vector;
    double root_norm;
    std::size_t size;
};

struct DocumentComparison {
    double distance;
    double similarity;
    double best_similarity;
    int best_left_sentence;
    int best_right_sentence;
};

struct Fragment {
    std::string label;
    std::string title;
    std::string normalized_title;
    std::string document_id;
    std::string text;
    std::vector<FlatTree> vector_trees;
    int doc_index;
    int section_index;
};

struct NativeFragment;

struct SectionPairComparison {
    const NativeFragment* left;
    const NativeFragment* right;
    DocumentComparison comp;
};

struct SectionSummary {
    std::string title;
    std::vector<std::string> source_titles;
    SectionPairComparison best_pair;
    SectionPairComparison worst_pair;
    double similarity;
    double distance;
    int fragment_count;
    int pair_count;
    int total_sentence_pairs;
};

struct OverallSummary {
    SectionSummary most_homogeneous_section;
    SectionSummary most_diverse_section;
    double similarity;
    double distance;
    int section_count;
    int fragment_count;
    int pair_count;
    int total_sentence_pairs;
};

struct DocumentPairSummary {
    SectionPairComparison best_section;
    SectionPairComparison worst_section;
    std::vector<SectionPairComparison> sections;
    std::string left_document_id;
    std::string right_document_id;
    double similarity;
    double distance;
    int left_doc_index;
    int right_doc_index;
    int section_count;
    int total_sentence_pairs;
};

struct DocumentInfo {
    std::string doc_id;
    int doc_index;
    int fragment_count;
};

struct DocumentAnalysisResult {
    int documents;
    int source_documents;
    int fragments;
    int sections;
    int comparable_sections;
    int worker_count;
    int document_limit;
    std::vector<DocumentInfo> document_inventory;
    std::vector<SectionSummary> section_summaries;
    std::vector<DocumentPairSummary> document_pair_summaries;
    std::optional<OverallSummary> overall_summary;
    std::vector<std::string> skipped_sections;
    std::string message;
};

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

template <typename T>
using PyArray = pybind11::array_t<T, pybind11::array::c_style | pybind11::array::forcecast>;

struct PyFragment {
    std::string label;
    std::string title;
    std::string normalized_title;
    std::string document_id;
    int doc_index;
    int section_index;

    const PyArray<float> vectors;
    const PyArray<int> parents;
    const PyArray<int> tree_size;
};

struct NativeFragment {
    std::string label;
    std::string title;
    std::string normalized_title;
    std::string document_id;
    int doc_index;
    int section_index;
    int dim = 300;

    std::span<const float> vectors;
    std::span<const int> parents;
    std::span<const int> tree_size;

    NativeFragment(const PyFragment& py_fragment) {
        this->doc_index = py_fragment.doc_index;
        this->section_index = py_fragment.section_index;

        this->label = py_fragment.label;
        this->title = py_fragment.title;
        this->normalized_title = py_fragment.normalized_title;
        this->document_id = py_fragment.document_id;

        auto v_buf = py_fragment.vectors.request();
        if (v_buf.ndim == 2) {
            this->dim = static_cast<int>(v_buf.shape[1]);
        } else {
            this->dim = 300;
        }
        this->vectors = std::span(
            static_cast<const float*>(v_buf.ptr),
            py_fragment.vectors.size()
        );

        auto p_buf = py_fragment.parents.request();
        this->parents = std::span(
            static_cast<const int*>(p_buf.ptr),
            py_fragment.parents.size()
        );

        auto s_buf = py_fragment.tree_size.request();
        this->tree_size = std::span(
            static_cast<const int*>(s_buf.ptr),
            py_fragment.tree_size.size()
        );
    }
};
