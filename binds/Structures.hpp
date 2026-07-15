#pragma once

#include <vector>
#include <string>
#include <optional>

struct FlatTree {
    std::vector<std::vector<double>> vectors;
    std::vector<int> parents;
};

struct TreeMetaData {
    std::vector<double> root_vector;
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

struct SectionPairComparison {
    Fragment left;
    Fragment right;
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