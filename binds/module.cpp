#include "Structures.hpp"
#include "ComputeFunction.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;

double compute_apted_distance(
    const py::array_t<float, py::array::c_style | py::array::forcecast> &vec1,
    const py::array_t<int, py::array::c_style | py::array::forcecast> &parents1,
    const py::array_t<float, py::array::c_style | py::array::forcecast> &vec2,
    const py::array_t<int, py::array::c_style | py::array::forcecast> &parents2
) {
    int dim = static_cast<int>(vec1.shape(1));

    py::gil_scoped_release release;

    return compute_apted_distance_internal(
        std::span<const float>(vec1.data(), vec1.size()),
        std::span<const int>(parents1.data(), parents1.size()),
        std::span<const float>(vec2.data(), vec2.size()),
        std::span<const int>(parents2.data(), parents2.size()),
        dim
    );
}

PYBIND11_MODULE(tree_wrapper, m) {
    m.doc() = "APTED tree distance bindings";

    py::class_<PyFragment>(m, "PyFragment")
        .def(py::init<std::string, std::string, std::string, std::string,
                int, int,
                PyArray<float>,
                PyArray<int>,
                PyArray<int>
                >());

    m.def(
        "compute_apted_distance",
        &compute_apted_distance);

    m.def("analyze_documents_opt", &analyze_documents);
}