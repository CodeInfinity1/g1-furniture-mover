// What Python can use of the C++ side.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <vector>

#include "network.hpp"

namespace py = pybind11;
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;

namespace {

// [robots, inputs] in, [robots, outputs] out.
py::array_t<float> run_network(const Network& network, const Floats& in) {
    if (in.ndim() != 2 || in.shape(1) != network.inputs())
        throw py::value_error("expected " + std::to_string(network.inputs()) + " inputs per robot");
    const auto robots = static_cast<int>(in.shape(0));
    py::array_t<float> out({robots, network.outputs()});
    auto x = in.unchecked<2>();
    auto y = out.mutable_unchecked<2>();
    std::vector<Lanes> seen(network.inputs()), answer(network.outputs());
    for (int first = 0; first < robots; first += kLanes) {
        const int count = std::min(kLanes, robots - first);
        for (int i = 0; i < network.inputs(); ++i)
            for (int lane = 0; lane < kLanes; ++lane)
                seen[i][lane] = lane < count ? x(first + lane, i) : 0.0f;
        network.run(seen.data(), answer.data());
        for (int o = 0; o < network.outputs(); ++o)
            for (int lane = 0; lane < count; ++lane) y(first + lane, o) = answer[o][lane];
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    py::class_<Network>(m, "Network")
        .def(py::init([](const std::string& path, const std::string& name) {
                 return Network(load_weights(path), name);
             }),
             py::arg("path"), py::arg("name"))
        .def_property_readonly("inputs", &Network::inputs)
        .def_property_readonly("outputs", &Network::outputs)
        .def("run", &run_network, "One answer per row.");
}
