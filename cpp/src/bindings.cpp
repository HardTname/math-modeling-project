#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "diffusion.h"
#include "push_opt.h"
#include "recommend.h"

namespace py = pybind11;

PYBIND11_MODULE(_native, m) {
  m.doc() = "Native acceleration for campus_social.";
  m.def("score_candidates", &campus::score_candidates, py::arg("features"), py::arg("weights"));
  m.def("simulate_diffusion",
        &campus::simulate_diffusion_cpp,
        py::arg("indptr"),
        py::arg("indices"),
        py::arg("participation"),
        py::arg("interaction"),
        py::arg("active_slot"),
        py::arg("seed_users"),
        py::arg("push_times"),
        py::arg("push_users"),
        py::arg("horizon_hours"),
        py::arg("iterations"),
        py::arg("seed"),
        py::arg("start_clock_hour"));
  m.def("evaluate_push_marginals",
        &campus::evaluate_push_marginals,
        py::arg("indptr"),
        py::arg("indices"),
        py::arg("participation"),
        py::arg("interaction"),
        py::arg("active_slot"),
        py::arg("seed_users"),
        py::arg("base_push_times"),
        py::arg("base_push_users"),
        py::arg("candidate_push_times"),
        py::arg("candidate_push_users"),
        py::arg("horizon_hours"),
        py::arg("iterations"),
        py::arg("seed"),
        py::arg("start_clock_hour"));
}
