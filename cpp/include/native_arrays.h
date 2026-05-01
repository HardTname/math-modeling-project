#pragma once

#include <pybind11/numpy.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace campus {

using IntArray = pybind11::array_t<int, pybind11::array::c_style | pybind11::array::forcecast>;
using DoubleArray = pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast>;

template <typename Array>
inline std::size_t checked_1d_size(const Array& array, const char* name) {
  if (array.ndim() != 1) {
    throw std::invalid_argument(std::string(name) + " must be a one-dimensional C-contiguous array");
  }
  return static_cast<std::size_t>(array.size());
}

}  // namespace campus
