cmake_minimum_required(VERSION 3.20)

project(campus_social_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP)

pybind11_add_module(
  _native
  cpp/src/bindings.cpp
  cpp/src/recommend.cpp
  cpp/src/diffusion.cpp
  cpp/src/push_opt.cpp
)

target_include_directories(_native PRIVATE cpp/include)

if(OpenMP_CXX_FOUND)
  target_compile_definitions(_native PRIVATE CAMPUS_SOCIAL_OPENMP=1)
  target_link_libraries(_native PRIVATE OpenMP::OpenMP_CXX)
endif()

if(MSVC)
  target_compile_options(_native PRIVATE /O2 /EHsc)
else()
  target_compile_options(_native PRIVATE -O3)
endif()

install(TARGETS _native LIBRARY DESTINATION campus_social)
