cmake_minimum_required(VERSION 3.18)
project(bbo_viewer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)
find_package(Threads REQUIRED)

nanobind_add_module(_core NB_STATIC cpp/bindings.cpp cpp/bbo_core.cpp cpp/mesh.cpp)
target_compile_options(_core PRIVATE -O3)
# mesh.cpp: no fused multiply-add and no fast-math, so the size field rounds the same on every machine
set_source_files_properties(cpp/mesh.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")
target_link_libraries(_core PRIVATE Threads::Threads)
if(SKBUILD)
  install(TARGETS _core LIBRARY DESTINATION bbo COMPONENT python)
else()
  # developer build: put the module next to the Python package
  set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/bbo")
endif()

# standalone benchmark tool (no Python)
add_executable(bbo_bench cpp/bench.cpp cpp/bbo_core.cpp)
target_compile_options(bbo_bench PRIVATE -O3)
target_link_libraries(bbo_bench PRIVATE Threads::Threads)
