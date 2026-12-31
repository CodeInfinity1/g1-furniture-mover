cmake_minimum_required(VERSION 3.20)
project(g1_furniture_mover LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(MOVER_NATIVE "Use every instruction this computer has" ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(Threads REQUIRED)

# MuJoCo's library and headers come with its Python package, and so does pybind11.
execute_process(
  COMMAND ${Python_EXECUTABLE} -c
          "import mujoco, pathlib, pybind11; print(pathlib.Path(mujoco.__file__).parent.as_posix(), pybind11.get_cmake_dir(), sep=';')"
  OUTPUT_VARIABLE PLACES OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(GET PLACES 0 MUJOCO_DIR)
list(GET PLACES 1 pybind11_DIR)
file(GLOB MUJOCO_LIBRARY ${MUJOCO_DIR}/libmujoco.*)
list(GET MUJOCO_LIBRARY 0 MUJOCO_LIBRARY)
find_package(pybind11 CONFIG REQUIRED)

add_library(mover STATIC src/curve.cpp src/episode.cpp src/network.cpp src/planner.cpp
            src/play.cpp src/pool.cpp src/scene.cpp src/simulation.cpp src/task.cpp src/value.cpp
            src/walker.cpp)
target_include_directories(mover PUBLIC src ${MUJOCO_DIR}/include)
target_link_libraries(mover PUBLIC ${MUJOCO_LIBRARY} Threads::Threads)
target_compile_options(mover PUBLIC -Wall -Wextra -Wno-psabi $<$<CONFIG:Release>:-O3>)
if(MOVER_NATIVE)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
  if(HAS_MARCH_NATIVE)
    target_compile_options(mover PUBLIC -march=native)
  endif()
endif()

# On a Mac, MuJoCo's library says that it is part of a framework. In the Python package it is not.
function(use_mover target)
  target_link_libraries(${target} PRIVATE mover)
  if(APPLE)
    get_filename_component(NAME ${MUJOCO_LIBRARY} NAME)
    add_custom_command(TARGET ${target} POST_BUILD COMMAND install_name_tool -change
      "@rpath/mujoco.framework/Versions/A/${NAME}" "@rpath/${NAME}" $<TARGET_FILE:${target}>)
  endif()
endfunction()

# The Python package loads this one. It finds MuJoCo's library next to itself in site-packages.
pybind11_add_module(_core src/python.cpp)
use_mover(_core)
set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/mover)
if(APPLE)
  set_target_properties(_core PROPERTIES INSTALL_RPATH "@loader_path/../mujoco")
else()
  set_target_properties(_core PROPERTIES INSTALL_RPATH "$ORIGIN/../mujoco")
endif()
install(TARGETS _core DESTINATION mover)

# The same robot without Python.
option(MOVER_PROGRAM "Build the program `move`" ON)
if(MOVER_PROGRAM AND NOT SKBUILD)
  add_executable(move src/main.cpp)
  use_mover(move)
  target_compile_definitions(move PRIVATE MOVER_HOME="${PROJECT_SOURCE_DIR}")
endif()

option(MOVER_TESTS "Build the C++ tests" OFF)
if(MOVER_TESTS)
  enable_testing()
  add_executable(test_pool tests/cpp/test_pool.cpp)
  use_mover(test_pool)
  add_test(NAME pool COMMAND test_pool)
  add_test(NAME move COMMAND move box 90)
endif()
