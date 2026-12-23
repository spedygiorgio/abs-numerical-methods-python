# Builds the C++ library "abspack" and puts it inside the Python package, in abspack/_lib/.
# This file is run by scikit-build-core (pyproject.toml), not by hand.
cmake_minimum_required(VERSION 3.18)
project(abspack_python LANGUAGES C CXX)

# ---- where the C++ library is ----------------------------------------------------------------------
# In the repository it is in ../cpp.  A source distribution contains a copy in core/ instead.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../cpp/include/abspack.h")
  get_filename_component(default_core "${CMAKE_CURRENT_SOURCE_DIR}/../cpp" ABSOLUTE)
else()
  set(default_core "${CMAKE_CURRENT_SOURCE_DIR}/core")
endif()
set(ABSPACK_CORE_DIR "${default_core}" CACHE PATH "folder of the C++ library (the one with include/abspack.h)")

# Building the source distribution: make the copy, and compile nothing.
if(SKBUILD_STATE STREQUAL "sdist")
  if(NOT ABSPACK_CORE_DIR STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/core")
    file(REMOVE_RECURSE "${CMAKE_CURRENT_SOURCE_DIR}/core")
    foreach(item CMakeLists.txt abi cmake include src)
      file(COPY "${ABSPACK_CORE_DIR}/${item}" DESTINATION "${CMAKE_CURRENT_SOURCE_DIR}/core")
    endforeach()
  endif()
  return()
endif()

# ---- BLAS --------------------------------------------------------------------------------------------
# By default the library looks for a BLAS on this computer, and uses its own matrix product if there is
# none (option ABSPACK_BLAS of the library).  The wheels to be distributed carry OpenBLAS with them.
option(ABSPACK_BUNDLE_OPENBLAS "copy the OpenBLAS of the package scipy-openblas32 into the wheel" OFF)
if(ABSPACK_BUNDLE_OPENBLAS)
  find_package(Python REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import scipy_openblas32 as s; print(s.get_lib_dir())"
    OUTPUT_VARIABLE openblas_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  # What the linker needs, and what must be there when the program runs.
  if(WIN32)
    file(GLOB openblas_link "${openblas_dir}/*.lib")
    file(GLOB openblas_runtime "${openblas_dir}/*.dll")
  else()
    file(GLOB openblas_link "${openblas_dir}/libscipy_openblas*")
    set(openblas_runtime "${openblas_link}")
  endif()
  if(NOT openblas_link OR NOT openblas_runtime)
    message(FATAL_ERROR "no OpenBLAS library in ${openblas_dir}")
  endif()
  set(ABSPACK_BLAS ON CACHE STRING "" FORCE)
  set(BLAS_LIBRARIES "${openblas_link}" CACHE STRING "" FORCE)
endif()

# ---- the library -------------------------------------------------------------------------------------
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(ABSPACK_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ABSPACK_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory("${ABSPACK_CORE_DIR}" core-build)

# Plain file name, without the version: wheels cannot contain symbolic links, and nobody else links to
# this private copy.
set_property(TARGET abspack PROPERTY VERSION)
set_property(TARGET abspack PROPERTY SOVERSION)
if(MSVC)
  # C++ runtime inside the DLL: the package then works without the Visual C++ redistributable.
  set_property(TARGET abspack PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()
if(ABSPACK_BUNDLE_OPENBLAS)
  # The functions of this OpenBLAS have a prefix, so that they never clash with another BLAS.
  target_compile_definitions(abspack PRIVATE dgemm_=scipy_dgemm_)
  # Look for OpenBLAS in the folder of the library itself.  (Windows does it by default.)
  set_target_properties(abspack PROPERTIES INSTALL_RPATH "$ORIGIN")
  install(FILES ${openblas_runtime} DESTINATION abspack/_lib COMPONENT python)
  file(GLOB openblas_licence "${openblas_dir}/../../scipy_openblas32-*.dist-info/licenses/LICENSE.txt")
  if(NOT openblas_licence)
    message(FATAL_ERROR "the licence of OpenBLAS, which must accompany it, was not found")
  endif()
  install(FILES ${openblas_licence} DESTINATION abspack/_lib RENAME LICENSE-OpenBLAS.txt COMPONENT python)
endif()
install(TARGETS abspack
  RUNTIME DESTINATION abspack/_lib COMPONENT python
  LIBRARY DESTINATION abspack/_lib COMPONENT python
  ARCHIVE DESTINATION abspack/_lib COMPONENT unused)
