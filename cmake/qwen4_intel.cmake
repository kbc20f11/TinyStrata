# The Qwen4 GGUF engine uses the upstream q4_lite geometry separately from Qwen3.6.
if(NOT TINYSTRATA_INTEL_AOT_TARGET STREQUAL "intel_gpu_ptl_h")
  message(FATAL_ERROR "The experimental Intel Qwen4 engine requires intel_gpu_ptl_h")
endif()

include(ExternalProject)
find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
get_filename_component(_qwen4_make_directory "${CMAKE_MAKE_PROGRAM}" DIRECTORY)
find_program(_qwen4_intel_ninja NAMES ninja REQUIRED HINTS "${_qwen4_make_directory}")
set(_qwen4_intel_revision 209be8e612f987e3f1ccb76f74e2dd16368106eb)
set(_qwen4_intel_sha256 4d90979e70fa444d4bbdbd2f0a1cd3f03830fbd32f87d8f54fdb0d1f8d800651)
set(TINYSTRATA_QWEN4_INTEL_ARCHIVE "" CACHE FILEPATH "Local copy of the pinned Intel Qwen4 engine source archive")
set(_qwen4_intel_archive "https://codeload.github.com/Niko1221/Strata/tar.gz/${_qwen4_intel_revision}")
if(TINYSTRATA_QWEN4_INTEL_ARCHIVE)
  set(_qwen4_intel_archive "${TINYSTRATA_QWEN4_INTEL_ARCHIVE}")
endif()
set(_qwen4_intel_patch "${CMAKE_CURRENT_LIST_DIR}/qwen4_intel_upstream.patch")
set(_qwen4_intel_apply "${CMAKE_CURRENT_LIST_DIR}/apply-qwen4-patch.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_qwen4_intel_patch}" "${_qwen4_intel_apply}")
file(SHA256 "${_qwen4_intel_patch}" _qwen4_intel_patch_hash)
file(SHA256 "${_qwen4_intel_apply}" _qwen4_intel_apply_hash)
string(SHA256 _qwen4_intel_source_hash "${_qwen4_intel_revision};${_qwen4_intel_patch_hash};${_qwen4_intel_apply_hash}")
string(SUBSTRING "${_qwen4_intel_source_hash}" 0 10 _qwen4_intel_source_key)
set(_qwen4_intel_prefix "${CMAKE_CURRENT_BINARY_DIR}/q4i-${_qwen4_intel_source_key}")
set(_qwen4_intel_source "${_qwen4_intel_prefix}/s")
set(_qwen4_intel_build "${_qwen4_intel_prefix}/b")
set(_qwen4_intel_native "${_qwen4_intel_build}/strata${CMAKE_EXECUTABLE_SUFFIX}")
set(_qwen4_intel_exe "${CMAKE_CURRENT_BINARY_DIR}/tinystrata-intel-qwen4${CMAKE_EXECUTABLE_SUFFIX}")

# Share the Windows SYCL build's oneMKL selection, including builds without the oneMKL SDK.
set(_qwen4_no_onemkl ON)
if(TINYSTRATA_INTEL_MKL)
  set(_qwen4_no_onemkl OFF)
endif()
ExternalProject_Add(tinystrata-intel-qwen4-native
  PREFIX "${_qwen4_intel_prefix}"
  SOURCE_DIR "${_qwen4_intel_source}"
  BINARY_DIR "${_qwen4_intel_build}"
  DOWNLOAD_DIR "${CMAKE_CURRENT_BINARY_DIR}/q4-downloads"
  DOWNLOAD_NAME "strata-${_qwen4_intel_revision}.tar.gz"
  URL "${_qwen4_intel_archive}"
  URL_HASH "SHA256=${_qwen4_intel_sha256}"
  DOWNLOAD_EXTRACT_TIMESTAMP FALSE
  SOURCE_SUBDIR engine/sycl
  PATCH_COMMAND "${Python3_EXECUTABLE}" -I -B "${_qwen4_intel_apply}" <SOURCE_DIR> "${_qwen4_intel_patch}"
  CMAKE_GENERATOR Ninja
  CMAKE_ARGS
    "-DCMAKE_BUILD_TYPE:STRING=Release"
    "-DCMAKE_MAKE_PROGRAM:FILEPATH=${_qwen4_intel_ninja}"
    "-DCMAKE_C_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}"
    "-DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}"
    "-DSTRATA_GEOMETRY:STRING=q4_lite"
    "-DSTRATA_SYCL_PARITY:BOOL=OFF"
    "-DSTRATA_SYCL_NO_ONEMKL:BOOL=${_qwen4_no_onemkl}"
    "-DSTRATA_SYCL_AOT:STRING=ptl-h"
    "-DSTRATA_ZE_LOADER:FILEPATH=${TINYSTRATA_LEVEL_ZERO_LIBRARY}"
    "-DTINYSTRATA_LEVEL_ZERO_INCLUDE_DIR:PATH=${TINYSTRATA_LEVEL_ZERO_INCLUDE_DIR}"
    "-DTINYSTRATA_SOURCE_DIR:PATH=${CMAKE_CURRENT_SOURCE_DIR}"
  BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --target strata --parallel 4
  BUILD_BYPRODUCTS "${_qwen4_intel_native}"
  INSTALL_COMMAND "")

set(_qwen4_tools_plan "${CMAKE_CURRENT_LIST_DIR}/windows-api-cuda.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_qwen4_tools_plan}")
file(READ "${_qwen4_tools_plan}" _qwen4_tools_json)
set(_qwen4_intel_tool_sources)
set(_qwen4_intel_tool_outputs)
set(_qwen4_intel_tool_names)
foreach(_qwen4_tool_list IN ITEMS qwen4_tools intel_qwen4_extra_tools)
  string(JSON _qwen4_tool_count LENGTH "${_qwen4_tools_json}" "${_qwen4_tool_list}")
  math(EXPR _qwen4_last_tool "${_qwen4_tool_count} - 1")
  foreach(_qwen4_tool RANGE ${_qwen4_last_tool})
    string(JSON _qwen4_tool_name GET "${_qwen4_tools_json}" "${_qwen4_tool_list}" ${_qwen4_tool})
    list(APPEND _qwen4_intel_tool_names "${_qwen4_tool_name}")
  endforeach()
endforeach()
foreach(_qwen4_tool_name IN LISTS _qwen4_intel_tool_names)
  if(_qwen4_tool_name MATCHES "^prepare_qwen4(_mtp)?\\.py$")
    list(APPEND _qwen4_intel_tool_sources "${CMAKE_CURRENT_LIST_DIR}/${_qwen4_tool_name}")
  elseif(_qwen4_tool_name STREQUAL "draft_vocab.bin")
    list(APPEND _qwen4_intel_tool_sources "${_qwen4_intel_source}/terminal/data/${_qwen4_tool_name}")
  else()
    list(APPEND _qwen4_intel_tool_sources "${_qwen4_intel_source}/terminal/tools/${_qwen4_tool_name}")
  endif()
  list(APPEND _qwen4_intel_tool_outputs "${CMAKE_CURRENT_BINARY_DIR}/qwen4-tools/${_qwen4_tool_name}")
endforeach()

set(_qwen4_intel_manifest "${CMAKE_CURRENT_SOURCE_DIR}/third_party/strata-inkling/cmake/strata-utf8.manifest")
add_custom_command(OUTPUT "${_qwen4_intel_exe}" ${_qwen4_intel_tool_outputs}
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_qwen4_intel_native}" "${_qwen4_intel_exe}"
  COMMAND "${CMAKE_MT}" -nologo "-inputresource:${_qwen4_intel_native};#1"
    -manifest "${_qwen4_intel_manifest}" "-outputresource:${_qwen4_intel_exe};#1"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/qwen4-tools"
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_qwen4_intel_tool_sources} "${CMAKE_CURRENT_BINARY_DIR}/qwen4-tools"
  DEPENDS tinystrata-intel-qwen4-native "${_qwen4_intel_native}"
    "${CMAKE_CURRENT_LIST_DIR}/prepare_qwen4.py" "${CMAKE_CURRENT_LIST_DIR}/prepare_qwen4_mtp.py" "${_qwen4_intel_manifest}"
  VERBATIM)
add_custom_target(tinystrata-intel-qwen4 DEPENDS "${_qwen4_intel_exe}" ${_qwen4_intel_tool_outputs})

install(PROGRAMS "${_qwen4_intel_exe}" DESTINATION bin COMPONENT IntelQwen4)
install(FILES ${_qwen4_intel_tool_outputs} DESTINATION bin/qwen4-tools COMPONENT IntelQwen4)
install(FILES "${_qwen4_intel_source}/LICENSE" DESTINATION share/licenses/TinyStrata/strata-qwen4 COMPONENT IntelQwen4)
install(FILES "${_qwen4_intel_source}/engine/third_party/ggml/LICENSE" DESTINATION share/licenses/TinyStrata/strata-qwen4/ggml COMPONENT IntelQwen4)
