# The Qwen4 engine compiles a different geometry and keeps its own native symbols.
if(STRATA_ENABLE_CUDA AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
  message(FATAL_ERROR "TINYSTRATA_QWEN4 requires CUDA 12.8 or newer")
endif()

include(ExternalProject)
find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
get_filename_component(_qwen4_make_directory "${CMAKE_MAKE_PROGRAM}" DIRECTORY)
find_program(_qwen4_ninja NAMES ninja HINTS "${_qwen4_make_directory}")
if(_qwen4_ninja)
  set(_qwen4_generator Ninja)
  set(_qwen4_make_program "${_qwen4_ninja}")
elseif(WIN32)
  message(FATAL_ERROR "TINYSTRATA_QWEN4 requires ninja on Windows")
else()
  set(_qwen4_generator "${CMAKE_GENERATOR}")
  set(_qwen4_make_program "${CMAKE_MAKE_PROGRAM}")
endif()
set(_qwen4_revision 781d7d55abe30e99eb9394a8601f68536cf99f6c)
set(_qwen4_sha256 0b1536cdb25c24d644c0f92cbcd9d0e7383a2bb0b7d464a92a0ac94b02e84f86)
set(TINYSTRATA_QWEN4_ARCHIVE "" CACHE FILEPATH "Local copy of the pinned Qwen4 engine source archive")
set(_qwen4_archive "https://codeload.github.com/Niko1221/Strata/tar.gz/${_qwen4_revision}")
if(TINYSTRATA_QWEN4_ARCHIVE)
  set(_qwen4_archive "${TINYSTRATA_QWEN4_ARCHIVE}")
endif()
set(_qwen4_patch "${CMAKE_CURRENT_SOURCE_DIR}/benchmark/qwen4_lite_upstream.patch")
set(_qwen4_apply "${CMAKE_CURRENT_LIST_DIR}/apply-qwen4-patch.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_qwen4_patch}" "${_qwen4_apply}")
file(SHA256 "${_qwen4_patch}" _qwen4_patch_hash)
file(SHA256 "${_qwen4_apply}" _qwen4_apply_hash)
set(_qwen4_source_inputs "${_qwen4_revision};${_qwen4_patch_hash};${_qwen4_apply_hash}")
if(STRATA_ENABLE_HIP)
  set(_qwen4_vmm_header "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/hip_compat/managed_vmm.hpp")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_qwen4_vmm_header}")
  file(SHA256 "${_qwen4_vmm_header}" _qwen4_vmm_hash)
  list(APPEND _qwen4_source_inputs "${_qwen4_vmm_hash}")
endif()
string(SHA256 _qwen4_source_hash "${_qwen4_source_inputs}")
string(SUBSTRING "${_qwen4_source_hash}" 0 10 _qwen4_source_key)

set(_qwen4_prefix "${CMAKE_CURRENT_BINARY_DIR}/q4-${_qwen4_source_key}")
set(_qwen4_source "${_qwen4_prefix}/s")
set(_qwen4_binary "${_qwen4_prefix}/b")
set(_qwen4_exe "${CMAKE_CURRENT_BINARY_DIR}/tinystrata-qwen4${CMAKE_EXECUTABLE_SUFFIX}")
set(_qwen4_manifest "${CMAKE_CURRENT_SOURCE_DIR}/third_party/strata-inkling/cmake/strata-utf8.manifest")

if(STRATA_ENABLE_HIP)
  set(_qwen4_plan "${CMAKE_CURRENT_LIST_DIR}/windows-api-hip.json")
  set(_qwen4_arch_keys architectures)
  set(_qwen4_requested_archs ${STRATA_HIP_ARCH_LIST})
else()
  set(_qwen4_plan "${CMAKE_CURRENT_LIST_DIR}/windows-api-cuda.json")
  set(_qwen4_arch_keys binaries tinystrata-qwen4.exe)
  set(_qwen4_requested_archs ${CMAKE_CUDA_ARCHITECTURES})
  if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
    set(_qwen4_requested_archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
  endif()
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_qwen4_plan}")
file(READ "${_qwen4_plan}" _qwen4_plan_json)
string(JSON _qwen4_arch_count LENGTH "${_qwen4_plan_json}" ${_qwen4_arch_keys})
math(EXPR _qwen4_last_arch "${_qwen4_arch_count} - 1")
set(_qwen4_real_archs)
foreach(_qwen4_index RANGE ${_qwen4_last_arch})
  string(JSON _qwen4_arch GET "${_qwen4_plan_json}" ${_qwen4_arch_keys} ${_qwen4_index})
  if(STRATA_ENABLE_HIP)
    if(_qwen4_arch IN_LIST _qwen4_requested_archs)
      list(APPEND _qwen4_real_archs "${_qwen4_arch}")
    endif()
  elseif(_qwen4_arch IN_LIST _qwen4_requested_archs OR "${_qwen4_arch}-real" IN_LIST _qwen4_requested_archs
     OR CMAKE_CUDA_ARCHITECTURES MATCHES "^all(-major)?$")
    list(APPEND _qwen4_real_archs "${_qwen4_arch}-real")
  endif()
endforeach()
if(NOT _qwen4_real_archs)
  message(FATAL_ERROR "TINYSTRATA_QWEN4 needs SM86/SM89/SM120 or gfx1200/gfx1201 in the backend architectures")
endif()
list(JOIN _qwen4_real_archs "|" _qwen4_arch_argument)

if(STRATA_ENABLE_HIP)
  list(JOIN CMAKE_PREFIX_PATH "|" _qwen4_prefix_path)
  set(_qwen4_backend_args
    "-DSTRATA_ENABLE_HIP:BOOL=ON"
    "-DTINYSTRATA_HIP_COMPAT_INCLUDE:PATH=${CMAKE_CURRENT_SOURCE_DIR}/include"
    "-DCMAKE_HIP_COMPILER:FILEPATH=${CMAKE_HIP_COMPILER}"
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT:PATH=${CMAKE_HIP_COMPILER_ROCM_ROOT}"
    "-DCMAKE_HIP_FLAGS:STRING=${CMAKE_HIP_FLAGS}"
    "-DCMAKE_PREFIX_PATH:STRING=${_qwen4_prefix_path}"
    "-DCMAKE_HIP_ARCHITECTURES:STRING=${_qwen4_arch_argument}")
else()
  set(_qwen4_cuda_root "${CUDAToolkit_LIBRARY_ROOT}")
  if(NOT _qwen4_cuda_root AND CUDAToolkit_BIN_DIR)
    get_filename_component(_qwen4_cuda_root "${CUDAToolkit_BIN_DIR}" DIRECTORY)
  endif()
  set(_qwen4_backend_args
    "-DSTRATA_ENABLE_CUDA:BOOL=ON"
    "-DCMAKE_CUDA_COMPILER:FILEPATH=${CMAKE_CUDA_COMPILER}"
    "-DCUDAToolkit_ROOT:PATH=${_qwen4_cuda_root}"
    "-DCMAKE_CUDA_ARCHITECTURES:STRING=${_qwen4_arch_argument}")
  if(MSVC)
    list(APPEND _qwen4_backend_args
      "-DCMAKE_C_FLAGS:STRING=/utf-8"
      "-DCMAKE_CXX_FLAGS:STRING=/utf-8"
      "-DCMAKE_CUDA_FLAGS:STRING=-Xcompiler=/utf-8")
  endif()
  if(CMAKE_CUDA_HOST_COMPILER)
    list(APPEND _qwen4_backend_args "-DCMAKE_CUDA_HOST_COMPILER:FILEPATH=${CMAKE_CUDA_HOST_COMPILER}")
  endif()
endif()

ExternalProject_Add(tinystrata-qwen4-native
  PREFIX "${_qwen4_prefix}"
  SOURCE_DIR "${_qwen4_source}"
  BINARY_DIR "${_qwen4_binary}"
  DOWNLOAD_DIR "${CMAKE_CURRENT_BINARY_DIR}/q4-downloads"
  DOWNLOAD_NAME "strata-${_qwen4_revision}.tar.gz"
  URL "${_qwen4_archive}"
  URL_HASH "SHA256=${_qwen4_sha256}"
  DOWNLOAD_EXTRACT_TIMESTAMP FALSE
  SOURCE_SUBDIR engine
  PATCH_COMMAND "${Python3_EXECUTABLE}" -I -B "${_qwen4_apply}" <SOURCE_DIR> "${_qwen4_patch}"
  CMAKE_GENERATOR "${_qwen4_generator}"
  LIST_SEPARATOR |
  CMAKE_ARGS
    "-DCMAKE_BUILD_TYPE:STRING=Release"
    "-DCMAKE_MAKE_PROGRAM:FILEPATH=${_qwen4_make_program}"
    "-DCMAKE_C_COMPILER:FILEPATH=${CMAKE_C_COMPILER}"
    "-DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}"
    ${_qwen4_backend_args}
    "-DSTRATA_PORTABLE:BOOL=${STRATA_PORTABLE}"
    "-DSTRATA_GEOMETRY:STRING=q4_lite"
    "-DSTRATA_BUILD_INKLING:BOOL=OFF"
    "-DSTRATA_BUILD_INKLING2:BOOL=OFF"
    "-DSTRATA_BUILD_TESTS:BOOL=OFF"
  BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --target strata --parallel 2
  BUILD_BYPRODUCTS "${_qwen4_binary}/strata${CMAKE_EXECUTABLE_SUFFIX}"
  INSTALL_COMMAND ""
)

string(JSON _qwen4_tool_count LENGTH "${_qwen4_plan_json}" qwen4_tools)
math(EXPR _qwen4_last_tool "${_qwen4_tool_count} - 1")
set(_qwen4_local_tools prepare_qwen4.py prepare_qwen4_mtp.py)
set(_qwen4_tool_sources)
set(_qwen4_tool_outputs)
foreach(_qwen4_tool RANGE ${_qwen4_last_tool})
  string(JSON _qwen4_name GET "${_qwen4_plan_json}" qwen4_tools ${_qwen4_tool})
  if(_qwen4_name IN_LIST _qwen4_local_tools)
    list(APPEND _qwen4_tool_sources "${CMAKE_CURRENT_LIST_DIR}/${_qwen4_name}")
  elseif(_qwen4_name STREQUAL "draft_vocab.bin")
    list(APPEND _qwen4_tool_sources "${_qwen4_source}/terminal/data/draft_vocab.bin")
  else()
    list(APPEND _qwen4_tool_sources "${_qwen4_source}/terminal/tools/${_qwen4_name}")
  endif()
  list(APPEND _qwen4_tool_outputs "${CMAKE_CURRENT_BINARY_DIR}/qwen4-tools/${_qwen4_name}")
endforeach()
set(_qwen4_manifest_cmd)
set(_qwen4_manifest_dep)
if(WIN32)
  set(_qwen4_mt "${CMAKE_MT}")
  if(NOT _qwen4_mt)
    # The GNU-style ROCm Clang driver does not populate CMAKE_MT.
    find_program(_qwen4_sdk_mt NAMES mt.exe REQUIRED)
    set(_qwen4_mt "${_qwen4_sdk_mt}")
  endif()
  # Merge the process-level UTF-8 code page into the executable's linker manifest.
  # Keep the resource index in the same argument when expanding the command list.
  set(_qwen4_manifest_cmd
    COMMAND "${_qwen4_mt}" -nologo "-inputresource:${_qwen4_binary}/strata${CMAKE_EXECUTABLE_SUFFIX}\\;#1"
      -manifest "${_qwen4_manifest}" "-outputresource:${_qwen4_exe}\\;#1")
  set(_qwen4_manifest_dep "${_qwen4_manifest}")
endif()
add_custom_command(OUTPUT "${_qwen4_exe}" ${_qwen4_tool_outputs}
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_qwen4_binary}/strata${CMAKE_EXECUTABLE_SUFFIX}" "${_qwen4_exe}"
  ${_qwen4_manifest_cmd}
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/qwen4-tools"
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_qwen4_tool_sources} "${CMAKE_CURRENT_BINARY_DIR}/qwen4-tools"
  DEPENDS tinystrata-qwen4-native "${_qwen4_binary}/strata${CMAKE_EXECUTABLE_SUFFIX}"
    "${CMAKE_CURRENT_LIST_DIR}/prepare_qwen4.py" "${CMAKE_CURRENT_LIST_DIR}/prepare_qwen4_mtp.py" ${_qwen4_manifest_dep}
  VERBATIM)
# On Linux CMAKE_EXECUTABLE_SUFFIX is empty, so a custom target named "tinystrata-qwen4"
# collides with the output file of the same name under Unix Makefiles.
set(_qwen4_target tinystrata-qwen4)
if(NOT CMAKE_EXECUTABLE_SUFFIX)
  set(_qwen4_target tinystrata-qwen4-stage)
endif()
add_custom_target(${_qwen4_target} ALL DEPENDS "${_qwen4_exe}" ${_qwen4_tool_outputs})

install(PROGRAMS "${_qwen4_exe}" DESTINATION bin COMPONENT Qwen4)
install(FILES ${_qwen4_tool_outputs} DESTINATION bin/qwen4-tools COMPONENT Qwen4)
install(FILES "${_qwen4_source}/LICENSE" DESTINATION share/licenses/TinyStrata/strata-qwen4 COMPONENT Qwen4)
install(FILES "${_qwen4_source}/engine/third_party/ggml/LICENSE" DESTINATION share/licenses/TinyStrata/strata-qwen4/ggml COMPONENT Qwen4)
