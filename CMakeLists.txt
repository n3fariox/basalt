# basalt: a local inference engine for one NVIDIA GPU (experimental AMD HIP gfx1201 support: BASALT_BACKEND=HIP).
cmake_minimum_required(VERSION 3.24)
set(BASALT_BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BASALT_BACKEND PROPERTY STRINGS CUDA HIP)
set(BASALT_HIP_ARCH "gfx1201" CACHE STRING "AMD HIP architecture when BASALT_BACKEND=HIP")
if(NOT BASALT_BACKEND STREQUAL "CUDA" AND NOT BASALT_BACKEND STREQUAL "HIP")
  message(FATAL_ERROR "BASALT_BACKEND is '${BASALT_BACKEND}'; expected CUDA or HIP")
endif()
# The compute capability defaults by target architecture (120 on x86-64, 121 on Arm64), which is known only after
# project(): cmake/target_arch.cmake sets it there when the caller named none.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(_basalt_cuda_arch_default ON)
endif()
# The generator, its build tool and nvcc, before project() runs any of them (cmake/requirements.cmake).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/requirements.cmake)
if(BASALT_BACKEND STREQUAL "CUDA")
  basalt_check_build_tools()
endif()
# Set the default after reading the toolchain and before enabling the languages.
list(APPEND CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
if(BASALT_BACKEND STREQUAL "HIP")
  project(basalt VERSION 0.11.0 LANGUAGES C CXX)
else()
  project(basalt VERSION 0.11.0 LANGUAGES C CXX CUDA)
endif()
list(REMOVE_ITEM CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
if("${CMAKE_PROJECT_TOP_LEVEL_INCLUDES}" STREQUAL "")
  unset(CMAKE_PROJECT_TOP_LEVEL_INCLUDES)
endif()
basalt_check_host_compiler()
if(BASALT_BACKEND STREQUAL "HIP")
  # the engine's sources read the CUDA capability they were built for; gfx1201 stands in as 12.0
  set(BASALT_ARM64 OFF)
  set(BASALT_CUDA_CC 120)
  set(BASALT_CUDA_ARCH_A 120)   # read only by CUDA_ARCHITECTURES, which HIP sources ignore
  add_compile_definitions(BASALT_CUDA_CC=120)
else()
  include(cmake/target_arch.cmake)
endif()
# The version reaches the sources that print it as a header (on the include path of the targets that hold them), not
# as a definition on every compile command: a new version recompiles those sources alone.
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/basalt_version.h
     CONTENT "#define BASALT_VERSION \"@PROJECT_VERSION@\"\n" @ONLY)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Build the tests and parity programs" OFF)
option(BASALT_BUILD_BENCH "Build microbenchmark executables when BUILD_TESTING is ON" OFF)
# Covers the project's own C++ and CUDA sources only; off by default so a newer compiler's new warning cannot break a user build.
option(WERROR "Treat compiler warnings as errors" OFF)
# Optional peer architectures: building the peer-tier kernels for sm_89 (Ada) in addition to sm_120
# allows a non-Blackwell card to serve as the expert tier, but adds build time.
option(PEER_ADA "Compile peer kernels for sm_89 (Ada) in addition to sm_120" OFF)
option(PEER_AMPERE "Compile peer kernels for sm_86 and sm_80 (Ampere) in addition to sm_120" OFF)
option(BASALT_NVTX "NVTX ranges and marks in domain basalt (header-only, no cost without a tool attached)" ON)
# The define and the include stay global on purpose: trace.hpp's inline Scope/mark must compile the same in every
# translation unit. A CUDA toolkit installed without its nvtx3 headers builds with NVTX off.
if(BASALT_NVTX AND BASALT_BACKEND STREQUAL "CUDA")
  find_path(BASALT_NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH)
  if(BASALT_NVTX_INCLUDE_DIR)
    add_compile_definitions(BASALT_NVTX=1)
    include_directories(SYSTEM ${BASALT_NVTX_INCLUDE_DIR})
    # The NVTX headers include <windows.h>, so trace.hpp carries it into engine code: the two defines of
    # platform/win.hpp keep its min and max macros from breaking std::min and std::max there.
    if(WIN32)
      add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
  else()
    message(STATUS "basalt: NVTX off, the CUDA toolkit has no nvtx3/nvToolsExt.h")
  endif()
endif()
if(BUILD_TESTING)
  enable_testing()
endif()

# Every test is registered through one of these so it carries a label: `cpu` tests run with no GPU or driver present,
# `gpu` tests need a device. `ctest -L cpu` is what the hosted CI runs.
function(_basalt_labelled_test label)
  add_test(${ARGN})
  cmake_parse_arguments(_t "" "NAME" "" ${ARGN})
  set_property(TEST ${_t_NAME} APPEND PROPERTY LABELS ${label})
endfunction()
function(basalt_cpu_test)
  _basalt_labelled_test(cpu ${ARGN})
endfunction()
function(basalt_gpu_test)
  _basalt_labelled_test(gpu ${ARGN})
endfunction()

if(BASALT_BACKEND STREQUAL "HIP")
  # HIP (gfx1201): the CUDA sources compile as HIP through include/basalt/hip_shim, force-included as cuda_runtime.h.
  # BASALT_ROCM_ROOT: the ROCm installation (an extracted SDK elsewhere than /opt/rocm works too).
  set(BASALT_ROCM_ROOT "/opt/rocm" CACHE PATH "ROCm installation root for BASALT_BACKEND=HIP")
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_EXTENSIONS OFF)
  set(CMAKE_HIP_ARCHITECTURES "${BASALT_HIP_ARCH}")
  if(WIN32)
    # The Windows HIP SDK has no CMake HIP language: a Findhip module on CMAKE_MODULE_PATH (a cross build's import of the
    # SDK's headers and amdhip64.lib) gives hip::host and hip::device, and the device sources compile as C++ through
    # clang's HIP driver with hip::device's options (below, where every .cu is given its language).
    set(GPU_TARGETS "${BASALT_HIP_ARCH}")
    find_package(hip REQUIRED)
    set(BASALT_ROCM_ROOT "${HIP_ROOT}" CACHE PATH "ROCm installation root for BASALT_BACKEND=HIP" FORCE)
    set(BASALT_HIP_AS_CXX ON)
    get_target_property(_basalt_hip_device_options hip::device INTERFACE_COMPILE_OPTIONS)
    list(APPEND _basalt_hip_device_options -DOCML_BASIC_ROUNDED_OPERATIONS -include
         "${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/hip_shim/cuda_runtime.h")
  else()
    enable_language(HIP)
    find_package(hip REQUIRED PATHS ${BASALT_ROCM_ROOT} ${BASALT_ROCM_ROOT}/hip)
  endif()
  message(STATUS "basalt: HIP arch ${BASALT_HIP_ARCH}")
  add_library(basalt_hip_runtime INTERFACE)
  target_include_directories(basalt_hip_runtime BEFORE INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/hip_shim ${BASALT_ROCM_ROOT}/include)
  target_compile_definitions(basalt_hip_runtime INTERFACE BASALT_HIP=1 __HIP_PLATFORM_AMD__=1)
  if(WIN32)
    # hip::device's link side only (the runtime, compiler-rt's builtins for the launch wrappers' host FP16 conversions,
    # --hip-link): its compile options would put every source of a target, host .cpp files too, through the device pass
    get_target_property(_basalt_hip_link_libraries hip::device INTERFACE_LINK_LIBRARIES)
    get_target_property(_basalt_hip_link_options hip::device INTERFACE_LINK_OPTIONS)
    target_link_libraries(basalt_hip_runtime INTERFACE ${_basalt_hip_link_libraries})
    target_link_options(basalt_hip_runtime INTERFACE ${_basalt_hip_link_options})
  else()
    target_link_libraries(basalt_hip_runtime INTERFACE hip::host)
  endif()
  if(NOT WIN32)
    target_link_options(basalt_hip_runtime INTERFACE "-Wl,-rpath,${BASALT_ROCM_ROOT}/lib")
  endif()
  include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/hip_shim)
  include_directories(${BASALT_ROCM_ROOT}/include)
  add_compile_definitions(BASALT_HIP=1 __HIP_PLATFORM_AMD__=1)
  string(APPEND CMAKE_HIP_FLAGS " -DOCML_BASIC_ROUNDED_OPERATIONS -include \"${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/hip_shim/cuda_runtime.h\"")
  set(_gpu_runtime_target basalt_hip_runtime)
  set(_gpu_include_directories ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/hip_shim ${BASALT_ROCM_ROOT}/include)
  # the CUDA toolkit's imported targets, named by targets shared with the CUDA build: the runtime maps to HIP's, the
  # rest to nothing (the HIP build carries its own products in place of cuBLAS)
  foreach(_t cudart cudart_static cublas cublasLt cuda_driver nvml)
    add_library(CUDA::${_t} INTERFACE IMPORTED)
  endforeach()
  target_link_libraries(CUDA::cudart INTERFACE basalt_hip_runtime)
  target_link_libraries(CUDA::cudart_static INTERFACE basalt_hip_runtime)
else()
# the toolkit libraries (cudart, cuBLAS) come from the CUDA compiler's own toolkit: without a root, FindCUDAToolkit can take
# them from a distribution package's library root instead (Debian's nvidia-cuda-toolkit), an older cuBLAS beside a newer nvcc
if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT} AND CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
  set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
endif()
# the CUDA language gives the .cu compile rules but not the imported targets, so the runtime is brought in explicitly
# for the host-side programs that call it themselves
find_package(CUDAToolkit REQUIRED)
# Main kernels (NVFP4 tensor cores, TMA, Blackwell instructions) compile for sm_120 only.
# When PEER_ADA or PEER_AMPERE is enabled, peer kernels (Q8_1/Q2_0 expert rows, standard CUDA) additionally
# compile for sm_89 (Ada) or sm_86 / sm_80 (Ampere) so a non-Blackwell card can serve as the expert tier.
# cmake/target_arch.cmake has checked CMAKE_CUDA_ARCHITECTURES: one capability, 12.0 or 12.1 (BASALT_CUDA_CC).
message(STATUS "basalt: CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
# The CUDA runtime is linked statically everywhere (CUDA code takes it so by default, CMAKE_CUDA_RUNTIME_LIBRARY), so a
# program never needs a cudart library at run time; only the driver's own library loads. cuBLAS is reached through
# `cublas_library` (cmake/cublas.cmake), never linked.
set(_gpu_runtime_target CUDA::cudart_static)
set(_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

# MSVC reports __cplusplus as 199711L unless /Zc:__cplusplus is given. cuda.h applies alignas(TENSOR_MAP_ALIGN) to
# CUtensorMap only when __cplusplus says C++11 or later, so without the option the type keeps the 8-byte alignment
# of its single array member and the TMA descriptors inside a __grid_constant__ kernel-argument struct fault on a
# misaligned address. The option has to be global: the alignment is decided in the translation unit that reads the
# header, which is not necessarily one that links the target carrying a compile option.
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:C>:/Zc:__cplusplus>)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>)
  # nvcc takes host-compiler options through -Xcompiler, and this reaches every CUDA target.
  string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:__cplusplus")
endif()
# CCCL in CUDA 13.2 and later rejects cl.exe's traditional preprocessor (C1189); nvcc's default Windows host is cl.exe.
if(WIN32)
  file(TO_CMAKE_PATH "${CMAKE_CUDA_HOST_COMPILER}" _cuda_host)
  get_filename_component(_cuda_host "${_cuda_host}" NAME)
  string(TOLOWER "${_cuda_host}" _cuda_host)
  if(_cuda_host STREQUAL "" OR _cuda_host MATCHES "^cl(\\.exe)?$")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:preprocessor")
  endif()
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/cuda_host_flags.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/host_tuning.cmake)

# The `warnings` and `platform` targets, one file shared with the standalone `tools/vision` configuration.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)
if(BASALT_BACKEND STREQUAL "HIP")
  add_library(cublas_library INTERFACE)   # no cuBLAS: the HIP build's products are its own
else()
  include(${CMAKE_CURRENT_LIST_DIR}/cmake/cublas.cmake)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/python_env.cmake)

# BASALT_MODELS: which models this build contains (all by default).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)
if(BASALT_BACKEND STREQUAL "HIP")
  foreach(_m IN LISTS BASALT_MODELS)
    if(NOT _m MATCHES "^(qwen4exp|museglimmer)$")
      message(FATAL_ERROR "BASALT_BACKEND=HIP supports only BASALT_MODELS=qwen4exp;museglimmer (got '${_m}')")
    endif()
  endforeach()
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/flag_table.cmake)

# The application manifest, for every program that names a file path in its command line. Windows decodes argv and
# the CRT's narrow opens in the machine's ANSI code page unless the image says otherwise, so the same pack path
# opens at one call site and fails at another. The manifest says the process code page is UTF-8 and that long paths
# are in use; it is listed as a source, so CMake hands it to its own manifest step, which embeds it in the
# RT_MANIFEST resource. Nothing changes on Linux, where a path is bytes.
set(_basalt_manifest ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/basalt.exe.manifest)
function(basalt_embed_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${_basalt_manifest})
    # a manifest edit has to relink the program, and the link command is the only thing that reads the file
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${_basalt_manifest})
  endif()
endfunction()

# The vector-extension flags per file, in each compiler's spelling. MSVC has no per-feature ISA switches: /arch:
# turns on the whole rung (and a TU built with it may use those instructions anywhere in itself, exactly as the
# GNU flags do), so the run-time probe still decides which of these objects runs.
#
# /arch:AVX512 predefines __AVX__, __AVX2__ and __AVX512F/BW/VL/DQ__ but leaves __F16C__, __AVX512VNNI__ and
# __AVX512VBMI__ undefined, while accepting the intrinsics of all three. The sources branch on those macros (the
# ggml dot products pick their VNNI form by __AVX512VNNI__), so they are defined to match what the GNU flags give:
# without it a file compiles down its no-VNNI path and runs slower than the same build on Linux. __BMI2__ is left
# alone because -mavx2 and -mavx512* do not enable BMI2 either, so that branch is out on both platforms.
if(MSVC)
  # /arch:AVX512 also permits conflict detection instructions in the dispatched objects.
  set_property(SOURCE src/kernels/cpu/expert_layout.cpp APPEND PROPERTY COMPILE_DEFINITIONS BASALT_REQUIRE_AVX512CD)
  set(_isa_avx512_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1;-D__AVX512VBMI__=1")
  set(_isa_avx512_novbmi_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1")
  set(_isa_avx2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnni_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnniint8_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avx1_flags "/arch:AVX")
else()
  set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set(_isa_avx512_novbmi_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mno-avx512vbmi;-mf16c;-mfma")
  # A per-feature -mavx2 does not disable AVX-512 inherited from a global -march=native. Keep every lower-ISA
  # file below EVEX: the compiler may otherwise use AVX-512 forms anywhere in the file, including its fallback code.
  set(_isa_avx2_flags "-mavx2;-mfma;-mf16c;-mno-avx512f")
  set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2;-mno-avx512f")
  set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
  set(_isa_avx1_flags "-mavx;-mno-avx512f")
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/model_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/artifact_tools.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/core_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/programs.cmake)
if(BUILD_TESTING)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_runs_kernels.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_host.cmake)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/cpu_prefill_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_prefill_cpu.cmake)

# HIP: the libraries built on sm_90+ TMA, mbarrier and block-scaled tensor-core code take stand-ins (queries answer "not
# available", products stop with an error) or their HIP versions (prefill_fp4 / prefill_mxfp8's expert products)
if(BASALT_BACKEND STREQUAL "HIP")
  set(_hip_stub_dir ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/hip_stubs)
  set(_hip_swaps
    "prefill_i8|${_hip_stub_dir}/i8_gemm_stub.cpp"
    "prefill_q8|${_hip_stub_dir}/q8_gemm_stub.cpp"
    "prefill_fp8|${_hip_stub_dir}/fp8_prefill_stub.cpp"
    "fp8_tma|${_hip_stub_dir}/fp8_tma_stub.cpp"
    "kernels_tile|${_hip_stub_dir}/kernels_tile_stub.cpp|${_hip_stub_dir}/gqa_window_hip.cu|${_hip_stub_dir}/head_topk_hip.cu"
    "model_qwen4exp_hc_fp8_mix|${CMAKE_CURRENT_SOURCE_DIR}/src/models/qwen4exp/kernels/hc_fp8_mix_hip.cu"
    "prefill_fp4|${_hip_stub_dir}/prefill_fp4_stub.cpp|${_hip_stub_dir}/fp4_dense_stub.cpp|${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_fp4_hip.cu|${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/q8_0_hip.cu"
    "prefill_mxfp8|${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_mxfp8_hip.cu|${_hip_stub_dir}/mxfp8_stub.cpp"
    "museglimmer_stq_mxfp8|${CMAKE_CURRENT_SOURCE_DIR}/src/models/museglimmer/kernels/hip/stq_prompt_mxfp8_none.cpp")
  if(TARGET museglimmer_kernels)   # Muse Glimmer's STQ products and prompt attention on WMMA (kernels/hip)
    get_target_property(_mg_kernels museglimmer_kernels SOURCES)
    list(FILTER _mg_kernels EXCLUDE REGEX "(attn_prompt|attn_mma|stq_dense_ws)\\.cu$")
    file(GLOB _mg_hip CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/models/museglimmer/kernels/hip/*.cu)
    set_property(TARGET museglimmer_kernels PROPERTY SOURCES ${_mg_kernels} ${_mg_hip})
    target_include_directories(museglimmer_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    get_target_property(_mg_model model_museglimmer SOURCES)
    list(TRANSFORM _mg_model REPLACE "split_blas\\.cpp$" "kernels/hip/split_blas_none.cpp")
    set_property(TARGET model_museglimmer PROPERTY SOURCES ${_mg_model})
  endif()
  foreach(_swap IN LISTS _hip_swaps)
    string(REPLACE "|" ";" _swap "${_swap}")
    list(POP_FRONT _swap _target)
    if(TARGET ${_target})
      set_property(TARGET ${_target} PROPERTY SOURCES ${_swap})
    endif()
  endforeach()
endif()

# HIP: every CUDA source compiles as HIP (with the shim), whichever target lists it, and nvcc-only per-source options are
# dropped (they are spelled for nvcc; the HIP flags are global, above).
if(BASALT_BACKEND STREQUAL "HIP")
  get_property(_basalt_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  get_property(_basalt_vision_targets DIRECTORY tools/vision PROPERTY BUILDSYSTEM_TARGETS)
  foreach(_t IN LISTS _basalt_targets _basalt_vision_targets)
    get_target_property(_srcs ${_t} SOURCES)
    if(NOT _srcs)
      continue()
    endif()
    foreach(_s IN LISTS _srcs)
      if(_s MATCHES "\\.cu$")
        get_source_file_property(_o ${_s} TARGET_DIRECTORY ${_t} COMPILE_OPTIONS)
        if(NOT _o)
          set(_o "")
        endif()
        list(FILTER _o EXCLUDE REGEX "^(-?-use_fast_math|--extended-lambda|--generate-code.*|-Xcompiler.*|-lineinfo|--expt-.*|-maxrregcount.*)$")
        if(BASALT_HIP_AS_CXX)
          set_source_files_properties(${_s} TARGET_DIRECTORY ${_t} PROPERTIES LANGUAGE CXX
                                      COMPILE_OPTIONS "${_basalt_hip_device_options};${_o}")
        else()
          set_source_files_properties(${_s} TARGET_DIRECTORY ${_t} PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "${_o}")
        endif()
      endif()
    endforeach()
  endforeach()
endif()
