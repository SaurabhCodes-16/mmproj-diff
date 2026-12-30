# Builds the recorder, which runs llama.cpp's own vision code. llama.cpp itself is not modified.
cmake_minimum_required(VERSION 3.18)
project(mmproj_diff LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(LLAMA ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
if(NOT EXISTS ${LLAMA}/CMakeLists.txt)
    message(FATAL_ERROR "llama.cpp is missing. Run: git submodule update --init --depth 1")
endif()

set(BUILD_SHARED_LIBS OFF)
set(LLAMA_BUILD_COMMON ON)
set(LLAMA_BUILD_TOOLS ON) # the vision code lives in tools/mtmd
foreach(part TESTS EXAMPLES SERVER APP)
    set(LLAMA_BUILD_${part} OFF)
endforeach()
set(LLAMA_CURL OFF)
set(LLAMA_OPENSSL OFF)
add_subdirectory(${LLAMA} EXCLUDE_FROM_ALL)

add_executable(recorder src/recorder.cpp)
target_compile_features(recorder PRIVATE cxx_std_17)
target_include_directories(recorder PRIVATE ${LLAMA}/tools/mtmd ${LLAMA}/common ${LLAMA}/vendor)
target_link_libraries(recorder PRIVATE mtmd)
if(MSVC)
    target_compile_options(recorder PRIVATE /utf-8 /DNOMINMAX)
endif()
# The same place with every build tool.
set_target_properties(recorder PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}>")
