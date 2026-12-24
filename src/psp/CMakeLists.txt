cmake_minimum_required(VERSION 3.13)
project(llamapsp C)

set(ENGINE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../engine)
file(GLOB ENGINE_SOURCES ${ENGINE_DIR}/*.c)
add_library(engine STATIC ${ENGINE_SOURCES} kernels_vfpu.c)
target_include_directories(engine PUBLIC ${ENGINE_DIR})
target_compile_definitions(engine PUBLIC LPSP_CUSTOM_KERNELS)
target_compile_options(engine PRIVATE -O3 -ffast-math -Wall -Wextra -Wdouble-promotion)
target_link_libraries(engine PUBLIC m)

add_executable(selftest selftest.c)
target_link_libraries(selftest engine)

add_executable(app main.c story.c ui.c)
set(APP_VERSION dev CACHE STRING "Version shown in the app")
target_compile_definitions(app PRIVATE APP_VERSION="${APP_VERSION}")
target_link_libraries(app engine intrafont pspgum pspgu pspge pspdisplay
                      pspctrl psputility psppower)
create_pbp_file(TARGET app TITLE "LlamaPSP" MEMSIZE 1 BUILD_PRX
                ICON_PATH ${CMAKE_CURRENT_SOURCE_DIR}/icon.png
                OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/LlamaPSP)
create_pbp_file(TARGET selftest TITLE "LlamaPSP selftest" MEMSIZE 1 BUILD_PRX
                OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/LlamaPSP-selftest)
