cmake_minimum_required(VERSION 3.22.1)
project(lfm3jni LANGUAGES C)

add_library(lfm3jni SHARED
    lfm3_jni.c
)

target_compile_definitions(lfm3jni PRIVATE LFM3_LIB=1)
target_link_libraries(lfm3jni
    m
    log
)
