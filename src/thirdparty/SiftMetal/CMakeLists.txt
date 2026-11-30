# SiftMetal - Metal-accelerated SIFT feature extraction.
# Compiles Metal shaders to .metallib and builds Obj-C++ host code.

set(SIFT_METAL_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SIFT_METAL_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")

# List all Metal shader sources.
set(METAL_SHADERS
    ${SIFT_METAL_SHADER_DIR}/BilinearUpScale.metal
    ${SIFT_METAL_SHADER_DIR}/Convolution.metal
    ${SIFT_METAL_SHADER_DIR}/ConvolutionSeries.metal
    ${SIFT_METAL_SHADER_DIR}/NearestNeighborDownScale.metal
    ${SIFT_METAL_SHADER_DIR}/SIFTDescriptor.metal
    ${SIFT_METAL_SHADER_DIR}/SIFTExtrema.metal
    ${SIFT_METAL_SHADER_DIR}/SIFTInterpolate.metal
    ${SIFT_METAL_SHADER_DIR}/SIFTMatcher.metal
    ${SIFT_METAL_SHADER_DIR}/SIFTOrientation.metal
    ${SIFT_METAL_SHADER_DIR}/Subtract.metal
)

set(METAL_SHADER_HEADERS
    ${SIFT_METAL_SHADER_DIR}/Common.hpp
    ${SIFT_METAL_INCLUDE_DIR}/ConvolutionSeries.h
    ${SIFT_METAL_INCLUDE_DIR}/NearestNeighbor.h
    ${SIFT_METAL_INCLUDE_DIR}/SeedStage.h
    ${SIFT_METAL_INCLUDE_DIR}/SIFTDescriptor.h
    ${SIFT_METAL_INCLUDE_DIR}/SIFTExtrema.h
    ${SIFT_METAL_INCLUDE_DIR}/SIFTInterpolate.h
    ${SIFT_METAL_INCLUDE_DIR}/SIFTMatcher.h
    ${SIFT_METAL_INCLUDE_DIR}/SIFTOrientation.h
)

set(METALLIB_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/sift.metallib")

# Compile each .metal to .air, then link into .metallib.
set(AIR_FILES)
set(METAL_FLAGS -fno-fast-math)
if(CMAKE_OSX_DEPLOYMENT_TARGET)
    list(APPEND METAL_FLAGS "-mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}")
endif()
foreach(SHADER ${METAL_SHADERS})
    get_filename_component(SHADER_NAME ${SHADER} NAME_WE)
    set(AIR_FILE "${CMAKE_CURRENT_BINARY_DIR}/${SHADER_NAME}.air")
    add_custom_command(
        OUTPUT ${AIR_FILE}
        COMMAND xcrun -sdk macosx metal
            ${METAL_FLAGS}
            -c ${SHADER}
            -o ${AIR_FILE}
            -I ${SIFT_METAL_INCLUDE_DIR}
            -I ${SIFT_METAL_SHADER_DIR}
        DEPENDS ${SHADER} ${METAL_SHADER_HEADERS}
        COMMENT "Compiling Metal shader ${SHADER_NAME}.metal"
    )
    list(APPEND AIR_FILES ${AIR_FILE})
endforeach()

add_custom_command(
    OUTPUT ${METALLIB_OUTPUT}
    COMMAND xcrun -sdk macosx metallib ${AIR_FILES} -o ${METALLIB_OUTPUT}
    DEPENDS ${AIR_FILES}
    COMMENT "Linking Metal library sift.metallib"
)

add_custom_target(sift_metallib DEPENDS ${METALLIB_OUTPUT})

# Build the Obj-C++ host library.
add_library(colmap_sift_metal STATIC
    SiftMetal.mm
    SiftMetal.h
)

add_dependencies(colmap_sift_metal sift_metallib)

target_include_directories(colmap_sift_metal PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${SIFT_METAL_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_compile_definitions(colmap_sift_metal PRIVATE
    SIFT_METAL_METALLIB_PATH="${METALLIB_OUTPUT}"
)

# Obj-C++ compilation flags.
set_source_files_properties(SiftMetal.mm PROPERTIES
    COMPILE_FLAGS "-fobjc-arc -std=c++17"
)

# Link Metal and Foundation frameworks.
target_link_libraries(colmap_sift_metal PUBLIC
    "-framework Metal"
    "-framework Foundation"
)

# Install metallib where the runtime loader can find it in both command-line
# and library/framework layouts.
install(FILES ${METALLIB_OUTPUT}
        DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES ${METALLIB_OUTPUT}
        DESTINATION ${CMAKE_INSTALL_LIBDIR})
