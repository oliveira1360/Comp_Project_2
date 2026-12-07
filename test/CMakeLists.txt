enable_testing()

set(TEST_TARGETS
        gelu_forward
        residual_forward
        layernorm_forward
        softmax_forward
        attention_forward
)

foreach(TARGET_NAME ${TEST_TARGETS})
    add_executable(${TARGET_NAME}_test
            ${TARGET_NAME}_test.cu
            ${CMAKE_SOURCE_DIR}/src/project/${TARGET_NAME}.cu
            ${CMAKE_SOURCE_DIR}/src/reference/reference.cpp
            ${CMAKE_SOURCE_DIR}/src/common/rng.cpp
            ${CMAKE_SOURCE_DIR}/src/common/check_tensor.cpp
            )
    target_link_libraries(${TARGET_NAME}_test PRIVATE ${GTEST_BOTH_LIBRARIES})
endforeach()

# End-to-end Google Test target for GPU pipeline versions (V0..V3).
add_executable(block_forward_test
        block_forward_test.cu
        ${CMAKE_SOURCE_DIR}/src/assemble/block_forward/pipeline_v0_base.cu
        ${CMAKE_SOURCE_DIR}/src/assemble/block_forward/pipeline_v1_async_copy.cu
        ${CMAKE_SOURCE_DIR}/src/assemble/block_forward/pipeline_v2_qkv_streams.cu
        ${CMAKE_SOURCE_DIR}/src/assemble/block_forward/pipeline_v3_fused.cu
        ${CMAKE_SOURCE_DIR}/src/assemble/linear_forward.cu
        ${CMAKE_SOURCE_DIR}/src/project/gelu_forward.cu
        ${CMAKE_SOURCE_DIR}/src/project/residual_forward.cu
        ${CMAKE_SOURCE_DIR}/src/project/layernorm_forward.cu
        ${CMAKE_SOURCE_DIR}/src/project/softmax_forward.cu
        ${CMAKE_SOURCE_DIR}/src/project/attention_forward.cu
        ${CMAKE_SOURCE_DIR}/src/reference/reference.cpp
        ${CMAKE_SOURCE_DIR}/src/common/rng.cpp
        ${CMAKE_SOURCE_DIR}/src/common/check_tensor.cpp
)
target_include_directories(block_forward_test PRIVATE ${CMAKE_SOURCE_DIR}/src/assemble)
target_link_libraries(block_forward_test PRIVATE ${GTEST_BOTH_LIBRARIES} CUDA::cublas)
add_test(NAME block_forward_test COMMAND block_forward_test)


