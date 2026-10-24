/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "test_common.h"
#include <pto/pto-inst.hpp>
#include <gtest/gtest.h>
#include <array>
#include <cstring>

using namespace std;
using namespace PtoTestCommon;

class TGETTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

std::string GetGoldenDir()
{
    const testing::TestInfo* testInfo = testing::UnitTest::GetInstance()->current_test_info();
    const std::string caseName = testInfo->name();
    std::string suiteName = testInfo->test_suite_name();
    std::string fullPath = "../" + suiteName + "." + caseName;
    return fullPath;
}

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void LaunchTGet(T* out, T* src, void* stream);

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void test_tget()
{
    size_t fileSize = kGRows_ * kGCols_ * sizeof(T);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    T *dstHost, *srcHost;
    T *dstDevice, *srcDevice;

    aclrtMallocHost((void**)(&dstHost), fileSize);
    aclrtMallocHost((void**)(&srcHost), fileSize);

    aclrtMalloc((void**)&dstDevice, fileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, fileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/input.bin", fileSize, srcHost, fileSize));

    aclrtMemcpy(srcDevice, fileSize, srcHost, fileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    LaunchTGet<T, kGRows_, kGCols_, kTRows_, kTCols_>(dstDevice, srcDevice, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, fileSize, dstDevice, fileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output.bin", dstHost, fileSize);

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<T> golden(fileSize / sizeof(T));
    std::vector<T> devFinal(fileSize / sizeof(T));
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/golden.bin", fileSize, golden.data(), fileSize));
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/output.bin", fileSize, devFinal.data(), fileSize));

    bool ret = ResultCmp<T>(golden, devFinal, 0.001f);

    EXPECT_TRUE(ret);
}

TEST_F(TGETTest, case_float_64x64_64x64_64x64) { test_tget<float, 64, 64, 64, 64>(); }
TEST_F(TGETTest, case_int32_64x64_64x64_64x64) { test_tget<int32_t, 64, 64, 64, 64>(); }
TEST_F(TGETTest, case_int16_64x64_64x64_64x64) { test_tget<int16_t, 64, 64, 64, 64>(); }
TEST_F(TGETTest, case_half_16x256_16x256_16x256) { test_tget<aclFloat16, 16, 256, 16, 256>(); }
#ifdef CPU_SIM_BFLOAT_ENABLED
TEST_F(TGETTest, case_bf16_16x256_16x256_16x256) { test_tget<bfloat16_t, 16, 256, 16, 256>(); }
#endif

TEST_F(TGETTest, copy_rows_across_different_page_offsets_preserves_padding)
{
    alignas(4096) std::array<uint16_t, 32768> source{};
    alignas(4096) std::array<uint16_t, 32768> output{};
    for (size_t i = 0; i < source.size(); ++i) {
        source[i] = static_cast<uint16_t>(i * 37 + 11);
    }
    output.fill(0xa55a);
    auto expected = output;
    for (size_t row = 0; row < 3; ++row) {
        for (size_t col = 0; col < 4096; ++col) {
            expected[1872 + row * 4128 + col] = source[8 + row * 4112 + col];
        }
    }
    using Shape = pto::Shape<1, 1, 1, 3, 4096>;
    pto::GlobalTensor<uint16_t, Shape, pto::Stride<1, 1, 1, 4112, 1>> src(source.data() + 8);
    pto::GlobalTensor<uint16_t, Shape, pto::Stride<1, 1, 1, 4128, 1>> dst(output.data() + 1872);
    pto::comm::Copy_Data(dst, src);
    EXPECT_EQ(std::memcmp(output.data(), expected.data(), sizeof(output)), 0);
}

TEST_F(TGETTest, copy_overlapping_rows_preserves_forward_element_order)
{
    alignas(16) std::array<int32_t, 64> data{};
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<int32_t>(i);
    }
    auto expected = data;
    for (size_t i = 0; i < 16; ++i) {
        expected[i + 4] = expected[i];
    }
    using Global = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 16>, pto::Stride<1, 1, 1, 16, 1>>;
    Global src(data.data());
    Global dst(data.data() + 4);
    pto::comm::Copy_Data(dst, src);
    EXPECT_EQ(data, expected);
}

TEST_F(TGETTest, copy_strided_inner_dimension_preserves_holes)
{
    alignas(16) std::array<int32_t, 128> source{};
    alignas(16) std::array<int32_t, 128> output{};
    for (size_t i = 0; i < source.size(); ++i) {
        source[i] = static_cast<int32_t>(i) - 32;
    }
    output.fill(-777);
    auto expected = output;
    for (size_t row = 0; row < 2; ++row) {
        for (size_t col = 0; col < 16; ++col) {
            expected[row * 32 + col * 2] = source[row * 48 + col * 3];
        }
    }
    using Shape = pto::Shape<1, 1, 1, 2, 16>;
    pto::GlobalTensor<int32_t, Shape, pto::Stride<1, 1, 1, 48, 3>> src(source.data());
    pto::GlobalTensor<int32_t, Shape, pto::Stride<1, 1, 1, 32, 2>> dst(output.data());
    pto::comm::Copy_Data(dst, src);
    EXPECT_EQ(output, expected);
}

TEST_F(TGETTest, copy_unaligned_odd_rows_preserves_guards)
{
    alignas(16) std::array<uint16_t, 128> source{};
    alignas(16) std::array<uint16_t, 128> output{};
    for (size_t i = 0; i < source.size(); ++i) {
        source[i] = static_cast<uint16_t>(i * 13);
    }
    output.fill(0xbeef);
    auto expected = output;
    for (size_t row = 0; row < 3; ++row) {
        for (size_t col = 0; col < 17; ++col) {
            expected[3 + row * 25 + col] = source[1 + row * 21 + col];
        }
    }
    using Shape = pto::Shape<1, 1, 1, 3, 17>;
    pto::GlobalTensor<uint16_t, Shape, pto::Stride<1, 1, 1, 21, 1>> src(source.data() + 1);
    pto::GlobalTensor<uint16_t, Shape, pto::Stride<1, 1, 1, 25, 1>> dst(output.data() + 3);
    pto::comm::Copy_Data(dst, src);
    EXPECT_EQ(output, expected);
}

TEST_F(TGETTest, copy_atomic_add_keeps_addition_semantics)
{
    alignas(16) std::array<int32_t, 16> source{};
    alignas(16) std::array<int32_t, 16> output{};
    output.fill(10);
    for (size_t i = 0; i < source.size(); ++i) {
        source[i] = static_cast<int32_t>(i + 1);
    }
    using Global = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 16>, pto::Stride<1, 1, 1, 16, 1>>;
    Global src(source.data());
    Global dst(output.data());
    pto::comm::Copy_Data<Global, Global, pto::AtomicType::AtomicAdd>(dst, src);
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(output[i], static_cast<int32_t>(i + 11));
    }
}

TEST_F(TGETTest, copy_different_types_keeps_element_conversion)
{
    alignas(16) std::array<int16_t, 16> source{};
    alignas(16) std::array<int32_t, 16> output{};
    for (size_t i = 0; i < source.size(); ++i) {
        source[i] = static_cast<int16_t>(static_cast<int>(i) - 8);
    }
    using Shape = pto::Shape<1, 1, 1, 1, 16>;
    using Stride = pto::Stride<1, 1, 1, 16, 1>;
    pto::GlobalTensor<int16_t, Shape, Stride> src(source.data());
    pto::GlobalTensor<int32_t, Shape, Stride> dst(output.data());
    pto::comm::Copy_Data(dst, src);
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(output[i], static_cast<int32_t>(source[i]));
    }
}
