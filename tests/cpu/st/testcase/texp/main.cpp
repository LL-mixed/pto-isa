/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include <cmath>
#include <cstring>

using namespace std;
using namespace PtoTestCommon;

TEST(TEXPPrecision, Fp32UsesFloatOverload)
{
    constexpr int count = 256;
    using TileData = pto::Tile<pto::TileType::Vec, float, 1, count>;
    using GlobalData = pto::GlobalTensor<float, pto::Shape<1, 1, 1, 1, count>,
                                       pto::Stride<count, count, count, count, 1>>;
    std::array<float, count> input{}, output{};
    float (*volatile exp32)(float) = std::exp;
    auto bits = [](float value) {
        uint32_t result;
        std::memcpy(&result, &value, sizeof(result));
        return result;
    };
    for (int batch = 0; batch < 64; ++batch) {
        for (int i = 0; i < count; ++i) {
            input[i] = float(i + batch * count - 8192) / 397.0f;
        }
        TileData source, destination;
        pto::TASSIGN(source, 0);
        pto::TASSIGN(destination, TileData::GetSizeInBytes());
        GlobalData src(input.data()), dst(output.data());
        pto::TLOAD(source, src);
        pto::TEXP(destination, source);
        pto::TSTORE(dst, destination);
        for (int i = 0; i < count; ++i) {
            EXPECT_EQ(bits(output[i]), bits(exp32(input[i]))) << "input=" << input[i];
        }
    }
}

class TEXPTest : public testing::Test {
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
void LaunchTExp(T* out, T* src, void* stream);

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void test_texp()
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
    aclrtMemset(dstDevice, fileSize, 0, fileSize);

    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/input1.bin", fileSize, srcHost, fileSize));

    aclrtMemcpy(srcDevice, fileSize, srcHost, fileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    LaunchTExp<T, kGRows_, kGCols_, kTRows_, kTCols_>(dstDevice, srcDevice, stream);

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

TEST_F(TEXPTest, case_float_64x64_64x64_64x64) { test_texp<float, 64, 64, 64, 64>(); }
TEST_F(TEXPTest, case_half_64x64_64x64_64x64) { test_texp<aclFloat16, 64, 64, 64, 64>(); }
#ifdef CPU_SIM_BFLOAT_ENABLED
TEST_F(TEXPTest, case_bf16_64x64_64x64_64x64) { test_texp<bfloat16_t, 64, 64, 64, 64>(); }
#endif
TEST_F(TEXPTest, case_half_32x32_32x32_32x32) { test_texp<aclFloat16, 32, 32, 32, 32>(); }
#ifdef CPU_SIM_BFLOAT_ENABLED
TEST_F(TEXPTest, case_bf16_32x32_32x32_32x32) { test_texp<bfloat16_t, 32, 32, 32, 32>(); }
#endif
TEST_F(TEXPTest, case_float_32x32_32x32_32x32) { test_texp<float, 32, 32, 32, 32>(); }
TEST_F(TEXPTest, case_float_32x16_32x16_32x16) { test_texp<float, 32, 16, 32, 16>(); }
