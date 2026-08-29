/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>
#include <gtest/gtest.h>
#include <pto/cpu/ub_gm_access.hpp>
#include <pto/pto-inst.hpp>
#include "test_common.h"

using namespace std;
using namespace PtoTestCommon;

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void LaunchTAdd(T *out, T *src0, T *src1, void *stream);

namespace {

using pto::cpu::ub_gm::Access;
using pto::cpu::ub_gm::AccessOps;
using pto::cpu::ub_gm::Binding;
using pto::cpu::ub_gm::Error;
using pto::cpu::ub_gm::ErrorCode;
using pto::cpu::ub_gm::RunContext;

thread_local const RunContext *g_ubGmRunContext = nullptr;

const RunContext *currentUbGmRunContext()
{
    return g_ubGmRunContext;
}

class ScopedUbGmRunContext {
public:
    explicit ScopedUbGmRunContext(const RunContext *context) : previous_(g_ubGmRunContext)
    {
        pto::cpu::ub_gm::installRunContextProvider(currentUbGmRunContext);
        g_ubGmRunContext = context;
    }

    ~ScopedUbGmRunContext()
    {
        g_ubGmRunContext = previous_;
    }

private:
    const RunContext *previous_;
};

struct MockRegion {
    uint64_t binding_id;
    uint64_t ub_gm_base;
    std::vector<uint8_t> bytes;
};

struct MockUbGm {
    std::array<MockRegion, 3> regions;
    uint64_t read_count{0};
    uint64_t write_count{0};
    uint64_t fence_count{0};
    uint64_t read_bytes{0};
    uint64_t write_bytes{0};
    bool fail_read{false};

    MockRegion *find(uint64_t binding_id, uint64_t ub_gm_addr, uint64_t length)
    {
        for (MockRegion &region : regions) {
            if (region.binding_id != binding_id || ub_gm_addr < region.ub_gm_base) {
                continue;
            }
            const uint64_t offset = ub_gm_addr - region.ub_gm_base;
            if (offset <= region.bytes.size() && length <= region.bytes.size() - offset) {
                return &region;
            }
        }
        return nullptr;
    }
};

int mockRead(
    void *context, uint64_t request_id, uint64_t binding_id, uint64_t ub_gm_addr, void *dst, uint64_t length
)
{
    auto *mock = static_cast<MockUbGm *>(context);
    if (request_id != 9001 || mock->fail_read) {
        return -1;
    }
    MockRegion *region = mock->find(binding_id, ub_gm_addr, length);
    if (region == nullptr) {
        return -1;
    }
    const uint64_t offset = ub_gm_addr - region->ub_gm_base;
    std::memcpy(dst, region->bytes.data() + offset, length);
    ++mock->read_count;
    mock->read_bytes += length;
    return 0;
}

int mockWrite(
    void *context, uint64_t request_id, uint64_t binding_id, uint64_t ub_gm_addr, const void *src, uint64_t length
)
{
    auto *mock = static_cast<MockUbGm *>(context);
    if (request_id != 9001) {
        return -1;
    }
    MockRegion *region = mock->find(binding_id, ub_gm_addr, length);
    if (region == nullptr) {
        return -1;
    }
    const uint64_t offset = ub_gm_addr - region->ub_gm_base;
    std::memcpy(region->bytes.data() + offset, src, length);
    ++mock->write_count;
    mock->write_bytes += length;
    return 0;
}

int mockFence(
    void *context, uint64_t request_id, uint64_t binding_id, uint64_t ub_gm_addr, uint64_t length, uint32_t flags
)
{
    auto *mock = static_cast<MockUbGm *>(context);
    if (request_id != 9001 || flags != 0 || mock->find(binding_id, ub_gm_addr, length) == nullptr) {
        return -1;
    }
    ++mock->fence_count;
    return 0;
}

struct MockVectorAddRun {
    static constexpr size_t kElements = 64 * 64;
    static constexpr uint64_t kBytes = kElements * sizeof(float);

    MockUbGm backend;
    std::array<Binding, 3> bindings;
    AccessOps ops{mockRead, mockWrite, mockFence};
    RunContext context;

    MockVectorAddRun()
        : backend{}, bindings{{
              {9001, 41, 0x700000000000, kBytes, 0x00200000, kBytes, static_cast<uint32_t>(Access::Read), 0, 1},
              {9001, 42, 0x700000010000, kBytes, 0x00300000, kBytes, static_cast<uint32_t>(Access::Read), 0, 2},
              {9001, 43, 0x700000020000, kBytes, 0x00400000, kBytes, static_cast<uint32_t>(Access::Write), 0, 3},
          }},
          context{9001, bindings.data(), bindings.size(), &ops, &backend}
    {
        backend.regions[0] = {41, 0x00200000, std::vector<uint8_t>(kBytes)};
        backend.regions[1] = {42, 0x00300000, std::vector<uint8_t>(kBytes)};
        backend.regions[2] = {43, 0x00400000, std::vector<uint8_t>(kBytes)};
        for (size_t index = 0; index < kElements; ++index) {
            const float lhs = static_cast<float>(index);
            const float rhs = static_cast<float>(index * 2);
            std::memcpy(backend.regions[0].bytes.data() + index * sizeof(float), &lhs, sizeof(lhs));
            std::memcpy(backend.regions[1].bytes.data() + index * sizeof(float), &rhs, sizeof(rhs));
        }
    }

    float output(size_t index) const
    {
        float value = 0;
        std::memcpy(&value, backend.regions[2].bytes.data() + index * sizeof(float), sizeof(value));
        return value;
    }

    void launch()
    {
        LaunchTAdd<float, 64, 64, 64, 64>(
            reinterpret_cast<float *>(bindings[2].aperture_base),
            reinterpret_cast<float *>(bindings[0].aperture_base),
            reinterpret_cast<float *>(bindings[1].aperture_base), nullptr
        );
    }

    void launch_tail()
    {
        LaunchTAdd<float, 3, 5, 4, 8>(
            reinterpret_cast<float *>(bindings[2].aperture_base),
            reinterpret_cast<float *>(bindings[0].aperture_base),
            reinterpret_cast<float *>(bindings[1].aperture_base), nullptr
        );
    }
};

void expect_ub_gm_error(const std::function<void()> &operation, ErrorCode expected)
{
    try {
        operation();
        FAIL() << "expected UB GM failure";
    } catch (const Error &error) {
        EXPECT_EQ(error.code(), expected);
        EXPECT_STREQ(error.what(), pto::cpu::ub_gm::errorCodeString(expected));
    }
}

} // namespace

template <int32_t tilingKey>
void launchTADD_demo(uint8_t *out, uint8_t *src, void *stream);

class TADDTest : public testing::Test {
protected:
    void SetUp() override
    {}
    void TearDown() override
    {}
};

std::string GetGoldenDir()
{
    const testing::TestInfo *testInfo = testing::UnitTest::GetInstance()->current_test_info();
    const std::string caseName = testInfo->name();
    std::string suiteName = testInfo->test_suite_name();
    std::string fullPath = "../" + suiteName + "." + caseName;
    return fullPath;
}

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void test_tadd()
{
    size_t fileSize = kGRows_ * kGCols_ * sizeof(T);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    T *dstHost, *src0Host, *src1Host;
    T *dstDevice, *src0Device, *src1Device;

    aclrtMallocHost((void **)(&dstHost), fileSize);
    aclrtMallocHost((void **)(&src0Host), fileSize);
    aclrtMallocHost((void **)(&src1Host), fileSize);

    aclrtMalloc((void **)&dstDevice, fileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void **)&src0Device, fileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void **)&src1Device, fileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/input1.bin", fileSize, src0Host, fileSize));
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/input2.bin", fileSize, src1Host, fileSize));

    aclrtMemcpy(src0Device, fileSize, src0Host, fileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src1Device, fileSize, src1Host, fileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    LaunchTAdd<T, kGRows_, kGCols_, kTRows_, kTCols_>(dstDevice, src0Device, src1Device, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, fileSize, dstDevice, fileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output.bin", dstHost, fileSize);

    aclrtFree(dstDevice);
    aclrtFree(src0Device);
    aclrtFree(src1Device);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(src0Host);
    aclrtFreeHost(src1Host);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<T> golden(fileSize);
    std::vector<T> devFinal(fileSize);
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/golden.bin", fileSize, golden.data(), fileSize));
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/output.bin", fileSize, devFinal.data(), fileSize));

    bool ret = ResultCmp<T>(golden, devFinal, 0.001f);

    EXPECT_TRUE(ret);
}

TEST_F(TADDTest, case_float_64x64_64x64_64x64)
{
    test_tadd<float, 64, 64, 64, 64>();
}
TEST_F(TADDTest, case_int32_64x64_64x64_64x64)
{
    test_tadd<int32_t, 64, 64, 64, 64>();
}
TEST_F(TADDTest, case_int16_64x64_64x64_64x64)
{
    test_tadd<int16_t, 64, 64, 64, 64>();
}
TEST_F(TADDTest, case_half_16x256_16x256_16x256)
{
    test_tadd<aclFloat16, 16, 256, 16, 256>();
}

TEST_F(TADDTest, case_ub_gm_float_64x64_mock_callbacks)
{
    MockVectorAddRun run;
    ScopedUbGmRunContext scope(&run.context);

    run.launch();
    pto::cpu::ub_gm::fenceWritableBindings(run.context);

    EXPECT_EQ(run.backend.read_count, 2u);
    EXPECT_EQ(run.backend.write_count, 1u);
    EXPECT_EQ(run.backend.fence_count, 1u);
    EXPECT_EQ(run.backend.read_bytes, MockVectorAddRun::kBytes * 2);
    EXPECT_EQ(run.backend.write_bytes, MockVectorAddRun::kBytes);
    for (size_t index = 0; index < MockVectorAddRun::kElements; ++index) {
        EXPECT_FLOAT_EQ(run.output(index), static_cast<float>(index * 3));
    }
}

TEST_F(TADDTest, case_ub_gm_rejects_oob_store)
{
    MockVectorAddRun run;
    run.bindings[2].aperture_length -= sizeof(float);
    ScopedUbGmRunContext scope(&run.context);

    expect_ub_gm_error([&run]() { run.launch(); }, ErrorCode::BadMemref);
    EXPECT_EQ(run.backend.write_count, 0u);
}

TEST_F(TADDTest, case_ub_gm_contiguous_tail_tile)
{
    MockVectorAddRun run;
    ScopedUbGmRunContext scope(&run.context);

    run.launch_tail();
    pto::cpu::ub_gm::fenceWritableBindings(run.context);

    EXPECT_EQ(run.backend.read_count, 2u);
    EXPECT_EQ(run.backend.write_count, 1u);
    EXPECT_EQ(run.backend.fence_count, 1u);
    EXPECT_EQ(run.backend.read_bytes, 15u * sizeof(float) * 2);
    EXPECT_EQ(run.backend.write_bytes, 15u * sizeof(float));
    for (size_t index = 0; index < 15; ++index) {
        EXPECT_FLOAT_EQ(run.output(index), static_cast<float>(index * 3));
    }
}

TEST_F(TADDTest, case_ub_gm_rejects_read_only_store)
{
    MockVectorAddRun run;
    run.bindings[2].access = static_cast<uint32_t>(Access::Read);
    ScopedUbGmRunContext scope(&run.context);

    expect_ub_gm_error([&run]() { run.launch(); }, ErrorCode::AccessDenied);
    EXPECT_EQ(run.backend.write_count, 0u);
}

TEST_F(TADDTest, case_ub_gm_propagates_callback_failure)
{
    MockVectorAddRun run;
    run.backend.fail_read = true;
    ScopedUbGmRunContext scope(&run.context);

    expect_ub_gm_error([&run]() { run.launch(); }, ErrorCode::CallbackFailed);
    EXPECT_EQ(run.backend.write_count, 0u);
}

TEST_F(TADDTest, case_ub_gm_unbind_after_use_fails_closed)
{
    MockVectorAddRun run;
    {
        ScopedUbGmRunContext scope(&run.context);
        run.launch();
    }

    expect_ub_gm_error([&run]() { run.launch(); }, ErrorCode::Unbound);
}

#ifdef CPU_SIM_BFLOAT_ENABLED
TEST_F(TADDTest, case_bf16_16x256_16x256_16x256)
{
    test_tadd<bfloat16_t, 16, 256, 16, 256>();
}
#endif
