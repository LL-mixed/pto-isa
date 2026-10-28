/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>
#include <gtest/gtest.h>
#include <pto/pto-inst.hpp>

namespace {
template <pto::SyncCoreType CoreType>
void checkBarrier(int participants)
{
    alignas(64) int32_t workspace[16]{};
    using Shape = pto::Shape<1, 1, 1, 1, 16>;
    using Stride = pto::Stride<16, 16, 16, 16, 1>;
    pto::GlobalTensor<int32_t, Shape, Stride> global(workspace);
    std::vector<std::atomic<int>> payload(participants);
    for (auto& value : payload) {
        value.store(0);
    }
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    for (int lane = 0; lane < participants; ++lane) {
        workers.emplace_back([&, lane] {
            for (int epoch = 1; epoch <= 8; ++epoch) {
                if (lane == participants - 1) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                payload[lane].store(epoch, std::memory_order_relaxed);
                pto::SYNCALL<pto::SyncAllMode::Soft, CoreType>(global, participants);
                for (const auto& value : payload) {
                    if (value.load(std::memory_order_relaxed) != epoch) {
                        failures.fetch_add(1);
                    }
                }
                pto::SYNCALL<pto::SyncAllMode::Soft, CoreType>(global, participants);
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    EXPECT_EQ(failures.load(), 0);
    EXPECT_EQ(workspace[0], participants * 16);
}
} // namespace

TEST(SyncAll, MixedParticipantsPublishAndRepeat) { checkBarrier<pto::SyncCoreType::Mix>(24); }
TEST(SyncAll, VectorParticipantsPublishAndRepeat) { checkBarrier<pto::SyncCoreType::AIVOnly>(4); }
TEST(SyncAll, CubeParticipantsPublishAndRepeat) { checkBarrier<pto::SyncCoreType::AICOnly>(4); }
TEST(SyncAll, IndependentWorkspaces)
{
    std::thread first([] { checkBarrier<pto::SyncCoreType::Mix>(6); });
    checkBarrier<pto::SyncCoreType::Mix>(9);
    first.join();
}

TEST(SyncAll, RejectInvalidCountsBeforeArrival)
{
    alignas(64) int32_t workspace[16]{};
    EXPECT_THROW(pto::CPU_SYNCALL_SOFT_BARRIER(workspace, 0), std::invalid_argument);
    EXPECT_THROW(pto::CPU_SYNCALL_SOFT_BARRIER(workspace, -1), std::invalid_argument);
    EXPECT_THROW(pto::CPU_SYNCALL_SOFT_BARRIER(nullptr, 1), std::invalid_argument);
    EXPECT_EQ(workspace[0], 0);
}

TEST(SyncAll, RejectCounterOverflowBeforeArrival)
{
    alignas(64) int32_t workspace[16]{};
    workspace[0] = std::numeric_limits<int32_t>::max();
    EXPECT_THROW(pto::CPU_SYNCALL_SOFT_BARRIER(workspace, 2), std::overflow_error);
    EXPECT_EQ(workspace[0], std::numeric_limits<int32_t>::max());
}
