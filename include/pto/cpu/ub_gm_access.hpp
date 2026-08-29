/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PTO_CPU_UB_GM_ACCESS_H_
#define PTO_CPU_UB_GM_ACCESS_H_

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace pto::cpu::ub_gm {

constexpr uintptr_t kApertureBase = 0x700000000000ULL;
constexpr uint64_t kApertureLength = 0x010000000000ULL;
constexpr size_t kMaxBindings = 256;

enum class Access : uint32_t {
    Read = 1,
    Write = 2,
    ReadWrite = 3,
};

enum class ErrorCode : uint32_t {
    BadMemref = 3,
    Unbound = 4,
    AccessDenied = 5,
    CallbackFailed = 7,
    ExecutionFailed = 8,
};

inline const char *errorCodeString(ErrorCode code)
{
    switch (code) {
        case ErrorCode::BadMemref:
            return "pto_ub_gm_bad_memref";
        case ErrorCode::Unbound:
            return "pto_ub_gm_unbound";
        case ErrorCode::AccessDenied:
            return "pto_ub_gm_access_denied";
        case ErrorCode::CallbackFailed:
            return "pto_ub_gm_callback_failed";
        case ErrorCode::ExecutionFailed:
            return "pto_ub_gm_execution_failed";
    }
    return "pto_ub_gm_execution_failed";
}

class Error : public std::runtime_error {
public:
    explicit Error(ErrorCode code) : std::runtime_error(errorCodeString(code)), code_(code) {}

    [[nodiscard]] ErrorCode code() const noexcept { return code_; }

private:
    ErrorCode code_;
};

struct Binding {
    uint64_t request_id;
    uint64_t binding_id;
    uint64_t aperture_base;
    uint64_t aperture_length;
    uint64_t ub_gm_base;
    uint64_t mapped_length;
    uint32_t access;
    uint32_t flags;
    uint64_t backend_cookie;
};

using ReadFn = int (*)(
    void *context, uint64_t request_id, uint64_t binding_id, uint64_t ub_gm_addr, void *dst, uint64_t length
);
using WriteFn = int (*)(
    void *context, uint64_t request_id, uint64_t binding_id, uint64_t ub_gm_addr, const void *src, uint64_t length
);
using FenceFn = int (*)(
    void *context, uint64_t request_id, uint64_t binding_id, uint64_t ub_gm_addr, uint64_t length, uint32_t flags
);

struct AccessOps {
    ReadFn read;
    WriteFn write;
    FenceFn fence;
};

struct RunContext {
    uint64_t request_id;
    const Binding *bindings;
    size_t binding_count;
    const AccessOps *ops;
    void *backend_context;
};

using CurrentRunContextFn = const RunContext *(*)();

inline std::atomic<CurrentRunContextFn> &runContextProvider()
{
    static std::atomic<CurrentRunContextFn> provider{nullptr};
    return provider;
}

inline void installRunContextProvider(CurrentRunContextFn provider)
{
    runContextProvider().store(provider, std::memory_order_release);
}

inline const RunContext *currentRunContext()
{
    CurrentRunContextFn provider = runContextProvider().load(std::memory_order_acquire);
    return provider == nullptr ? nullptr : provider();
}

inline bool checkedEnd(uint64_t start, uint64_t length, uint64_t *end)
{
    if (length == 0 || start > std::numeric_limits<uint64_t>::max() - length) {
        return false;
    }
    *end = start + length;
    return true;
}

inline bool checkedAdd(uint64_t lhs, uint64_t rhs, uint64_t *sum)
{
    if (lhs > std::numeric_limits<uint64_t>::max() - rhs) {
        return false;
    }
    *sum = lhs + rhs;
    return true;
}

inline bool checkedMul(uint64_t lhs, uint64_t rhs, uint64_t *product)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    *product = lhs * rhs;
    return true;
}

inline bool isReservedAddress(uintptr_t address)
{
    return address >= kApertureBase && address - kApertureBase < kApertureLength;
}

inline uint64_t contiguousElementCount(const uint64_t *shapes, const uint64_t *strides, size_t rank)
{
    if (shapes == nullptr || strides == nullptr || rank == 0) {
        throw Error(ErrorCode::BadMemref);
    }
    uint64_t elements = 1;
    uint64_t expected_stride = 1;
    for (size_t reverse = 0; reverse < rank; ++reverse) {
        const size_t index = rank - reverse - 1;
        if (shapes[index] == 0 || (shapes[index] > 1 && strides[index] != expected_stride) ||
            expected_stride > std::numeric_limits<uint64_t>::max() / shapes[index]) {
            throw Error(ErrorCode::BadMemref);
        }
        expected_stride *= shapes[index];
        elements = expected_stride;
    }
    return elements;
}

struct ElementRange {
    uint64_t offset;
    uint64_t count;
};

struct TensorAccessPlan {
    uint64_t logicalElements;
    uint64_t storageElements;
    std::vector<ElementRange> ranges;
};

inline TensorAccessPlan tensorAccessPlan(const uint64_t *shapes, const uint64_t *strides, size_t rank,
                                         uint64_t maxLogicalElements = std::numeric_limits<uint64_t>::max())
{
    if (shapes == nullptr || strides == nullptr || rank == 0 || rank > 5) {
        throw Error(ErrorCode::BadMemref);
    }

    uint64_t logicalElements = 1;
    uint64_t maxOffset = 0;
    for (size_t index = 0; index < rank; ++index) {
        if (shapes[index] == 0 || strides[index] == 0 ||
            !checkedMul(logicalElements, shapes[index], &logicalElements)) {
            throw Error(ErrorCode::BadMemref);
        }
        uint64_t dimOffset = 0;
        if (!checkedMul(shapes[index] - 1, strides[index], &dimOffset) ||
            !checkedAdd(maxOffset, dimOffset, &maxOffset)) {
            throw Error(ErrorCode::BadMemref);
        }
    }
    if (logicalElements > maxLogicalElements || logicalElements > std::numeric_limits<size_t>::max() ||
        maxOffset == std::numeric_limits<uint64_t>::max()) {
        throw Error(ErrorCode::BadMemref);
    }

    std::vector<uint64_t> offsets;
    offsets.reserve(static_cast<size_t>(logicalElements));
    for (uint64_t linear = 0; linear < logicalElements; ++linear) {
        uint64_t remainder = linear;
        uint64_t offset = 0;
        for (size_t reverse = 0; reverse < rank; ++reverse) {
            const size_t index = rank - reverse - 1;
            const uint64_t coordinate = remainder % shapes[index];
            remainder /= shapes[index];
            uint64_t term = 0;
            if (!checkedMul(coordinate, strides[index], &term) || !checkedAdd(offset, term, &offset)) {
                throw Error(ErrorCode::BadMemref);
            }
        }
        offsets.push_back(offset);
    }
    std::sort(offsets.begin(), offsets.end());

    TensorAccessPlan plan{logicalElements, maxOffset + 1, {}};
    plan.ranges.reserve(offsets.size());
    for (uint64_t offset : offsets) {
        if (!plan.ranges.empty()) {
            ElementRange &last = plan.ranges.back();
            uint64_t lastEnd = 0;
            if (!checkedAdd(last.offset, last.count, &lastEnd)) {
                throw Error(ErrorCode::BadMemref);
            }
            if (offset < lastEnd) {
                throw Error(ErrorCode::BadMemref);
            }
            if (offset == lastEnd) {
                ++last.count;
                continue;
            }
        }
        plan.ranges.push_back(ElementRange{offset, 1});
    }
    return plan;
}

struct Resolution {
    const RunContext *run;
    const Binding *binding;
    uint64_t ub_gm_addr;
};

template <typename TileData, typename GlobalData>
TensorAccessPlan tileAccessPlan(const GlobalData& tensor)
{
    uint64_t shapes[5];
    uint64_t strides[5];
    for (int dim = 0; dim < 5; ++dim) {
        shapes[dim] = static_cast<uint64_t>(tensor.GetShape(dim));
        strides[dim] = static_cast<uint64_t>(tensor.GetStride(dim));
    }
    uint64_t tileElements;
    if (!checkedMul(TileData::Rows, TileData::Cols, &tileElements)) {
        throw Error(ErrorCode::BadMemref);
    }
    return tensorAccessPlan(shapes, strides, 5, tileElements);
}

inline Resolution resolve(uintptr_t address, uint64_t length, Access access)
{
    if (!isReservedAddress(address)) {
        return {nullptr, nullptr, 0};
    }

    uint64_t request_end = 0;
    const uint64_t request_start = static_cast<uint64_t>(address);
    if (!checkedEnd(request_start, length, &request_end) || request_end - kApertureBase > kApertureLength) {
        throw Error(ErrorCode::BadMemref);
    }

    const RunContext *run = currentRunContext();
    if (run == nullptr || run->request_id == 0 || run->bindings == nullptr || run->binding_count == 0) {
        throw Error(ErrorCode::Unbound);
    }
    if (run->binding_count > kMaxBindings || run->ops == nullptr) {
        throw Error(ErrorCode::BadMemref);
    }

    const Binding *match = nullptr;
    for (size_t index = 0; index < run->binding_count; ++index) {
        const Binding &binding = run->bindings[index];
        uint64_t binding_end = 0;
        if (binding.request_id != run->request_id || binding.binding_id == 0 || binding.flags != 0 ||
            !isReservedAddress(static_cast<uintptr_t>(binding.aperture_base)) ||
            !checkedEnd(binding.aperture_base, binding.aperture_length, &binding_end) ||
            binding_end - kApertureBase > kApertureLength || binding.mapped_length < binding.aperture_length ||
            binding.ub_gm_base == 0 ||
            binding.ub_gm_base > std::numeric_limits<uint64_t>::max() - binding.mapped_length ||
            (binding.access != static_cast<uint32_t>(Access::Read) &&
             binding.access != static_cast<uint32_t>(Access::Write) &&
             binding.access != static_cast<uint32_t>(Access::ReadWrite))) {
            throw Error(ErrorCode::BadMemref);
        }
        const bool overlaps = request_start < binding_end && request_end > binding.aperture_base;
        if (overlaps) {
            if (request_start < binding.aperture_base || request_end > binding_end || match != nullptr) {
                throw Error(ErrorCode::BadMemref);
            }
            match = &binding;
        }
    }
    if (match == nullptr) {
        throw Error(ErrorCode::Unbound);
    }

    const uint32_t required = static_cast<uint32_t>(access);
    if ((match->access & required) != required) {
        throw Error(ErrorCode::AccessDenied);
    }
    const uint64_t offset = request_start - match->aperture_base;
    uint64_t ub_gm_addr = 0;
    if (!checkedAdd(match->ub_gm_base, offset, &ub_gm_addr)) {
        throw Error(ErrorCode::BadMemref);
    }
    uint64_t ub_gm_end = 0;
    if (!checkedEnd(ub_gm_addr, length, &ub_gm_end) || ub_gm_end - match->ub_gm_base > match->mapped_length) {
        throw Error(ErrorCode::BadMemref);
    }
    return {run, match, ub_gm_addr};
}

inline bool read(const void *address, void *dst, uint64_t length)
{
    Resolution resolution = resolve(reinterpret_cast<uintptr_t>(address), length, Access::Read);
    if (resolution.binding == nullptr) {
        return false;
    }
    if (resolution.run->ops->read == nullptr ||
        resolution.run->ops->read(
            resolution.run->backend_context, resolution.run->request_id, resolution.binding->binding_id,
            resolution.ub_gm_addr, dst, length
        ) != 0) {
        throw Error(ErrorCode::CallbackFailed);
    }
    return true;
}

inline bool write(void *address, const void *src, uint64_t length)
{
    Resolution resolution = resolve(reinterpret_cast<uintptr_t>(address), length, Access::Write);
    if (resolution.binding == nullptr) {
        return false;
    }
    if (resolution.run->ops->write == nullptr ||
        resolution.run->ops->write(
            resolution.run->backend_context, resolution.run->request_id, resolution.binding->binding_id,
            resolution.ub_gm_addr, src, length
        ) != 0) {
        throw Error(ErrorCode::CallbackFailed);
    }
    return true;
}

inline void fenceWritableBindings(const RunContext &run)
{
    if (run.ops == nullptr || run.ops->fence == nullptr) {
        throw Error(ErrorCode::CallbackFailed);
    }
    for (size_t index = 0; index < run.binding_count; ++index) {
        const Binding &binding = run.bindings[index];
        if ((binding.access & static_cast<uint32_t>(Access::Write)) == 0) {
            continue;
        }
        Resolution resolution = resolve(
            static_cast<uintptr_t>(binding.aperture_base), binding.aperture_length, Access::Write
        );
        if (resolution.binding != &binding ||
            run.ops->fence(
                run.backend_context, run.request_id, binding.binding_id, binding.ub_gm_base, binding.aperture_length, 0
            ) != 0) {
            throw Error(ErrorCode::CallbackFailed);
        }
    }
}

} // namespace pto::cpu::ub_gm

#endif // PTO_CPU_UB_GM_ACCESS_H_
