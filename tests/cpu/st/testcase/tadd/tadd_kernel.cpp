/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
#include <pto/common/constants.hpp>
#include <algorithm>

using namespace pto;

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
AICORE void runTAdd(__gm__ T __out__* out, __gm__ T __in__* src0, __gm__ T __in__* src1)
{
    using DynShapeDim5 = Shape<1, 1, 1, kGRows_, kGCols_>;
    using DynStridDim5 = Stride<1, 1, 1, kGCols_, 1>;
    using GlobalData = GlobalTensor<T, DynShapeDim5, DynStridDim5>;
    using TileData = Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;
    constexpr int validRows = std::min(kGRows_, kTRows_);
    constexpr int validCols = std::min(kGCols_, kTCols_);
    TileData src0Tile(validRows, validCols);
    TileData src1Tile(validRows, validCols);
    TileData dstTile(validRows, validCols);
    TASSIGN(src0Tile, 0x0);
    TASSIGN(src1Tile, src0Tile.GetSizeInBytes());
    TASSIGN(dstTile, src0Tile.GetSizeInBytes() + src1Tile.GetSizeInBytes());

    GlobalData src0Global(src0);
    GlobalData src1Global(src1);
    GlobalData dstGlobal(out);

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TADD(dstTile, src0Tile, src1Tile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void LaunchTAdd(T* out, T* src0, T* src1, void* stream)
{
    if constexpr (std::is_same_v<T, aclFloat16>)
        runTAdd<half, kGRows_, kGCols_, kTRows_, kTCols_>((half*)(out), (half*)(src0), (half*)(src1));
    else
        runTAdd<T, kGRows_, kGCols_, kTRows_, kTCols_>(out, src0, src1);
}

template <int kRows, int kCols>
AICORE void runTAddMixedValidShape(
    __gm__ int32_t __out__* out, __gm__ int32_t __in__* src0, __gm__ int32_t __in__* src1)
{
    using DynShapeDim5 = Shape<1, 1, 1, kRows, kCols>;
    using DynStridDim5 = Stride<1, 1, 1, kCols, 1>;
    using GlobalData = GlobalTensor<int32_t, DynShapeDim5, DynStridDim5>;
    using DynamicTile = Tile<TileType::Vec, int32_t, kRows, kCols, BLayout::RowMajor, -1, -1>;
    using StaticTile = Tile<TileType::Vec, int32_t, kRows, kCols, BLayout::RowMajor, kRows, kCols>;

    DynamicTile dstTile(kRows, kCols);
    StaticTile src0Tile;
    DynamicTile src1Tile(kRows, kCols);
    TASSIGN(dstTile, 0x0);
    TASSIGN(src0Tile, 0x4000);
    TASSIGN(src1Tile, 0x8000);

    GlobalData src0Global(src0);
    GlobalData src1Global(src1);
    GlobalData dstGlobal(out);

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
    TADD(dstTile, src0Tile, src1Tile);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <int kRows, int kCols>
void LaunchTAddMixedValidShape(int32_t* out, int32_t* src0, int32_t* src1, void* stream)
{
    (void)stream;
    runTAddMixedValidShape<kRows, kCols>(out, src0, src1);
}

template void LaunchTAddMixedValidShape<64, 64>(int32_t* out, int32_t* src0, int32_t* src1, void* stream);

template <typename GlobalData, typename TileData>
AICORE void runTAddLayout(__gm__ float __out__ *out, __gm__ float __in__ *src0, __gm__ float __in__ *src1,
                          int validRows, int validCols)
{
    TileData src0Tile(validRows, validCols);
    TileData src1Tile(validRows, validCols);
    TileData dstTile(validRows, validCols);
    TASSIGN(src0Tile, 0x0);
    TASSIGN(src1Tile, 0x4000);
    TASSIGN(dstTile, 0x8000);

    GlobalData src0Global(src0);
    GlobalData src1Global(src1);
    GlobalData dstGlobal(out);

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TADD(dstTile, src0Tile, src1Tile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
}

void LaunchTAddUbGmStrided(float *out, float *src0, float *src1, void *stream)
{
    (void)stream;
    using TensorShape = Shape<1, 1, 1, 3, 5>;
    using TensorStride = Stride<24, 24, 24, 8, 1>;
    using GlobalData = GlobalTensor<float, TensorShape, TensorStride, Layout::ND>;
    using TileData = Tile<TileType::Vec, float, 4, 8, BLayout::RowMajor, -1, -1>;
    runTAddLayout<GlobalData, TileData>(out, src0, src1, 3, 5);
}

void LaunchTAddUbGmDn(float *out, float *src0, float *src1, void *stream)
{
    (void)stream;
    using TensorShape = Shape<1, 1, 1, 3, 5>;
    using TensorStride = Stride<15, 15, 15, 1, 3>;
    using GlobalData = GlobalTensor<float, TensorShape, TensorStride, Layout::DN>;
    using TileData = Tile<TileType::Vec, float, 8, 8, BLayout::ColMajor, -1, -1>;
    runTAddLayout<GlobalData, TileData>(out, src0, src1, 3, 5);
}

void LaunchTAddUbGmNz(float *out, float *src0, float *src1, void *stream)
{
    (void)stream;
    using TensorShape = Shape<1, 1, 1, 16, 8>;
    using TensorStride = Stride<128, 128, 128, 8, 1>;
    using GlobalData = GlobalTensor<float, TensorShape, TensorStride, Layout::NZ>;
    using TileData = Tile<TileType::Vec, float, 16, 8, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512>;
    runTAddLayout<GlobalData, TileData>(out, src0, src1, 16, 8);
}

template void LaunchTAdd<float, 3, 5, 4, 8>(float* out, float* src0, float* src1, void* stream);

template void LaunchTAdd<float, 64, 64, 64, 64>(float* out, float* src0, float* src1, void* stream);
template void LaunchTAdd<int32_t, 64, 64, 64, 64>(int32_t* out, int32_t* src0, int32_t* src1, void* stream);
template void LaunchTAdd<aclFloat16, 16, 256, 16, 256>(
    aclFloat16* out, aclFloat16* src0, aclFloat16* src1, void* stream);
template void LaunchTAdd<int16_t, 64, 64, 64, 64>(int16_t* out, int16_t* src0, int16_t* src1, void* stream);
template void LaunchTAdd<int64_t, 64, 64, 64, 64>(int64_t* out, int64_t* src0, int64_t* src1, void* stream);
template void LaunchTAdd<uint64_t, 64, 64, 64, 64>(uint64_t* out, uint64_t* src0, uint64_t* src1, void* stream);
#ifdef CPU_SIM_BFLOAT_ENABLED
template void LaunchTAdd<bfloat16_t, 16, 256, 16, 256>(
    bfloat16_t* out, bfloat16_t* src0, bfloat16_t* src1, void* stream);
#endif
