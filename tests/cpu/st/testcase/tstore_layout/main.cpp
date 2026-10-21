/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// TSTORE of a single-row or single-column tile paired with the other GlobalTensor layout:
// the hardware writes one contiguous burst and ignores the other axis' stride.

#include <pto/pto-inst.hpp>

#include <gtest/gtest.h>
#include <array>
#include <vector>

using namespace pto;

namespace {

constexpr int kRows = 16;
constexpr int kPitch = 8; // ND row stride of the [N, kPitch] global buffer

class TStoreLayoutTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

template <typename T, int ValidCols, int ColumnStride, AtomicType Atomic = AtomicType::AtomicNone>
void checkPaddedRows(int prefix = 8)
{
    constexpr int rows = 4;
    constexpr int cols = 32;
    constexpr int pitch = 80;
    using RowTile = Tile<TileType::Vec, T, rows, cols, BLayout::RowMajor, -1, -1>;
    using GlobalND = GlobalTensor<
        T, pto::Shape<1, 1, 1, rows, cols>, pto::Stride<rows * pitch, rows * pitch, rows * pitch, pitch, ColumnStride>>;
    std::vector<T> global(rows * pitch + 2 * prefix, static_cast<T>(-7));
    RowTile src(3, ValidCols);
    TASSIGN(src, 0);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            src.SetElement(row, col, static_cast<T>(row * cols + col + 1));
        }
    }
    GlobalND dst(
        global.data() + prefix, pto::Shape<1, 1, 1, rows, cols>(),
        pto::Stride<rows * pitch, rows * pitch, rows * pitch, pitch, ColumnStride>());
    TSTORE<RowTile, GlobalND, Atomic>(dst, src);
    for (size_t index = 0; index < global.size(); ++index) {
        float expected = -7;
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < ValidCols; ++col) {
                if (index == static_cast<size_t>(prefix + row * pitch + col * ColumnStride)) {
                    expected = static_cast<float>(row * cols + col + 1);
                    if constexpr (Atomic == AtomicType::AtomicAdd) {
                        expected -= 7;
                    }
                }
            }
        }
        EXPECT_FLOAT_EQ(static_cast<float>(global[index]), expected) << "element " << index;
    }
}

TEST_F(TStoreLayoutTest, contiguous_rows_preserve_pitch_and_inactive_rows) { checkPaddedRows<float, 16, 1>(); }

TEST_F(TStoreLayoutTest, partial_and_strided_rows_preserve_untouched_values)
{
    checkPaddedRows<float, 9, 1>();
    checkPaddedRows<float, 16, 2>();
    checkPaddedRows<float, 16, 1>(9);
}

TEST_F(TStoreLayoutTest, contiguous_atomic_store_still_adds) { checkPaddedRows<float, 16, 1, AtomicType::AtomicAdd>(); }

TEST_F(TStoreLayoutTest, row_crossing_page_boundaries_preserves_canaries)
{
    constexpr size_t cols = 2048;
    constexpr size_t begin = 4096 - 16;
    alignas(4096) std::array<unsigned char, 16384> bytes;
    bytes.fill(0x5a);
    using RowTile = Tile<TileType::Vec, float, 1, cols>;
    using GlobalND = GlobalTensor<float, pto::Shape<1, 1, 1, 1, cols>, pto::Stride<cols, cols, cols, cols, 1>>;
    RowTile src;
    TASSIGN(src, 0);
    for (size_t col = 0; col < cols; ++col) {
        src.SetElement(0, col, static_cast<float>(col % 257));
    }
    auto* output = reinterpret_cast<float*>(bytes.data() + begin);
    GlobalND dst(output, pto::Shape<1, 1, 1, 1, cols>(), pto::Stride<cols, cols, cols, cols, 1>());
    TSTORE(dst, src);
    for (size_t col = 0; col < cols; ++col) {
        EXPECT_FLOAT_EQ(output[col], static_cast<float>(col % 257));
    }
    for (size_t i = 0; i < bytes.size(); ++i) {
        if (i < begin || i >= begin + cols * sizeof(float)) {
            EXPECT_EQ(bytes[i], 0x5a) << "canary " << i;
        }
    }
}

#if defined(CPU_SIM_BFLOAT_ENABLED)
TEST_F(TStoreLayoutTest, contiguous_bfloat_rows_preserve_pitch_and_inactive_rows)
{
    checkPaddedRows<bfloat16_t, 16, 1>();
    checkPaddedRows<bfloat16_t, 9, 1>();
}
#endif

TEST_F(TStoreLayoutTest, store_colmajor_tile_through_nd_tensor_is_contiguous)
{
    using ColTile = Tile<TileType::Vec, float, kRows, 1, BLayout::ColMajor>;
    using GlobalND = GlobalTensor<float, pto::Shape<1, 1, 1, kRows, 1>, pto::Stride<128, 128, 128, kPitch, 1>>;

    std::vector<float> global(static_cast<std::size_t>(kRows) * kPitch, -1.0f);

    ColTile src;
    TASSIGN(src, 0);
    for (int r = 0; r < kRows; ++r) {
        src.data()[GetTileElementOffset<ColTile>(r, 0)] = static_cast<float>(r + 1);
    }

    GlobalND dst(global.data(), pto::Shape<1, 1, 1, kRows, 1>(), pto::Stride<128, 128, 128, kPitch, 1>());
    TSTORE(dst, src);

    for (int r = 0; r < kRows; ++r) {
        EXPECT_FLOAT_EQ(global[r], static_cast<float>(r + 1)) << "contiguous element " << r;
    }
    for (std::size_t i = kRows; i < global.size(); ++i) {
        EXPECT_FLOAT_EQ(global[i], -1.0f) << "untouched element " << i;
    }
}

TEST_F(TStoreLayoutTest, store_then_dense_load_round_trips)
{
    using ColTile = Tile<TileType::Vec, float, kRows, 1, BLayout::ColMajor>;
    using BlockTile = Tile<TileType::Vec, float, kRows, kPitch>;
    using GlobalCol = GlobalTensor<float, pto::Shape<1, 1, 1, kRows, 1>, pto::Stride<128, 128, 128, kPitch, 1>>;
    using GlobalBlock = GlobalTensor<float, pto::Shape<1, 1, 1, kRows, kPitch>, pto::Stride<128, 128, 128, kPitch, 1>>;

    std::vector<float> global(static_cast<std::size_t>(kRows) * kPitch, 0.0f);

    ColTile src;
    TASSIGN(src, 0);
    for (int r = 0; r < kRows; ++r) {
        src.data()[GetTileElementOffset<ColTile>(r, 0)] = static_cast<float>(100 + r);
    }
    GlobalCol colView(global.data(), pto::Shape<1, 1, 1, kRows, 1>(), pto::Stride<128, 128, 128, kPitch, 1>());
    TSTORE(colView, src);

    BlockTile block;
    TASSIGN(block, static_cast<int>(sizeof(float)) * kRows);
    GlobalBlock blockView(global.data(), pto::Shape<1, 1, 1, kRows, kPitch>(), pto::Stride<128, 128, 128, kPitch, 1>());
    TLOAD(block, blockView);

    for (int r = 0; r < kRows; ++r) {
        EXPECT_FLOAT_EQ(block.data()[r], static_cast<float>(100 + r)) << "round trip element " << r;
    }
}

TEST_F(TStoreLayoutTest, store_single_row_tile_through_dn_tensor_is_contiguous)
{
    constexpr int kCols = 16;
    constexpr int kColPitch = 8; // DN column stride of the global buffer
    using RowTile = Tile<TileType::Vec, float, 1, kCols>;
    using GlobalDN =
        GlobalTensor<float, pto::Shape<1, 1, 1, 1, kCols>, pto::Stride<128, 128, 128, 1, kColPitch>, pto::Layout::DN>;

    std::vector<float> global(static_cast<std::size_t>(kCols) * kColPitch, -1.0f);

    RowTile src;
    TASSIGN(src, 0);
    for (int c = 0; c < kCols; ++c) {
        src.data()[GetTileElementOffset<RowTile>(0, c)] = static_cast<float>(c + 1);
    }

    GlobalDN dst(global.data(), pto::Shape<1, 1, 1, 1, kCols>(), pto::Stride<128, 128, 128, 1, kColPitch>());
    TSTORE(dst, src);

    for (int c = 0; c < kCols; ++c) {
        EXPECT_FLOAT_EQ(global[c], static_cast<float>(c + 1)) << "contiguous element " << c;
    }
    for (std::size_t i = kCols; i < global.size(); ++i) {
        EXPECT_FLOAT_EQ(global[i], -1.0f) << "untouched element " << i;
    }
}

TEST_F(TStoreLayoutTest, matching_dn_layout_is_unchanged)
{
    using ColTile = Tile<TileType::Vec, float, kRows, 1, BLayout::ColMajor>;
    using GlobalDN =
        GlobalTensor<float, pto::Shape<1, 1, 1, kRows, 1>, pto::Stride<kRows, kRows, kRows, 1, kRows>, pto::Layout::DN>;

    std::vector<float> global(kRows, 0.0f);

    ColTile src;
    TASSIGN(src, 0);
    for (int r = 0; r < kRows; ++r) {
        src.data()[GetTileElementOffset<ColTile>(r, 0)] = static_cast<float>(r * 3 + 1);
    }

    GlobalDN dst(global.data(), pto::Shape<1, 1, 1, kRows, 1>(), pto::Stride<kRows, kRows, kRows, 1, kRows>());
    TSTORE(dst, src);

    for (int r = 0; r < kRows; ++r) {
        EXPECT_FLOAT_EQ(global[r], static_cast<float>(r * 3 + 1)) << "dn element " << r;
    }
}

} // namespace
