/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-3 -- Fast Cut-Out Shadows texture-space grid lookup and shadow any-hit filter
 * decision: wrap parity against Cycles' `ImageInterpolator`, CLIP outside/border-strip/inside
 * rules, 1-channel `alpha_one`, `probe_invert`, NaN/Inf/huge-UV guards, and transparent-hit
 * counting semantics. */

#include <climits>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "util/math.h"
#include "util/types.h"

#include "kernel/device/cpu/compat.h"
#include "kernel/device/cpu/globals.h"
#include "kernel/types.h"
#include "kernel/util/image.h"

#include "kernel/geom/bevel_cutout_bake.h"
#include "kernel/geom/bevel_cutout_lookup.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Pack a 2x2 block grid (4 blocks) into one uint word, with unused lanes UNKNOWN. */
uint pack_2x2(const uint s00, const uint s10, const uint s01, const uint s11)
{
  uint w = 0u;
  w |= bevel_cutout_pack_state(s00, 0u);
  w |= bevel_cutout_pack_state(s10, 1u);
  w |= bevel_cutout_pack_state(s01, 2u);
  w |= bevel_cutout_pack_state(s11, 3u);
  for (uint k = 4u; k < 16u; k++) {
    w |= bevel_cutout_pack_state(BEVEL_CUTOUT_UNKNOWN, k);
  }
  return w;
}

}  // namespace

/* --- Exact wrap parity against Cycles' ImageInterpolator ---------------------------------- */

TEST(BevelCutoutLookup, WrapPeriodicMatchesKernel)
{
  using I = ImageInterpolator<float, float>;
  for (int size = 1; size <= 17; size++) {
    for (int x = -64; x <= 64; x++) {
      const int got = bevel_cutout_wrap_periodic(x, size);
      const int want = I::wrap_periodic(x, size);
      EXPECT_EQ(got, want) << "x=" << x << " size=" << size;
      EXPECT_GE(got, 0);
      EXPECT_LT(got, size);
    }
  }
}

TEST(BevelCutoutLookup, WrapMirrorMatchesKernel)
{
  using I = ImageInterpolator<float, float>;
  for (int size = 1; size <= 17; size++) {
    for (int x = -64; x <= 64; x++) {
      const int got = bevel_cutout_wrap_mirror(x, size);
      const int want = I::wrap_mirror(x, size);
      EXPECT_EQ(got, want) << "x=" << x << " size=" << size;
      EXPECT_GE(got, 0);
      EXPECT_LT(got, size);
    }
  }
}

/* --- Flag packing, sentinels, and state inversion ----------------------------------------- */

TEST(BevelCutoutLookup, PackFlagsAndGridDims)
{
  EXPECT_EQ(BEVEL_CUTOUT_GRID_NONE, 0xFFFFFFFFu);
  EXPECT_EQ(BEVEL_CUTOUT_UV_NONE, INT_MIN);

  const uint flags = bevel_cutout_pack_shader_flags(
      true, BEVEL_CUTOUT_EXT_MIRROR, true, BEVEL_CUTOUT_INTERP_CUBIC, true, true);
  EXPECT_NE(flags & BEVEL_CUTOUT_FLAG_INVERT, 0u);
  EXPECT_EQ((flags >> BEVEL_CUTOUT_FLAG_EXT_SHIFT) & BEVEL_CUTOUT_FLAG_EXT_MASK,
            uint(BEVEL_CUTOUT_EXT_MIRROR));
  EXPECT_NE(flags & BEVEL_CUTOUT_FLAG_ALPHA_ONE, 0u);
  EXPECT_EQ((flags >> BEVEL_CUTOUT_FLAG_INTERP_SHIFT) & BEVEL_CUTOUT_FLAG_INTERP_MASK,
            uint(BEVEL_CUTOUT_INTERP_CUBIC));
  EXPECT_NE(flags & BEVEL_CUTOUT_FLAG_PROBE_OPAQUE, 0u);
  EXPECT_NE(flags & BEVEL_CUTOUT_FLAG_PROBE_INVERT, 0u);

  const uint dims = bevel_cutout_pack_grid_dims(321, 654);
  EXPECT_EQ(int(dims & 0xFFFFu), 321);
  EXPECT_EQ(int(dims >> 16), 654);

  EXPECT_EQ(bevel_cutout_invert_known_state(BEVEL_CUTOUT_TRANSPARENT), BEVEL_CUTOUT_OPAQUE);
  EXPECT_EQ(bevel_cutout_invert_known_state(BEVEL_CUTOUT_OPAQUE), BEVEL_CUTOUT_TRANSPARENT);
  EXPECT_EQ(bevel_cutout_invert_known_state(BEVEL_CUTOUT_UNKNOWN), BEVEL_CUTOUT_UNKNOWN);
}

/* --- UV grid lookup across extensions, CLIP strip, alpha_one, and probe_invert ------------ */

TEST(BevelCutoutLookup, UvStateRepeatExtendMirror)
{
  /* 8x8 image, block_shift=2 (B=4) -> 2x2 blocks:
   * (0,0)=TRANSPARENT, (1,0)=OPAQUE, (0,1)=UNKNOWN, (1,1)=TRANSPARENT. */
  const uint grid = pack_2x2(
      BEVEL_CUTOUT_TRANSPARENT, BEVEL_CUTOUT_OPAQUE, BEVEL_CUTOUT_UNKNOWN, BEVEL_CUTOUT_TRANSPARENT);

  /* Inside block centers. */
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.25f, 0.25f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_TRANSPARENT);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.75f, 0.25f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_OPAQUE);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.25f, 0.75f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);

  /* REPEAT wraps negative and >1 UVs. */
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(-0.25f, 1.25f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_OPAQUE); /* wraps to (0.75, 0.25) -> block (1,0) */

  /* EXTEND clamps out-of-bounds UVs to border blocks. */
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(-1.5f, -0.5f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_EXTEND, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_TRANSPARENT); /* clamps to (0,0) */
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(2.5f, -0.5f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_EXTEND, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_OPAQUE); /* clamps to (7,0) -> block (1,0) */

  /* MIRROR reflects across 0 and 1. */
  /* ix = floor(-0.25 * 8) = -2 -> wrap_mirror(-2, 8) = 1 -> block x=0; iy = 2 -> block y=0. */
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(-0.25f, 0.25f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_MIRROR, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_TRANSPARENT);
  /* ix = floor(1.25 * 8) = 10 -> wrap_mirror(10, 8) = 5 -> block x=1; iy = 2 -> block y=0. */
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(1.25f, 0.25f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_MIRROR, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_OPAQUE);
}

TEST(BevelCutoutLookup, ClipOutsideBorderStripAndInside)
{
  const uint grid = pack_2x2(
      BEVEL_CUTOUT_OPAQUE, BEVEL_CUTOUT_TRANSPARENT, BEVEL_CUTOUT_UNKNOWN, BEVEL_CUTOUT_OPAQUE);

  /* Test every interpolation mode's exact pad width for the filter-bleed border strip. */
  for (const int interp : {BEVEL_CUTOUT_INTERP_CLOSEST,
                           BEVEL_CUTOUT_INTERP_LINEAR,
                           BEVEL_CUTOUT_INTERP_CUBIC,
                           BEVEL_CUTOUT_INTERP_SMART})
  {
    const int pad = bevel_cutout_block_pad(interp);

    /* Inside [0, w) x [0, h) reads the baked grid. */
    EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.25f, 0.25f),
                                    8, 8, 2, 2, 2,
                                    BEVEL_CUTOUT_EXT_CLIP, interp,
                                    false, false, false, &grid),
              BEVEL_CUTOUT_OPAQUE);

    /* Filter-bleed border strip: [-pad, -1] and [w, w + pad - 1] MUST stay UNKNOWN. */
    for (int d = 1; d <= pad; d++) {
      const float u_left = (float(-d) + 0.5f) / 8.0f;
      const float u_right = (float(8 + d - 1) + 0.5f) / 8.0f;
      const float v_mid = 0.25f;
      for (const bool alpha_one : {false, true}) {
        for (const bool probe_inv : {false, true}) {
          EXPECT_EQ(bevel_cutout_uv_state(make_float2(u_left, v_mid),
                                          8, 8, 2, 2, 2,
                                          BEVEL_CUTOUT_EXT_CLIP, interp,
                                          false, alpha_one, probe_inv, &grid),
                    BEVEL_CUTOUT_UNKNOWN)
              << "interp=" << interp << " d=" << d;
          EXPECT_EQ(bevel_cutout_uv_state(make_float2(u_right, v_mid),
                                          8, 8, 2, 2, 2,
                                          BEVEL_CUTOUT_EXT_CLIP, interp,
                                          false, alpha_one, probe_inv, &grid),
                    BEVEL_CUTOUT_UNKNOWN)
              << "interp=" << interp << " d=" << d;
          EXPECT_EQ(bevel_cutout_uv_state(make_float2(v_mid, u_left),
                                          8, 8, 2, 2, 2,
                                          BEVEL_CUTOUT_EXT_CLIP, interp,
                                          false, alpha_one, probe_inv, &grid),
                    BEVEL_CUTOUT_UNKNOWN);
          EXPECT_EQ(bevel_cutout_uv_state(make_float2(v_mid, u_right),
                                          8, 8, 2, 2, 2,
                                          BEVEL_CUTOUT_EXT_CLIP, interp,
                                          false, alpha_one, probe_inv, &grid),
                    BEVEL_CUTOUT_UNKNOWN);
        }
      }
    }

    /* Strictly outside [-pad, w + pad): returns known state without needing grid_words. */
    const float u_far_lo = (float(-pad - 1) + 0.5f) / 8.0f;
    const float u_far_hi = (float(8 + pad) + 0.5f) / 8.0f;
    for (const float u_out : {u_far_lo, u_far_hi}) {
      /* 4-ch normal -> TRANSPARENT; 4-ch invert -> OPAQUE. */
      EXPECT_EQ(bevel_cutout_uv_state(make_float2(u_out, 0.25f),
                                      8, 8, 2, 2, 2,
                                      BEVEL_CUTOUT_EXT_CLIP, interp,
                                      false, false, false, nullptr),
                BEVEL_CUTOUT_TRANSPARENT);
      EXPECT_EQ(bevel_cutout_uv_state(make_float2(u_out, 0.25f),
                                      8, 8, 2, 2, 2,
                                      BEVEL_CUTOUT_EXT_CLIP, interp,
                                      true, false, false, nullptr),
                BEVEL_CUTOUT_OPAQUE);
      /* 1-ch (alpha_one) normal -> OPAQUE; 1-ch invert -> TRANSPARENT. */
      EXPECT_EQ(bevel_cutout_uv_state(make_float2(u_out, 0.25f),
                                      8, 8, 2, 2, 2,
                                      BEVEL_CUTOUT_EXT_CLIP, interp,
                                      false, true, false, nullptr),
                BEVEL_CUTOUT_OPAQUE);
      EXPECT_EQ(bevel_cutout_uv_state(make_float2(u_out, 0.25f),
                                      8, 8, 2, 2, 2,
                                      BEVEL_CUTOUT_EXT_CLIP, interp,
                                      true, true, false, nullptr),
                BEVEL_CUTOUT_TRANSPARENT);
      /* probe_invert flips outside CLIP known states too. */
      EXPECT_EQ(bevel_cutout_uv_state(make_float2(u_out, 0.25f),
                                      8, 8, 2, 2, 2,
                                      BEVEL_CUTOUT_EXT_CLIP, interp,
                                      false, false, true, nullptr),
                BEVEL_CUTOUT_OPAQUE);
      EXPECT_EQ(bevel_cutout_uv_state(make_float2(u_out, 0.25f),
                                      8, 8, 2, 2, 2,
                                      BEVEL_CUTOUT_EXT_CLIP, interp,
                                      false, true, true, nullptr),
                BEVEL_CUTOUT_TRANSPARENT);
    }
  }
}

TEST(BevelCutoutLookup, ProbeInvertSwapsKnownOnly)
{
  const uint grid = pack_2x2(
      BEVEL_CUTOUT_TRANSPARENT, BEVEL_CUTOUT_OPAQUE, BEVEL_CUTOUT_UNKNOWN, BEVEL_CUTOUT_TRANSPARENT);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.25f, 0.25f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, true, &grid),
            BEVEL_CUTOUT_OPAQUE);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.75f, 0.25f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, true, &grid),
            BEVEL_CUTOUT_TRANSPARENT);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.25f, 0.75f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, true, &grid),
            BEVEL_CUTOUT_UNKNOWN);
}

TEST(BevelCutoutLookup, NanInfHugeUvAndBadArgsGuards)
{
  const uint grid = 0u; /* all TRANSPARENT */
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  /* NaN / Inf UVs -> UNKNOWN. */
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(qnan, 0.5f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.5f, qnan),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_CLIP, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(inf, 0.5f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.5f, -inf),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_EXTEND, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);

  /* Huge UV past BEVEL_CUTOUT_MAX_TEXEL_COORD -> UNKNOWN. */
  const float huge = BEVEL_CUTOUT_MAX_TEXEL_COORD / 8.0f;
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(huge, 0.5f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.5f, -huge * 2.0f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_CLIP, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);

  /* Null grid words, invalid dims, invalid shift, unknown extension -> UNKNOWN. */
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.5f, 0.5f),
                                  8, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, nullptr),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.5f, 0.5f),
                                  0, 8, 2, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.5f, 0.5f),
                                  8, 8, 0, 2, 2,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.5f, 0.5f),
                                  8, 8, 2, 2, -1,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.5f, 0.5f),
                                  8, 8, 2, 2, 16,
                                  BEVEL_CUTOUT_EXT_REPEAT, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_uv_state(make_float2(0.5f, 0.5f),
                                  8, 8, 2, 2, 2,
                                  99, BEVEL_CUTOUT_INTERP_LINEAR,
                                  false, false, false, &grid),
            BEVEL_CUTOUT_UNKNOWN);
}

/* --- Primitive filter and transparent-hit counting ---------------------------------------- */

TEST(BevelCutoutLookup, NonTriangleIgnored)
{
  EXPECT_TRUE(bevel_cutout_hit_applies(PRIMITIVE_TRIANGLE));
  EXPECT_FALSE(bevel_cutout_hit_applies(PRIMITIVE_MOTION_TRIANGLE));
  EXPECT_FALSE(bevel_cutout_hit_applies(PRIMITIVE_CURVE_THICK));
  EXPECT_FALSE(bevel_cutout_hit_applies(PRIMITIVE_CURVE_RIBBON));
  EXPECT_FALSE(bevel_cutout_hit_applies(PRIMITIVE_POINT));
  EXPECT_FALSE(bevel_cutout_hit_applies(PRIMITIVE_LAMP));
  EXPECT_FALSE(bevel_cutout_hit_applies(PRIMITIVE_NONE));
}

TEST(BevelCutoutLookup, FilterActionCountingAndBounceLimit)
{
  /* Exact transparent hit counting: hits <= max_transparent_hits skip; hit max + 1 blocks. */
  uint hits = 0;
  EXPECT_EQ(bevel_cutout_filter_action(BEVEL_CUTOUT_TRANSPARENT, &hits, 2u),
            BEVEL_CUTOUT_FILTER_SKIP);
  EXPECT_EQ(hits, 1u);
  EXPECT_EQ(bevel_cutout_filter_action(BEVEL_CUTOUT_TRANSPARENT, &hits, 2u),
            BEVEL_CUTOUT_FILTER_SKIP);
  EXPECT_EQ(hits, 2u);
  EXPECT_EQ(bevel_cutout_filter_action(BEVEL_CUTOUT_TRANSPARENT, &hits, 2u),
            BEVEL_CUTOUT_FILTER_BLOCK);
  EXPECT_EQ(hits, 3u);

  /* max_transparent_hits == 0 blocks on the very first transparent hit. */
  uint zero_hits = 0;
  EXPECT_EQ(bevel_cutout_filter_action(BEVEL_CUTOUT_TRANSPARENT, &zero_hits, 0u),
            BEVEL_CUTOUT_FILTER_BLOCK);
  EXPECT_EQ(zero_hits, 1u);

  /* OPAQUE blocks without incrementing num_transparent_hits. */
  uint opaque_hits = 5;
  EXPECT_EQ(bevel_cutout_filter_action(BEVEL_CUTOUT_OPAQUE, &opaque_hits, 64u),
            BEVEL_CUTOUT_FILTER_BLOCK);
  EXPECT_EQ(opaque_hits, 5u);

  /* UNKNOWN falls through to stock without incrementing num_transparent_hits. */
  uint unk_hits = 3;
  EXPECT_EQ(bevel_cutout_filter_action(BEVEL_CUTOUT_UNKNOWN, &unk_hits, 64u),
            BEVEL_CUTOUT_FILTER_STOCK);
  EXPECT_EQ(unk_hits, 3u);

  /* Mixed sequence: 4 recorded UNKNOWN hits + 2 skipped TRANSPARENT hits reach limit 6; the 7th
   * transparent hit blocks. */
  uint mixed = 0;
  for (int i = 0; i < 4; i++) {
    EXPECT_EQ(bevel_cutout_filter_action(BEVEL_CUTOUT_UNKNOWN, &mixed, 6u),
              BEVEL_CUTOUT_FILTER_STOCK);
    mixed += 1u; /* stock path increments */
  }
  EXPECT_EQ(bevel_cutout_filter_action(BEVEL_CUTOUT_TRANSPARENT, &mixed, 6u),
            BEVEL_CUTOUT_FILTER_SKIP);
  EXPECT_EQ(bevel_cutout_filter_action(BEVEL_CUTOUT_TRANSPARENT, &mixed, 6u),
            BEVEL_CUTOUT_FILTER_SKIP);
  EXPECT_EQ(mixed, 6u);
  EXPECT_EQ(bevel_cutout_filter_action(BEVEL_CUTOUT_TRANSPARENT, &mixed, 6u),
            BEVEL_CUTOUT_FILTER_BLOCK);
  EXPECT_EQ(mixed, 7u);
}

CCL_NAMESPACE_END
