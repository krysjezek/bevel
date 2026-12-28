/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <limits>
#include <string>

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include "scene/integrator.h"
#include "test/bevel_test_util.h"
#include "util/math.h"
#include "util/types_spectrum.h"

CCL_NAMESPACE_BEGIN

TEST(bevel_scaffold, version_constants)
{
  EXPECT_EQ(BEVEL_VERSION_MAJOR, 0);
  EXPECT_EQ(BEVEL_VERSION_MINOR, 1);
  EXPECT_EQ(BEVEL_VERSION_PATCH, 0);
  EXPECT_EQ(std::string(BEVEL_VERSION_STRING), "0.1.0");
}

TEST(bevel_scaffold, math_and_spectrum_sanity)
{
  EXPECT_EQ(SPECTRUM_CHANNELS, 3);

  const Spectrum zero = zero_spectrum();
  const Spectrum one = one_spectrum();
  const Spectrum rgb = make_float3(0.25f, 0.50f, 0.75f);

  EXPECT_TRUE(bevel_is_finite(zero));
  EXPECT_TRUE(bevel_is_finite(one));
  EXPECT_TRUE(bevel_is_finite(rgb));

  EXPECT_FLOAT_EQ(average(zero), 0.0f);
  EXPECT_FLOAT_EQ(average(one), 1.0f);
  EXPECT_FLOAT_EQ(average(rgb), 0.5f);

  const float3 div_zero = safe_divide(rgb, 0.0f);
  EXPECT_TRUE(bevel_is_finite(div_zero));
  EXPECT_FLOAT_EQ(div_zero.x, 0.0f);
  EXPECT_FLOAT_EQ(div_zero.y, 0.0f);
  EXPECT_FLOAT_EQ(div_zero.z, 0.0f);

  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(bevel_is_finite(make_float3(qnan, 0.0f, 0.0f)));
  EXPECT_FALSE(bevel_is_finite(make_float3(0.0f, inf, 0.0f)));
  EXPECT_FALSE(bevel_is_finite(make_float3(0.0f, 0.0f, -inf)));
}

TEST(bevel_scaffold, socket_default_reads_stock_values)
{
  const NodeType *integrator = Integrator::get_node_type();
  EXPECT_EQ(bevel_socket_default<float>(integrator, "filter_glossy"), 1.0f);
  EXPECT_EQ(bevel_socket_default<int>(integrator, "max_bounce"), 7);
  EXPECT_TRUE(bevel_socket_default<bool>(integrator, "caustics_reflective"));
}

TEST(bevel_scaffold, socket_default_fails_loudly)
{
  EXPECT_NONFATAL_FAILURE(
      bevel_socket_default<float>(Integrator::get_node_type(), "bevel_no_such_socket"),
      "bevel_no_such_socket");
  EXPECT_NONFATAL_FAILURE(bevel_socket_default<float>(Integrator::get_node_type(), "max_bounce"),
                          "max_bounce");
}

CCL_NAMESPACE_END
