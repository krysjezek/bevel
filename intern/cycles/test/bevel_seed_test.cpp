/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B5-5 begin */
/* Per-frame noise seed by default in Bevel mode: activation rule. */

#include <gtest/gtest.h>

#include "blender/bevel_seed.h"

CCL_NAMESPACE_BEGIN

TEST(BevelAnimatedSeed, ActivationTruthTable)
{
  /* Base row: Bevel mode, switch on, final render, not a material preview, not baking. */
  EXPECT_TRUE(bevel_animated_seed_active(true, true, false, false, false));

  /* Each flipped input turns it off. */
  EXPECT_FALSE(bevel_animated_seed_active(false, true, false, false, false)); /* Stock mode. */
  EXPECT_FALSE(bevel_animated_seed_active(true, false, false, false, false)); /* Switch off. */
  EXPECT_FALSE(bevel_animated_seed_active(true, true, true, false, false));   /* Viewport. */
  EXPECT_FALSE(bevel_animated_seed_active(true, true, false, true, false));   /* Preview. */
  EXPECT_FALSE(bevel_animated_seed_active(true, true, false, false, true));   /* Baking. */
}

CCL_NAMESPACE_END
/* BEVEL: BV-B5-5 end */
