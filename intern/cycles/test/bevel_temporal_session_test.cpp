/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-3 -- temporal denoising activation rules and process stage. */

#include <set>
#include <thread>

#include <gtest/gtest.h>

#include "blender/bevel_temporal_session.h"

CCL_NAMESPACE_BEGIN

namespace {

BevelTemporalInputs active_inputs()
{
  BevelTemporalInputs in;
  in.bevel_mode = true;
  in.background = true;
  in.preview = false;
  in.baking = false;
  in.animation = true;
  in.denoise_use = true;
  in.motion_blur = false;
  in.panorama = false;
  in.shadow_catcher_pass = false;
  in.frame_step = 1;
  in.stage = BEVEL_TEMPORAL_BAKE;
  return in;
}

}  // namespace

TEST(BevelTemporalSession, ActivationTruthTable)
{
  string reason = "stale";
  EXPECT_TRUE(bevel_temporal_activation(active_inputs(), &reason));
  EXPECT_EQ(reason, "");
  BevelTemporalInputs replay = active_inputs();
  replay.stage = BEVEL_TEMPORAL_REPLAY;
  EXPECT_TRUE(bevel_temporal_activation(replay, &reason));
  EXPECT_TRUE(bevel_temporal_activation(active_inputs(), nullptr));

  /* Motion blur is supported for both BAKE and REPLAY stages. */
  BevelTemporalInputs mb_bake = active_inputs();
  mb_bake.motion_blur = true;
  reason = "stale";
  EXPECT_TRUE(bevel_temporal_activation(mb_bake, &reason));
  EXPECT_EQ(reason, "");
  BevelTemporalInputs mb_replay = mb_bake;
  mb_replay.stage = BEVEL_TEMPORAL_REPLAY;
  EXPECT_TRUE(bevel_temporal_activation(mb_replay, &reason));
  EXPECT_EQ(reason, "");

  struct Row {
    const char *name;
    void (*flip)(BevelTemporalInputs &);
  };
  const Row rows[] = {
      {"bevel_mode", [](BevelTemporalInputs &in) { in.bevel_mode = false; }},
      {"background", [](BevelTemporalInputs &in) { in.background = false; }},
      {"preview", [](BevelTemporalInputs &in) { in.preview = true; }},
      {"baking", [](BevelTemporalInputs &in) { in.baking = true; }},
      {"animation", [](BevelTemporalInputs &in) { in.animation = false; }},
      {"denoise_use", [](BevelTemporalInputs &in) { in.denoise_use = false; }},
      {"panorama", [](BevelTemporalInputs &in) { in.panorama = true; }},
      {"shadow_catcher_pass", [](BevelTemporalInputs &in) { in.shadow_catcher_pass = true; }},
      {"frame_step 2", [](BevelTemporalInputs &in) { in.frame_step = 2; }},
      {"stage NONE", [](BevelTemporalInputs &in) { in.stage = BEVEL_TEMPORAL_NONE; }},
  };

  std::set<string> reasons;
  for (const Row &row : rows) {
    BevelTemporalInputs in = active_inputs();
    row.flip(in);
    string why;
    EXPECT_FALSE(bevel_temporal_activation(in, &why)) << row.name;
    EXPECT_FALSE(why.empty()) << row.name;
    EXPECT_TRUE(reasons.insert(why).second) << row.name << ": reason not distinct: " << why;
    EXPECT_FALSE(bevel_temporal_activation(in, nullptr)) << row.name;
  }
  EXPECT_EQ(reasons.size(), std::size(rows));

  BevelTemporalInputs step0 = active_inputs();
  step0.frame_step = 0;
  EXPECT_FALSE(bevel_temporal_activation(step0, nullptr));

  BevelTemporalInputs stock = active_inputs();
  stock.bevel_mode = false;
  bevel_temporal_activation(stock, &reason);
  EXPECT_EQ(reason, "stock mode");
}

TEST(BevelTemporalSession, StageNames)
{
  BevelTemporalStage stage = BEVEL_TEMPORAL_NONE;
  EXPECT_TRUE(bevel_temporal_stage_from_name("BAKE", &stage));
  EXPECT_EQ(stage, BEVEL_TEMPORAL_BAKE);
  EXPECT_TRUE(bevel_temporal_stage_from_name("REPLAY", &stage));
  EXPECT_EQ(stage, BEVEL_TEMPORAL_REPLAY);
  EXPECT_TRUE(bevel_temporal_stage_from_name("NONE", &stage));
  EXPECT_EQ(stage, BEVEL_TEMPORAL_NONE);
  EXPECT_FALSE(bevel_temporal_stage_from_name("bake", &stage));
  EXPECT_FALSE(bevel_temporal_stage_from_name("", &stage));
  EXPECT_EQ(stage, BEVEL_TEMPORAL_NONE);
}

TEST(BevelTemporalSession, StageAndBakeActive)
{
  bevel_temporal_set_stage(BEVEL_TEMPORAL_BAKE, "cache/manifest.json");
  EXPECT_EQ(bevel_temporal_stage(), BEVEL_TEMPORAL_BAKE);
  EXPECT_EQ(bevel_temporal_manifest_path(), "cache/manifest.json");

  BevelTemporalInputs in = active_inputs();
  EXPECT_TRUE(bevel_temporal_sync_activation(in));
  EXPECT_TRUE(bevel_temporal_bake_active());
  BevelTemporalStatus status = bevel_temporal_status();
  EXPECT_EQ(status.stage, BEVEL_TEMPORAL_BAKE);
  EXPECT_EQ(status.manifest, "cache/manifest.json");
  EXPECT_TRUE(status.has_last_render);
  EXPECT_TRUE(status.last_active);
  EXPECT_EQ(status.last_stage, BEVEL_TEMPORAL_BAKE);
  EXPECT_EQ(status.last_reason, "");

  /* A replay is active but not a bake. */
  in.stage = BEVEL_TEMPORAL_REPLAY;
  EXPECT_TRUE(bevel_temporal_sync_activation(in));
  EXPECT_FALSE(bevel_temporal_bake_active());

  /* A viewport synchronizing on another thread changes neither this thread's bake flag nor the
   * last-render status. */
  in.stage = BEVEL_TEMPORAL_BAKE;
  EXPECT_TRUE(bevel_temporal_sync_activation(in));
  std::thread viewport([] {
    BevelTemporalInputs vp = active_inputs();
    vp.background = false;
    EXPECT_FALSE(bevel_temporal_sync_activation(vp));
    EXPECT_FALSE(bevel_temporal_bake_active());
  });
  viewport.join();
  EXPECT_TRUE(bevel_temporal_bake_active());
  EXPECT_TRUE(bevel_temporal_status().last_active);

  /* Stock mode: inactive, reason recorded. */
  in.bevel_mode = false;
  EXPECT_FALSE(bevel_temporal_sync_activation(in));
  EXPECT_FALSE(bevel_temporal_bake_active());
  status = bevel_temporal_status();
  EXPECT_FALSE(status.last_active);
  EXPECT_EQ(status.last_reason, "stock mode");

  bevel_temporal_set_stage(BEVEL_TEMPORAL_NONE, "");
  EXPECT_EQ(bevel_temporal_stage(), BEVEL_TEMPORAL_NONE);
  EXPECT_EQ(bevel_temporal_manifest_path(), "");
}

CCL_NAMESPACE_END
