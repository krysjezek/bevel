/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "device/bevel_vram_budget.h" /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming */
#include "device/memory.h"

/* BEVEL: BV-B9-2 begin */
#include <functional>
/* BEVEL: BV-B9-2 end */
/* BEVEL: BV-B9-3 begin */
#include <atomic>

#include "scene/bevel_image_dedupe.h"
/* BEVEL: BV-B9-3 end */

#include "scene/image_cache.h"
#include "scene/image_loader.h"

#include "util/colorspace.h"
#include "util/image_metadata.h"
#include "util/set.h"
#include "util/thread.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class Device;
class DeviceInfo;
class ImageLoader;
class ImageSingle;
class ImageHandle;
class ImageKey;
class ImageManager;
class ImageUDIM;
class ImageTexture;
class Progress;
class RenderStats;
class Scene;
class SceneParams;
class TaskPool; /* BEVEL: BV-SYNC-OVERLAP */
class ColorSpaceProcessor;
class VDBImageLoader;

/* Image Parameters */
class ImageParams {
 public:
  bool animated = false;
  InterpolationType interpolation = INTERPOLATION_LINEAR;
  ExtensionType extension = EXTENSION_CLIP;
  ImageAlphaType alpha_type = IMAGE_ALPHA_AUTO;
  ustring colorspace;
  float frame = 0.0f;

  ImageParams() : colorspace(u_colorspace_scene_linear) {}

  bool operator==(const ImageParams &other) const
  {
    return (animated == other.animated && interpolation == other.interpolation &&
            extension == other.extension && alpha_type == other.alpha_type &&
            colorspace == other.colorspace && frame == other.frame);
  }
};

/* Image Handle
 *
 * Access handle for image in the image manager. Multiple shader nodes may
 * share the same image, and this class handles reference counting for that.
 *
 * This may reference a single image, or a UDIM with multiple images. */
class ImageHandle {
 public:
  ImageHandle();
  ImageHandle(ImageTexture *image_texture, ImageManager *manager);
  ImageHandle(const ImageHandle &other);
  ImageHandle(ImageHandle &&other) noexcept;
  ImageHandle &operator=(const ImageHandle &other);
  ImageHandle &operator=(ImageHandle &&other) noexcept;
  ~ImageHandle();

  bool operator==(const ImageHandle &other) const;

  void clear();

  bool empty() const;
  int num_tiles() const;

  ImageMetaData metadata(Progress &progress);
  bool all_udim_tiled(Progress &progress);
  int kernel_id() const;

  device_image *vdb_image_memory() const;
  VDBImageLoader *vdb_loader() const;

  ImageManager *get_manager() const;

  void add_to_set(set<const ImageSingle *> &images) const;

 protected:
  ImageTexture *image_texture = nullptr;
  ImageManager *manager = nullptr;

  friend class ImageManager;
};

/* Image Texture
 *
 * Base class for an entry in the image manager, which can either be
 * a single image or a UDIM. */
class ImageTexture {
 public:
  std::atomic<int> users = 0;
  enum { SINGLE, UDIM } type = SINGLE;
  bool need_load = true;
};

/* Image Single
 *
 * Representation of single image texture in the image manager. */
class ImageSingle : public ImageTexture {
 public:
  ~ImageSingle();

  /* Index into ImageManager::images and DeviceScene::image_textures. */
  int image_texture_id = KERNEL_IMAGE_NONE;

  ImageParams params;
  ImageMetaData metadata;
  unique_ptr<ImageLoader> loader;

  bool need_metadata = true;
  bool builtin = false;

  /* Number of top mip levels in the image file to discard. */
  int miplevel_offset = 0;

  thread_mutex mutex;

  device_image *vdb_memory = nullptr;

  /* BEVEL: BV-B9-2 begin */
  /* The tile-descriptor range of a tiled image parked by auto-evict, reused when it loads again
   * with the same levels and tiles, so park/resume cycles never grow the descriptor array.
   * KERNEL_TILE_LOAD_NONE: none. */
  uint bevel_parked_tile_offset = KERNEL_TILE_LOAD_NONE;
  int bevel_parked_tile_levels = 0;
  int bevel_parked_tile_num = 0;
  /* Freed by an auto-evict park and not loaded since. */
  bool bevel_parked = false;
  /* A parked image whose Blender image is gone from Main (`bevel_mark_dead_parked`): never loaded
   * again, whatever its users (UDIM tiles and OSL keep handles past the shader's). */
  bool bevel_dead = false;
  bool bevel_dead_logged = false; /* Counted once in "skipped N dead parked images". */
  /* BEVEL: BV-B9-2 end */

  /* BEVEL: BV-B9-3 begin */
  /* Exact image dedupe: this image holds a reference on a shared slot (zero: it owns its slot as
   * stock). */
  BevelImageHash bevel_dedupe_hash;
  /* BEVEL: BV-B9-3 end */

  /* BEVEL: BV-B10-2 begin */
  /* Unique per device load of this image's data (0: never loaded): used by the Fast Cut-Out
   * Shadows grid cache key so a reloaded image is baked again. */
  uint64_t bevel_load_generation = 0;
  /* BEVEL: BV-B10-2 end */

  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
  /* True when this packed/builtin image was promoted to on-demand tiled mip streaming from an
   * in-memory mip pyramid owned by its loader. */
  bool bevel_packed_tiled = false;
  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */
};

/* Image UDIM
 *
 * Representation of an UDIM image in the image manager. */
class ImageUDIM : public ImageTexture {
 public:
  /* Negative kernel ID encoding offset into DeviceScene::image_texture_udims. */
  int id = KERNEL_IMAGE_NONE;

  vector<std::pair<int, ImageHandle>> tiles;
};

/* Image Manager
 *
 * Handles loading and storage of all images in the scene. This includes 2D
 * texture images and 3D volume images. */
class ImageManager {
 public:
  explicit ImageManager(const DeviceInfo &info, const SceneParams &params);
  ~ImageManager();

  ImageHandle add_image(const string &filename, const ImageParams &params);
  ImageHandle add_image(const string &filename,
                        const ImageParams &params,
                        const array<int> &tiles);
  ImageHandle add_image(unique_ptr<ImageLoader> &&loader,
                        const ImageParams &params,
                        const bool builtin = true);
  ImageHandle add_image(vector<unique_ptr<ImageLoader>> &&loaders, const ImageParams &params);

  void device_update(Device *device, Scene *scene, Progress &progress);
  void device_free(Scene *scene);

  void device_load_builtin(Device *device, Scene *scene, Progress &progress);
  void device_free_builtin(Scene *scene);

  void device_load_images(Device *device,
                          Scene *scene,
                          Progress &progress,
                          const set<const ImageSingle *> &images);

  /* BEVEL: BV-SYNC-OVERLAP begin */
  /* Launch overlapped background CPU decode/conform/dedupe for non-builtin file images.
   * Must ONLY be called after `GeometryManager::device_update_preprocess()` when neither true
   * displacement nor hair shadow transparency is active (so `device_load_images()` will never run
   * concurrently). Never touches `BlenderImageLoader`/`ImBuf` or GPU/CUDA APIs. Returns true if
   * background tasks were spawned. */
  bool bevel_start_async_load(Scene *scene, Progress &progress);
  /* Wait for (or cancel on error/cancel) any in-flight overlapped disk-image decode tasks.
   * Idempotent; unconditionally invoked via `BevelAsyncImageLoadGuard` on all exit paths. */
  void bevel_finish_async_load(Scene *scene, Progress &progress);
  /* BEVEL: BV-SYNC-OVERLAP end */

  bool set_animation_frame_update(const int frame);

  void evict_unused(Device *device, Scene *scene);

  void collect_statistics(RenderStats *stats, Scene *scene);

  void tag_update();

  bool need_update() const;

  bool get_use_texture_cache() const;
  bool get_auto_texture_cache() const;

  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
  /* Pressure-triggered packed-image mip/tile streaming policy (default OFF; set to AUTO in Bevel
   * mode, strictly OFF in Stock Cycles mode). */
  void set_bevel_packed_streaming_policy(BevelPackedStreamPolicy policy);
  BevelPackedStreamPolicy get_bevel_packed_streaming_policy() const;
  /* Mid-session revert of all promoted packed-tiled images back to plain full-res textures
   * (frees GPU tiles & descriptors, releases host mip pyramids, marks live images for reload,
   * clears `bevel_packed_streaming_active_`, and tags image shaders for recompilation). */
  void bevel_revert_packed_tiled(Scene *scene);
  bool bevel_is_packed_streaming_active() const
  {
    return bevel_packed_streaming_active_.load();
  }
  /* Decoupled derivative flag for SVM shader compilation: enables texture derivatives whenever
   * either Blender's texture cache is enabled OR packed mip streaming promoted at least one image.
   */
  bool get_use_texture_cache_for_derivatives() const
  {
    return use_texture_cache || bevel_packed_streaming_active_.load();
  }
  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */

  /* BEVEL: BV-B10-2 begin */
  /* The load generation of image texture `image_texture_id` (0: none or never loaded). */
  uint64_t bevel_load_generation(int image_texture_id) const;
  /* Authoritative storage dimensions of a loaded full image (`image_info_id`), reflecting any
   * `texture_limit` / `texture_resolution` downscale; returns false when unavailable. */
  bool bevel_full_image_dims(uint image_info_id, int &r_width, int &r_height);
  /* BEVEL: BV-B10-2 end */

  /* BEVEL: Phase 7A begin */
  using BevelFullHostImageView = ImageCache::BevelFullHostImageView;
  /* Read-only host pixel view for a loaded, non-tiled, non-VDB image texture slot. Returns false
   * if tiled, unloaded, parked, dead, or NanoVDB. */
  bool bevel_get_full_host_image(const DeviceScene &dscene,
                                 int image_texture_id,
                                 BevelFullHostImageView &out);
  /* BEVEL: Phase 7A end */

  /* BEVEL: BV-B9-3 begin */
  /* Exact image dedupe (`bevel_pipe_image_dedupe`, off in Stock mode): images loaded from now on
   * share a device copy with byte-identical, same-key images. Turning it off (or switching to
   * Stock mode) in a Persistent Data session keeps the slots already shared until their images are
   * freed or reloaded: their bytes are identical, so the render stays bit-identical to
   * unshared slots; only the memory saving lingers. */
  void set_bevel_image_dedupe(bool enabled);
  /* Images that share another's copy, and the bytes that saves (since the last full free). */
  size_t bevel_deduped_image_count() const;
  size_t bevel_deduped_bytes_saved() const;
  /* BEVEL: BV-B9-3 end */

  /* BEVEL: BV-P1-1 begin */
  /* Compact 1-channel BYTE upload for opaque grayscale packed/builtin images (Bevel mode only;
   * strictly off in Stock Cycles mode). In a Persistent Data session, images already loaded keep
   * their storage until freed or reloaded: sampling is bit-identical either way. */
  void set_bevel_compact_grayscale(bool enabled);
  /* BEVEL: BV-P1-1 end */

  /* BEVEL: BV-B9-2 begin */
  struct BevelParkCounts {
    int images = 0;  /* All images freed. */
    int builtin = 0; /* Of which builtin (packed/generated through the Blender loader). */
    int tiled = 0;   /* Of which tiled (`.tx`): their descriptor range is kept. */
    size_t tile_descriptors = 0; /* Size of the descriptor array after the park. */
  };
  /* Auto-evict park: frees the device memory of the loaded images and marks them to load again,
   * keeping the handles and metadata, so a parked Persistent Data session resumes without a
   * Blender sync. File images always; builtin images only when `may_reload_builtin(loader)` (the
   * Blender glue allows its own image loader, which re-reads Blender's in-memory data); never VDB
   * grids. */
  BevelParkCounts bevel_park_device_memory(
      Scene *scene, const std::function<bool(ImageLoader &)> &may_reload_builtin);
  /* Before the next load after a park: releases the UDIMs no shader uses (their tile handles), then
   * marks every parked builtin image whose loader `is_alive` rejects (its Blender image is gone)
   * as dead, so no load path touches its loader. Returns the images it newly marked dead. A no-op
   * (and no call to `is_alive`) while nothing is parked. */
  int bevel_mark_dead_parked(const std::function<bool(const ImageLoader &)> &is_alive);
  /* An auto-evict park freed images that are not loaded again yet (one atomic load). */
  bool bevel_any_parked() const
  {
    return bevel_any_parked_.load();
  }
  /* A load path meets `img`: true when it is dead (never load it); counts it once in
   * `skipped_new` for `bevel_log_dead_skipped`. */
  static bool bevel_skip_dead(ImageSingle *img, int &skipped_new);
  static void bevel_log_dead_skipped(int skipped_new);
  /* BEVEL: BV-B9-2 end */

 private:
  bool need_update_ = true;

  thread_mutex device_mutex;
  thread_mutex images_mutex;
  int animation_frame = 0;

  unique_ptr_vector<ImageSingle> images;
  unique_ptr_vector<ImageUDIM> image_udims;
  int num_udim_tiles = 0;

  ImageCache image_cache;

  bool use_texture_cache = true;
  bool auto_texture_cache = false;
  std::string texture_cache_path;

  std::atomic<int> load_failure_num = 0;
  std::atomic<int> tx_failure_num = 0;

  /* BEVEL: BV-B9-2 begin */
  /* An auto-evict park freed images (cleared once none is parked). */
  std::atomic<bool> bevel_any_parked_ = false;
  /* BEVEL: BV-B9-2 end */
  /* BEVEL: BV-B9-3 begin */
  std::atomic<bool> bevel_dedupe_enabled_ = false;
  BevelImageDedupeCache bevel_dedupe_cache_;
  /* After a full load into `tex`: share an identical resident copy when there is one. */
  void bevel_dedupe_after_load(Scene *scene, ImageSingle *img, KernelImageTexture &tex);
  /* Logs the images a load pass shared (`hits_before`: the count when it began). */
  void bevel_dedupe_log(size_t hits_before) const;
  /* BEVEL: BV-B9-3 end */
  /* BEVEL: BV-P1-1 begin */
  std::atomic<bool> bevel_compact_grayscale_ = false;
  std::atomic<size_t> bevel_compact_gray_count_ = 0;
  std::atomic<size_t> bevel_compact_gray_bytes_saved_ = 0;
  void bevel_compact_gray_log(size_t count_before, size_t bytes_before) const;
  /* BEVEL: BV-P1-1 end */

  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
  std::atomic<BevelPackedStreamPolicy> bevel_packed_streaming_policy_ = BEVEL_PACKED_STREAM_OFF;
  std::atomic<bool> bevel_packed_streaming_active_ = false;
  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */

  /* BEVEL: BV-SYNC-OVERLAP begin */
  unique_ptr<TaskPool> bevel_async_pool_;
  size_t bevel_async_hits_before_ = 0;
  /* BEVEL: BV-SYNC-OVERLAP end */

  ImageSingle *add_image_texture(unique_ptr<ImageLoader> &&loader,
                                 const ImageParams &params,
                                 const bool builtin);
  ImageUDIM *add_image_texture(vector<std::pair<int, ImageHandle>> &&tiles);

  void load_image_metadata(ImageSingle *img, Progress &progress);

  void device_gpu_load_requested(Device *device, DeviceQueue &queue, Scene *scene);
  void device_cpu_load_requested(Device *device,
                                 Scene *scene,
                                 size_t image_texture_id,
                                 int miplevel,
                                 int x,
                                 int y,
                                 KernelTileDescriptor &tile_descriptor);

  void device_load_image(Device *device,
                         Scene *scene,
                         const size_t image_texture_id,
                         Progress &progress);
  void device_load_tiled_descriptors(Scene *scene);
  void device_free_image(Scene *scene, const size_t image_texture_id);

  void device_update_udims(Device *device, Scene *scene);

  void device_resize_image_textures(Scene *scene);
  void device_copy_image_textures(Device *device, Scene *scene);

  void report_failures();

  friend class ImageHandle;
};

/* BEVEL: BV-SYNC-OVERLAP begin */
/* RAII guard guaranteeing `ImageManager::bevel_finish_async_load()` executes on EVERY exit path
 * (normal completion, cancel, device error, or exception) before `Scene::device_update()` leaves
 * scope or calls `ImageManager::device_update()`. */
class BevelAsyncImageLoadGuard {
 public:
  BevelAsyncImageLoadGuard() = default;
  BevelAsyncImageLoadGuard(ImageManager *manager, Scene *scene, Progress &progress)
  {
    start(manager, scene, progress);
  }
  BevelAsyncImageLoadGuard(const BevelAsyncImageLoadGuard &) = delete;
  BevelAsyncImageLoadGuard &operator=(const BevelAsyncImageLoadGuard &) = delete;
  ~BevelAsyncImageLoadGuard()
  {
    finish();
  }

  void start(ImageManager *manager, Scene *scene, Progress &progress)
  {
    finish();
    if (manager != nullptr && scene != nullptr &&
        manager->bevel_start_async_load(scene, progress))
    {
      manager_ = manager;
      scene_ = scene;
      progress_ = &progress;
    }
  }

  void finish()
  {
    if (manager_ != nullptr) {
      ImageManager *manager = manager_;
      Scene *scene = scene_;
      Progress *progress = progress_;
      manager_ = nullptr;
      scene_ = nullptr;
      progress_ = nullptr;
      manager->bevel_finish_async_load(scene, *progress);
    }
  }

  bool active() const
  {
    return manager_ != nullptr;
  }

 private:
  ImageManager *manager_ = nullptr;
  Scene *scene_ = nullptr;
  Progress *progress_ = nullptr;
};
/* BEVEL: BV-SYNC-OVERLAP end */

CCL_NAMESPACE_END
