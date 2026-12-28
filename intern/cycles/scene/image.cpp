/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "device/device.h"
#include "device/queue.h"

#include "scene/bevel_cutout_eligibility.h" /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming */
#include "scene/devicescene.h"
#include "scene/image.h"
#include "scene/image_loader.h"
#include "scene/image_oiio.h"
#include "scene/image_vdb.h"
#include "scene/integrator.h"   /* BEVEL: Phase 5B #2B */
#include "scene/scene.h"
#include "scene/shader.h"       /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming */
#include "scene/shader_graph.h" /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming */
#include "scene/shader_nodes.h" /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming */
#include "scene/stats.h"

#include "util/colorspace.h"
#include "util/debug.h"
#include "util/log.h"
#include "util/progress.h"
#include "util/task.h"
#include "util/types_image.h"

#include <atomic>   /* BEVEL: BV-B10-2 */
#include <cstring>  /* BEVEL: BV-SYNC-OVERLAP */
#include <optional> /* BEVEL: BV-B9-3 */

CCL_NAMESPACE_BEGIN

/* Image Handle */

ImageHandle::ImageHandle() = default;

ImageHandle::ImageHandle(ImageTexture *image_texture, ImageManager *manager)
    : image_texture(image_texture), manager(manager)
{
  if (image_texture) {
    image_texture->users++;
  }
}

ImageHandle::ImageHandle(const ImageHandle &other)
    : image_texture(other.image_texture), manager(other.manager)
{
  if (image_texture) {
    image_texture->users++;
  }
}

ImageHandle::ImageHandle(ImageHandle &&other) noexcept
    : image_texture(other.image_texture), manager(other.manager)
{
  other.image_texture = nullptr;
  other.manager = nullptr;
}

ImageHandle &ImageHandle::operator=(const ImageHandle &other)
{
  clear();
  image_texture = other.image_texture;
  manager = other.manager;

  if (image_texture) {
    image_texture->users++;
  }

  return *this;
}

ImageHandle &ImageHandle::operator=(ImageHandle &&other) noexcept
{
  if (this != &other) {
    clear();
    image_texture = other.image_texture;
    manager = other.manager;
    other.image_texture = nullptr;
    other.manager = nullptr;
  }
  return *this;
}

ImageHandle::~ImageHandle()
{
  clear();
}

void ImageHandle::clear()
{
  /* Don't remove immediately, rather do it all together later on. one of
   * the reasons for this is that on shader changes we add and remove nodes
   * that use them, but we do not want to reload the image all the time. */
  if (image_texture) {
    assert(image_texture->users >= 1);
    image_texture->users--;
    if (image_texture->users == 0) {
      manager->tag_update();
    }
    image_texture = nullptr;
  }

  manager = nullptr;
}

bool ImageHandle::empty() const
{
  return image_texture == nullptr;
}

int ImageHandle::num_tiles() const
{
  if (image_texture && image_texture->type == ImageTexture::UDIM) {
    ImageUDIM *udim = static_cast<ImageUDIM *>(image_texture);
    return udim->tiles.size();
  }

  return 0;
}

ImageMetaData ImageHandle::metadata(Progress &progress)
{
  if (image_texture) {
    if (image_texture->type == ImageTexture::SINGLE) {
      ImageSingle *img = static_cast<ImageSingle *>(image_texture);
      manager->load_image_metadata(img, progress);
      const thread_scoped_lock image_lock(img->mutex);
      return img->metadata;
    }
    if (image_texture->type == ImageTexture::UDIM) {
      ImageUDIM *udim = static_cast<ImageUDIM *>(image_texture);
      return udim->tiles[0].second.metadata(progress);
    }
  }

  return ImageMetaData();
}

bool ImageHandle::all_udim_tiled(Progress &progress)
{
  if (image_texture && image_texture->type == ImageTexture::UDIM) {
    ImageUDIM *udim = static_cast<ImageUDIM *>(image_texture);
    for (auto &tile : udim->tiles) {
      if (!tile.second.metadata(progress).has_tiles_and_mipmaps) {
        return false;
      }
    }
    return true;
  }
  return metadata(progress).has_tiles_and_mipmaps;
}

int ImageHandle::kernel_id() const
{
  if (!image_texture) {
    return KERNEL_IMAGE_NONE;
  }
  if (image_texture->type == ImageTexture::SINGLE) {
    return static_cast<const ImageSingle *>(image_texture)->image_texture_id;
  }
  return static_cast<const ImageUDIM *>(image_texture)->id;
}

device_image *ImageHandle::vdb_image_memory() const
{
  if (image_texture == nullptr || image_texture->type != ImageTexture::SINGLE) {
    return nullptr;
  }

  ImageSingle *img = static_cast<ImageSingle *>(image_texture);
  return img->vdb_memory;
}

VDBImageLoader *ImageHandle::vdb_loader() const
{
  if (image_texture == nullptr || image_texture->type != ImageTexture::SINGLE) {
    return nullptr;
  }

  ImageSingle *img = static_cast<ImageSingle *>(image_texture);
  ImageLoader *loader = img->loader.get();
  if (loader == nullptr) {
    return nullptr;
  }

  if (loader->is_vdb_loader()) {
    return dynamic_cast<VDBImageLoader *>(loader);
  }

  return nullptr;
}

ImageManager *ImageHandle::get_manager() const
{
  return manager;
}

bool ImageHandle::operator==(const ImageHandle &other) const
{
  return image_texture == other.image_texture && manager == other.manager;
}

void ImageHandle::add_to_set(set<const ImageSingle *> &images) const
{
  if (empty()) {
    return;
  }

  if (image_texture->type == ImageTexture::SINGLE) {
    images.insert(static_cast<const ImageSingle *>(image_texture));
  }
  else {
    for (const auto &tile : static_cast<const ImageUDIM *>(image_texture)->tiles) {
      images.insert(static_cast<const ImageSingle *>(tile.second.image_texture));
    }
  }
}

/* Image Single */

ImageSingle::~ImageSingle() = default;

/* Image Manager */

ImageManager::ImageManager(const DeviceInfo & /*info*/, const SceneParams &params)
{
  use_texture_cache = params.use_texture_cache;
  auto_texture_cache = params.auto_texture_cache;
  texture_cache_path = params.texture_cache_path;
}

ImageManager::~ImageManager()
{
  /* BEVEL: BV-SYNC-OVERLAP begin */
  if (bevel_async_pool_) {
    bevel_async_pool_->cancel();
    bevel_async_pool_.reset();
  }
  /* BEVEL: BV-SYNC-OVERLAP end */
  for (ImageSingle *img : images) {
    assert(!img);
    (void)img;
  }
}

bool ImageManager::set_animation_frame_update(const int frame)
{
  if (frame != animation_frame) {
    const thread_scoped_lock device_lock(images_mutex);
    animation_frame = frame;

    for (ImageSingle *img : images) {
      if (img && img->params.animated) {
        return true;
      }
    }
  }

  return false;
}

void ImageManager::load_image_metadata(ImageSingle *img, Progress &progress)
{
  if (!img->need_metadata) {
    return;
  }

  const thread_scoped_lock image_lock(img->mutex);
  if (!img->need_metadata) {
    return;
  }

  /* Isolate threading since we are holding a mutex lock and metadata loading
   * may involve multi-threading from e.g. the texture cache generation or host
   * application processing. */
  isolate_task([&]() {
    /* Change image to use tx file if supported. */
    bool metadata_incomplete = false;
    const ImageLoaderParams params = {.use_texture_cache = use_texture_cache,
                                      .auto_texture_cache = auto_texture_cache,
                                      .texture_cache_path = texture_cache_path,
                                      .colorspace = img->params.colorspace,
                                      .alpha_type = img->params.alpha_type,
                                      /* BEVEL: BV-P1-1 begin */
                                      .extension = img->params.extension,
                                      .bevel_compact_grayscale = bevel_compact_grayscale_.load(),
                                      /* BEVEL: BV-P1-1 end */
                                      .load_failure_num = load_failure_num,
                                      .tx_failure_num = tx_failure_num,
                                      .metadata_incomplete = metadata_incomplete};

    ImageMetaData &metadata = img->metadata;
    metadata = ImageMetaData();
    metadata.colorspace = img->params.colorspace;

    if (img->loader->load_metadata(metadata, params, progress)) {
      assert(metadata.type != IMAGE_DATA_NUM_TYPES);
    }
    else {
      metadata.type = IMAGE_DATA_TYPE_BYTE4;
    }

    metadata.finalize(img->params.alpha_type);

    /* BEVEL: BV-P1-1 begin */
    if (!metadata_incomplete && img->builtin && params.bevel_compact_grayscale &&
        metadata.type == IMAGE_DATA_TYPE_BYTE && metadata.channels == 1 && metadata.width > 0 &&
        metadata.height > 0)
    {
      bevel_compact_gray_count_.fetch_add(1, std::memory_order_relaxed);
      bevel_compact_gray_bytes_saved_.fetch_add(
          size_t(metadata.width) * size_t(metadata.height) * 3, std::memory_order_relaxed);
      LOG_DEBUG << "Bevel compact grayscale: " << img->loader->name() << " (" << metadata.width
                << "x" << metadata.height << ") loaded as 1-channel BYTE";
    }
    /* BEVEL: BV-P1-1 end */

    /* Load again next update if cancelled, tx generation might be incomplete. */
    if (!metadata_incomplete) {
      img->need_metadata = false;
    }
  });
}

ImageHandle ImageManager::add_image(const string &filename, const ImageParams &params)
{
  ImageSingle *image = add_image_texture(make_unique<OIIOImageLoader>(filename), params, false);
  return ImageHandle(image, this);
}

ImageHandle ImageManager::add_image(const string &filename,
                                    const ImageParams &params,
                                    const array<int> &tiles)
{
  if (tiles.empty()) {
    return add_image(filename, params);
  }

  vector<std::pair<int, ImageHandle>> udim_tiles;
  for (const int tile : tiles) {
    string tile_filename = filename;

    /* Since we don't have information about the exact tile format used in this code location,
     * just attempt all replacement patterns that Blender supports. */
    string_replace(tile_filename, "<UDIM>", string_printf("%04d", tile));

    const int u = ((tile - 1001) % 10);
    const int v = ((tile - 1001) / 10);
    string_replace(tile_filename, "<UVTILE>", string_printf("u%d_v%d", u + 1, v + 1));

    ImageSingle *image = add_image_texture(
        make_unique<OIIOImageLoader>(tile_filename), params, false);
    udim_tiles.emplace_back(tile, ImageHandle(image, this));
  }

  ImageUDIM *udim = add_image_texture(std::move(udim_tiles));
  return ImageHandle(udim, this);
}

ImageHandle ImageManager::add_image(unique_ptr<ImageLoader> &&loader,
                                    const ImageParams &params,
                                    const bool builtin)
{
  ImageSingle *image = add_image_texture(std::move(loader), params, builtin);
  return ImageHandle(image, this);
}

ImageHandle ImageManager::add_image(vector<unique_ptr<ImageLoader>> &&loaders,
                                    const ImageParams &params)
{
  vector<std::pair<int, ImageHandle>> udim_tiles;

  for (unique_ptr<ImageLoader> &loader : loaders) {
    unique_ptr<ImageLoader> local_loader;
    std::swap(loader, local_loader);
    ImageSingle *image = add_image_texture(std::move(local_loader), params, true);
    udim_tiles.emplace_back(image->loader->get_tile_number(), ImageHandle(image, this));
  }

  ImageUDIM *udim = add_image_texture(std::move(udim_tiles));
  return ImageHandle(udim, this);
}

/* ImageManager */

ImageSingle *ImageManager::add_image_texture(unique_ptr<ImageLoader> &&loader,
                                             const ImageParams &params,
                                             const bool builtin)
{
  const thread_scoped_lock device_lock(images_mutex);

  /* Find existing image. */
  size_t image_texture_id;
  for (image_texture_id = 0; image_texture_id < images.size(); image_texture_id++) {
    ImageSingle *img = images[image_texture_id];
    if (img && ImageLoader::equals(img->loader.get(), loader.get()) && img->params == params &&
        !img->bevel_dead /* BEVEL: BV-B9-2: a new Image at a dead one's address is not it */)
    {
      return img;
    }
  }

  /* Find free image_texture_id. */
  for (image_texture_id = 0; image_texture_id < images.size(); image_texture_id++) {
    if (!images[image_texture_id]) {
      break;
    }
  }

  if (image_texture_id == images.size()) {
    images.resize(images.size() + 1);
  }

  /* Add new image. */
  unique_ptr<ImageSingle> img = make_unique<ImageSingle>();
  img->type = ImageTexture::SINGLE;
  img->image_texture_id = image_texture_id;
  img->params = params;
  img->loader = std::move(loader);
  img->builtin = builtin;

  images.replace(image_texture_id, std::move(img));

  tag_update();

  return images[image_texture_id];
}

ImageUDIM *ImageManager::add_image_texture(vector<std::pair<int, ImageHandle>> &&tiles)
{
  const thread_scoped_lock device_lock(images_mutex);

  /* Find existing UDIM. */
  size_t image_texture_id;
  for (image_texture_id = 0; image_texture_id < image_udims.size(); image_texture_id++) {
    ImageUDIM *udim = image_udims[image_texture_id];
    if (udim && udim->tiles == tiles) {
      return udim;
    }
  }

  /* Find free image_texture_id. */
  for (image_texture_id = 0; image_texture_id < image_udims.size(); image_texture_id++) {
    if (!image_udims[image_texture_id]) {
      break;
    }
  }

  if (image_texture_id == image_udims.size()) {
    image_udims.resize(image_udims.size() + 1);
  }

  /* Add new image. */
  unique_ptr<ImageUDIM> img = make_unique<ImageUDIM>();
  img->type = ImageTexture::UDIM;
  img->id = -num_udim_tiles - 1;
  img->tiles = std::move(tiles);

  num_udim_tiles += img->tiles.size() + 1;

  image_udims.replace(image_texture_id, std::move(img));

  tag_update();

  return image_udims[image_texture_id];
}

void ImageManager::device_resize_image_textures(Scene *scene)
{
  const thread_scoped_lock device_lock(device_mutex);
  DeviceScene &dscene = scene->dscene;

  if (dscene.image_textures.size() < images.size()) {
    dscene.image_textures.resize(images.size());
  }
}

void ImageManager::device_copy_image_textures(Device *device, Scene *scene)
{
  image_cache.copy_to_device(scene->dscene);

  const thread_scoped_lock device_lock(device_mutex);
  DeviceScene &dscene = scene->dscene;

  dscene.image_textures.copy_to_device_if_modified();
  dscene.image_texture_udims.copy_to_device_if_modified();

  dscene.image_textures.clear_modified();
  dscene.image_texture_udims.clear_modified();

  device->set_image_cache_func(
      [this, device, scene](size_t image_texture_id,
                            int miplevel,
                            int x,
                            int y,
                            KernelTileDescriptor &tile_descriptor) {
        this->device_cpu_load_requested(
            device, scene, image_texture_id, miplevel, x, y, tile_descriptor);
      },
      [this, device, scene](DeviceQueue &queue) {
        this->device_gpu_load_requested(device, queue, scene);
      });
}

void ImageManager::device_load_image(Device *device,
                                     Scene *scene,
                                     const size_t image_texture_id,
                                     Progress &progress)
{
  if (progress.get_cancel()) {
    return;
  }

  ImageSingle *img = images[image_texture_id];

  progress.set_status("Updating Images", "Loading " + img->loader->name());

  load_image_metadata(img, progress);

  /* Metadata may be incomplete if cancelled, don't load pixels then. */
  if (progress.get_cancel()) {
    return;
  }

  KernelImageTexture tex;
  tex.width = img->metadata.width;
  tex.height = img->metadata.height;
  tex.interpolation = img->params.interpolation;
  tex.extension = img->params.extension;
  tex.use_transform_3d = img->metadata.use_transform_3d;
  tex.transform_3d = img->metadata.transform_3d;
  tex.average_color = img->metadata.average_color;

  int max_dim = std::max(img->metadata.width, img->metadata.height);

  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming */
  if ((use_texture_cache || img->bevel_packed_tiled) && img->metadata.has_tiles_and_mipmaps &&
      img->metadata.tile_size)
  {
    /* Apply texture size limit by skipping the highest mip levels. */
    const int texture_limit = scene->params.texture_limit;
    img->miplevel_offset = 0;
    while (texture_limit > 0 && max_dim > texture_limit) {
      img->miplevel_offset++;
      tex.width = std::max(1, tex.width / 2);
      tex.height = std::max(1, tex.height / 2);
      max_dim /= 2;
    }
    image_cache.load_image_tiled(img->metadata, tex);
    /* BEVEL: BV-B9-2 begin */
    /* Reloaded after an auto-evict park: reuse the parked descriptor range. */
    if (img->bevel_parked_tile_offset != KERNEL_TILE_LOAD_NONE &&
        img->bevel_parked_tile_levels == tex.tile_levels &&
        img->bevel_parked_tile_num == tex.tile_num)
    {
      tex.tile_descriptor_offset = img->bevel_parked_tile_offset;
    }
    img->bevel_parked_tile_offset = KERNEL_TILE_LOAD_NONE;
    /* BEVEL: BV-B9-2 end */
  }
  else {
    /* Compute texture resolution scale factor from texture size limit. */
    float texture_resolution = scene->params.texture_resolution;
    const int texture_limit = scene->params.texture_limit;
    if (texture_limit > 0 && max_dim > texture_limit) {
      texture_resolution = std::min(texture_resolution, float(texture_limit) / float(max_dim));
    }
    img->vdb_memory = image_cache.load_image_full(
        *device, *img->loader, img->metadata, texture_resolution, tex);
    /* BEVEL: BV-B9-3 begin */
    if (bevel_dedupe_enabled_.load()) {
      bevel_dedupe_after_load(scene, img, tex);
    }
    /* BEVEL: BV-B9-3 end */
  }

  /* Update image texture device data. */
  scene->dscene.image_textures[image_texture_id] = tex;
  scene->dscene.image_textures.tag_modified();

  /* Cleanup memory in image loader. */
  img->loader->cleanup();
  img->need_load = false;
  img->bevel_parked = false; /* BEVEL: BV-B9-2 */
  /* BEVEL: BV-B10-2 begin */
  static std::atomic<uint64_t> bevel_load_counter = 0;
  img->bevel_load_generation = ++bevel_load_counter;
  /* BEVEL: BV-B10-2 end */
}

/* BEVEL: BV-B10-2 begin */
uint64_t ImageManager::bevel_load_generation(const int image_texture_id) const
{
  if (image_texture_id < 0 || size_t(image_texture_id) >= images.size()) {
    return 0;
  }
  const ImageSingle *img = images[image_texture_id];
  return img ? img->bevel_load_generation : 0;
}

bool ImageManager::bevel_full_image_dims(const uint image_info_id, int &r_width, int &r_height)
{
  return image_cache.bevel_full_image_dims(image_info_id, r_width, r_height);
}
/* BEVEL: BV-B10-2 end */

/* BEVEL: Phase 7A begin */
bool ImageManager::bevel_get_full_host_image(const DeviceScene &dscene,
                                             const int image_texture_id,
                                             BevelFullHostImageView &out)
{
  out = {};
  if (image_texture_id < 0 || size_t(image_texture_id) >= images.size() ||
      size_t(image_texture_id) >= dscene.image_textures.size())
  {
    return false;
  }
  const ImageSingle *img = images[image_texture_id];
  if (img == nullptr || img->need_load || img->bevel_parked || img->bevel_dead ||
      img->metadata.type >= IMAGE_DATA_TYPE_NANOVDB_FLOAT)
  {
    return false;
  }
  const KernelImageTexture *textures = dscene.image_textures.data();
  if (textures == nullptr) {
    return false;
  }
  const KernelImageTexture &tex = textures[image_texture_id];
  if (tex.tile_descriptor_offset != KERNEL_TILE_LOAD_NONE ||
      tex.image_info_id == KERNEL_IMAGE_NONE)
  {
    return false;
  }
  if (!image_cache.bevel_full_host_image_info(tex.image_info_id, out)) {
    return false;
  }
  out.is_srgb = img->metadata.is_compressible_as_srgb;
  return true;
}
/* BEVEL: Phase 7A end */

void ImageManager::device_load_tiled_descriptors(Scene *scene)
{
  DeviceScene &dscene = scene->dscene;
  image_cache.load_image_tiled_descriptors(
      dscene, {dscene.image_textures.data(), dscene.image_textures.size()});
}

void ImageManager::device_free_image(Scene *scene, size_t image_texture_id)
{
  ImageSingle *img = images[image_texture_id];
  if (img == nullptr) {
    return;
  }

  if (!img->need_load) {
    const KernelImageTexture &tex = scene->dscene.image_textures[image_texture_id];
    /* BEVEL: BV-B9-3: a shared slot is freed only with its last reference. */
    if (bevel_dedupe_cache_.release_for_free(img->bevel_dedupe_hash)) {
      image_cache.free_image(scene->dscene, tex);
    }
  }

  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
  if (img->loader) {
    img->loader->bevel_free_mip_pyramid();
  }
  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */

  images.steal(image_texture_id);
}

void ImageManager::device_cpu_load_requested(Device *device,
                                             Scene *scene,
                                             size_t image_texture_id,
                                             int miplevel,
                                             int x,
                                             int y,
                                             KernelTileDescriptor &tile_descriptor)
{
  /* Load the tile. */
  const ImageSingle *img = images[image_texture_id];
  const KernelImageTexture &tex = scene->dscene.image_textures[image_texture_id];
  image_cache.load_requested_tile(*device,
                                  scene->dscene,
                                  tex,
                                  tile_descriptor,
                                  miplevel,
                                  x,
                                  y,
                                  *img->loader,
                                  img->metadata,
                                  img->miplevel_offset);
}

void ImageManager::device_gpu_load_requested(Device *device, DeviceQueue &queue, Scene *scene)
{
  DeviceScene &dscene = scene->dscene;

  /* Copy tile access state from the device, using either the storage or just a pointer to
   * existing allocation for unified memory. */
  vector<uint8_t> local_storage;
  const uint8_t *access_state = reinterpret_cast<const uint8_t *>(
      queue.copy_from_device_synchronized(dscene.image_texture_tile_access_state, local_storage));

  /* Load tiles requested by this device in parallel. */
  parallel_for(blocked_range<size_t>(0, images.size(), 1), [&](const blocked_range<size_t> &r) {
    for (size_t i = r.begin(); i != r.end(); i++) {
      if (images[i] && dscene.image_textures[i].tile_descriptor_offset != KERNEL_TILE_LOAD_NONE) {
        ImageSingle *img = images[i];
        image_cache.load_requested_tiles(*device,
                                         dscene,
                                         dscene.image_textures[i],
                                         *img->loader,
                                         img->metadata,
                                         img->miplevel_offset,
                                         access_state);
      }
    }
  });

  /* Copy data to just this GPU device, using the queue so it happens before kernel execution
   * without the need for another synchronize call. */
  image_cache.copy_to_device(dscene, queue);
}

void ImageManager::device_update_udims(Device * /*device*/, Scene *scene)
{
  const thread_scoped_lock device_lock(device_mutex);
  device_vector<KernelImageUDIM> &device_udims = scene->dscene.image_texture_udims;
  if (device_udims.size() == num_udim_tiles) {
    return;
  }

  device_udims.resize(num_udim_tiles);

  for (auto [udim_id, udim] : image_udims.enumerate()) {
    if (udim == nullptr) {
      continue;
    }

    if (udim->users == 0) {
      image_udims.replace(udim_id, nullptr);
    }
    else if (udim->need_load) {
      const uint udim_offset = -udim->id - 1;
      KernelImageUDIM *udim_data = device_udims.data() + udim_offset;

      udim_data[0] = KernelImageUDIM{.tile = int(udim->tiles.size()), .image_texture_id = 0};
      for (int i = 0; i < udim->tiles.size(); i++) {
        const auto &tile = udim->tiles[i];
        udim_data[i + 1] = KernelImageUDIM{.tile = tile.first,
                                           .image_texture_id = tile.second.kernel_id()};
      }
      udim->need_load = false;
    }
  }
}

/* BEVEL: BV-SYNC-OVERLAP begin */
bool ImageManager::bevel_start_async_load(Scene *scene, Progress &progress)
{
  if (!need_update() || scene == nullptr || scene->device == nullptr || progress.get_cancel() ||
      scene->device->have_error() || bevel_async_pool_ != nullptr)
  {
    return false;
  }

  /* Collect ONLY non-builtin file images (`!img->builtin`, non-VDB, live, needing load).
   * Builtin images (BlenderImageLoader / ImBuf) are NEVER touched off the main thread, and
   * `users == 0` freeing stays on the main thread because freeing uploaded images touches GPU. */
  vector<size_t> async_ids;
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (img != nullptr && img->users > 0 && img->need_load && !img->builtin && !img->bevel_dead &&
        img->loader != nullptr && !img->loader->is_vdb_loader())
    {
      async_ids.push_back(image_texture_id);
    }
  }

  if (async_ids.empty()) {
    return false;
  }

  /* Pre-size `dscene.image_textures` on the calling thread so parallel workers only write to
   * disjoint slots while GPU uploads remain deferred in `ImageCache::deferred_updates`. */
  device_resize_image_textures(scene);

  bevel_async_hits_before_ = bevel_dedupe_cache_.deduped_hits();
  bevel_async_pool_ = make_unique<TaskPool>();
  Device *device = scene->device;
  for (const size_t image_texture_id : async_ids) {
    bevel_async_pool_->push([this, device, scene, image_texture_id, &progress] {
      if (progress.get_cancel() || TaskPool::canceled()) {
        return;
      }
      device_load_image(device, scene, image_texture_id, progress);
    });
  }

  LOG_DEBUG << "Bevel sync-overlap: launched background decode for " << async_ids.size()
            << " disk image(s)";
  return true;
}

void ImageManager::bevel_finish_async_load(Scene *scene, Progress &progress)
{
  if (!bevel_async_pool_) {
    return;
  }

  const bool aborted = progress.get_cancel() ||
                       (scene != nullptr && scene->device != nullptr &&
                        scene->device->have_error());
  if (aborted) {
    bevel_async_pool_->cancel();
  }
  else {
    bevel_async_pool_->wait_work();
  }
  bevel_async_pool_.reset();
  bevel_dedupe_log(bevel_async_hits_before_);
}
/* BEVEL: BV-SYNC-OVERLAP end */

void ImageManager::device_update(Device *device, Scene *scene, Progress &progress)
{
  /* BEVEL: BV-SYNC-OVERLAP begin */
  bevel_finish_async_load(scene, progress);
  /* BEVEL: BV-SYNC-OVERLAP end */

  if (!need_update()) {
    return;
  }

  const scoped_callback_timer timer([scene](double time) {
    if (scene->update_stats) {
      scene->update_stats->image.times.add_entry({"device_update", time});
    }
  });

  /* Set mip bias for tiled images based on texture resolution. */
  KernelImage *kimage = &scene->dscene.data.image;
  kimage->mip_bias = (scene->params.texture_resolution < 1.0f) ?
                         -log2f(scene->params.texture_resolution) :
                         0.0f;

  /* Update UDIM ids. */
  device_update_udims(device, scene);

  /* Resize devices arrays to match. */
  device_resize_image_textures(scene);

  /* Free and load images. */
  const size_t bevel_hits_before = bevel_dedupe_cache_.deduped_hits(); /* BEVEL: BV-B9-3 */
  const size_t bevel_compact_count_before = bevel_compact_gray_count_.load();       /* BEVEL: BV-P1-1 */
  const size_t bevel_compact_bytes_before = bevel_compact_gray_bytes_saved_.load(); /* BEVEL: BV-P1-1 */
  int bevel_dead_skipped = 0;                                           /* BEVEL: BV-B9-2 */
  TaskPool pool;
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (img && img->users == 0) {
      device_free_image(scene, image_texture_id);
    }
    else if (img && img->need_load && bevel_skip_dead(img, bevel_dead_skipped)) {
      /* BEVEL: BV-B9-2: never load a parked image whose Blender image is gone. */
    }
    else if (img && img->need_load) {
      pool.push([this, device, scene, image_texture_id, &progress] {
        device_load_image(device, scene, image_texture_id, progress);
      });
    }
  }

  pool.wait_work();
  bevel_compact_gray_log(bevel_compact_count_before, bevel_compact_bytes_before); /* BEVEL: BV-P1-1 */
  bevel_dedupe_log(bevel_hits_before); /* BEVEL: BV-B9-3 */
  bevel_log_dead_skipped(bevel_dead_skipped); /* BEVEL: BV-B9-2 */
  device_load_tiled_descriptors(scene);
  report_failures();

  /* Copy device arrays. */
  device_copy_image_textures(device, scene);

  /* Load remaining images next update if cancelled. */
  if (!progress.get_cancel()) {
    need_update_ = false;
  }
}

void ImageManager::device_load_images(Device *device,
                                      Scene *scene,
                                      Progress &progress,
                                      const set<const ImageSingle *> &images)
{
  /* BEVEL: BV-SYNC-OVERLAP begin */
  bevel_finish_async_load(scene, progress);
  /* BEVEL: BV-SYNC-OVERLAP end */

  /* Set mip bias for tiled images based on texture resolution. */
  KernelImage *kimage = &scene->dscene.data.image;
  kimage->mip_bias = (scene->params.texture_resolution < 1.0f) ?
                         -log2f(scene->params.texture_resolution) :
                         0.0f;

  /* Update UDIM ids. */
  device_update_udims(device, scene);

  /* Resize devices arrays to match number of images. */
  device_resize_image_textures(scene);

  /* Load handles. */
  TaskPool pool;
  for (const ImageSingle *img : images) {
    pool.push([this, device, scene, img, &progress] {
      assert(img != nullptr);
      if (img->users == 0) {
        device_free_image(scene, img->image_texture_id);
      }
      else if (img->need_load && !img->bevel_dead /* BEVEL: BV-B9-2: never load a dead one */) {
        device_load_image(device, scene, img->image_texture_id, progress);
      }
    });
  }
  pool.wait_work();
  device_load_tiled_descriptors(scene);
  report_failures();

  /* Copy device arrays. */
  device_copy_image_textures(device, scene);
}

/* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
namespace {

BevelVramState bevel_query_device_vram_state(Device *device,
                                             const Scene *scene,
                                             bool &r_have_vram_info)
{
  BevelVramState state;
  r_have_vram_info = false;
  if (device == nullptr) {
    return state;
  }

  size_t tightest_free = size_t(-1);
  size_t tightest_total = 0;
  size_t max_map_host = 0;

  device->foreach_device([&](Device *sub) {
    if (sub == nullptr || !bevel_pipe_is_discrete_vram(sub->info)) {
      return;
    }
    size_t sub_total = 0;
    size_t sub_free = 0;
    if (sub->info.has_gpu_queue) {
      unique_ptr<DeviceQueue> queue = sub->gpu_queue_create();
      if (queue) {
        queue->bevel_get_memory_info(sub_total, sub_free);
      }
    }
    if (sub_total == 0) {
      size_t device_wide_free = 0;
      if (sub->bevel_device_wide_free_memory(device_wide_free)) {
        sub_free = device_wide_free;
      }
    }
    max_map_host = std::max(max_map_host, sub->bevel_host_mapped_bytes());
    if (sub_total > 0 && (!r_have_vram_info || sub_free < tightest_free)) {
      r_have_vram_info = true;
      tightest_free = sub_free;
      tightest_total = sub_total;
    }
  });

  if (r_have_vram_info) {
    state.total = tightest_total;
    state.free = tightest_free;
  }
  state.map_host_used = max_map_host;

  /* BEVEL: Phase 5B #2B begin */
  /* Cancel the phantom 768 MiB `BEVEL_DENOISER_SCRATCH_FALLBACK` reserve when GPU denoising is
   * inactive (denoising OFF or CPU-only OIDN), matching `PathTrace::bevel_vram_state`. */
  const bool use_gpu_denoiser =
      (scene != nullptr && scene->integrator != nullptr) &&
      scene->integrator->get_use_denoise() &&
      (scene->integrator->get_denoiser_type() == DENOISER_OPTIX ||
       scene->integrator->get_denoise_use_gpu());
  if (!use_gpu_denoiser) {
    state.resident_denoiser_scratch = bevel_pipe_resident_scratch_for_device(
        /*denoiser_on_device=*/false, state.resident_denoiser_scratch, state.denoiser_scratch);
  }
  /* BEVEL: Phase 5B #2B end */

  return state;
}

/* Collect image texture IDs used as alpha/cutout masks so BV-B10 Fast Cut-Out Shadows keeps
 * direct full-res image access and cutout masks incur zero tile indirection. */
set<int> bevel_collect_cutout_image_ids(const Scene *scene)
{
  set<int> cutout_ids;
  if (scene == nullptr) {
    return cutout_ids;
  }

  auto link_feeds_cutout = [](ShaderInput *dst) -> bool {
    if (dst == nullptr || dst->parent == nullptr) {
      return false;
    }
    ShaderNode *dst_node = dst->parent;
    if (dst_node->type == PrincipledBsdfNode::get_node_type() && dst->name() == "Alpha") {
      return true;
    }
    if (dst_node->type == MixClosureNode::get_node_type() && dst->name() == "Fac") {
      return true;
    }
    return false;
  };

  for (const Shader *shader : scene->shaders) {
    if (shader == nullptr || !shader->graph) {
      continue;
    }
    const BevelCutoutShaderAlpha alpha = bevel_cutout_shader_alpha(*shader, nullptr);
    if (alpha.reject == BEVEL_CUTOUT_SHADER_OK && alpha.image_texture_id >= 0) {
      cutout_ids.insert(alpha.image_texture_id);
    }
    for (ShaderNode *node : shader->graph->nodes) {
      if (node == nullptr || node->type != ImageTextureNode::get_node_type()) {
        continue;
      }
      ImageTextureNode *img_node = static_cast<ImageTextureNode *>(node);
      if (img_node->handle.empty()) {
        continue;
      }
      const int id = img_node->handle.kernel_id();
      if (id < 0) {
        continue;
      }
      ShaderOutput *alpha_out = img_node->output("Alpha");
      if (alpha_out && !alpha_out->links.empty()) {
        cutout_ids.insert(id);
        continue;
      }
      ShaderOutput *color_out = img_node->output("Color");
      if (color_out) {
        for (ShaderInput *dst : color_out->links) {
          if (link_feeds_cutout(dst)) {
            cutout_ids.insert(id);
            break;
          }
          if (dst && dst->parent && dst->parent->type == RGBToBWNode::get_node_type()) {
            ShaderOutput *bw_val = dst->parent->output("Val");
            if (bw_val) {
              bool bw_cutout = false;
              for (ShaderInput *bw_dst : bw_val->links) {
                if (link_feeds_cutout(bw_dst)) {
                  bw_cutout = true;
                  break;
                }
              }
              if (bw_cutout) {
                cutout_ids.insert(id);
                break;
              }
            }
          }
        }
      }
    }
  }
  return cutout_ids;
}

/* Match `ImageManager::device_load_image()`'s tiled `miplevel_offset` calculation verbatim. */
int bevel_compute_miplevel_offset(const int64_t width,
                                  const int64_t height,
                                  const int texture_limit)
{
  int offset = 0;
  int max_dim = int(std::max(width, height));
  while (texture_limit > 0 && max_dim > texture_limit) {
    offset++;
    max_dim /= 2;
  }
  return offset;
}

/* Match `ImageManager::device_load_image()` + `ImageCache::load_full()`'s post-scale dimensions
 * and VRAM byte size when Simplify `texture_limit` or `texture_resolution < 1.0` is active. */
void bevel_compute_effective_full_size(const ImageMetaData &metadata,
                                       const Scene *scene,
                                       int &r_eff_width,
                                       int &r_eff_height,
                                       size_t &r_eff_bytes)
{
  r_eff_width = int(metadata.width);
  r_eff_height = int(metadata.height);
  r_eff_bytes = metadata.memory_size();
  if (scene == nullptr || metadata.width <= 0 || metadata.height <= 0) {
    return;
  }
  float eff_res = scene->params.texture_resolution;
  const int texture_limit = scene->params.texture_limit;
  const int max_dim = std::max(r_eff_width, r_eff_height);
  if (texture_limit > 0 && max_dim > texture_limit) {
    eff_res = std::min(eff_res, float(texture_limit) / float(max_dim));
  }
  if (eff_res > 0.0f && eff_res < 1.0f) {
    const float scale_factor = powf(2.0f, floorf(log2f(eff_res)));
    if (scale_factor > 0.0f && scale_factor < 1.0f) {
      r_eff_width = std::max(int(float(r_eff_width) * scale_factor), 1);
      r_eff_height = std::max(int(float(r_eff_height) * scale_factor), 1);
      r_eff_bytes = size_t(r_eff_width) * size_t(r_eff_height) * metadata.pixel_memory_size();
    }
  }
}

void bevel_tag_image_shaders_modified(Scene *scene)
{
  if (scene == nullptr || scene->shader_manager == nullptr) {
    return;
  }
  bool tagged_any = false;
  for (Shader *shader : scene->shaders) {
    if (shader == nullptr || !shader->graph) {
      continue;
    }
    for (const ShaderNode *node : shader->graph->nodes) {
      if (node->type == ImageTextureNode::get_node_type() ||
          node->type == EnvironmentTextureNode::get_node_type())
      {
        shader->tag_modified();
        tagged_any = true;
        break;
      }
    }
  }
  if (tagged_any) {
    scene->shader_manager->tag_update(scene, ShaderManager::SHADER_MODIFIED);
  }
}

}  // namespace
/* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */

void ImageManager::device_load_builtin(Device *device, Scene *scene, Progress &progress)
{
  /* BEVEL: BV-SYNC-OVERLAP begin */
  bevel_finish_async_load(scene, progress);
  /* BEVEL: BV-SYNC-OVERLAP end */

  /* Load only builtin images, Blender needs this to load evaluated
   * scene data from depsgraph before it is freed. */
  if (!need_update()) {
    return;
  }

  device_resize_image_textures(scene);

  const size_t bevel_hits_before = bevel_dedupe_cache_.deduped_hits(); /* BEVEL: BV-B9-3 */
  const size_t bevel_compact_count_before = bevel_compact_gray_count_.load();       /* BEVEL: BV-P1-1 */
  const size_t bevel_compact_bytes_before = bevel_compact_gray_bytes_saved_.load(); /* BEVEL: BV-P1-1 */
  int bevel_dead_skipped = 0;                                           /* BEVEL: BV-B9-2 */

  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
  const bool prev_streaming_active = bevel_packed_streaming_active_.load();
  const BevelPackedStreamPolicy stream_policy = bevel_packed_streaming_policy_.load();
  const bool stream_discrete = (device != nullptr) && bevel_pipe_is_discrete_vram(device->info);
  const bool run_packed_streaming = (stream_policy == BEVEL_PACKED_STREAM_ALWAYS) ||
                                    (stream_policy == BEVEL_PACKED_STREAM_AUTO && stream_discrete);

  if (!run_packed_streaming) {
    /* If policy switched to OFF mid-session (e.g. toggling `bevel_packed_mip_streaming` without
     * toggling `bevel_enabled`), revert any still-active packed-tiled images before reloading. */
    if (bevel_packed_streaming_active_.load()) {
      bevel_revert_packed_tiled(scene);
    }

    /* Exact existing single-pass loop (Stock mode, OFF, or non-discrete GPU in AUTO):
     * 0% overhead, 100% stock bit-identity. */
    bool reverted_any_tiled = false;
    TaskPool pool;
    for (auto [image_texture_id, img] : images.enumerate()) {
      /* BEVEL: BV-B9-2 begin */
      /* An image an auto-evict park freed whose Blender image is gone (`bevel_dead`, decided from
       * Main) or that no shader uses any more: its loader's Blender data may be gone. Never load
       * it; `device_update` frees it once unused. */
      if (img && img->need_load && bevel_skip_dead(img, bevel_dead_skipped)) {
        continue;
      }
      if (img && img->bevel_parked && img->users == 0) {
        continue;
      }
      /* BEVEL: BV-B9-2 end */
      if (img && img->need_load && img->builtin) {
        if (img->bevel_packed_tiled) {
          /* Reverting to OFF/Stock mode in a Persistent Data session after a park: restore plain
           * full-res upload and release the host mip pyramid. */
          img->bevel_packed_tiled = false;
          img->metadata.has_tiles_and_mipmaps = false;
          img->metadata.tile_size = 0;
          img->metadata.tile_need_conform = true;
          reverted_any_tiled = true;
          if (img->loader) {
            img->loader->bevel_free_mip_pyramid();
          }
        }
        pool.push([this, device, scene, image_texture_id, &progress] {
          device_load_image(device, scene, image_texture_id, progress);
        });
      }
    }

    pool.wait_work();
    bool any_packed_tiled = false;
    for (const ImageSingle *img : images) {
      if (img && img->bevel_packed_tiled) {
        any_packed_tiled = true;
        break;
      }
    }
    bevel_packed_streaming_active_.store(any_packed_tiled);
    if (reverted_any_tiled || any_packed_tiled != prev_streaming_active) {
      bevel_tag_image_shaders_modified(scene);
    }
    bevel_compact_gray_log(bevel_compact_count_before, bevel_compact_bytes_before); /* BEVEL: BV-P1-1 */
    bevel_dedupe_log(bevel_hits_before); /* BEVEL: BV-B9-3 */
    bevel_log_dead_skipped(bevel_dead_skipped); /* BEVEL: BV-B9-2 */
    device_load_tiled_descriptors(scene);
    report_failures();
    return;
  }

  /* Two-phase packed-image mip/tile streaming path (AUTO on discrete VRAM, or ALWAYS). */
  vector<size_t> pending_builtin_ids;
  for (auto [image_texture_id, img] : images.enumerate()) {
    /* BEVEL: BV-B9-2 begin */
    if (img && img->need_load && bevel_skip_dead(img, bevel_dead_skipped)) {
      continue;
    }
    if (img && img->bevel_parked && img->users == 0) {
      continue;
    }
    /* BEVEL: BV-B9-2 end */
    if (img && img->need_load && img->builtin) {
      pending_builtin_ids.push_back(image_texture_id);
    }
  }

  if (pending_builtin_ids.empty()) {
    bevel_log_dead_skipped(bevel_dead_skipped);
    device_load_tiled_descriptors(scene);
    report_failures();
    return;
  }

  /* Pass 1: Parallel metadata probe across pending builtin images (populates width, height, and
   * type including BV-P1-1 1-channel grayscale). */
  {
    TaskPool meta_pool;
    for (const size_t image_texture_id : pending_builtin_ids) {
      ImageSingle *img = images[image_texture_id];
      meta_pool.push([this, img, &progress] {
        if (!progress.get_cancel()) {
          load_image_metadata(img, progress);
        }
      });
    }
    meta_pool.wait_work();
  }

  const set<int> cutout_ids = bevel_collect_cutout_image_ids(scene);

  size_t resident_image_bytes = 0;
  {
    set<uint> counted_full_slots;
    for (auto [image_texture_id, img] : images.enumerate()) {
      if (!img || img->need_load || img->bevel_dead || img->users == 0) {
        continue;
      }
      if (image_texture_id >= scene->dscene.image_textures.size()) {
        continue;
      }
      const KernelImageTexture &tex = scene->dscene.image_textures[image_texture_id];
      if (tex.tile_descriptor_offset == KERNEL_TILE_LOAD_NONE &&
          tex.image_info_id != KERNEL_IMAGE_NONE &&
          counted_full_slots.insert(tex.image_info_id).second)
      {
        int resident_w = 0;
        int resident_h = 0;
        const size_t resident_bytes =
            image_cache.bevel_full_image_dims(tex.image_info_id, resident_w, resident_h) ?
                (size_t(resident_w) * size_t(resident_h) * img->metadata.pixel_memory_size()) :
                img->metadata.memory_size();
        resident_image_bytes = bevel_vram_sat_add(resident_image_bytes, resident_bytes);
      }
    }
    const int64_t tiled_bytes = image_cache.get_stats().current_tiled_bytes;
    if (tiled_bytes > 0) {
      resident_image_bytes = bevel_vram_sat_add(resident_image_bytes, size_t(tiled_bytes));
    }
  }

  vector<BevelPackedStreamCandidate> candidates;
  candidates.reserve(pending_builtin_ids.size());
  for (const size_t image_texture_id : pending_builtin_ids) {
    ImageSingle *img = images[image_texture_id];
    if (!img || !img->loader || img->loader->is_vdb_loader()) {
      continue;
    }
    if (!img->loader->bevel_supports_packed_streaming()) {
      continue;
    }
    if (img->metadata.width <= 0 || img->metadata.height <= 0 || img->metadata.channels <= 0) {
      continue;
    }
    if (img->metadata.has_tiles_and_mipmaps && !img->bevel_packed_tiled) {
      continue;
    }
    int eff_width = 0;
    int eff_height = 0;
    size_t eff_full_bytes = 0;
    bevel_compute_effective_full_size(img->metadata, scene, eff_width, eff_height, eff_full_bytes);
    BevelPackedStreamCandidate cand;
    cand.index = image_texture_id;
    cand.width = eff_width;
    cand.height = eff_height;
    cand.full_bytes = eff_full_bytes;
    cand.is_cutout = cutout_ids.count(int(image_texture_id)) != 0;
    candidates.push_back(cand);
  }

  bool have_vram_info = false;
  const BevelVramState vram = bevel_query_device_vram_state(device, scene, have_vram_info);
  size_t env_headroom_unused = 0;
  const bool have_env_headroom = bevel_packed_stream_env_headroom_bytes(env_headroom_unused);

  BevelPackedStreamPlan plan;
  if (!candidates.empty() &&
      (stream_policy == BEVEL_PACKED_STREAM_ALWAYS || have_vram_info || have_env_headroom ||
       vram.map_host_used > 0))
  {
    plan = bevel_plan_packed_mip_streaming(stream_policy, vram, resident_image_bytes, candidates);
  }

  static constexpr int BEVEL_PACKED_TILE_SIZE = 64;
  static constexpr size_t BEVEL_LARGE_MATERIALIZE_BYTES = size_t(64) << 20;
  const int texture_limit = (scene != nullptr) ? scene->params.texture_limit : 0;

  vector<size_t> newly_promoted_candidates;
  if (plan.triggered && !plan.promote_indices.empty()) {
    for (const size_t image_texture_id : plan.promote_indices) {
      ImageSingle *img = images[image_texture_id];
      if (!img) {
        continue;
      }
      if (!img->bevel_packed_tiled || !img->metadata.has_tiles_and_mipmaps) {
        newly_promoted_candidates.push_back(image_texture_id);
      }
      img->bevel_packed_tiled = true;
      img->metadata.has_tiles_and_mipmaps = true;
      img->metadata.tile_size = BEVEL_PACKED_TILE_SIZE;
      img->metadata.tile_need_conform = false;
    }
  }

  /* Pass 2a: Serialize materialization of large promoted images (>= 64 MiB raw) on the calling
   * thread. `BevelMipPyramid::build_from_bottom_up()` already parallelizes every mip level across
   * all CPU cores via TBB, so serializing large builds keeps full CPU utilization while
   * eliminating the N x concurrent peak host RAM multiplier (ImBuf + transient float buffers) and
   * avoiding any TBB lock contention. */
  for (const size_t image_texture_id : pending_builtin_ids) {
    if (progress.get_cancel()) {
      break;
    }
    ImageSingle *img = images[image_texture_id];
    if (img && img->bevel_packed_tiled && !img->loader->bevel_has_mip_pyramid() &&
        img->metadata.memory_size() >= BEVEL_LARGE_MATERIALIZE_BYTES)
    {
      const int min_miplevel = bevel_compute_miplevel_offset(
          img->metadata.width, img->metadata.height, texture_limit);
      float4 avg_color = zero_float4();
      if (img->loader->bevel_materialize_mip_pyramid(
              img->metadata, avg_color, BEVEL_PACKED_TILE_SIZE, min_miplevel))
      {
        img->metadata.average_color = avg_color;
      }
      else {
        /* Graceful fallback to plain full-res upload on materialization failure. */
        img->bevel_packed_tiled = false;
        img->metadata.has_tiles_and_mipmaps = false;
        img->metadata.tile_size = 0;
        img->metadata.tile_need_conform = true;
      }
    }
  }

  /* Pass 2b: Parallel materialize remaining small promoted images + upload all pending builtins. */
  std::atomic<size_t> promoted_succeeded = 0;
  std::atomic<size_t> promoted_bytes_succeeded = 0;
  {
    TaskPool load_pool;
    for (const size_t image_texture_id : pending_builtin_ids) {
      load_pool.push([this,
                      device,
                      scene,
                      image_texture_id,
                      texture_limit,
                      &progress,
                      &promoted_succeeded,
                      &promoted_bytes_succeeded] {
        if (progress.get_cancel()) {
          return;
        }
        ImageSingle *img = images[image_texture_id];
        if (img && img->bevel_packed_tiled) {
          int eff_w = 0;
          int eff_h = 0;
          size_t eff_bytes = 0;
          bevel_compute_effective_full_size(img->metadata, scene, eff_w, eff_h, eff_bytes);
          if (img->loader->bevel_has_mip_pyramid()) {
            /* Already materialized in Pass 2a or resumed after an auto-evict park. */
            promoted_succeeded.fetch_add(1, std::memory_order_relaxed);
            promoted_bytes_succeeded.fetch_add(eff_bytes, std::memory_order_relaxed);
          }
          else {
            const int min_miplevel = bevel_compute_miplevel_offset(
                img->metadata.width, img->metadata.height, texture_limit);
            float4 avg_color = zero_float4();
            if (img->loader->bevel_materialize_mip_pyramid(
                    img->metadata, avg_color, BEVEL_PACKED_TILE_SIZE, min_miplevel))
            {
              img->metadata.average_color = avg_color;
              promoted_succeeded.fetch_add(1, std::memory_order_relaxed);
              promoted_bytes_succeeded.fetch_add(eff_bytes, std::memory_order_relaxed);
            }
            else {
              /* Graceful fallback to plain full-res upload on materialization failure. */
              img->bevel_packed_tiled = false;
              img->metadata.has_tiles_and_mipmaps = false;
              img->metadata.tile_size = 0;
              img->metadata.tile_need_conform = true;
            }
          }
        }
        device_load_image(device, scene, image_texture_id, progress);
      });
    }
    load_pool.wait_work();
  }

  const size_t num_promoted = promoted_succeeded.load();
  if (num_promoted > 0) {
    bevel_packed_streaming_active_.store(true);
    LOG_INFO << "Bevel Packed Mip Streaming: promoted " << num_promoted << "/" << candidates.size()
             << " packed images (" << (promoted_bytes_succeeded.load() >> 20)
             << " MiB full -> tiled, headroom " << (plan.headroom_bytes >> 20) << " MiB)";
    bool any_newly_tiled = (!prev_streaming_active);
    if (!any_newly_tiled) {
      for (const size_t image_texture_id : newly_promoted_candidates) {
        const ImageSingle *img = images[image_texture_id];
        if (img && img->bevel_packed_tiled && img->metadata.has_tiles_and_mipmaps) {
          any_newly_tiled = true;
          break;
        }
      }
    }
    if (any_newly_tiled) {
      /* Tag image shaders for update so SVM recompiles with UV derivatives for newly promoted
       * tiled/mipmapped images. */
      bevel_tag_image_shaders_modified(scene);
    }
  }

  bevel_compact_gray_log(bevel_compact_count_before, bevel_compact_bytes_before); /* BEVEL: BV-P1-1 */
  bevel_dedupe_log(bevel_hits_before);        /* BEVEL: BV-B9-3 */
  bevel_log_dead_skipped(bevel_dead_skipped); /* BEVEL: BV-B9-2 */
  device_load_tiled_descriptors(scene);

  /* Pre-upload and pin the single coarsest mip tile (<=64x64) for every promoted packed image so
   * sample 0 already has valid coarse mip data resident that is never evicted mid-render. */
  if (num_promoted > 0 && !progress.get_cancel()) {
    DeviceScene &dscene = scene->dscene;
    TaskPool preload_pool;
    for (const size_t image_texture_id : pending_builtin_ids) {
      ImageSingle *img = images[image_texture_id];
      if (!img || !img->bevel_packed_tiled || !img->loader || !img->loader->bevel_has_mip_pyramid())
      {
        continue;
      }
      if (image_texture_id >= dscene.image_textures.size()) {
        continue;
      }
      const KernelImageTexture &tex = dscene.image_textures[image_texture_id];
      if (tex.tile_descriptor_offset == KERNEL_TILE_LOAD_NONE || tex.tile_levels <= 0) {
        continue;
      }
      preload_pool.push([this, device, scene, image_texture_id] {
        ImageSingle *preload_img = images[image_texture_id];
        DeviceScene &preload_dscene = scene->dscene;
        const KernelImageTexture &preload_tex = preload_dscene.image_textures[image_texture_id];
        image_cache.bevel_preload_coarsest_tile(*device,
                                                preload_dscene,
                                                preload_tex,
                                                *preload_img->loader,
                                                preload_img->metadata,
                                                preload_img->miplevel_offset);
      });
    }
    preload_pool.wait_work();
  }

  report_failures();
  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */
}

void ImageManager::device_free_builtin(Scene *scene)
{
  /* BEVEL: BV-SYNC-OVERLAP begin */
  if (bevel_async_pool_) {
    bevel_async_pool_->cancel();
    bevel_async_pool_.reset();
  }
  /* BEVEL: BV-SYNC-OVERLAP end */
  image_udims.clear();
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (img && img->builtin) {
      device_free_image(scene, image_texture_id);
    }
  }
  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
  bevel_packed_streaming_active_.store(false);
  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */
}

void ImageManager::device_free(Scene *scene)
{
  /* BEVEL: BV-SYNC-OVERLAP begin */
  if (bevel_async_pool_) {
    bevel_async_pool_->cancel();
    bevel_async_pool_.reset();
  }
  /* BEVEL: BV-SYNC-OVERLAP end */
  image_udims.clear();
  for (auto [image_texture_id, img] : images.enumerate()) {
    device_free_image(scene, image_texture_id);
  }
  images.clear();
  bevel_dedupe_cache_.clear(); /* BEVEL: BV-B9-3 */
  /* BEVEL: BV-P1-1 begin */
  bevel_compact_gray_count_.store(0);
  bevel_compact_gray_bytes_saved_.store(0);
  /* BEVEL: BV-P1-1 end */
  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
  bevel_packed_streaming_active_.store(false);
  /* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */
  image_cache.device_free(scene->dscene);
  scene->dscene.image_textures.free();
  scene->dscene.image_texture_udims.free();
}

void ImageManager::evict_unused(Device *device, Scene *scene)
{
  if (!DebugFlags().texture_cache.use_eviction) {
    return;
  }

  DeviceScene &dscene = scene->dscene;
  device_vector<uint8_t> &tile_access = dscene.image_texture_tile_access_state;

  if (tile_access.size() == 0) {
    return;
  }

  /* Read back tile access state from all devices and OR together. */
  device->mem_or_from_device(tile_access);

  image_cache.evict_unused(*device,
                           dscene,
                           {dscene.image_textures.data(), dscene.image_textures.size()},
                           tile_access.data());

  /* Reset access state on both host and device, so no more tiles are marked as used.
   * Any tile not marked as used before the next eviction cycle will be evicted. */
  memset(tile_access.data(), KERNEL_TILE_ACCESS_NONE, tile_access.size() * sizeof(uint8_t));
  tile_access.zero_to_device();
  tile_access.clear_modified();
  device_copy_image_textures(device, scene);
}

void ImageManager::collect_statistics(RenderStats *stats, Scene *scene)
{
  DeviceScene &dscene = scene->dscene;
  /* BEVEL: BV-B9-3 begin */
  /* Shared slots count once. */
  const bool bevel_shared = bevel_dedupe_cache_.unique_count() > 0;
  /* Built only while slots are shared (no allocation otherwise). */
  std::optional<set<uint>> bevel_counted_slots;
  if (bevel_shared) {
    bevel_counted_slots.emplace();
  }
  /* BEVEL: BV-B9-3 end */

  for (auto [image_texture_id, image] : images.enumerate()) {
    if (!image || image->bevel_dead /* BEVEL: BV-B9-2: its loader's Blender data is gone */) {
      continue;
    }

    const KernelImageTexture &tex = dscene.image_textures[image_texture_id];

    if (tex.tile_descriptor_offset != KERNEL_TILE_LOAD_NONE) {
      /* Tiled image. */
      ImageTileStats tile_stats;
      tile_stats.name = image->loader->name();
      tile_stats.size = 0;

      image_cache.collect_statistics(dscene, tex, image->metadata, tile_stats);

      stats->image.tiled_images.push_back(tile_stats);
      stats->image.tiled_images_size += tile_stats.size;
    }
    else {
      /* Non-tiled image. */
      /* BEVEL: BV-B9-3 begin */
      if (bevel_shared && tex.image_info_id != KERNEL_IMAGE_NONE &&
          !bevel_counted_slots->insert(tex.image_info_id).second)
      {
        continue;
      }
      /* BEVEL: BV-B9-3 end */
      stats->image.full_images.add_entry(
          NamedSizeEntry(image->loader->name(), image->metadata.memory_size()));
    }
  }

  /* Add global overhead from device vectors. */
  stats->image.overhead_size = dscene.image_textures.memory_size() +
                               dscene.image_texture_udims.memory_size() +
                               image_cache.memory_size(dscene);

  /* Map image cache stats to eviction statistics. */
  const ImageCacheStats &cache_stats = image_cache.get_stats();
  stats->image.eviction.tiles_loaded = cache_stats.total_loaded;
  stats->image.eviction.tiles_evicted = cache_stats.total_evicted;
  stats->image.eviction.tiles_reloaded = cache_stats.total_reloaded;
  stats->image.eviction.peak_loaded = cache_stats.peak_loaded;
  stats->image.tiled_images_peak_size = size_t(cache_stats.peak_tiled_bytes);
}

void ImageManager::tag_update()
{
  need_update_ = true;
}

bool ImageManager::need_update() const
{
  return need_update_;
}

bool ImageManager::get_use_texture_cache() const
{
  return use_texture_cache;
}

bool ImageManager::get_auto_texture_cache() const
{
  return auto_texture_cache;
}

/* BEVEL: BV-B9-2 begin */
ImageManager::BevelParkCounts ImageManager::bevel_park_device_memory(
    Scene *scene, const std::function<bool(ImageLoader &)> &may_reload_builtin)
{
  const thread_scoped_lock images_lock(images_mutex);
  const thread_scoped_lock device_lock(device_mutex);

  BevelParkCounts counts;
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (img == nullptr || img->need_load || !img->loader || img->loader->is_vdb_loader()) {
      continue;
    }
    /* Builtin images (packed, generated): only those the loader can reload. They load
     * again in `device_load_builtin` while the next frame's Blender data is alive. */
    if (img->builtin && !(may_reload_builtin && may_reload_builtin(*img->loader))) {
      continue;
    }
    bool bevel_tiled = false;
    if (image_texture_id < scene->dscene.image_textures.size()) {
      KernelImageTexture &tex = scene->dscene.image_textures[image_texture_id];
      /* BEVEL: BV-B9-3: a shared slot stays while another image holds it. */
      const bool bevel_free_slot = bevel_dedupe_cache_.release_for_free(img->bevel_dedupe_hash);
      if (tex.tile_descriptor_offset != KERNEL_TILE_LOAD_NONE) {
        /* Frees the tiles; the range stays allocated and is reused on reload.
         * BEVEL: Phase 3C: for `bevel_packed_tiled` images, keep the host-side mip pyramid
         * resident in `img->loader` (it lives in host RAM, not VRAM) so resume after park avoids
         * re-acquiring Blender ImBufs and rebuilding the pyramid while reusing the parked tile
         * descriptor range; it is freed on `device_free_image` / `device_free` or Stock revert. */
        img->bevel_parked_tile_offset = tex.tile_descriptor_offset;
        img->bevel_parked_tile_levels = tex.tile_levels;
        img->bevel_parked_tile_num = tex.tile_num;
        bevel_tiled = true;
        counts.tiled++;
      }
      if (bevel_free_slot) {
        image_cache.free_image(scene->dscene, tex);
      }
      tex = KernelImageTexture();
    }
    img->vdb_memory = nullptr;
    img->need_load = true;
    /* A file image reloads with the metadata of its file as it is then, not
     * as it was before the park (the file may have been re-exported at another size meanwhile).
     * Builtin images re-read theirs through the Blender loader's own size check. A tiled image
     * reads the tiles of its `.tx` file, which a change of the source file does not touch, and
     * keeps its metadata (the loader resolves the `.tx` only once, from the source path); the
     * pixel load's size check (`ImageMetaData::oiio_load_pixels`) fails any other mismatch instead
     * of overflowing. A file deleted or moved while parked cannot be reloaded: it renders as a
     * missing image (pink), as a new render of that scene would. */
    if (!img->builtin && !bevel_tiled) {
      img->need_metadata = true;
    }
    img->bevel_parked = true;
    bevel_any_parked_.store(true);
    counts.images++;
    counts.builtin += img->builtin ? 1 : 0;
  }
  if (counts.images > 0) {
    scene->dscene.image_textures.tag_modified();
    tag_update();
  }
  counts.tile_descriptors = scene->dscene.image_texture_tile_descriptors.size();
  return counts;
}

bool ImageManager::bevel_skip_dead(ImageSingle *img, int &skipped_new)
{
  if (!img->bevel_dead) {
    return false;
  }
  if (!img->bevel_dead_logged) {
    img->bevel_dead_logged = true;
    skipped_new++;
  }
  return true;
}

void ImageManager::bevel_log_dead_skipped(const int skipped_new)
{
  if (skipped_new > 0) {
    LOG_INFO << "Bevel arbiter: skipped " << skipped_new
             << " dead parked images (their Blender image is gone)";
  }
}

int ImageManager::bevel_mark_dead_parked(
    const std::function<bool(const ImageLoader &)> &is_alive)
{
  if (!bevel_any_parked_.load()) {
    return 0;
  }
  const thread_scoped_lock images_lock(images_mutex);
  {
    /* UDIMs no shader uses: drop their tile handles now (`device_update_udims` does it only when
     * the UDIM count changes), so their tiles reach users == 0. */
    const thread_scoped_lock device_lock(device_mutex);
    for (auto [udim_id, udim] : image_udims.enumerate()) {
      if (udim != nullptr && udim->users == 0) {
        image_udims.replace(udim_id, nullptr);
      }
    }
  }
  int dead = 0;
  bool parked = false;
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (img == nullptr || !img->bevel_parked) {
      continue;
    }
    parked = true;
    if (!img->bevel_dead && img->builtin && img->loader && !is_alive(*img->loader)) {
      img->bevel_dead = true;
      dead++;
    }
  }
  if (!parked) {
    bevel_any_parked_.store(false);
  }
  return dead;
}
/* BEVEL: BV-B9-2 end */

/* BEVEL: BV-B9-3 begin */
void ImageManager::set_bevel_image_dedupe(const bool enabled)
{
  bevel_dedupe_enabled_.store(enabled);
}

size_t ImageManager::bevel_deduped_image_count() const
{
  return bevel_dedupe_cache_.deduped_hits();
}

size_t ImageManager::bevel_deduped_bytes_saved() const
{
  return bevel_dedupe_cache_.deduped_bytes_saved();
}

void ImageManager::bevel_dedupe_after_load(Scene *scene, ImageSingle *img, KernelImageTexture &tex)
{
  device_image *mem = img->vdb_memory;
  if (mem == nullptr || tex.image_info_id == KERNEL_IMAGE_NONE || !img->loader ||
      img->loader->is_vdb_loader() || mem->host_pointer == nullptr || mem->memory_size() == 0)
  {
    return;
  }
  BevelImageDedupeKey key;
  key.width = img->metadata.width;
  key.height = img->metadata.height;
  key.storage_width = int64_t(mem->data_width);
  key.storage_height = int64_t(mem->data_height);
  key.channels = img->metadata.channels;
  key.data_type = int(img->metadata.type);
  key.interpolation = int(tex.interpolation);
  key.extension = int(tex.extension);
  key.alpha_type = int(img->params.alpha_type);
  key.is_unassociated_alpha = img->metadata.is_unassociated_alpha;
  key.ignore_alpha = img->metadata.ignore_alpha;
  key.is_channel_packed = img->metadata.is_channel_packed;
  key.is_compressible_as_srgb = img->metadata.is_compressible_as_srgb;
  key.colorspace = img->metadata.colorspace.string();

  const size_t bytes = mem->memory_size();
  /* BEVEL: BV-SYNC-OVERLAP begin */
  /* Two-stage 3-slice pre-hash dedupe: unique images skip full-buffer hashing and `memcmp`
   * completely; quick-hash matches verify exact byte equality outside the cache mutex on a pinned
   * entry. */
  const void *pixels = mem->host_pointer;
  const BevelDedupeAcquireResult res = bevel_dedupe_cache_.acquire_or_insert_fast(
      key,
      tex.image_info_id,
      bytes,
      pixels,
      [this, pixels, bytes](const uint32_t existing_slot) {
        const void *resident_pixels = image_cache.bevel_full_host_pixels(existing_slot);
        return resident_pixels != nullptr && std::memcmp(resident_pixels, pixels, bytes) == 0;
      });
  /* BEVEL: BV-SYNC-OVERLAP end */
  if (res.free_other_slot) {
    KernelImageTexture other;
    other.image_info_id = res.other_slot_id;
    image_cache.free_image(scene->dscene, other);
  }
  if (!res.tracked) {
    return;
  }
  img->bevel_dedupe_hash = res.hash;
  if (res.hit) {
    /* Not uploaded yet (uploads are deferred): free this copy, share the resident one. */
    image_cache.free_image(scene->dscene, tex);
    tex.image_info_id = res.slot_id;
    img->vdb_memory = nullptr;
  }
}

void ImageManager::bevel_dedupe_log(const size_t hits_before) const
{
  const size_t hits = bevel_dedupe_cache_.deduped_hits();
  if (hits > hits_before) {
    LOG_INFO << "Bevel image dedupe: " << (hits - hits_before)
             << " image(s) share a device copy (" << (bevel_dedupe_cache_.deduped_bytes_saved() >> 20)
             << " MiB saved in total, " << bevel_dedupe_cache_.unique_count() << " shared slots)";
  }
}
/* BEVEL: BV-B9-3 end */

/* BEVEL: BV-P1-1 begin */
void ImageManager::set_bevel_compact_grayscale(const bool enabled)
{
  bevel_compact_grayscale_.store(enabled);
}

void ImageManager::bevel_compact_gray_log(const size_t count_before,
                                          const size_t bytes_before) const
{
  const size_t count = bevel_compact_gray_count_.load();
  if (count > count_before) {
    const size_t pass_count = count - count_before;
    const size_t pass_bytes = bevel_compact_gray_bytes_saved_.load() - bytes_before;
    LOG_INFO << "Bevel compact grayscale: " << pass_count
             << " image(s) loaded as 1-channel BYTE ("
             << string_printf("%.2f", double(pass_bytes) / double(1024 * 1024))
             << " MiB saved)";
  }
}
/* BEVEL: BV-P1-1 end */

/* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
void ImageManager::set_bevel_packed_streaming_policy(const BevelPackedStreamPolicy policy)
{
  bevel_packed_streaming_policy_.store(policy);
  if (policy == BEVEL_PACKED_STREAM_OFF && bevel_packed_streaming_active_.load()) {
    /* Ensure `device_load_builtin()` runs to revert any live packed-tiled images even when only
     * the packed-streaming checkbox was toggled mid-session without toggling `bevel_enabled`. */
    tag_update();
  }
}

BevelPackedStreamPolicy ImageManager::get_bevel_packed_streaming_policy() const
{
  return bevel_packed_streaming_policy_.load();
}

void ImageManager::bevel_revert_packed_tiled(Scene *scene)
{
  const bool prev_streaming_active = bevel_packed_streaming_active_.load();
  size_t reverted_count = 0;

  {
    const thread_scoped_lock images_lock(images_mutex);
    const thread_scoped_lock device_lock(device_mutex);

    for (auto [image_texture_id, img] : images.enumerate()) {
      if (img == nullptr || !img->bevel_packed_tiled) {
        continue;
      }

      if (!img->need_load && scene != nullptr &&
          image_texture_id < scene->dscene.image_textures.size())
      {
        KernelImageTexture &tex = scene->dscene.image_textures[image_texture_id];
        if (tex.tile_descriptor_offset != KERNEL_TILE_LOAD_NONE) {
          image_cache.free_image(scene->dscene, tex);
        }
        tex = KernelImageTexture();
        scene->dscene.image_textures.tag_modified();
      }

      img->bevel_packed_tiled = false;
      img->metadata.has_tiles_and_mipmaps = false;
      img->metadata.tile_size = 0;
      img->metadata.tile_need_conform = true;
      img->metadata.average_color = zero_float4();
      img->miplevel_offset = 0;
      img->bevel_parked_tile_offset = KERNEL_TILE_LOAD_NONE;
      img->bevel_parked_tile_levels = 0;
      img->bevel_parked_tile_num = 0;

      if (img->loader) {
        img->loader->bevel_free_mip_pyramid();
      }

      if (!img->bevel_dead && img->users > 0) {
        img->need_load = true;
        img->need_metadata = true;
      }
      reverted_count++;
    }
  }

  bevel_packed_streaming_active_.store(false);

  if (reverted_count == 0 && !prev_streaming_active) {
    return;
  }

  tag_update();
  bevel_tag_image_shaders_modified(scene);

  if (reverted_count > 0) {
    LOG_INFO << "Bevel Packed Mip Streaming: reverted " << reverted_count
             << " packed-tiled image(s) to plain full-res textures";
  }
}
/* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */

void ImageManager::report_failures()
{
  /* Report failure once after the full update. If we report an error immediately then
   * exit-on-error will abort the process without waiting for other threads to cleanly finish
   * generating their tx files. */
  const int load_num = load_failure_num.exchange(0);
  if (load_num > 0) {
    LOG_ERROR << "Failed to load " << load_num << " image files";
  }

  const int tx_num = tx_failure_num.exchange(0);
  if (tx_num > 0) {
    LOG_ERROR << "Failed to generate " << tx_num << " tx files";
  }
}

CCL_NAMESPACE_END
