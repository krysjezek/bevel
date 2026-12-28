/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-DN05 -- Apple MetalFX Temporal Viewport Denoiser (MTLFXTemporalDenoisedScaler).
 *
 * 100% host-only implementation using Apple's system MetalFX framework (-weak_framework MetalFX)
 * with compile-time and runtime macOS 26 availability guards. Compiles cleanly on older macOS
 * SDKs (reporting unsupported at runtime) and is excluded on non-Metal platforms. */

#ifdef WITH_METAL

#  include "integrator/denoiser_metalfx.h"

#  include <cstring>

#  include "device/metal/device_impl.h"
#  include "device/metal/queue.h"
#  include "session/buffers.h"
#  include "util/log.h"

#  import <Foundation/Foundation.h>
#  import <Metal/Metal.h>
#  import <simd/simd.h>
#  if defined(__has_include)
#    if __has_include(<MetalFX/MetalFX.h>)
#      import <MetalFX/MetalFX.h>
#    endif
#  endif

#  if __has_feature(objc_arc)
#    define BEVEL_MTL_RELEASE(obj) ((obj) = nil)
#    define BEVEL_MTL_BRIDGE __bridge
#  else
#    define BEVEL_MTL_RELEASE(obj) \
      do { \
        if ((obj) != nil) { \
          [(obj) release]; \
          (obj) = nil; \
        } \
      } while (0)
#    define BEVEL_MTL_BRIDGE
#  endif

CCL_NAMESPACE_BEGIN

namespace {

/* Inline MSL conversion kernels between Cycles interleaved float RenderBuffers (bottom-up) and
 * MetalFX 2D textures (top-down). Compiled once per MetalFXDenoiser instance. */
static const char *kBevelMetalFXKernelsSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct BevelMetalFXColorPreParams {
  int full_x;
  int full_y;
  int width;
  int height;
  int offset;
  int stride;
  int pass_stride;
  int pass_denoised;
  int num_components;
};

struct BevelMetalFXGuidingParams {
  int full_x;
  int full_y;
  int width;
  int height;
  int offset;
  int stride;
  int pass_stride;
  int num_samples;
  int pass_sample_count;
  int pass_depth;
  int pass_albedo;
  int pass_specular_albedo;
  int pass_normal;
  int pass_roughness;
  int pass_backward_motion;
  float view_to_clip_r2z;
  float view_to_clip_r2w;
  float view_to_clip_r3z;
  float view_to_clip_r3w;
  float cam_to_world_00;
  float cam_to_world_01;
  float cam_to_world_02;
  float cam_to_world_10;
  float cam_to_world_11;
  float cam_to_world_12;
  float cam_to_world_20;
  float cam_to_world_21;
  float cam_to_world_22;
};

struct BevelMetalFXColorPostParams {
  int full_x;
  int full_y;
  int width;
  int height;
  int offset;
  int stride;
  int pass_stride;
  int num_samples;
  int pass_denoised;
  int pass_sample_count;
  int num_components;
  float upscale_factor;
};

kernel void bevel_metalfx_color_preprocess(
    constant BevelMetalFXColorPreParams &params [[buffer(0)]],
    device const float *render_buffer [[buffer(1)]],
    texture2d<float, access::write> tex_color [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
  if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
    return;
  }

  /* Cycles render buffers are bottom-up; Metal textures are top-down. */
  const int cy = params.height - 1 - int(gid.y);
  const ulong pixel_index = ulong(params.offset) + ulong(int(gid.x) + params.full_x) +
                            ulong(cy + params.full_y) * ulong(params.stride);
  device const float *px = render_buffer + pixel_index * ulong(params.pass_stride) +
                           params.pass_denoised;

  const float r = isfinite(px[0]) ? clamp(px[0], 0.0f, 65000.0f) : 0.0f;
  const float g = isfinite(px[1]) ? clamp(px[1], 0.0f, 65000.0f) : 0.0f;
  const float b = isfinite(px[2]) ? clamp(px[2], 0.0f, 65000.0f) : 0.0f;
  const float a = (params.num_components > 3 && isfinite(px[3])) ? clamp(px[3], 0.0f, 1.0f) : 1.0f;

  tex_color.write(float4(r, g, b, a), gid);
}

kernel void bevel_metalfx_guiding_preprocess(
    constant BevelMetalFXGuidingParams &params [[buffer(0)]],
    device const float *render_buffer [[buffer(1)]],
    texture2d<float, access::write> tex_depth [[texture(0)]],
    texture2d<float, access::write> tex_diffuse_albedo [[texture(1)]],
    texture2d<float, access::write> tex_specular_albedo [[texture(2)]],
    texture2d<float, access::write> tex_world_normal [[texture(3)]],
    texture2d<float, access::write> tex_roughness [[texture(4)]],
    texture2d<float, access::write> tex_motion [[texture(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
    return;
  }

  const int cy = params.height - 1 - int(gid.y);
  const ulong pixel_index = ulong(params.offset) + ulong(int(gid.x) + params.full_x) +
                            ulong(cy + params.full_y) * ulong(params.stride);
  device const float *buffer = render_buffer + pixel_index * ulong(params.pass_stride);

  float pixel_scale = 1.0f / float(max(params.num_samples, 1));
  if (params.pass_sample_count != -1) {
    const uint sc = as_type<uint>(buffer[params.pass_sample_count]);
    if (sc > 0u) {
      pixel_scale = 1.0f / float(sc);
    }
  }

  /* 1. Depth: convert Cycles linear camera Z depth to Metal NDC depth in [0, 1]. */
  float ndc_depth = 1.0f;
  if (params.pass_depth != -1) {
    const float linear_d = buffer[params.pass_depth] * pixel_scale;
    if (isfinite(linear_d)) {
      const float z_clip = params.view_to_clip_r2z * linear_d + params.view_to_clip_r2w;
      const float w_clip = params.view_to_clip_r3z * linear_d + params.view_to_clip_r3w;
      if (fabs(w_clip) > 1e-6f) {
        ndc_depth = clamp(z_clip / w_clip, 0.0f, 1.0f);
      }
    }
  }
  tex_depth.write(float4(ndc_depth, 0.0f, 0.0f, 0.0f), gid);

  /* 2. Diffuse albedo. */
  float4 diff = float4(0.0f, 0.0f, 0.0f, 1.0f);
  if (params.pass_albedo != -1) {
    device const float *a = buffer + params.pass_albedo;
    float3 rgb = float3(a[0], a[1], a[2]) * pixel_scale;
    rgb = select(float3(0.0f), clamp(rgb, 0.0f, 1.0f), isfinite(rgb));
    diff = float4(rgb, 1.0f);
  }
  tex_diffuse_albedo.write(diff, gid);

  /* 3. Specular albedo. */
  float4 spec = float4(0.0f, 0.0f, 0.0f, 1.0f);
  if (params.pass_specular_albedo != -1) {
    device const float *sa = buffer + params.pass_specular_albedo;
    float3 rgb = float3(sa[0], sa[1], sa[2]) * pixel_scale;
    rgb = select(float3(0.0f), clamp(rgb, 0.0f, 1.0f), isfinite(rgb));
    spec = float4(rgb, 1.0f);
  }
  tex_specular_albedo.write(spec, gid);

  /* 4. World normal (Cycles stores camera-space normals in PASS_DENOISING_NORMAL). */
  float4 wn = float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (params.pass_normal != -1) {
    device const float *n = buffer + params.pass_normal;
    float3 cn = float3(n[0], n[1], n[2]) * pixel_scale;
    cn = select(float3(0.0f), cn, isfinite(cn));
    float3 world_n = float3(
        params.cam_to_world_00 * cn.x + params.cam_to_world_01 * cn.y +
            params.cam_to_world_02 * cn.z,
        params.cam_to_world_10 * cn.x + params.cam_to_world_11 * cn.y +
            params.cam_to_world_12 * cn.z,
        params.cam_to_world_20 * cn.x + params.cam_to_world_21 * cn.y +
            params.cam_to_world_22 * cn.z);
    const float len_sq = dot(world_n, world_n);
    if (len_sq > 1e-12f) {
      world_n *= rsqrt(len_sq);
      wn = float4(world_n, 0.0f);
    }
  }
  tex_world_normal.write(wn, gid);

  /* 5. Roughness. */
  float rough = 1.0f;
  if (params.pass_roughness != -1) {
    const float r = buffer[params.pass_roughness] * pixel_scale;
    rough = isfinite(r) ? clamp(r, 0.0f, 1.0f) : 1.0f;
  }
  tex_roughness.write(float4(rough, 0.0f, 0.0f, 0.0f), gid);

  /* 6. Backward motion vectors (Cycles raster delta; Y sign handled by motionVectorScaleY). */
  float2 mv = float2(0.0f, 0.0f);
  if (params.pass_backward_motion != -1) {
    device const float *m = buffer + params.pass_backward_motion;
    const float2 raw = float2(m[0], m[1]) * pixel_scale;
    mv = select(float2(0.0f), clamp(raw, -65000.0f, 65000.0f), isfinite(raw));
  }
  tex_motion.write(float4(mv.x, mv.y, 0.0f, 0.0f), gid);
}

kernel void bevel_metalfx_color_postprocess(
    constant BevelMetalFXColorPostParams &params [[buffer(0)]],
    device float *render_buffer [[buffer(1)]],
    texture2d<float, access::read> tex_output [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
  if (int(gid.x) >= params.width || int(gid.y) >= params.height) {
    return;
  }

  const int cy = params.height - 1 - int(gid.y);
  const ulong pixel_index = ulong(params.offset) + ulong(int(gid.x) + params.full_x) +
                            ulong(cy + params.full_y) * ulong(params.stride);
  device float *buffer = render_buffer + pixel_index * ulong(params.pass_stride);
  device float *denoised_pixel = buffer + params.pass_denoised;

  const float4 color_value = tex_output.read(gid);
  const float3 rgb = select(float3(0.0f), color_value.xyz, isfinite(color_value.xyz));
  const float alpha = isfinite(color_value.w) ? clamp(color_value.w, 0.0f, 1.0f) : 1.0f;

  float pixel_scale = 1.0f;
  bool apply_scale = false;
  if (params.pass_sample_count == -1) {
    pixel_scale = float(max(params.num_samples, 1));
    apply_scale = true;
  }
  else if (params.upscale_factor == 1.0f) {
    pixel_scale = float(as_type<uint>(buffer[params.pass_sample_count]));
    apply_scale = true;
  }

  denoised_pixel[0] = apply_scale ? (rgb.x * pixel_scale) : rgb.x;
  denoised_pixel[1] = apply_scale ? (rgb.y * pixel_scale) : rgb.y;
  denoised_pixel[2] = apply_scale ? (rgb.z * pixel_scale) : rgb.z;
  if (params.num_components > 3) {
    /* Convert alpha back to Cycles transparency. */
    const float transparency = 1.0f - alpha;
    denoised_pixel[3] = apply_scale ? (transparency * pixel_scale) : transparency;
  }
}
)MSL";

struct BevelMetalFXColorPreParamsHost {
  int full_x;
  int full_y;
  int width;
  int height;
  int offset;
  int stride;
  int pass_stride;
  int pass_denoised;
  int num_components;
};

struct BevelMetalFXGuidingParamsHost {
  int full_x;
  int full_y;
  int width;
  int height;
  int offset;
  int stride;
  int pass_stride;
  int num_samples;
  int pass_sample_count;
  int pass_depth;
  int pass_albedo;
  int pass_specular_albedo;
  int pass_normal;
  int pass_roughness;
  int pass_backward_motion;
  float view_to_clip_r2z;
  float view_to_clip_r2w;
  float view_to_clip_r3z;
  float view_to_clip_r3w;
  float cam_to_world_00;
  float cam_to_world_01;
  float cam_to_world_02;
  float cam_to_world_10;
  float cam_to_world_11;
  float cam_to_world_12;
  float cam_to_world_20;
  float cam_to_world_21;
  float cam_to_world_22;
};

struct BevelMetalFXColorPostParamsHost {
  int full_x;
  int full_y;
  int width;
  int height;
  int offset;
  int stride;
  int pass_stride;
  int num_samples;
  int pass_denoised;
  int pass_sample_count;
  int num_components;
  float upscale_factor;
};

static PassType get_actual_display_pass_type(const BufferParams &buffer_params)
{
  return buffer_params.get_actual_display_pass(PASS_COMBINED, PassMode::DENOISED)->type;
}

#  if defined(__MAC_26_0)
static simd_float4x4 make_simd_float4x4_from_col_major(const float m[16])
{
  simd_float4x4 mat;
  mat.columns[0] = simd_make_float4(m[0], m[1], m[2], m[3]);
  mat.columns[1] = simd_make_float4(m[4], m[5], m[6], m[7]);
  mat.columns[2] = simd_make_float4(m[8], m[9], m[10], m[11]);
  mat.columns[3] = simd_make_float4(m[12], m[13], m[14], m[15]);
  return mat;
}
#  endif

}  // namespace

struct MetalFXDenoiser::Impl {
  id<MTLLibrary> library = nil;
  id<MTLComputePipelineState> pso_color_preprocess = nil;
  id<MTLComputePipelineState> pso_guiding_preprocess = nil;
  id<MTLComputePipelineState> pso_color_postprocess = nil;

#  if defined(__MAC_26_0)
  API_AVAILABLE(macos(26.0))
  id<MTLFXTemporalDenoisedScaler> scaler = nil;
#  endif

  id<MTLTexture> tex_color = nil;
  id<MTLTexture> tex_depth = nil;
  id<MTLTexture> tex_diffuse_albedo = nil;
  id<MTLTexture> tex_specular_albedo = nil;
  id<MTLTexture> tex_world_normal = nil;
  id<MTLTexture> tex_roughness = nil;
  id<MTLTexture> tex_motion = nil;
  id<MTLTexture> tex_output = nil;

  bool ensure_pipelines(MetalDevice *metal_device)
  {
    if (pso_color_preprocess != nil && pso_guiding_preprocess != nil &&
        pso_color_postprocess != nil)
    {
      return true;
    }

    @autoreleasepool {
      NSError *error = nil;
      MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
      options.fastMathEnabled = YES;

      NSString *src = [NSString stringWithUTF8String:kBevelMetalFXKernelsSource];
      library = [metal_device->mtlDevice newLibraryWithSource:src options:options error:&error];
      BEVEL_MTL_RELEASE(options);

      if (library == nil) {
        const char *err = error ? [[error localizedDescription] UTF8String] : "unknown error";
        metal_device->set_error(
            string_printf("MetalFX: failed to compile conversion MSL library: %s", err));
        return false;
      }

      auto make_pso = [&](NSString *fn_name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [library newFunctionWithName:fn_name];
        if (fn == nil) {
          metal_device->set_error(
              string_printf("MetalFX: missing kernel function %s", [fn_name UTF8String]));
          return nil;
        }
        NSError *pso_err = nil;
        id<MTLComputePipelineState> pso = [metal_device->mtlDevice
            newComputePipelineStateWithFunction:fn
                                          error:&pso_err];
        BEVEL_MTL_RELEASE(fn);
        if (pso == nil) {
          const char *err = pso_err ? [[pso_err localizedDescription] UTF8String] : "unknown";
          metal_device->set_error(string_printf(
              "MetalFX: failed to build pipeline %s: %s", [fn_name UTF8String], err));
        }
        return pso;
      };

      pso_color_preprocess = make_pso(@"bevel_metalfx_color_preprocess");
      pso_guiding_preprocess = make_pso(@"bevel_metalfx_guiding_preprocess");
      pso_color_postprocess = make_pso(@"bevel_metalfx_color_postprocess");

      if (pso_color_preprocess == nil || pso_guiding_preprocess == nil ||
          pso_color_postprocess == nil)
      {
        destroy_pipelines();
        return false;
      }
      return true;
    }
  }

  id<MTLTexture> create_texture(MetalDevice *metal_device,
                                const MTLPixelFormat format,
                                const int width,
                                const int height,
                                const MTLTextureUsage extra_usage,
                                NSString *label)
  {
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                    width:width
                                                                                   height:height
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | extra_usage;

    id<MTLTexture> tex = [metal_device->mtlDevice newTextureWithDescriptor:desc];
    if (tex != nil) {
      tex.label = label;
      metal_device->add_to_residency_set(tex);
    }
    return tex;
  }

  void release_texture(MetalDevice *metal_device, id<MTLTexture> &tex)
  {
    if (tex != nil) {
      if (metal_device != nullptr) {
        metal_device->remove_from_residency_set(tex);
      }
      BEVEL_MTL_RELEASE(tex);
    }
  }

  void destroy_textures(MetalDevice *metal_device)
  {
    release_texture(metal_device, tex_color);
    release_texture(metal_device, tex_depth);
    release_texture(metal_device, tex_diffuse_albedo);
    release_texture(metal_device, tex_specular_albedo);
    release_texture(metal_device, tex_world_normal);
    release_texture(metal_device, tex_roughness);
    release_texture(metal_device, tex_motion);
    release_texture(metal_device, tex_output);
  }

  void destroy_scaler()
  {
#  if defined(__MAC_26_0)
    if (@available(macos 26.0, *)) {
      BEVEL_MTL_RELEASE(scaler);
    }
#  endif
  }

  void destroy_pipelines()
  {
    BEVEL_MTL_RELEASE(pso_color_preprocess);
    BEVEL_MTL_RELEASE(pso_guiding_preprocess);
    BEVEL_MTL_RELEASE(pso_color_postprocess);
    BEVEL_MTL_RELEASE(library);
  }
};

MetalFXDenoiser::MetalFXDenoiser(Device *denoiser_device, const DenoiseParams &params)
    : DenoiserGPU(denoiser_device, params), impl_(make_unique<Impl>())
{
}

MetalFXDenoiser::~MetalFXDenoiser()
{
  if (denoiser_queue_) {
    denoiser_queue_->synchronize();
  }

  MetalDevice *const metal_device = static_cast<MetalDevice *>(denoiser_device_);
  if (impl_) {
    impl_->destroy_textures(metal_device);
    impl_->destroy_scaler();
    impl_->destroy_pipelines();
  }
}

bool MetalFXDenoiser::is_metal_device_supported(id<MTLDevice> device)
{
  if (device == nil) {
    return false;
  }

#  if defined(__MAC_26_0)
  if (@available(macos 26.0, *)) {
    Class desc_cls = NSClassFromString(@"MTLFXTemporalDenoisedScalerDescriptor");
    if (desc_cls == Nil) {
      return false;
    }
    if ([desc_cls respondsToSelector:@selector(supportsDevice:)]) {
      return [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:device];
    }
    return false;
  }
#  endif

  return false;
}

bool MetalFXDenoiser::is_device_supported(const DeviceInfo &device)
{
  if (device.type != DEVICE_METAL) {
    return false;
  }
  return (device.denoisers & DENOISER_METALFX) != 0;
}

void MetalFXDenoiser::bevel_set_temporal_camera(const BevelMetalFXCameraState &cam)
{
  camera_state_ = cam;
  camera_matrices_valid_ = bevel_metalfx_compute_camera_matrices(camera_state_, camera_matrices_);
}

bool MetalFXDenoiser::denoise_create_if_needed(DenoiseContext &context)
{
  const int in_w = context.buffer_params.width;
  const int in_h = context.buffer_params.height;
  const int out_w = context.denoised_buffer_params.width;
  const int out_h = context.denoised_buffer_params.height;
  const float upscale = context.denoise_params.upscale_factor;

  if (!bevel_metalfx_validate_dimensions(in_w, in_h, out_w, out_h, upscale)) {
    last_input_width_ = 0;
    last_input_height_ = 0;
    last_output_width_ = 0;
    last_output_height_ = 0;
    prev_history_key_.valid = false;
    return false;
  }

  const bool recreate = last_input_width_ != in_w || last_input_height_ != in_h ||
                        last_output_width_ != out_w || last_output_height_ != out_h ||
                        last_upscale_factor_ != upscale;

#  if defined(__MAC_26_0)
  if (@available(macos 26.0, *)) {
    if (impl_->scaler != nil && !recreate) {
      return true;
    }

    MetalDevice *const metal_device = static_cast<MetalDevice *>(denoiser_device_);
    if (!impl_->ensure_pipelines(metal_device)) {
      return false;
    }

    if (denoiser_queue_) {
      denoiser_queue_->synchronize();
    }
    impl_->destroy_textures(metal_device);
    impl_->destroy_scaler();

    Class desc_cls = NSClassFromString(@"MTLFXTemporalDenoisedScalerDescriptor");
    if (desc_cls == Nil || ![MTLFXTemporalDenoisedScalerDescriptor supportsDevice:metal_device->mtlDevice]) {
      set_error("MetalFX Temporal Denoised Scaler is not supported on this device");
      return false;
    }

    @autoreleasepool {
      MTLFXTemporalDenoisedScalerDescriptor *desc =
          [[MTLFXTemporalDenoisedScalerDescriptor alloc] init];
      desc.inputWidth = in_w;
      desc.inputHeight = in_h;
      desc.outputWidth = out_w;
      desc.outputHeight = out_h;
      desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
      desc.depthTextureFormat = MTLPixelFormatR32Float;
      desc.motionTextureFormat = MTLPixelFormatRG16Float;
      desc.diffuseAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
      desc.specularAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
      desc.normalTextureFormat = MTLPixelFormatRGBA16Float;
      desc.roughnessTextureFormat = MTLPixelFormatR16Float;
      desc.outputTextureFormat = MTLPixelFormatRGBA16Float;
      desc.autoExposureEnabled = NO;
      desc.inputContentPropertiesEnabled = NO;

      impl_->scaler = [desc newTemporalDenoisedScalerWithDevice:metal_device->mtlDevice];
      BEVEL_MTL_RELEASE(desc);

      if (impl_->scaler == nil) {
        set_error("Failed to create MTLFXTemporalDenoisedScaler instance");
        return false;
      }

      impl_->tex_color = impl_->create_texture(metal_device,
                                               MTLPixelFormatRGBA16Float,
                                               in_w,
                                               in_h,
                                               impl_->scaler.colorTextureUsage,
                                               @"BevelMetalFX_Color");
      impl_->tex_depth = impl_->create_texture(metal_device,
                                               MTLPixelFormatR32Float,
                                               in_w,
                                               in_h,
                                               impl_->scaler.depthTextureUsage,
                                               @"BevelMetalFX_Depth");
      impl_->tex_diffuse_albedo = impl_->create_texture(metal_device,
                                                        MTLPixelFormatRGBA16Float,
                                                        in_w,
                                                        in_h,
                                                        impl_->scaler.diffuseAlbedoTextureUsage,
                                                        @"BevelMetalFX_DiffuseAlbedo");
      impl_->tex_specular_albedo = impl_->create_texture(metal_device,
                                                         MTLPixelFormatRGBA16Float,
                                                         in_w,
                                                         in_h,
                                                         impl_->scaler.specularAlbedoTextureUsage,
                                                         @"BevelMetalFX_SpecularAlbedo");
      impl_->tex_world_normal = impl_->create_texture(metal_device,
                                                      MTLPixelFormatRGBA16Float,
                                                      in_w,
                                                      in_h,
                                                      impl_->scaler.normalTextureUsage,
                                                      @"BevelMetalFX_WorldNormal");
      impl_->tex_roughness = impl_->create_texture(metal_device,
                                                   MTLPixelFormatR16Float,
                                                   in_w,
                                                   in_h,
                                                   impl_->scaler.roughnessTextureUsage,
                                                   @"BevelMetalFX_Roughness");
      impl_->tex_motion = impl_->create_texture(metal_device,
                                                MTLPixelFormatRG16Float,
                                                in_w,
                                                in_h,
                                                impl_->scaler.motionTextureUsage,
                                                @"BevelMetalFX_Motion");
      impl_->tex_output = impl_->create_texture(metal_device,
                                                MTLPixelFormatRGBA16Float,
                                                out_w,
                                                out_h,
                                                impl_->scaler.outputTextureUsage,
                                                @"BevelMetalFX_Output");

      if (impl_->tex_color == nil || impl_->tex_depth == nil || impl_->tex_diffuse_albedo == nil ||
          impl_->tex_specular_albedo == nil || impl_->tex_world_normal == nil ||
          impl_->tex_roughness == nil || impl_->tex_motion == nil || impl_->tex_output == nil)
      {
        impl_->destroy_textures(metal_device);
        impl_->destroy_scaler();
        set_error("Failed to allocate MetalFX intermediate textures");
        return false;
      }
    }

    last_input_width_ = in_w;
    last_input_height_ = in_h;
    last_output_width_ = out_w;
    last_output_height_ = out_h;
    last_upscale_factor_ = upscale;
    prev_history_key_.valid = false;
    return !metal_device->have_error();
  }
#  endif

  (void)recreate;
  set_error("MetalFX Temporal Denoised Scaler requires macOS 26.0 or newer");
  return false;
}

bool MetalFXDenoiser::denoise_configure_if_needed(DenoiseContext & /*context*/)
{
  return true;
}

bool MetalFXDenoiser::denoise_filter_color_preprocess(const DenoiseContext &context,
                                                      const DenoisePass &pass)
{
  if (pass.type != get_actual_display_pass_type(context.buffer_params)) {
    return DenoiserGPU::denoise_filter_color_preprocess(context, pass);
  }

  MetalDevice *const metal_device = static_cast<MetalDevice *>(denoiser_device_);
  MetalDeviceQueue *const metal_queue = static_cast<MetalDeviceQueue *>(denoiser_queue_.get());

  id<MTLCommandBuffer> cmd_buf = metal_queue->bevel_begin_external_command_buffer();
  if (cmd_buf == nil || impl_->pso_color_preprocess == nil || impl_->tex_color == nil) {
    return false;
  }

  id<MTLBuffer> render_buf = (BEVEL_MTL_BRIDGE id<MTLBuffer>)metal_device->get_native_buffer(
      context.render_buffers->buffer.device_pointer);
  if (render_buf == nil) {
    return false;
  }

  const BufferParams &bp = context.buffer_params;
  BevelMetalFXColorPreParamsHost params = {};
  params.full_x = bp.full_x;
  params.full_y = bp.full_y;
  params.width = bp.width;
  params.height = bp.height;
  params.offset = bp.offset;
  params.stride = bp.stride;
  params.pass_stride = bp.pass_stride;
  params.pass_denoised = pass.denoised_offset;
  params.num_components = pass.num_components;

  @autoreleasepool {
    id<MTLComputeCommandEncoder> encoder = [cmd_buf computeCommandEncoder];
    encoder.label = @"BevelMetalFX_ColorPreprocess";
    [encoder setComputePipelineState:impl_->pso_color_preprocess];
    [encoder setBytes:&params length:sizeof(params) atIndex:0];
    [encoder setBuffer:render_buf offset:0 atIndex:1];
    [encoder setTexture:impl_->tex_color atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(bp.width, bp.height, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [encoder endEncoding];
  }

  return !metal_device->have_error();
}

bool MetalFXDenoiser::denoise_filter_guiding_preprocess(DenoiseContext &context)
{
  MetalDevice *const metal_device = static_cast<MetalDevice *>(denoiser_device_);
  MetalDeviceQueue *const metal_queue = static_cast<MetalDeviceQueue *>(denoiser_queue_.get());

  id<MTLCommandBuffer> cmd_buf = metal_queue->bevel_begin_external_command_buffer();
  if (cmd_buf == nil || impl_->pso_guiding_preprocess == nil || impl_->tex_depth == nil) {
    return false;
  }

  id<MTLBuffer> render_buf = (BEVEL_MTL_BRIDGE id<MTLBuffer>)metal_device->get_native_buffer(
      context.render_buffers->buffer.device_pointer);
  if (render_buf == nil) {
    return false;
  }

  const BufferParams &bp = context.buffer_params;
  BevelMetalFXGuidingParamsHost params = {};
  params.full_x = bp.full_x;
  params.full_y = bp.full_y;
  params.width = bp.width;
  params.height = bp.height;
  params.offset = bp.offset;
  params.stride = bp.stride;
  params.pass_stride = bp.pass_stride;
  params.num_samples = context.num_samples;
  params.pass_sample_count = context.pass_sample_count;
  params.pass_depth = bp.get_pass_offset(PASS_DENOISING_DEPTH);
  params.pass_albedo = context.pass_denoising_albedo;
  params.pass_specular_albedo = bp.get_pass_offset(PASS_DENOISING_SPECULAR_ALBEDO);
  params.pass_normal = context.pass_denoising_normal;
  params.pass_roughness = bp.get_pass_offset(PASS_DENOISING_ROUGHNESS);
  params.pass_backward_motion = bp.get_pass_offset(PASS_DENOISING_BACKWARD_MOTION);

  /* Row 2 and Row 3 of column-major view_to_clip for linear Z -> NDC depth conversion. */
  if (camera_matrices_valid_) {
    params.view_to_clip_r2z = camera_matrices_.view_to_clip[2 * 4 + 2];
    params.view_to_clip_r2w = camera_matrices_.view_to_clip[3 * 4 + 2];
    params.view_to_clip_r3z = camera_matrices_.view_to_clip[2 * 4 + 3];
    params.view_to_clip_r3w = camera_matrices_.view_to_clip[3 * 4 + 3];

    const Transform camtoworld = transform_inverse(camera_state_.worldtocam);
    params.cam_to_world_00 = camtoworld.x.x;
    params.cam_to_world_01 = camtoworld.x.y;
    params.cam_to_world_02 = camtoworld.x.z;
    params.cam_to_world_10 = camtoworld.y.x;
    params.cam_to_world_11 = camtoworld.y.y;
    params.cam_to_world_12 = camtoworld.y.z;
    params.cam_to_world_20 = camtoworld.z.x;
    params.cam_to_world_21 = camtoworld.z.y;
    params.cam_to_world_22 = camtoworld.z.z;
  }
  else {
    params.view_to_clip_r2z = 0.0f;
    params.view_to_clip_r2w = 1.0f;
    params.view_to_clip_r3z = 0.0f;
    params.view_to_clip_r3w = 1.0f;
    params.cam_to_world_00 = 1.0f;
    params.cam_to_world_11 = 1.0f;
    params.cam_to_world_22 = 1.0f;
  }

  @autoreleasepool {
    id<MTLComputeCommandEncoder> encoder = [cmd_buf computeCommandEncoder];
    encoder.label = @"BevelMetalFX_GuidingPreprocess";
    [encoder setComputePipelineState:impl_->pso_guiding_preprocess];
    [encoder setBytes:&params length:sizeof(params) atIndex:0];
    [encoder setBuffer:render_buf offset:0 atIndex:1];
    [encoder setTexture:impl_->tex_depth atIndex:0];
    [encoder setTexture:impl_->tex_diffuse_albedo atIndex:1];
    [encoder setTexture:impl_->tex_specular_albedo atIndex:2];
    [encoder setTexture:impl_->tex_world_normal atIndex:3];
    [encoder setTexture:impl_->tex_roughness atIndex:4];
    [encoder setTexture:impl_->tex_motion atIndex:5];
    [encoder dispatchThreads:MTLSizeMake(bp.width, bp.height, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [encoder endEncoding];
  }

  return !metal_device->have_error();
}

bool MetalFXDenoiser::denoise_run(const DenoiseContext &context, const DenoisePass &pass)
{
  if (pass.type != get_actual_display_pass_type(context.buffer_params)) {
    return true;
  }

  if (!camera_matrices_valid_) {
    LOG_WARNING << "MetalFX: camera type or clip planes unsupported; skipping MetalFX encode.";
    return false;
  }

#  if defined(__MAC_26_0)
  if (@available(macos 26.0, *)) {
    if (impl_->scaler == nil) {
      return false;
    }

    MetalDeviceQueue *const metal_queue = static_cast<MetalDeviceQueue *>(denoiser_queue_.get());
    id<MTLCommandBuffer> cmd_buf = metal_queue->bevel_begin_external_command_buffer();
    if (cmd_buf == nil) {
      return false;
    }

    BevelMetalFXHistoryKey curr_key = {};
    curr_key.input_width = context.buffer_params.width;
    curr_key.input_height = context.buffer_params.height;
    curr_key.output_width = context.denoised_buffer_params.width;
    curr_key.output_height = context.denoised_buffer_params.height;
    curr_key.upscale_factor = context.denoise_params.upscale_factor;
    curr_key.camera_type = camera_state_.type;
    curr_key.reset_generation = camera_state_.reset_generation;
    curr_key.valid = bevel_metalfx_extract_camera_pose(
        camera_state_.worldtocam, curr_key.cam_pos, curr_key.cam_dir);

    const bool should_reset = bevel_metalfx_should_reset_history(
        prev_history_key_, curr_key, context.num_samples);
    prev_history_key_ = curr_key;

    @autoreleasepool {
      id<MTLFXTemporalDenoisedScaler> scaler = impl_->scaler;
      scaler.colorTexture = impl_->tex_color;
      scaler.depthTexture = impl_->tex_depth;
      scaler.motionTexture = impl_->tex_motion;
      scaler.diffuseAlbedoTexture = impl_->tex_diffuse_albedo;
      scaler.specularAlbedoTexture = impl_->tex_specular_albedo;
      scaler.normalTexture = impl_->tex_world_normal;
      scaler.roughnessTexture = impl_->tex_roughness;
      scaler.outputTexture = impl_->tex_output;

      scaler.inputContentWidth = context.buffer_params.width;
      scaler.inputContentHeight = context.buffer_params.height;
      scaler.jitterOffsetX = context.pixel_jitter.x;
      scaler.jitterOffsetY = -context.pixel_jitter.y;
      scaler.motionVectorScaleX = 1.0f;
      scaler.motionVectorScaleY = -1.0f;
      scaler.depthReversed = NO;
      scaler.worldToViewMatrix = make_simd_float4x4_from_col_major(camera_matrices_.world_to_view);
      scaler.viewToClipMatrix = make_simd_float4x4_from_col_major(camera_matrices_.view_to_clip);
      scaler.shouldResetHistory = should_reset ? YES : NO;

      [scaler encodeToCommandBuffer:cmd_buf];
    }

    MetalDevice *const metal_device = static_cast<MetalDevice *>(denoiser_device_);
    return !metal_device->have_error();
  }
#  endif

  return false;
}

bool MetalFXDenoiser::denoise_filter_color_postprocess(const DenoiseContext &context,
                                                       const DenoisePass &pass)
{
  if (pass.type != get_actual_display_pass_type(context.buffer_params)) {
    return DenoiserGPU::denoise_filter_color_postprocess(context, pass);
  }

  MetalDevice *const metal_device = static_cast<MetalDevice *>(denoiser_device_);
  MetalDeviceQueue *const metal_queue = static_cast<MetalDeviceQueue *>(denoiser_queue_.get());

  id<MTLCommandBuffer> cmd_buf = metal_queue->bevel_begin_external_command_buffer();
  if (cmd_buf == nil || impl_->pso_color_postprocess == nil || impl_->tex_output == nil) {
    return false;
  }

  id<MTLBuffer> render_buf = (BEVEL_MTL_BRIDGE id<MTLBuffer>)metal_device->get_native_buffer(
      context.render_buffers->buffer.device_pointer);
  if (render_buf == nil) {
    return false;
  }

  const BufferParams &bp = context.denoised_buffer_params;
  BevelMetalFXColorPostParamsHost params = {};
  params.full_x = bp.full_x;
  params.full_y = bp.full_y;
  params.width = bp.width;
  params.height = bp.height;
  params.offset = bp.offset;
  params.stride = bp.stride;
  params.pass_stride = bp.pass_stride;
  params.num_samples = context.num_samples;
  params.pass_denoised = pass.denoised_offset;
  params.pass_sample_count = context.pass_sample_count;
  params.num_components = pass.num_components;
  params.upscale_factor =
      (context.buffer_params.width != context.denoised_buffer_params.width ||
       context.buffer_params.height != context.denoised_buffer_params.height) ?
          params_.upscale_factor :
          1.0f;

  @autoreleasepool {
    id<MTLComputeCommandEncoder> encoder = [cmd_buf computeCommandEncoder];
    encoder.label = @"BevelMetalFX_ColorPostprocess";
    [encoder setComputePipelineState:impl_->pso_color_postprocess];
    [encoder setBytes:&params length:sizeof(params) atIndex:0];
    [encoder setBuffer:render_buf offset:0 atIndex:1];
    [encoder setTexture:impl_->tex_output atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(bp.width, bp.height, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [encoder endEncoding];
  }

  return !metal_device->have_error();
}

CCL_NAMESPACE_END

#endif /* WITH_METAL */
