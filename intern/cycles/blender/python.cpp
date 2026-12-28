/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <Python.h>

#include "blender/CCL_api.h"

#include "blender/device.h"
#include "blender/session.h"
#include "blender/sync.h"
#include "blender/util.h"

/* BEVEL: BV-B3-2 begin */
#include "integrator/bevel_temporal_stable_files.h"
/* BEVEL: BV-B3-2 end */
/* BEVEL: BV-B3-3 begin */
#include "blender/bevel_temporal_session.h"
/* BEVEL: BV-B3-3 end */
/* BEVEL: BV-B3-5 begin */
#include "blender/bevel_temporal_bake.h"
/* BEVEL: BV-B3-5 end */
/* BEVEL: BV-B3-6 begin */
#include "blender/bevel_temporal_replay.h"
#include "blender/bevel_temporal_overlap.h" /* BEVEL: BV-B5-7 */
/* BEVEL: BV-B3-6 end */
/* BEVEL: BV-B3-8 begin */
#include "integrator/bevel_temporal_accum.h"
/* BEVEL: BV-B3-8 end */
/* BEVEL: BV-B3-9 begin */
#include "integrator/bevel_temporal_record.h"
/* BEVEL: BV-B3-9 end */
/* BEVEL: BV-B9-0 begin */
#include "blender/bevel_pipe_settings.h"
/* BEVEL: BV-B9-0 end */
/* BEVEL: BV-B10-1 begin */
#include "scene/bevel_cutout.h"
/* BEVEL: BV-B10-1 end */
/* BEVEL: BV-B9-2 begin */
#include "device/bevel_session_arbiter.h"
/* BEVEL: BV-B9-2 end */
/* BEVEL: Phase 3A begin */
#include "device/cuda/bevel_cuda_spec.h"
#include "device/cuda/bevel_nvrtc.h"
#include "device/cuda/device.h"
/* BEVEL: Phase 3A end */
/* BEVEL: BV-PASS-FAST begin */
#ifdef WITH_OPENIMAGEDENOISE
#  include "integrator/denoiser_oidn_gpu.h"
#endif
/* BEVEL: BV-PASS-FAST end */

#include "session/denoising.h"
#include "session/merge.h"

#include "util/colorspace.h"
#include "util/debug.h"
#include "util/guiding.h"
#include "util/image_maketx.h"
#include "util/image_metadata.h"
#include "util/log.h"
#include "util/openimagedenoise.h"
#include "util/path.h"
#include "util/string.h"
#include "util/system.h" /* BEVEL: BV-B5-7 */
#include "util/task.h"
#include "util/types.h"

#include "GPU_state.hh"

#include "DNA_screen_types.h"

#include "scene/osl.h"

#ifdef WITH_METAL
#  include "device/metal/device.h"
#endif

CCL_NAMESPACE_BEGIN

namespace {

/* Flag describing whether debug flags were synchronized from scene. */
bool debug_flags_set = false;

void *pylong_as_voidptr_typesafe(PyObject *object)
{
  if (object == Py_None) {
    return nullptr;
  }
  return PyLong_AsVoidPtr(object);
}

PyObject *pyunicode_from_string(const char *str)
{
  /* Ignore errors if device API returns invalid UTF8 strings. */
  return PyUnicode_DecodeUTF8(str, strlen(str), "ignore");
}

/* Synchronize debug flags from a given Blender scene.
 * Return truth when device list needs invalidation.
 */
void debug_flags_sync_from_scene(blender::Scene &b_scene)
{
  DebugFlagsRef flags = DebugFlags();
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene.id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");
  /* Synchronize CPU flags. */
  flags.cpu.avx2 = get_boolean(cscene, "debug_use_cpu_avx2");
  flags.cpu.sse42 = get_boolean(cscene, "debug_use_cpu_sse42");
  flags.cpu.bvh_layout = (BVHLayout)get_enum(cscene, "debug_bvh_layout");
  /* Synchronize CUDA flags. */
  flags.cuda.adaptive_compile = get_boolean(cscene, "debug_use_cuda_adaptive_compile");
  flags.hip.adaptive_compile = get_boolean(cscene, "debug_use_hip_adaptive_compile");
  flags.metal.adaptive_compile = get_boolean(cscene, "debug_use_metal_adaptive_compile");
  /* Synchronize OptiX flags. */
  flags.optix.use_debug = get_boolean(cscene, "debug_use_optix_debug");
  /* Synchronize Texture Cache flags. */
  flags.texture_cache.use_eviction = get_boolean(cscene, "debug_use_texture_cache_eviction");
  flags.texture_cache.preserve_unused = get_int(cscene, "debug_texture_cache_preserve_unused");
}

/* Reset debug flags to default values.
 * Return truth when device list needs invalidation.
 */
void debug_flags_reset()
{
  DebugFlagsRef flags = DebugFlags();
  flags.reset();
}

} /* namespace */

static const char *PyC_UnicodeAsBytes(PyObject *py_str, PyObject **coerce)
{
  const char *result = PyUnicode_AsUTF8(py_str);
  if (result) {
    /* 99% of the time this is enough but we better support non unicode
     * chars since blender doesn't limit this.
     */
    return result;
  }
  PyErr_Clear();
  if (PyBytes_Check(py_str)) {
    return PyBytes_AS_STRING(py_str);
  }

  *coerce = PyUnicode_EncodeFSDefault(py_str);
  if (*coerce) {
    return PyBytes_AS_STRING(*coerce);
  }
  /* Clear the error, so Cycles can be at least used without
   * GPU and OSL support,
   */
  PyErr_Clear();
  return "";
}

static PyObject *init_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *path;
  PyObject *user_path;
  int headless;

  if (!PyArg_ParseTuple(args,
                        "O" /* `path` */
                        "O" /* `user_path` */
                        "i" /* `headless` */,
                        &path,
                        &user_path,
                        &headless))
  {
    return nullptr;
  }

  PyObject *path_coerce = nullptr;
  PyObject *user_path_coerce = nullptr;
  path_init(PyC_UnicodeAsBytes(path, &path_coerce),
            PyC_UnicodeAsBytes(user_path, &user_path_coerce));
  Py_XDECREF(path_coerce);
  Py_XDECREF(user_path_coerce);

  BlenderSession::headless = headless;

  Py_RETURN_NONE;
}

static PyObject *exit_func(PyObject * /*self*/, PyObject * /*args*/)
{
  /* BEVEL: BV-B3-5 begin */
  /* A bake's last record is on disk before Cycles frees its devices and exits (the writer thread
   * is otherwise joined only in static destruction). Never starts the writer. */
  Py_BEGIN_ALLOW_THREADS;
  bevel_temporal_bake_flush();
  /* BEVEL: BV-B5-7: a temporal overlap worker no run's `finally` closed ends before the devices
   * go (M3). */
  BevelTemporalOverlap::get().discard();
  /* BEVEL: Phase 3A: join async NVRTC worker threads before Blender tears down CLG logging. */
  BevelCudaSpecCompiler::shutdown();
  /* BEVEL: BV-PASS-FAST begin */
#ifdef WITH_OPENIMAGEDENOISE
  /* Release cached OIDN GPU device/filters while CUDA/HIP driver DLLs are still loaded,
   * before `Device::free_memory()` tears down device contexts. */
  OIDNDenoiserGPU::bevel_clear_persistent_cache(true);
#endif
  /* BEVEL: BV-PASS-FAST end */
  Py_END_ALLOW_THREADS;
  /* BEVEL: BV-B3-5 end */

#ifdef WITH_METAL
  device_metal_exit();
#endif

  ColorSpaceManager::free_memory();
  OSLManager::free_memory();
  TaskScheduler::free_memory();
  Device::free_memory();
  /* BEVEL: BV-B3-6 begin */
  bevel_temporal_replay_release();
  /* BEVEL: BV-B3-6 end */
  Py_RETURN_NONE;
}

static PyObject *create_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pyengine;
  PyObject *pypreferences;
  PyObject *pydata;
  PyObject *pyscreen;
  PyObject *pyregion;
  PyObject *pyv3d;
  PyObject *pyrv3d;
  int preview_osl;

  if (!PyArg_ParseTuple(args,
                        "O" /* `engine` */
                        "O" /* `preferences` */
                        "O" /* `data` */
                        "O" /* `screen` */
                        "O" /* `region` */
                        "O" /* `v3d` */
                        "O" /* `rv3d` */
                        "i" /* `preview_osl` */,
                        &pyengine,
                        &pypreferences,
                        &pydata,
                        &pyscreen,
                        &pyregion,
                        &pyv3d,
                        &pyrv3d,
                        &preview_osl))
  {
    return nullptr;
  }

  /* RNA */
  blender::ID *bScreen = (blender::ID *)PyLong_AsVoidPtr(pyscreen);

  blender::RenderEngine *engine = static_cast<blender::RenderEngine *>(PyLong_AsVoidPtr(pyengine));
  blender::UserDef *preferences = static_cast<blender::UserDef *>(PyLong_AsVoidPtr(pypreferences));
  blender::Main *data = static_cast<blender::Main *>(PyLong_AsVoidPtr(pydata));
  blender::View3D *v3d = static_cast<blender::View3D *>(pylong_as_voidptr_typesafe(pyv3d));
  blender::ARegion *region = static_cast<blender::ARegion *>(pylong_as_voidptr_typesafe(pyregion));

  /* create session */
  BlenderSession *session;

  if (region) {
    blender::RegionView3D *rv3d = static_cast<blender::RegionView3D *>(region->regiondata);
    /* interactive viewport session */
    const int width = region->winx;
    const int height = region->winy;

    session = new BlenderSession(*engine,
                                 *preferences,
                                 *data,
                                 blender::id_cast<blender::bScreen *>(bScreen),
                                 v3d,
                                 rv3d,
                                 width,
                                 height);
  }
  else {
    /* offline session or preview render */
    session = new BlenderSession(*engine, *preferences, *data, preview_osl);
  }

  return PyLong_FromVoidPtr(session);
}

static PyObject *free_func(PyObject * /*self*/, PyObject *value)
{
  delete (BlenderSession *)PyLong_AsVoidPtr(value);

  Py_RETURN_NONE;
}

static PyObject *render_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pysession;
  PyObject *pydepsgraph;

  if (!PyArg_ParseTuple(args,
                        "O" /* `session` */
                        "O" /* `depsgraph` */,
                        &pysession,
                        &pydepsgraph))
  {
    return nullptr;
  }

  BlenderSession *session = (BlenderSession *)PyLong_AsVoidPtr(pysession);
  blender::Depsgraph *b_depsgraph = static_cast<blender::Depsgraph *>(
      PyLong_AsVoidPtr(pydepsgraph));

  /* Allow Blender to execute other Python scripts. */
  Py_BEGIN_ALLOW_THREADS;
  session->render(*b_depsgraph);
  Py_END_ALLOW_THREADS;

  Py_RETURN_NONE;
}

static PyObject *render_frame_finish_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pysession;

  if (!PyArg_ParseTuple(args, "O" /* `session` */, &pysession)) {
    return nullptr;
  }

  BlenderSession *session = (BlenderSession *)PyLong_AsVoidPtr(pysession);

  /* Allow Blender to execute other Python scripts. */
  Py_BEGIN_ALLOW_THREADS;
  session->render_frame_finish();
  Py_END_ALLOW_THREADS;

  Py_RETURN_NONE;
}

static PyObject *draw_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_session;
  PyObject *py_graph;
  PyObject *py_screen;
  PyObject *py_space_image;

  if (!PyArg_ParseTuple(args,
                        "O" /* `session` */
                        "O" /* `graph` */
                        "O" /* `screen` */
                        "O" /* `space_image` */,
                        &py_session,
                        &py_graph,
                        &py_screen,
                        &py_space_image))
  {
    return nullptr;
  }

  BlenderSession *session = (BlenderSession *)PyLong_AsVoidPtr(py_session);

  blender::ID *b_screen = (blender::ID *)PyLong_AsVoidPtr(py_screen);

  blender::SpaceImage *b_space_image = static_cast<blender::SpaceImage *>(
      pylong_as_voidptr_typesafe(py_space_image));

  /* Release GIL, this is required because draw() can indirectly cause
   * a Python render_stats handler to be run, which can deadlock otherwise. */
  Py_BEGIN_ALLOW_THREADS;
  session->draw(blender::id_cast<blender::bScreen &>(*b_screen), *b_space_image);
  Py_END_ALLOW_THREADS;

  Py_RETURN_NONE;
}

/* pixel_array and result passed as pointers */
static PyObject *bake_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pysession;
  PyObject *pydepsgraph;
  PyObject *pyobject;
  const char *pass_type;
  int pass_filter;
  int width;
  int height;

  if (!PyArg_ParseTuple(args,
                        "O" /* `session` */
                        "O" /* `depsgraph` */
                        "O" /* `object` */
                        "s" /* `pass_type` */
                        "i" /* `pass_filter` */
                        "i" /* `width` */
                        "i" /* `height` */,
                        &pysession,
                        &pydepsgraph,
                        &pyobject,
                        &pass_type,
                        &pass_filter,
                        &width,
                        &height))
  {
    return nullptr;
  }

  BlenderSession *session = (BlenderSession *)PyLong_AsVoidPtr(pysession);

  blender::Depsgraph *b_depsgraph = static_cast<blender::Depsgraph *>(
      PyLong_AsVoidPtr(pydepsgraph));
  blender::Object *b_object = static_cast<blender::Object *>(PyLong_AsVoidPtr(pyobject));

  Py_BEGIN_ALLOW_THREADS;
  session->bake(*b_depsgraph, *b_object, pass_type, pass_filter, width, height);
  Py_END_ALLOW_THREADS;

  Py_RETURN_NONE;
}

static PyObject *view_draw_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pysession;
  PyObject *pygraph;
  PyObject *pyv3d;
  PyObject *pyrv3d;

  if (!PyArg_ParseTuple(args,
                        "O" /* `session` */
                        "O" /* `graph` */
                        "O" /* `v3d` */
                        "O" /* `rv3d` */,
                        &pysession,
                        &pygraph,
                        &pyv3d,
                        &pyrv3d))
  {
    return nullptr;
  }

  BlenderSession *session = (BlenderSession *)PyLong_AsVoidPtr(pysession);

  if (PyLong_AsVoidPtr(pyrv3d)) {
    /* 3d view drawing */
    int viewport[4];
    blender::GPU_viewport_size_get_i(viewport);

    Py_BEGIN_ALLOW_THREADS;
    session->view_draw(viewport[2], viewport[3]);
    Py_END_ALLOW_THREADS;
  }

  Py_RETURN_NONE;
}

static PyObject *view_pause_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pysession;
  int pause;

  if (!PyArg_ParseTuple(args, "Op", &pysession, &pause)) {
    return nullptr;
  }

  BlenderSession *session = (BlenderSession *)PyLong_AsVoidPtr(pysession);
  Py_BEGIN_ALLOW_THREADS;
  session->view_pause(pause);
  Py_END_ALLOW_THREADS;

  Py_RETURN_NONE;
}

static PyObject *reset_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pysession;
  PyObject *pydata;
  PyObject *pydepsgraph;

  if (!PyArg_ParseTuple(args,
                        "O" /* `session` */
                        "O" /* `data` */
                        "O" /* `depsgraph` */,
                        &pysession,
                        &pydata,
                        &pydepsgraph))
  {
    return nullptr;
  }

  BlenderSession *session = (BlenderSession *)PyLong_AsVoidPtr(pysession);

  blender::Main *b_data = static_cast<blender::Main *>(PyLong_AsVoidPtr(pydata));
  blender::Depsgraph *b_depsgraph = static_cast<blender::Depsgraph *>(
      PyLong_AsVoidPtr(pydepsgraph));

  Py_BEGIN_ALLOW_THREADS;
  session->reset_session(*b_data, *b_depsgraph);
  Py_END_ALLOW_THREADS;

  Py_RETURN_NONE;
}

static PyObject *sync_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pysession;
  PyObject *pydepsgraph;

  if (!PyArg_ParseTuple(args,
                        "O" /* `session` */
                        "O" /* `depsgraph` */,
                        &pysession,
                        &pydepsgraph))
  {
    return nullptr;
  }

  BlenderSession *session = (BlenderSession *)PyLong_AsVoidPtr(pysession);

  blender::Depsgraph *b_depsgraph = static_cast<blender::Depsgraph *>(
      PyLong_AsVoidPtr(pydepsgraph));

  Py_BEGIN_ALLOW_THREADS;
  session->synchronize(*b_depsgraph);
  Py_END_ALLOW_THREADS;

  Py_RETURN_NONE;
}

static PyObject *available_devices_func(PyObject * /*self*/, PyObject *args)
{
  const char *type_name;
  if (!PyArg_ParseTuple(args, "s" /* `type_name` */, &type_name)) {
    return nullptr;
  }

  const DeviceType type = Device::type_from_string(type_name);
  /* "NONE" is defined by the add-on, see: `CyclesPreferences.get_device_types`. */
  if ((type == DEVICE_NONE) && (strcmp(type_name, "NONE") != 0)) {
    PyErr_Format(PyExc_ValueError, "Device \"%s\" not known.", type_name);
    return nullptr;
  }

  uint mask = (type == DEVICE_NONE) ? DEVICE_MASK_ALL : DEVICE_MASK(type);
  mask |= DEVICE_MASK_CPU;

  vector<DeviceInfo> devices = Device::available_devices(mask);
  PyObject *ret = PyTuple_New(devices.size());

  for (size_t i = 0; i < devices.size(); i++) {
    const DeviceInfo &device = devices[i];
    const string type_name = Device::string_from_type(device.type);
    PyObject *device_tuple = PyTuple_New(11);
    PyTuple_SET_ITEM(device_tuple, 0, pyunicode_from_string(device.description.c_str()));
    PyTuple_SET_ITEM(device_tuple, 1, pyunicode_from_string(type_name.c_str()));
    PyTuple_SET_ITEM(device_tuple, 2, pyunicode_from_string(device.id.c_str()));
    PyTuple_SET_ITEM(device_tuple, 3, PyBool_FromLong(device.has_peer_memory));
    PyTuple_SET_ITEM(device_tuple, 4, PyBool_FromLong(device.use_hardware_raytracing));
    PyTuple_SET_ITEM(
        device_tuple, 5, PyBool_FromLong(device.denoisers & DENOISER_OPENIMAGEDENOISE));
    PyTuple_SET_ITEM(device_tuple, 6, PyBool_FromLong(device.denoisers & DENOISER_OPTIX));
    PyTuple_SET_ITEM(device_tuple, 7, PyBool_FromLong(device.has_execution_optimization));
    PyTuple_SET_ITEM(device_tuple, 8, PyBool_FromLong(device.meets_driver_requirement));
    PyTuple_SET_ITEM(device_tuple, 9, PyBool_FromLong(device.denoisers & DENOISER_DLSS));
    /* BEVEL: BV-DN05 begin */
    PyTuple_SET_ITEM(
        device_tuple, 10, PyBool_FromLong((device.denoisers & DENOISER_METALFX) != 0));
    /* BEVEL: BV-DN05 end */
    PyTuple_SET_ITEM(ret, i, device_tuple);
  }

  return ret;
}

#ifdef WITH_OSL

static PyObject *osl_compile_func(PyObject * /*self*/, PyObject *args)
{
  const char *inputfile = nullptr;
  const char *outputfile = nullptr;

  if (!PyArg_ParseTuple(args,
                        "s" /* `inputfile` */
                        "s" /* `outputfile` */,
                        &inputfile,
                        &outputfile))
  {
    return nullptr;
  }

  /* return */
  if (!OSLManager::osl_compile(inputfile, outputfile)) {
    Py_RETURN_FALSE;
  }

  Py_RETURN_TRUE;
}
#endif

static PyObject *system_info_func(PyObject * /*self*/, PyObject * /*value*/)
{
  const string system_info = Device::device_capabilities();
  return pyunicode_from_string(system_info.c_str());
}

static bool image_parse_filepaths(PyObject *pyfilepaths, vector<string> &filepaths)
{
  if (PyUnicode_Check(pyfilepaths)) {
    const char *filepath = PyUnicode_AsUTF8(pyfilepaths);
    filepaths.push_back(filepath);
    return true;
  }

  PyObject *sequence = PySequence_Fast(pyfilepaths,
                                       "File paths must be a string or sequence of strings");
  if (sequence == nullptr) {
    return false;
  }

  for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(sequence); i++) {
    PyObject *item = PySequence_Fast_GET_ITEM(sequence, i);
    const char *filepath = PyUnicode_AsUTF8(item);
    if (filepath == nullptr) {
      PyErr_SetString(PyExc_ValueError, "File paths must be a string or sequence of strings.");
      Py_DECREF(sequence);
      return false;
    }
    filepaths.push_back(filepath);
  }
  Py_DECREF(sequence);

  return true;
}

static PyObject *denoise_func(PyObject * /*self*/, PyObject *args, PyObject *keywords)
{
  static const char *keyword_list[] = {
      "preferences", "scene", "view_layer", "input", "output", nullptr};
  PyObject *pypreferences;
  PyObject *pyscene;
  PyObject *pyviewlayer;
  PyObject *pyinput;
  PyObject *pyoutput = nullptr;

  if (!PyArg_ParseTupleAndKeywords(args,
                                   keywords,
                                   "O" /* `preferences` */
                                   "O" /* `scene` */
                                   "O" /* `view_layer` */
                                   "O" /* `input` */
                                   "|" /* Optional arguments. */
                                   "O" /* `output` */,
                                   (char **)keyword_list,
                                   &pypreferences,
                                   &pyscene,
                                   &pyviewlayer,
                                   &pyinput,
                                   &pyoutput))
  {
    return nullptr;
  }

  /* Get device specification from preferences and scene. */
  blender::UserDef *b_preferences = static_cast<blender::UserDef *>(
      PyLong_AsVoidPtr(pypreferences));
  blender::Scene *b_scene = static_cast<blender::Scene *>(PyLong_AsVoidPtr(pyscene));

  DeviceInfo preferences_device;
  const DeviceInfo pathtrace_device = blender_device_info(
      *b_preferences, *b_scene, true, true, preferences_device);

  /* Get denoising parameters from view layer. */
  blender::ViewLayer *b_view_layer = static_cast<blender::ViewLayer *>(
      PyLong_AsVoidPtr(pyviewlayer));

  DenoiseParams params = BlenderSync::get_denoise_params(
      *b_scene, b_view_layer, true, preferences_device);
  params.use = true;

  /* Parse file paths list. */
  vector<string> input;
  vector<string> output;

  if (!image_parse_filepaths(pyinput, input)) {
    return nullptr;
  }

  if (pyoutput) {
    if (!image_parse_filepaths(pyoutput, output)) {
      return nullptr;
    }
  }
  else {
    output = input;
  }

  if (input.empty()) {
    PyErr_SetString(PyExc_ValueError, "No input file paths specified.");
    return nullptr;
  }
  if (input.size() != output.size()) {
    PyErr_SetString(PyExc_ValueError, "Number of input and output file paths does not match.");
    return nullptr;
  }

  /* Create denoiser. */
  /* We are using preference device here, because path trace device will be identical to it unless
   * scene is setting CPU render or command line override render device. But both of this options
   * are for render, not for denoising. */
  DenoiserPipeline denoiser(preferences_device, params);
  denoiser.input = input;
  denoiser.output = output;

  /* Run denoiser. */
  if (!denoiser.run()) {
    PyErr_SetString(PyExc_ValueError, denoiser.error.c_str());
    return nullptr;
  }

  Py_RETURN_NONE;
}

static PyObject *merge_func(PyObject * /*self*/, PyObject *args, PyObject *keywords)
{
  static const char *keyword_list[] = {"input", "output", nullptr};
  PyObject *pyinput;
  PyObject *pyoutput = nullptr;

  if (!PyArg_ParseTupleAndKeywords(args,
                                   keywords,
                                   "O" /* `input` */
                                   "O" /* `output` */,
                                   (char **)keyword_list,
                                   &pyinput,
                                   &pyoutput))
  {
    return nullptr;
  }

  /* Parse input list. */
  vector<string> input;
  if (!image_parse_filepaths(pyinput, input)) {
    return nullptr;
  }

  /* Parse output string. */
  if (!PyUnicode_Check(pyoutput)) {
    PyErr_SetString(PyExc_ValueError, "Output must be a string.");
    return nullptr;
  }
  const string output = PyUnicode_AsUTF8(pyoutput);

  /* Merge. */
  ImageMerger merger;
  merger.input = input;
  merger.output = output;

  if (!merger.run()) {
    PyErr_SetString(PyExc_ValueError, merger.error.c_str());
    return nullptr;
  }

  Py_RETURN_NONE;
}

/* BEVEL: BV-B3-2 begin */
/* bevel_temporal_stable_files(pattern, first, last, out_dir, radius=3, tau=0.05, cuts=[]) -> dict
 * {"frames": n, "seconds_per_frame": s, "cuts": {t: [k, ...]}, "frames_read": n,
 *  "frames_with_share": n, "missing": [t, ...], "threads": n}. Raises ValueError on an invalid
 * pattern or arguments, RuntimeError on a read, blend or write failure. */
static PyObject *bevel_temporal_stable_files_func(PyObject * /*self*/,
                                                  PyObject *args,
                                                  PyObject *keywords)
{
  static const char *keyword_list[] = {
      "pattern", "first", "last", "out_dir", "radius", "tau", "cuts", nullptr};
  const char *pattern = nullptr;
  const char *out_dir = nullptr;
  int first = 0, last = 0, radius = 3;
  float tau = 0.05f;
  PyObject *pycuts = nullptr;
  if (!PyArg_ParseTupleAndKeywords(args,
                                   keywords,
                                   "siis|ifO",
                                   (char **)keyword_list,
                                   &pattern,
                                   &first,
                                   &last,
                                   &out_dir,
                                   &radius,
                                   &tau,
                                   &pycuts))
  {
    return nullptr;
  }

  string error;
  if (!bevel_frame_pattern_valid(pattern, &error)) {
    PyErr_SetString(PyExc_ValueError, error.c_str());
    return nullptr;
  }
  if (last < first || radius < 0 || !(tau > 0.0f)) {
    PyErr_SetString(PyExc_ValueError, "need first <= last, radius >= 0 and tau > 0");
    return nullptr;
  }
  vector<int> cuts;
  if (pycuts != nullptr && pycuts != Py_None) {
    PyObject *seq = PySequence_Fast(pycuts, "cuts must be a sequence of frame numbers");
    if (seq == nullptr) {
      return nullptr;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
      const long c = PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i));
      if (c == -1 && PyErr_Occurred()) {
        Py_DECREF(seq);
        return nullptr;
      }
      cuts.push_back(int(c));
    }
    Py_DECREF(seq);
  }

  BevelStableParams params;
  params.radius = radius;
  params.tau = tau;
  BevelStableFilesResult res;
  bool ok;
  Py_BEGIN_ALLOW_THREADS;
  ok = bevel_temporal_stable_files(pattern, first, last, out_dir, params, cuts, res, &error);
  Py_END_ALLOW_THREADS;
  if (!ok) {
    PyErr_SetString(PyExc_RuntimeError, error.c_str());
    return nullptr;
  }

  PyObject *pycut_map = PyDict_New();
  for (const auto &entry : res.cuts) {
    PyObject *key = PyLong_FromLong(entry.first);
    PyObject *list = PyList_New(Py_ssize_t(entry.second.size()));
    for (size_t i = 0; i < entry.second.size(); i++) {
      PyList_SET_ITEM(list, Py_ssize_t(i), PyLong_FromLong(entry.second[i]));
    }
    PyDict_SetItem(pycut_map, key, list);
    Py_DECREF(key);
    Py_DECREF(list);
  }
  PyObject *pymissing = PyList_New(Py_ssize_t(res.missing.size()));
  for (size_t i = 0; i < res.missing.size(); i++) {
    PyList_SET_ITEM(pymissing, Py_ssize_t(i), PyLong_FromLong(res.missing[i]));
  }
  return Py_BuildValue("{s:i,s:d,s:d,s:N,s:i,s:i,s:N,s:i}",
                       "frames",
                       res.frames,
                       "seconds_per_frame",
                       res.seconds_per_frame,
                       "seconds",
                       res.seconds,
                       "cuts",
                       pycut_map,
                       "frames_read",
                       res.frames_read,
                       "frames_with_share",
                       res.frames_with_share,
                       "missing",
                       pymissing,
                       "threads",
                       res.threads);
}
/* BEVEL: BV-B3-2 end */

/* BEVEL: BV-B3-6 begin */
/* bevel_temporal_record_stable_exr(record, exr) -> None: the decoded view of a temporal record,
 * written in the layout `bevel_temporal_stable_files` reads. Raises RuntimeError on failure. */
static PyObject *bevel_temporal_record_stable_exr_func(PyObject * /*self*/, PyObject *args)
{
  const char *record = nullptr;
  const char *exr = nullptr;
  if (!PyArg_ParseTuple(args, "ss", &record, &exr)) {
    return nullptr;
  }
  string error;
  bool ok;
  Py_BEGIN_ALLOW_THREADS;
  ok = bevel_temporal_record_stable_exr(record, exr, &error);
  Py_END_ALLOW_THREADS;
  if (!ok) {
    PyErr_SetString(PyExc_RuntimeError, error.c_str());
    return nullptr;
  }
  Py_RETURN_NONE;
}
/* BEVEL: BV-B3-6 end */

/* BEVEL: BV-B3-7 begin */
/* bevel_temporal_record_path(cache_dir, layer, view, frame) -> str: the path of a temporal record,
 * so cleanup deletes exactly the records the cache owns. */
static PyObject *bevel_temporal_record_path_func(PyObject * /*self*/, PyObject *args)
{
  const char *dir = nullptr;
  const char *layer = nullptr;
  const char *view = nullptr;
  int frame = 0;
  if (!PyArg_ParseTuple(args, "sssi", &dir, &layer, &view, &frame)) {
    return nullptr;
  }
  return PyUnicode_FromString(bevel_temporal_record_path(dir, layer, view, frame).c_str());
}

/* bevel_temporal_record_info(path) -> {"frame", "layer", "view", "settings_hash", "complete",
 * "samples"} from a record's header, or None when it cannot be read. A resumed bake compares the
 * records it keeps with one it has just written. */
static PyObject *bevel_temporal_record_info_func(PyObject * /*self*/, PyObject *args)
{
  const char *path = nullptr;
  if (!PyArg_ParseTuple(args, "s", &path)) {
    return nullptr;
  }
  BevelTemporalRecordInfo info;
  bool ok;
  Py_BEGIN_ALLOW_THREADS;
  ok = path_exists(path) && bevel_temporal_record_read_info(path, info, nullptr);
  Py_END_ALLOW_THREADS;
  if (!ok) {
    Py_RETURN_NONE;
  }
  return Py_BuildValue("{s:i,s:N,s:N,s:s,s:O,s:i}",
                       "frame",
                       info.frame,
                       "layer",
                       pyunicode_from_string(info.layer.c_str()),
                       "view",
                       pyunicode_from_string(info.view.c_str()),
                       "settings_hash",
                       info.settings_hash.c_str(),
                       "complete",
                       info.complete ? Py_True : Py_False,
                       "samples",
                       info.samples);
}

/* bevel_temporal_cache_missing(cache_dir, layer, view, settings_hash, first, last) -> [frame]:
 * the frames of [first, last] whose record of (layer, view) a bake must (re-)render
 * (`BevelTemporalCache::missing`: no record of that hash, or one incomplete or without samples). */
static PyObject *bevel_temporal_cache_missing_func(PyObject * /*self*/, PyObject *args)
{
  const char *dir = nullptr;
  const char *layer = nullptr;
  const char *view = nullptr;
  const char *hash = nullptr;
  int first = 0, last = 0;
  if (!PyArg_ParseTuple(args, "ssssii", &dir, &layer, &view, &hash, &first, &last)) {
    return nullptr;
  }
  vector<int> missing;
  if (first <= last) {
    Py_BEGIN_ALLOW_THREADS;
    const BevelTemporalCache cache(dir, layer, view, hash);
    missing = cache.missing(first, last - first, first, last);
    Py_END_ALLOW_THREADS;
  }
  PyObject *list = PyList_New(Py_ssize_t(missing.size()));
  for (size_t i = 0; i < missing.size(); i++) {
    PyList_SET_ITEM(list, Py_ssize_t(i), PyLong_FromLong(missing[i]));
  }
  return list;
}
/* BEVEL: BV-B3-7 end */

/* BEVEL: BV-B3-8 begin */
/* Copies a float32 buffer of exactly `count` values from frame dict key `key`. A missing key is
 * an error unless `optional`. Returns false with a Python exception set. */
static bool bevel_accum_buffer(PyObject *frame_dict,
                               const char *key,
                               const size_t count,
                               const bool optional,
                               vector<float> &out,
                               bool *present)
{
  *present = false;
  PyObject *obj = PyDict_GetItemString(frame_dict, key);
  if (obj == nullptr || obj == Py_None) {
    if (optional) {
      return true;
    }
    PyErr_Format(PyExc_ValueError, "frame dict lacks '%s'", key);
    return false;
  }
  Py_buffer view;
  if (PyObject_GetBuffer(obj, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) != 0) {
    return false;
  }
  /* Native or little-endian float32 only ("f", "@f", "=f", "<f"). */
  const char *fmt = view.format ? view.format : "B";
  if (fmt[0] == '@' || fmt[0] == '=' || fmt[0] == '<') {
    fmt++;
  }
  const bool ok = strcmp(fmt, "f") == 0 && view.itemsize == sizeof(float) &&
                  size_t(view.len) == count * sizeof(float);
  if (ok) {
    out.resize(count);
    memcpy(out.data(), view.buf, count * sizeof(float));
  }
  PyBuffer_Release(&view);
  if (!ok) {
    PyErr_Format(
        PyExc_ValueError, "'%s' must be a contiguous float32 buffer of %zu values", key, count);
    return false;
  }
  *present = true;
  return true;
}

/* bevel_temporal_accum_arrays(frames, centre, radius, tau) -> (bytes, dict). Test entry for the
 * equivalence test only. frames: {frame: {"width", "height", "noisy", "guide", "albedo" (float32
 * RGB), "vector" (4 ch), "depth", "back_z" (1 ch), "share" (1 ch, optional)}}, top row first,
 * as contiguous float32 buffers (numpy arrays). Returns the accumulated noisy RGB as float32
 * bytes and {"cut": [k, ...], "mean_weight": w, "dark_pixels": n, "gated_pixels": n,
 * "back": counts, "forward": counts} with counts {"hops", "rejected_flow", "rejected_bounds",
 * "rejected_depth", "alive", "guide_partial", "guide_zero"} of BevelAccumSideCounts. */
static PyObject *bevel_temporal_accum_arrays_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pyframes = nullptr;
  int centre = 0, radius = 3;
  float tau = 0.2f;
  if (!PyArg_ParseTuple(args, "O!iif", &PyDict_Type, &pyframes, &centre, &radius, &tau)) {
    return nullptr;
  }
  vector<BevelAccumFrame> frames(size_t(PyDict_Size(pyframes)));
  PyObject *key, *value;
  Py_ssize_t pos = 0;
  size_t index = 0;
  while (PyDict_Next(pyframes, &pos, &key, &value)) {
    BevelAccumFrame &f = frames[index++];
    f.frame = int(PyLong_AsLong(key));
    if (PyErr_Occurred()) {
      return nullptr;
    }
    if (!PyDict_Check(value)) {
      PyErr_SetString(PyExc_ValueError, "each frame must be a dict");
      return nullptr;
    }
    PyObject *pyw = PyDict_GetItemString(value, "width");
    PyObject *pyh = PyDict_GetItemString(value, "height");
    const long w = pyw ? PyLong_AsLong(pyw) : -1, h = pyh ? PyLong_AsLong(pyh) : -1;
    if (PyErr_Occurred()) {
      return nullptr;
    }
    if (w <= 0 || h <= 0) {
      PyErr_SetString(PyExc_ValueError, "frame dict needs positive 'width' and 'height'");
      return nullptr;
    }
    const size_t n = size_t(w) * size_t(h);
    struct Plane {
      const char *key;
      BevelImage *img;
      vector<float> *raw;
      int channels;
      bool optional;
    } planes[] = {{"noisy", &f.noisy, nullptr, 3, false},
                  {"guide", &f.guide, nullptr, 3, false},
                  {"albedo", &f.albedo, nullptr, 3, false},
                  {"vector", &f.vector, nullptr, 4, false},
                  {"share", &f.share, nullptr, 1, true},
                  {"depth", nullptr, &f.depth, 1, false},
                  {"back_z", nullptr, &f.back_z, 1, false}};
    for (const Plane &plane : planes) {
      bool present = false;
      vector<float> &dst = plane.img ? plane.img->data : *plane.raw;
      if (!bevel_accum_buffer(value, plane.key, n * plane.channels, plane.optional, dst, &present))
      {
        return nullptr;
      }
      if (present && plane.img) {
        plane.img->width = int(w);
        plane.img->height = int(h);
        plane.img->channels = plane.channels;
      }
    }
  }
  map<int, const BevelAccumFrame *> window;
  for (const BevelAccumFrame &f : frames) {
    window[f.frame] = &f;
  }
  BevelAccumParams params;
  params.radius = radius;
  params.tau = tau;
  BevelImage out;
  BevelAccumStats stats;
  string error;
  bool ok;
  Py_BEGIN_ALLOW_THREADS;
  ok = bevel_temporal_accumulate(window, centre, params, out, &stats, &error);
  Py_END_ALLOW_THREADS;
  if (!ok) {
    PyErr_SetString(PyExc_ValueError, error.c_str());
    return nullptr;
  }
  PyObject *pycut = PyList_New(Py_ssize_t(stats.cut_at.size()));
  for (size_t i = 0; i < stats.cut_at.size(); i++) {
    PyList_SET_ITEM(pycut, Py_ssize_t(i), PyLong_FromLong(stats.cut_at[i]));
  }
  auto side_dict = [](const BevelAccumSideCounts &c) {
    return Py_BuildValue("{s:L,s:L,s:L,s:L,s:L,s:L,s:L}",
                         "hops",
                         (long long)c.hops,
                         "rejected_flow",
                         (long long)c.rejected_flow,
                         "rejected_bounds",
                         (long long)c.rejected_bounds,
                         "rejected_depth",
                         (long long)c.rejected_depth,
                         "alive",
                         (long long)c.alive,
                         "guide_partial",
                         (long long)c.guide_partial,
                         "guide_zero",
                         (long long)c.guide_zero);
  };
  return Py_BuildValue("(y#{s:N,s:d,s:L,s:L,s:N,s:N})",
                       reinterpret_cast<const char *>(out.data.data()),
                       Py_ssize_t(out.data.size() * sizeof(float)),
                       "cut",
                       pycut,
                       "mean_weight",
                       double(stats.mean_weight),
                       "dark_pixels",
                       (long long)stats.dark_pixels,
                       "gated_pixels",
                       (long long)stats.gated_pixels,
                       "back",
                       side_dict(stats.side[0]),
                       "forward",
                       side_dict(stats.side[1]));
}
/* BEVEL: BV-B3-8 end */

/* BEVEL: BV-B3-9 begin */
/* bevel_temporal_record_accum(record) -> dict: the ACCUMULATE view of a temporal record
 * (`bevel_temporal_record_read_accum`) as one frame of `bevel_temporal_accum_arrays`: {"width",
 * "height", "noisy", "guide", "albedo", "vector", "depth", "back_z", "share" (None without one)},
 * float32 bytes, top row first. Test entry. Raises RuntimeError on failure. */
static PyObject *bevel_temporal_record_accum_func(PyObject * /*self*/, PyObject *args)
{
  const char *record = nullptr;
  if (!PyArg_ParseTuple(args, "s", &record)) {
    return nullptr;
  }
  BevelAccumFrame f;
  string error;
  bool ok;
  Py_BEGIN_ALLOW_THREADS;
  ok = bevel_temporal_record_read_accum(record, f, &error);
  Py_END_ALLOW_THREADS;
  if (!ok) {
    PyErr_SetString(PyExc_RuntimeError, error.c_str());
    return nullptr;
  }
  /* Built item by item, so a failure leaks nothing. */
  PyObject *dict = PyDict_New();
  if (dict == nullptr) {
    return nullptr;
  }
  auto set = [dict](const char *key, PyObject *value) {
    if (value == nullptr) {
      return false;
    }
    const int result = PyDict_SetItemString(dict, key, value);
    Py_DECREF(value);
    return result == 0;
  };
  auto bytes = [](const vector<float> &v) -> PyObject * {
    return PyBytes_FromStringAndSize(reinterpret_cast<const char *>(v.data()),
                                     Py_ssize_t(v.size() * sizeof(float)));
  };
  const bool built = set("width", PyLong_FromLong(f.guide.width)) &&
                     set("height", PyLong_FromLong(f.guide.height)) &&
                     set("noisy", bytes(f.noisy.data)) && set("guide", bytes(f.guide.data)) &&
                     set("albedo", bytes(f.albedo.data)) && set("vector", bytes(f.vector.data)) &&
                     set("depth", bytes(f.depth)) && set("back_z", bytes(f.back_z)) &&
                     set("share", f.share.empty() ? Py_NewRef(Py_None) : bytes(f.share.data));
  if (!built) {
    Py_DECREF(dict);
    return nullptr;
  }
  return dict;
}

/* bevel_temporal_test_fail_denoiser(fail) -> None: test hook, see
 * `bevel_temporal_replay_fail_denoiser_for_test`. */
static PyObject *bevel_temporal_test_fail_denoiser_func(PyObject * /*self*/, PyObject *args)
{
  int fail = 0;
  if (!PyArg_ParseTuple(args, "p", &fail)) {
    return nullptr;
  }
  bevel_temporal_replay_fail_denoiser_for_test(fail != 0);
  Py_RETURN_NONE;
}
/* BEVEL: BV-B3-9 end */

/* BEVEL: BV-B5-7 begin */
/* bevel_temporal_overlap_arm(output_first, output_last, bake_first, bake_last, budget_kib=0)
 * -> None: arms the overlap worker for the next bake (whole-range runs only). */
static PyObject *bevel_temporal_overlap_arm_func(PyObject * /*self*/, PyObject *args)
{
  int of = 0, ol = 0, bf = 0, bl = 0, budget_kib = 0;
  if (!PyArg_ParseTuple(args, "iiii|i", &of, &ol, &bf, &bl, &budget_kib)) {
    return nullptr;
  }
  const size_t budget = budget_kib > 0 ? size_t(budget_kib) << 10 : 0;
  Py_BEGIN_ALLOW_THREADS;
  BevelTemporalOverlap::get().arm(of, ol, bf, bl, budget);
  Py_END_ALLOW_THREADS;
  Py_RETURN_NONE;
}

/* bevel_system_memory() -> int: total physical system memory in bytes (Cycles'
 * `system_physical_ram()`, 0 when unknown). The overlap worker is armed only with 48 GB or more. */
static PyObject *bevel_system_memory_func(PyObject * /*self*/, PyObject * /*args*/)
{
  return PyLong_FromUnsignedLongLong((unsigned long long)system_physical_ram());
}

/* bevel_temporal_test_poison_frame(frame) -> None: test hook, see
 * `bevel_temporal_bake_poison_for_test` (0: off). */
static PyObject *bevel_temporal_test_poison_frame_func(PyObject * /*self*/, PyObject *args)
{
  int frame = 0;
  if (!PyArg_ParseTuple(args, "i", &frame)) {
    return nullptr;
  }
  bevel_temporal_bake_poison_for_test(frame);
  Py_RETURN_NONE;
}

/* bevel_temporal_overlap_bake_finished() -> None */
static PyObject *bevel_temporal_overlap_bake_finished_func(PyObject * /*self*/,
                                                           PyObject * /*args*/)
{
  BevelTemporalOverlap::get().bake_finished();
  Py_RETURN_NONE;
}

/* bevel_temporal_overlap_discard() -> None: stops the worker, drops its results and spill
 * files. */
static PyObject *bevel_temporal_overlap_discard_func(PyObject * /*self*/, PyObject * /*args*/)
{
  Py_BEGIN_ALLOW_THREADS;
  BevelTemporalOverlap::get().discard();
  Py_END_ALLOW_THREADS;
  Py_RETURN_NONE;
}

/* bevel_temporal_overlap_test(fail_frame, refuse_disk, read_delay_ms=0) -> None: test hooks. */
static PyObject *bevel_temporal_overlap_test_func(PyObject * /*self*/, PyObject *args)
{
  int fail_frame = 0, refuse_disk = 0, read_delay_ms = 0;
  if (!PyArg_ParseTuple(args, "ip|i", &fail_frame, &refuse_disk, &read_delay_ms)) {
    return nullptr;
  }
  bevel_temporal_overlap_set_test_hooks(fail_frame, refuse_disk != 0, read_delay_ms);
  Py_RETURN_NONE;
}

/* bevel_temporal_overlap_status() -> dict */
static PyObject *bevel_temporal_overlap_status_func(PyObject * /*self*/, PyObject * /*args*/)
{
  const BevelTemporalOverlap::Status s = BevelTemporalOverlap::get().status();
  PyObject *computed = PyList_New(s.computed.size());
  for (size_t i = 0; i < s.computed.size(); i++) {
    PyList_SET_ITEM(computed, i, PyLong_FromLong(s.computed[i]));
  }
  return Py_BuildValue("{s:O,s:O,s:i,s:i,s:i,s:i,s:O,s:s,s:K,s:K,s:d,s:d,s:i,s:i,s:d,s:N}",
                       "armed",
                       s.armed ? Py_True : Py_False,
                       "worker_alive",
                       s.worker_alive ? Py_True : Py_False,
                       "done",
                       s.done,
                       "spilled",
                       s.spilled,
                       "paused_at",
                       s.paused_at,
                       "taken",
                       s.taken,
                       "failed",
                       s.failed ? Py_True : Py_False,
                       "error",
                       s.error.c_str(),
                       "held_bytes",
                       (unsigned long long)s.held_bytes,
                       "peak_bytes",
                       (unsigned long long)s.peak_bytes,
                       "worker_seconds",
                       s.worker_seconds,
                       "denoise_wait_seconds",
                       s.denoise_wait_seconds,
                       "served",
                       s.served,
                       "served_bake",
                       s.served_bake,
                       "served_seconds",
                       s.served_seconds,
                       "computed",
                       computed);
}
/* BEVEL: BV-B5-7 end */

/* BEVEL: BV-B3-3 begin */
/* bevel_temporal_stage(stage, manifest, farm=False, run_id="") -> None, stage
 * "NONE" | "BAKE" | "REPLAY". Process state for the temporal operator/CLI; never saved in the
 * .blend. `farm`: a farm-chunk replay, which needs every record of each frame's halo.
 * `run_id` (BV-B3-7): the run marker a bake writes into the manifest. Raises ValueError on
 * another stage. */
static PyObject *bevel_temporal_stage_func(PyObject * /*self*/, PyObject *args)
{
  const char *name = nullptr;
  const char *manifest = nullptr;
  int farm = 0;
  const char *run_id = "";
  if (!PyArg_ParseTuple(args, "ss|ps", &name, &manifest, &farm, &run_id)) {
    return nullptr;
  }
  BevelTemporalStage stage;
  if (!bevel_temporal_stage_from_name(name, &stage)) {
    PyErr_Format(PyExc_ValueError, "unknown temporal stage '%s', expected NONE, BAKE or REPLAY", name);
    return nullptr;
  }
  /* BEVEL: BV-B3-5 begin */
  /* Records of the previous stage are on disk before the stage changes. */
  Py_BEGIN_ALLOW_THREADS;
  bevel_temporal_bake_flush();
  Py_END_ALLOW_THREADS;
  /* BEVEL: BV-B3-5 end */
  /* BEVEL: BV-B3-6 begin */
  /* Decoded records of the previous stage. */
  bevel_temporal_replay_release();
  /* BEVEL: BV-B3-6 end */
  bevel_temporal_set_stage(stage, manifest, farm != 0, run_id);
  Py_RETURN_NONE;
}

/* BV-B3-7: bevel_temporal_manifest_finish(path, run_id) -> bool: marks the manifest's run finished
 * when its run marker is `run_id`'s (`bevel_temporal_manifest_finish`), once the bake's pending
 * records are written. False when it cannot (the reason is logged). */
static PyObject *bevel_temporal_manifest_finish_func(PyObject * /*self*/, PyObject *args)
{
  const char *path = nullptr;
  const char *run_id = nullptr;
  if (!PyArg_ParseTuple(args, "ss", &path, &run_id)) {
    return nullptr;
  }
  string error;
  bool ok;
  Py_BEGIN_ALLOW_THREADS;
  bevel_temporal_bake_flush();
  ok = bevel_temporal_manifest_finish(path, run_id, &error);
  Py_END_ALLOW_THREADS;
  if (!ok) {
    LOG_WARNING << "Bevel temporal: " << error;
  }
  return PyBool_FromLong(ok);
}

/* bevel_temporal_status() -> {"stage", "manifest", "has_last_render", "last_active", "last_stage",
 * "last_reason"}; the last_* keys describe the last final render synchronized in this process. */
static PyObject *bevel_temporal_status_func(PyObject * /*self*/, PyObject * /*args*/)
{
  const BevelTemporalStatus status = bevel_temporal_status();
  return Py_BuildValue("{s:s,s:N,s:O,s:O,s:s,s:s}",
                       "stage",
                       bevel_temporal_stage_name(status.stage),
                       "manifest",
                       pyunicode_from_string(status.manifest.c_str()),
                       "has_last_render",
                       status.has_last_render ? Py_True : Py_False,
                       "last_active",
                       status.last_active ? Py_True : Py_False,
                       "last_stage",
                       bevel_temporal_stage_name(status.last_stage),
                       "last_reason",
                       status.last_reason.c_str());
}
/* BEVEL: BV-B3-3 end */

/* BEVEL: BV-B9-0 begin */
/* bevel_pipe_settings(scene_pointer) -> dict: what the C++ reader `bevel_pipe_settings()` returns
 * for `scene.as_pointer()` (test and diagnostics readback; all-off in Stock mode). */
static PyObject *bevel_pipe_settings_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pyscene;
  if (!PyArg_ParseTuple(args, "O", &pyscene)) {
    return nullptr;
  }
  blender::Scene *b_scene = static_cast<blender::Scene *>(PyLong_AsVoidPtr(pyscene));
  if (PyErr_Occurred()) {
    return nullptr;
  }
  const BevelPipeSettings settings = bevel_pipe_settings(b_scene);
  return Py_BuildValue("{s:N,s:N,s:N,s:N}",
                       "bevel_mode",
                       PyBool_FromLong(settings.bevel_mode),
                       "vram_hygiene",
                       PyBool_FromLong(settings.vram_hygiene),
                       "auto_evict",
                       PyBool_FromLong(settings.auto_evict),
                       "image_dedupe",
                       PyBool_FromLong(settings.image_dedupe));
}
/* BEVEL: BV-B9-0 end */

/* BEVEL: BV-B10-1 begin */
/* bevel_cutout_status() -> dict: Fast Cut-Out Shadows status and statistics of the last render
 * synchronised in this process ("has_status" False before any). Also exposed as
 * `bevel_omm_status()`. */
static PyObject *bevel_cutout_status_func(PyObject * /*self*/, PyObject * /*args*/)
{
  const BevelCutoutStatus s = bevel_cutout_last_status();
  const BevelCutoutD1Stats &st = s.stats;

  PyObject *shaders = PyList_New(0);
  for (const auto &sh : s.shaders) {
    PyObject *v = Py_BuildValue("(ss)", sh.first.c_str(), sh.second.c_str());
    PyList_Append(shaders, v);
    Py_DECREF(v);
  }

  PyObject *result = PyDict_New();
  auto put = [result](const char *key, PyObject *value) {
    PyDict_SetItemString(result, key, value);
    Py_DECREF(value);
  };
  put("has_status", PyBool_FromLong(s.has_status));
  put("generation", PyLong_FromUnsignedLongLong(s.generation));
  put("active", PyBool_FromLong(s.active));
  put("preview", PyBool_FromLong(s.preview));
  put("reason", PyUnicode_FromString(bevel_cutout_reason_text(s.reason)));
  put("text", PyUnicode_FromString(s.text.c_str()));
  put("block_size", PyLong_FromLong(s.block_size));
  put("debug_mode", PyLong_FromLong(s.debug_mode));
  put("eligible_shaders", PyLong_FromSize_t(st.eligible_shaders));
  put("eligible_objects", PyLong_FromSize_t(st.eligible_objects));
  put("eligible_triangles", PyLong_FromSize_t(st.eligible_triangles));
  put("baked_grids", PyLong_FromSize_t(st.baked_grids));
  put("cached_grids", PyLong_FromSize_t(st.cached_grids));
  put("resident_bytes", PyLong_FromSize_t(st.resident_bytes));
  put("scratch_bytes", PyLong_FromSize_t(st.scratch_bytes));
  put("bake_ms", PyFloat_FromDouble(st.bake_ms));
  put("verify_violations", PyLong_FromUnsignedLongLong(st.verify_violations));
  put("verify_checked", PyLong_FromUnsignedLongLong(st.verify_checked));
  put("known_blocks", PyLong_FromUnsignedLongLong(st.known_blocks));
  put("total_blocks", PyLong_FromUnsignedLongLong(st.total_blocks));
  put("skipped_grids", PyLong_FromSize_t(st.skipped_grids));
  put("unbakeable_grids", PyLong_FromSize_t(st.unbakeable_grids));
  put("verify_dropped_grids", PyLong_FromSize_t(st.verify_dropped_grids));
  put("shaders", shaders);
  return result;
}
/* BEVEL: BV-B10-1 end */

/* BEVEL: BV-B9-2 begin */
/* bevel_debug_arbiter_viewport_active(action="ACTIVE") -> int: drives the auto-evict arbiter as a
 * rendered viewport would; returns how many sessions it parked. Used by the debug operator
 * `cycles.bevel_debug_arbiter_viewport_active` (registered only with debug value 9191) so the tests
 * need no UI. An internal test hook: without debug value 9191 it does nothing and returns 0,
 * so no script can register a fake viewport in a production session.
 * - ACTIVE: a viewport becoming active (parks now, nothing registers)
 * - REGISTER: a debug viewport registers (its first sync; the grace may defer the park)
 * - DRAW: that viewport redraws (`poll_deferred`)
 * - UNREGISTER: it goes away */
static PyObject *bevel_debug_arbiter_viewport_active_func(PyObject * /*self*/, PyObject *args)
{
  const char *action = "ACTIVE";
  if (!PyArg_ParseTuple(args, "|s", &action)) {
    return nullptr;
  }
  if (bevel_blender_debug_value() != BEVEL_ARBITER_DEBUG_VALUE) {
    return PyLong_FromLong(0);
  }
  static int debug_viewport_token = 0;
  const string act = action;
  int parked = 0;
  Py_BEGIN_ALLOW_THREADS;
  BevelSessionArbiter &arbiter = BevelSessionArbiter::instance();
  if (act == "REGISTER") {
    const size_t parked_before = arbiter.parked_count();
    BevelArbiterSession desc;
    desc.id = &debug_viewport_token;
    desc.discrete_vram = true;
    desc.is_background_f12 = false;
    arbiter.register_session(desc);
    parked = int(arbiter.parked_count() - parked_before);
  }
  else if (act == "DRAW") {
    parked = arbiter.poll_deferred();
  }
  else if (act == "UNREGISTER") {
    arbiter.unregister_session(&debug_viewport_token);
  }
  else {
    parked = arbiter.notify_viewport_active_unregistered();
  }
  Py_END_ALLOW_THREADS;
  return PyLong_FromLong(parked);
}
/* BEVEL: BV-B9-2 end */

static PyObject *debug_flags_update_func(PyObject * /*self*/, PyObject *args)
{
  PyObject *pyscene;
  if (!PyArg_ParseTuple(args, "O" /* `scene` */, &pyscene)) {
    return nullptr;
  }

  blender::Scene *b_scene = static_cast<blender::Scene *>(PyLong_AsVoidPtr(pyscene));

  debug_flags_sync_from_scene(*b_scene);

  debug_flags_set = true;

  Py_RETURN_NONE;
}

static PyObject *debug_flags_reset_func(PyObject * /*self*/, PyObject * /*args*/)
{
  debug_flags_reset();
  if (debug_flags_set) {
    debug_flags_set = false;
  }
  Py_RETURN_NONE;
}

static PyObject *enable_print_stats_func(PyObject * /*self*/, PyObject * /*args*/)
{
  BlenderSession::print_render_stats = true;
  Py_RETURN_NONE;
}

static PyObject *get_device_types_func(PyObject * /*self*/, PyObject * /*args*/)
{
  const vector<DeviceType> device_types = Device::available_types();
  bool has_cuda = false;
  bool has_optix = false;
  bool has_hip = false;
  bool has_metal = false;
  bool has_oneapi = false;
  bool has_hiprt = false;
  for (const DeviceType device_type : device_types) {
    has_cuda |= (device_type == DEVICE_CUDA);
    has_optix |= (device_type == DEVICE_OPTIX);
    has_hip |= (device_type == DEVICE_HIP);
    has_metal |= (device_type == DEVICE_METAL);
    has_oneapi |= (device_type == DEVICE_ONEAPI);
    has_hiprt |= (device_type == DEVICE_HIPRT);
  }
  PyObject *list = PyTuple_New(6);
  PyTuple_SET_ITEM(list, 0, PyBool_FromLong(has_cuda));
  PyTuple_SET_ITEM(list, 1, PyBool_FromLong(has_optix));
  PyTuple_SET_ITEM(list, 2, PyBool_FromLong(has_hip));
  PyTuple_SET_ITEM(list, 3, PyBool_FromLong(has_metal));
  PyTuple_SET_ITEM(list, 4, PyBool_FromLong(has_oneapi));
  PyTuple_SET_ITEM(list, 5, PyBool_FromLong(has_hiprt));
  return list;
}

static PyObject *set_device_override_func(PyObject * /*self*/, PyObject *arg)
{
  PyObject *override_string = PyObject_Str(arg);
  string override = PyUnicode_AsUTF8(override_string);
  Py_DECREF(override_string);

  bool include_cpu = false;
  const string cpu_suffix = "+CPU";
  if (string_endswith(override, cpu_suffix)) {
    include_cpu = true;
    override = override.substr(0, override.length() - cpu_suffix.length());
  }

  if (override == "CPU") {
    BlenderSession::device_override = DEVICE_MASK_CPU;
  }
  else if (override == "CUDA") {
    BlenderSession::device_override = DEVICE_MASK_CUDA;
  }
  else if (override == "OPTIX") {
    BlenderSession::device_override = DEVICE_MASK_OPTIX;
  }
  else if (override == "HIP") {
    BlenderSession::device_override = DEVICE_MASK_HIP;
  }
  else if (override == "METAL") {
    BlenderSession::device_override = DEVICE_MASK_METAL;
  }
  else if (override == "ONEAPI") {
    BlenderSession::device_override = DEVICE_MASK_ONEAPI;
  }
  else {
    LOG_ERROR << override << " is not a valid Cycles device.";
    Py_RETURN_FALSE;
  }

  if (include_cpu) {
    BlenderSession::device_override = (DeviceTypeMask)(BlenderSession::device_override |
                                                       DEVICE_MASK_CPU);
  }

  Py_RETURN_TRUE;
}

static PyObject *maketx_func(PyObject * /*self*/, PyObject *args, PyObject *keywords)
{
  static const char *keyword_list[] = {
      "filepath", "colorspace", "alpha_type", "cache_dir", nullptr};

  const char *filepath = nullptr;
  const char *colorspace = "auto";
  const char *alpha_type_str = "auto";
  const char *cache_dir = "";

  if (!PyArg_ParseTupleAndKeywords(args,
                                   keywords,
                                   "s" /* `filepath` */
                                   "|" /* Optional arguments. */
                                   "s" /* `colorspace` */
                                   "s" /* `alpha_type` */
                                   "s" /* `cache_dir` */,
                                   (char **)keyword_list,
                                   &filepath,
                                   &colorspace,
                                   &alpha_type_str,
                                   &cache_dir))
  {
    return nullptr;
  }

  /* Alpha type. */
  ImageAlphaType alpha_type;
  if (strcmp(alpha_type_str, "straight") == 0) {
    alpha_type = IMAGE_ALPHA_UNASSOCIATED;
  }
  else if (strcmp(alpha_type_str, "premultiplied") == 0) {
    alpha_type = IMAGE_ALPHA_ASSOCIATED;
  }
  else if (strcmp(alpha_type_str, "channel_packed") == 0) {
    alpha_type = IMAGE_ALPHA_CHANNEL_PACKED;
  }
  else if (strcmp(alpha_type_str, "none") == 0) {
    alpha_type = IMAGE_ALPHA_IGNORE;
  }
  else if (strcmp(alpha_type_str, "auto") == 0) {
    alpha_type = IMAGE_ALPHA_AUTO;
  }
  else {
    PyErr_Format(PyExc_ValueError, "Unknown alpha type: %s", alpha_type_str);
    return nullptr;
  }

  /* Colorspace. */
  const ustring colorspace_ustring = (strcmp(colorspace, "auto") == 0) ? u_colorspace_auto :
                                                                         ustring(colorspace);

  /* Resolve output path, and check if tx file is already up to date. */
  string out_filepath;
  ccl::ImageMetaData out_metadata;
  const bool up_to_date = resolve_tx(filepath,
                                     cache_dir,
                                     colorspace_ustring,
                                     alpha_type,
                                     IMAGE_FORMAT_PLAIN,
                                     out_filepath,
                                     out_metadata);

  if (out_filepath.empty()) {
    LOG_ERROR << "Source image not found: " << filepath;
    PyErr_Format(PyExc_RuntimeError, "Source image not found");
    return nullptr;
  }

  /* Generate tx file if needed. */
  if (!up_to_date) {
    bool ok;
    Py_BEGIN_ALLOW_THREADS;
    ok = make_tx(filepath, out_filepath, colorspace_ustring, alpha_type, IMAGE_FORMAT_PLAIN);
    Py_END_ALLOW_THREADS;

    if (!ok) {
      LOG_ERROR << "Failed to generate tx file";
      PyErr_Format(PyExc_RuntimeError, "Failed to generate tx file");
      return nullptr;
    }
  }

  return pyunicode_from_string(out_filepath.c_str());
}

/* BEVEL: Phase 5.2 begin */
/* Lightweight read-only NVRTC availability probe for Scene Check & diagnostics.
 * Never loads NVRTC DLLs (`loaded` stays False unless a cold shader compile has already run). */
static PyObject *bevel_nvrtc_status_func(PyObject * /*self*/, PyObject * /*args*/)
{
  const int driver_version = bevel_cuda_driver_version();
  const bool cuda_available = (driver_version > 0);
  const bool disabled = bevel_cuda_spec_disabled();
  const int nvrtc_version = cuda_available ? bevel_nvrtc_probe_version_lightweight(driver_version) :
                                             0;
  const bool nvrtc_available = (!disabled && nvrtc_version > 0);
  const bool loaded = bevel_nvrtc_is_loaded();
  const string nvrtc_version_str =
      (nvrtc_version > 0) ?
          string_printf("%d.%d", nvrtc_version / 1000, (nvrtc_version % 1000) / 10) :
          string();

  return Py_BuildValue("{s:O,s:i,s:O,s:i,s:s,s:O,s:O}",
                       "cuda_available",
                       cuda_available ? Py_True : Py_False,
                       "driver_version",
                       driver_version,
                       "nvrtc_available",
                       nvrtc_available ? Py_True : Py_False,
                       "nvrtc_version",
                       nvrtc_version,
                       "nvrtc_version_str",
                       nvrtc_version_str.c_str(),
                       "disabled",
                       disabled ? Py_True : Py_False,
                       "loaded",
                       loaded ? Py_True : Py_False);
}
/* BEVEL: Phase 5.2 end */

#ifdef __GNUC__
#  ifdef __clang__
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wcast-function-type"
#  else
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wcast-function-type"
#  endif
#endif

static PyMethodDef methods[] = {
    {"init", init_func, METH_VARARGS, ""},
    {"exit", exit_func, METH_VARARGS, ""},
    {"create", create_func, METH_VARARGS, ""},
    {"free", free_func, METH_O, ""},
    {"render", render_func, METH_VARARGS, ""},
    {"render_frame_finish", render_frame_finish_func, METH_VARARGS, ""},
    {"draw", draw_func, METH_VARARGS, ""},
    {"bake", bake_func, METH_VARARGS, ""},
    {"view_draw", view_draw_func, METH_VARARGS, ""},
    {"view_pause", view_pause_func, METH_VARARGS, ""},
    {"sync", sync_func, METH_VARARGS, ""},
    {"reset", reset_func, METH_VARARGS, ""},
#ifdef WITH_OSL
    {"osl_compile", osl_compile_func, METH_VARARGS, ""},
#endif
    {"available_devices", available_devices_func, METH_VARARGS, ""},
    {"system_info", system_info_func, METH_NOARGS, ""},

    /* Standalone denoising */
    {"denoise", (PyCFunction)denoise_func, METH_VARARGS | METH_KEYWORDS, ""},
    {"merge", (PyCFunction)merge_func, METH_VARARGS | METH_KEYWORDS, ""},
    /* BEVEL: BV-B3-2 begin */
    {"bevel_temporal_stable_files",
     (PyCFunction)bevel_temporal_stable_files_func,
     METH_VARARGS | METH_KEYWORDS,
     ""},
    /* BEVEL: BV-B3-2 end */
    /* BEVEL: BV-B3-3 begin */
    {"bevel_temporal_stage", bevel_temporal_stage_func, METH_VARARGS, ""},
    {"bevel_temporal_status", bevel_temporal_status_func, METH_NOARGS, ""},
    /* BV-B3-7 */
    {"bevel_temporal_manifest_finish", bevel_temporal_manifest_finish_func, METH_VARARGS, ""},
    /* BEVEL: BV-B3-3 end */
    /* BEVEL: BV-B3-6 begin */
    {"bevel_temporal_record_stable_exr", bevel_temporal_record_stable_exr_func, METH_VARARGS, ""},
    /* BEVEL: BV-B3-6 end */
    /* BEVEL: BV-B3-7 begin */
    {"bevel_temporal_record_path", bevel_temporal_record_path_func, METH_VARARGS, ""},
    {"bevel_temporal_record_info", bevel_temporal_record_info_func, METH_VARARGS, ""},
    {"bevel_temporal_cache_missing", bevel_temporal_cache_missing_func, METH_VARARGS, ""},
    /* BEVEL: BV-B3-7 end */
    /* BEVEL: BV-B3-8 begin */
    {"bevel_temporal_accum_arrays", bevel_temporal_accum_arrays_func, METH_VARARGS, ""},
    /* BEVEL: BV-B3-8 end */
    /* BEVEL: BV-B3-9 begin */
    {"bevel_temporal_record_accum", bevel_temporal_record_accum_func, METH_VARARGS, ""},
    {"bevel_temporal_test_fail_denoiser",
     bevel_temporal_test_fail_denoiser_func,
     METH_VARARGS,
     ""},
    /* BEVEL: BV-B3-9 end */
    /* BEVEL: BV-B5-7 begin */
    {"bevel_temporal_overlap_arm", bevel_temporal_overlap_arm_func, METH_VARARGS, ""},
    {"bevel_temporal_overlap_bake_finished",
     bevel_temporal_overlap_bake_finished_func,
     METH_NOARGS,
     ""},
    {"bevel_temporal_overlap_discard", bevel_temporal_overlap_discard_func, METH_NOARGS, ""},
    {"bevel_temporal_overlap_status", bevel_temporal_overlap_status_func, METH_NOARGS, ""},
    {"bevel_temporal_overlap_test", bevel_temporal_overlap_test_func, METH_VARARGS, ""},
    {"bevel_system_memory", bevel_system_memory_func, METH_NOARGS, ""},
    {"bevel_temporal_test_poison_frame",
     bevel_temporal_test_poison_frame_func,
     METH_VARARGS,
     ""},
    /* BEVEL: BV-B5-7 end */
    /* BEVEL: BV-B9-0 begin */
    {"bevel_pipe_settings", bevel_pipe_settings_func, METH_VARARGS, ""},
    /* BEVEL: BV-B9-0 end */
    /* BEVEL: BV-B10-1 begin */
    {"bevel_cutout_status", bevel_cutout_status_func, METH_NOARGS, ""},
    {"bevel_omm_status", bevel_cutout_status_func, METH_NOARGS, ""},
    /* BEVEL: BV-B10-1 end */
    /* BEVEL: BV-B9-2 begin */
    {"bevel_debug_arbiter_viewport_active",
     bevel_debug_arbiter_viewport_active_func,
     METH_VARARGS,
     ""},
    /* BEVEL: BV-B9-2 end */
    /* BEVEL: Phase 5.2 begin */
    {"bevel_nvrtc_status", bevel_nvrtc_status_func, METH_NOARGS, ""},
    /* BEVEL: Phase 5.2 end */

    /* Debugging routines */
    {"debug_flags_update", debug_flags_update_func, METH_VARARGS, ""},
    {"debug_flags_reset", debug_flags_reset_func, METH_NOARGS, ""},

    /* Statistics. */
    {"enable_print_stats", enable_print_stats_func, METH_NOARGS, ""},

    /* Compute Device selection */
    {"get_device_types", get_device_types_func, METH_VARARGS, ""},
    {"set_device_override", set_device_override_func, METH_O, ""},

    /* Texture cache */
    {"maketx", (PyCFunction)maketx_func, METH_VARARGS | METH_KEYWORDS, ""},

    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  ifdef __clang__
#    pragma clang diagnostic pop
#  else
#    pragma GCC diagnostic pop
#  endif
#endif

static struct PyModuleDef module = {
    /*m_base*/ PyModuleDef_HEAD_INIT,
    /*m_name*/ "_cycles",
    /*m_doc*/ "Blender cycles render integration",
    /*m_size*/ -1,
    /*m_methods*/ methods,
    /*m_slots*/ nullptr,
    /*m_traverse*/ nullptr,
    /*m_clear*/ nullptr,
    /*m_free*/ nullptr,
};

CCL_NAMESPACE_END

void *blender::CCL_python_module_init()
{
  PyObject *mod = PyModule_Create(&ccl::module);

#ifdef WITH_OSL
  /* TODO(sergey): This gives us library we've been linking against.
   *               In theory with dynamic OSL library it might not be
   *               accurate, but there's nothing in OSL API which we
   *               might use to get version in runtime.
   */
  const int curversion = OSL_LIBRARY_VERSION_CODE;
  PyModule_AddObjectRef(mod, "with_osl", Py_True);
  PyModule_AddObject(
      mod,
      "osl_version",
      Py_BuildValue("(iii)", curversion / 10000, (curversion / 100) % 100, curversion % 100));
  PyModule_AddObject(
      mod,
      "osl_version_string",
      PyUnicode_FromFormat(
          "%2d, %2d, %2d", curversion / 10000, (curversion / 100) % 100, curversion % 100));
#else
  PyModule_AddObjectRef(mod, "with_osl", Py_False);
  PyModule_AddStringConstant(mod, "osl_version", "unknown");
  PyModule_AddStringConstant(mod, "osl_version_string", "unknown");
#endif

  if (ccl::guiding_supported()) {
    PyModule_AddObjectRef(mod, "with_path_guiding", Py_True);
  }
  else {
    PyModule_AddObjectRef(mod, "with_path_guiding", Py_False);
  }

#ifdef WITH_EMBREE
  PyModule_AddObjectRef(mod, "with_embree", Py_True);
#else  /* WITH_EMBREE */
  PyModule_AddObjectRef(mod, "with_embree", Py_False);
#endif /* WITH_EMBREE */

#ifdef WITH_EMBREE_GPU
  PyModule_AddObjectRef(mod, "with_embree_gpu", Py_True);
#else  /* WITH_EMBREE_GPU */
  PyModule_AddObjectRef(mod, "with_embree_gpu", Py_False);
#endif /* WITH_EMBREE_GPU */

  if (ccl::openimagedenoise_supported()) {
    PyModule_AddObjectRef(mod, "with_openimagedenoise", Py_True);
  }
  else {
    PyModule_AddObjectRef(mod, "with_openimagedenoise", Py_False);
  }

#ifdef WITH_DLSS
  PyModule_AddObjectRef(mod, "with_dlss", Py_True);
#else
  PyModule_AddObjectRef(mod, "with_dlss", Py_False);
#endif

/* BEVEL: BV-DN05 begin */
#ifdef WITH_METAL
  PyModule_AddObjectRef(mod, "with_metalfx", Py_True);
#else
  PyModule_AddObjectRef(mod, "with_metalfx", Py_False);
#endif
/* BEVEL: BV-DN05 end */

#ifdef WITH_CYCLES_DEBUG
  PyModule_AddObjectRef(mod, "with_debug", Py_True);
#else  /* WITH_CYCLES_DEBUG */
  PyModule_AddObjectRef(mod, "with_debug", Py_False);
#endif /* WITH_CYCLES_DEBUG */

  return (void *)mod;
}
