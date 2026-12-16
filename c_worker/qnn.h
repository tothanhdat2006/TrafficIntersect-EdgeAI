/* Small QNN DLC adapter using the installed Qualcomm SDK headers.
 * The application-facing buffers are float32. Quantized graph I/O uses
 * its declared scale/offset; unsupported encodings fail explicitly.
 */
#ifndef TRAFFIC_QNN_H
#define TRAFFIC_QNN_H

#include <dlfcn.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"

#define OK(call) do { Qnn_ErrorHandle_t e_ = (call); if (e_ != QNN_SUCCESS) { \
  fprintf(stderr, "QNN %s failed: %llu\n", #call, (unsigned long long)e_); exit(2); } } while (0)
#define FIELD(t, f) ((t)->version == QNN_TENSOR_VERSION_1 ? (t)->v1.f : (t)->v2.f)

typedef struct {
  QNN_INTERFACE_VER_TYPE q;
  QNN_SYSTEM_INTERFACE_VER_TYPE s;
  Qnn_BackendHandle_t backend;
  Qnn_DeviceHandle_t device;
  Qnn_ContextHandle_t context;
  Qnn_GraphHandle_t g;
  Qnn_LogHandle_t log;
  QnnSystemDlc_Handle_t dlc;
  QnnSystemContext_GraphInfo_t *graphs;
  Qnn_Tensor_t in, *out;
  uint32_t n_out;
  void *backend_lib, *system_lib;
} Model;

static void die(const char *message) { fprintf(stderr, "%s\n", message); exit(2); }

static Qnn_ClientBuffer_t *client_buffer(Qnn_Tensor_t *t) {
  return t->version == QNN_TENSOR_VERSION_1 ? &t->v1.clientBuf : &t->v2.clientBuf;
}

static size_t num_elements(const Qnn_Tensor_t *t) {
  size_t count = 1;
  for (uint32_t i = 0; i < FIELD(t, rank); ++i) count *= FIELD(t, dimensions)[i];
  return count;
}

static size_t element_bytes(Qnn_DataType_t type) {
  switch (type) {
    case QNN_DATATYPE_FLOAT_32: return 4;
    case QNN_DATATYPE_UFIXED_POINT_16: case QNN_DATATYPE_SFIXED_POINT_16: return 2;
    case QNN_DATATYPE_UFIXED_POINT_8: case QNN_DATATYPE_SFIXED_POINT_8: return 1;
    default: die("Unsupported graph I/O data type"); return 0;
  }
}

static void allocate_tensor(Qnn_Tensor_t *t) {
  size_t bytes = num_elements(t) * element_bytes(FIELD(t, dataType));
  if (bytes > UINT32_MAX) die("Tensor buffer too large");
  if (t->version == QNN_TENSOR_VERSION_1) t->v1.memType = QNN_TENSORMEMTYPE_RAW;
  else if (t->version == QNN_TENSOR_VERSION_2) t->v2.memType = QNN_TENSORMEMTYPE_RAW;
  else die("Unsupported tensor version");
  client_buffer(t)->data = calloc(1, bytes);
  client_buffer(t)->dataSize = (uint32_t)bytes;
  if (!client_buffer(t)->data) die("Cannot allocate tensor");
  fprintf(stderr, "tensor %s dtype=%x shape=", FIELD(t, name), FIELD(t, dataType));
  for (uint32_t i = 0; i < FIELD(t, rank); ++i) fprintf(stderr, "%u,", FIELD(t, dimensions)[i]);
  fprintf(stderr, "\n");
}

static void log_callback(const char *format, QnnLog_Level_t level, uint64_t timestamp, va_list args) {
  (void)level; (void)timestamp; vfprintf(stderr, format, args);
}

static void *load_library(const char *name) {
  void *handle = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
  if (!handle) { fprintf(stderr, "%s: %s\n", name, dlerror()); exit(2); }
  return handle;
}

static void model_open(Model *m, const char *path) {
  memset(m, 0, sizeof(*m));
  const char *backend_name = getenv("QNN_BACKEND_LIB");
  m->backend_lib = load_library(backend_name ? backend_name : "libQnnHtp.so");
  m->system_lib = load_library("libQnnSystem.so");
  typedef Qnn_ErrorHandle_t (*GetProviders)(const QnnInterface_t ***, uint32_t *);
  typedef Qnn_ErrorHandle_t (*GetSystemProviders)(const QnnSystemInterface_t ***, uint32_t *);
  GetProviders get = (GetProviders)dlsym(m->backend_lib, "QnnInterface_getProviders");
  GetSystemProviders get_system = (GetSystemProviders)dlsym(m->system_lib, "QnnSystemInterface_getProviders");
  if (!get || !get_system) die("QNN interface provider missing");
  const QnnInterface_t **providers; const QnnSystemInterface_t **systems;
  uint32_t count = 0, system_count = 0;
  OK(get(&providers, &count)); OK(get_system(&systems, &system_count));
  const QnnInterface_t *provider = NULL;
  for (uint32_t i = 0; i < count; ++i)
    if (providers[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR &&
        providers[i]->apiVersion.coreApiVersion.minor >= QNN_API_VERSION_MINOR) { provider = providers[i]; break; }
  if (!provider || !system_count) die("Installed QNN libraries and headers are incompatible");
  m->q = provider->QNN_INTERFACE_VER_NAME;
  m->s = systems[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
  if (!m->s.systemDlcCreateFromFile || !m->s.systemDlcComposeGraphs) die("QNN runtime has no DLC loader");
  OK(m->q.logCreate(log_callback, QNN_LOG_LEVEL_ERROR, &m->log));
  OK(m->q.backendCreate(m->log, NULL, &m->backend));
  OK(m->q.deviceCreate(m->log, NULL, &m->device));
  OK(m->q.contextCreate(m->backend, m->device, NULL, &m->context));
  OK(m->s.systemDlcCreateFromFile(NULL, path, &m->dlc));
  uint32_t num_graphs = 0;
  OK(m->s.systemDlcComposeGraphs(m->dlc, NULL, 0, m->backend, m->context, *provider,
                                QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1, &m->graphs, &num_graphs));
  if (num_graphs != 1 || m->graphs[0].version != QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1)
    die("Worker requires one V1 graph-info entry");
  QnnSystemContext_GraphInfoV1_t *info = &m->graphs[0].graphInfoV1;
  if (info->numGraphInputs != 1 || !info->numGraphOutputs) die("Worker requires one input and at least one output");
  OK(m->q.graphRetrieve(m->context, info->graphName, &m->g));
  OK(m->q.graphFinalize(m->g, NULL, NULL));
  m->in = info->graphInputs[0];
  m->n_out = info->numGraphOutputs;
  m->out = malloc(m->n_out * sizeof(*m->out));
  if (!m->out) die("Cannot allocate output metadata");
  memcpy(m->out, info->graphOutputs, m->n_out * sizeof(*m->out));
  allocate_tensor(&m->in);
  for (uint32_t i = 0; i < m->n_out; ++i) allocate_tensor(&m->out[i]);
}

static Qnn_ScaleOffset_t encoding(const Qnn_Tensor_t *t) {
  Qnn_QuantizeParams_t p = FIELD(t, quantizeParams);
  if (p.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET || p.scaleOffsetEncoding.scale <= 0)
    die("Unsupported graph I/O quantization encoding");
  return p.scaleOffsetEncoding;
}

static void model_input(Model *m, const float *values) {
  Qnn_Tensor_t *t = &m->in;
  size_t n = num_elements(t);
  void *buffer = client_buffer(t)->data;
  Qnn_DataType_t type = FIELD(t, dataType);
  if (type == QNN_DATATYPE_FLOAT_32) { memcpy(buffer, values, n * 4); return; }
  Qnn_ScaleOffset_t p = encoding(t);
  for (size_t i = 0; i < n; ++i) {
    double v = nearbyint((double)values[i] / p.scale) - p.offset;
    switch (type) {
      case QNN_DATATYPE_UFIXED_POINT_16: ((uint16_t *)buffer)[i] = (uint16_t)fmin(65535, fmax(0, v)); break;
      case QNN_DATATYPE_SFIXED_POINT_16: ((int16_t *)buffer)[i] = (int16_t)fmin(32767, fmax(-32768, v)); break;
      case QNN_DATATYPE_UFIXED_POINT_8: ((uint8_t *)buffer)[i] = (uint8_t)fmin(255, fmax(0, v)); break;
      case QNN_DATATYPE_SFIXED_POINT_8: ((int8_t *)buffer)[i] = (int8_t)fmin(127, fmax(-128, v)); break;
      default: die("Unsupported input type");
    }
  }
}

static void model_output(Model *m, int index, float *values) {
  Qnn_Tensor_t *t = &m->out[index];
  size_t n = num_elements(t);
  void *buffer = client_buffer(t)->data;
  Qnn_DataType_t type = FIELD(t, dataType);
  if (type == QNN_DATATYPE_FLOAT_32) { memcpy(values, buffer, n * 4); return; }
  Qnn_ScaleOffset_t p = encoding(t);
  for (size_t i = 0; i < n; ++i) {
    int32_t v = 0;
    switch (type) {
      case QNN_DATATYPE_UFIXED_POINT_16: v = ((uint16_t *)buffer)[i]; break;
      case QNN_DATATYPE_SFIXED_POINT_16: v = ((int16_t *)buffer)[i]; break;
      case QNN_DATATYPE_UFIXED_POINT_8: v = ((uint8_t *)buffer)[i]; break;
      case QNN_DATATYPE_SFIXED_POINT_8: v = ((int8_t *)buffer)[i]; break;
      default: die("Unsupported output type");
    }
    values[i] = (v + p.offset) * p.scale;
  }
}

static void model_close(Model *m) {
  free(client_buffer(&m->in)->data);
  for (uint32_t i = 0; i < m->n_out; ++i) free(client_buffer(&m->out[i])->data);
  free(m->out);
  OK(m->q.contextFree(m->context, NULL));
  OK(m->s.systemDlcFree(m->dlc));
  free(m->graphs);
  OK(m->q.deviceFree(m->device));
  OK(m->q.backendFree(m->backend));
  OK(m->q.logFree(m->log));
  dlclose(m->system_lib); dlclose(m->backend_lib);
}
#endif
