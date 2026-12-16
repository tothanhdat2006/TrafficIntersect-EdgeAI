/* Persistent C-QNN NPU worker for real-time streaming on Arduino VENTUNO Q.
 * Protocol:
 *   stdin:  raw float32[in_elems] per frame
 *   stdout: uint32 n_out, then for each output: uint32 elems, float32[elems]
 *   startup handshake on stdout: uint32 in_elems (after model_open succeeds)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "qnn.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "Usage: %s <model.dlc>\n", argv[0]);
    return 1;
  }
  /* SDK diagnostics must never enter the binary protocol stream. */
  FILE* protocol = fdopen(dup(STDOUT_FILENO), "wb");
  if (!protocol || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 2;

  Model m;
  model_open(&m, argv[1]);

  uint32_t in_elems = (uint32_t)num_elements(&m.in);
  fwrite(&in_elems, sizeof(uint32_t), 1, protocol);
  fflush(protocol);

  float* in_buf = (float*)malloc((size_t)in_elems * sizeof(float));
  size_t max_out = 0;
  for (int i = 0; i < m.n_out; i++) {
    size_t ne = num_elements(&m.out[i]);
    if (ne > max_out) max_out = ne;
  }
  float* out_buf = (float*)malloc(max_out * sizeof(float));

  while (fread(in_buf, sizeof(float), in_elems, stdin) == in_elems) {
    model_input(&m, in_buf);
    OK(m.q.graphExecute(m.g, &m.in, 1, m.out, m.n_out, NULL, NULL));

    uint32_t n_out = (uint32_t)m.n_out;
    fwrite(&n_out, sizeof(uint32_t), 1, protocol);
    for (int i = 0; i < m.n_out; i++) {
      uint32_t ne = (uint32_t)num_elements(&m.out[i]);
      model_output(&m, i, out_buf);
      fwrite(&ne, sizeof(uint32_t), 1, protocol);
      fwrite(out_buf, sizeof(float), ne, protocol);
    }
    fflush(protocol);
  }

  free(in_buf);
  free(out_buf);
  model_close(&m);
  fclose(protocol);
  return 0;
}
