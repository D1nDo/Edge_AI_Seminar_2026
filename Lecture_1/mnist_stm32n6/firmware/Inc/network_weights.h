#ifndef NETWORK_WEIGHTS_H
#define NETWORK_WEIGHTS_H

#include <stdint.h>

/* Un blocco di pesi da copiare nella RAM dell'NPU prima dell'inferenza */
typedef struct {
  const char    *mem_name;
  uint32_t       dst_addr;
  const uint8_t *data;
  uint32_t       size;
} network_weights_blob_t;

extern const network_weights_blob_t network_weights_blobs[];
extern const uint32_t network_weights_blobs_count;

#endif /* NETWORK_WEIGHTS_H */
