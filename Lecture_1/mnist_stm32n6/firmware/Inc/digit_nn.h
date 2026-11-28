#ifndef DIGIT_NN_H
#define DIGIT_NN_H

#include <stdint.h>

#define NN_CLASSES 10

/* Dove viene eseguita la rete: stesso modello INT8, due implementazioni */
typedef enum {
  NN_BACKEND_CPU = 0,   /* kernel software ST Edge AI sul Cortex-M55 */
  NN_BACKEND_NPU = 1,   /* acceleratore hardware Neural-ART */
  NN_BACKENDS
} nn_backend_t;

/* Copia i pesi nella RAM dell'NPU e inizializza le due reti (NPU e CPU).
   Ritorna 0 se ok. */
int nn_init(void);

/* Esegue la CNN su un'immagine 28x28 uint8 (sfondo 0, tratto 255) sul backend scelto.
   probs: 10 probabilita' softmax. time_us: durata dell'inferenza in microsecondi.
   Ritorna la cifra riconosciuta (0..9) o -1. */
int nn_classify(nn_backend_t backend, const uint8_t img[28 * 28], float probs[NN_CLASSES],
                uint32_t *time_us);

#endif /* DIGIT_NN_H */
