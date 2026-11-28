#ifndef DIGIT_PREPROCESS_H
#define DIGIT_PREPROCESS_H

#include <stdint.h>

#define MNIST_SIZE       28
#define MNIST_BOX        20   /* la cifra MNIST occupa un box 20x20 dentro 28x28 */

/* Canvas interno a bassa risoluzione su cui si disegna (1 pixel = CANVAS_SCALE pixel schermo) */
#define CANVAS_SIZE      220
#define CANVAS_SCALE     2
#define BRUSH_RADIUS     8    /* raggio del pennello in pixel canvas (~16 px sullo schermo) */

extern uint8_t canvas[CANVAS_SIZE][CANVAS_SIZE];

void canvas_clear(void);
/* Disegna un tratto spesso dal punto (x0,y0) a (x1,y1), coordinate canvas */
void canvas_stroke(int x0, int y0, int x1, int y1);
/* 1 se sul canvas c'e' qualcosa */
int  canvas_is_empty(void);

/* Converte il canvas in un'immagine 28x28 stile MNIST (sfondo 0, tratto 255):
   ritaglio sul bounding box -> ridimensionamento a 20x20 mantenendo le proporzioni
   (media sulle aree = antialiasing) -> centratura sul baricentro in 28x28.
   Ritorna 0 se ok, -1 se il canvas e' vuoto. */
int  digit_preprocess(uint8_t out[MNIST_SIZE * MNIST_SIZE]);

#endif /* DIGIT_PREPROCESS_H */
