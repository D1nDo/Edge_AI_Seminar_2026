/*
 * Pre-processing del disegno touch -> input 28x28 della CNN.
 * Replica la normalizzazione del dataset MNIST originale.
 * Codice C puro, senza dipendenze HAL (compilabile anche su PC per i test).
 */
#include <string.h>
#include "digit_preprocess.h"

uint8_t canvas[CANVAS_SIZE][CANVAS_SIZE];

void canvas_clear(void)
{
  memset(canvas, 0, sizeof(canvas));
}

static void stamp_disc(int cx, int cy)
{
  const int r = BRUSH_RADIUS;
  for (int dy = -r; dy <= r; dy++)
  {
    int y = cy + dy;
    if (y < 0 || y >= CANVAS_SIZE) continue;
    for (int dx = -r; dx <= r; dx++)
    {
      int x = cx + dx;
      if (x < 0 || x >= CANVAS_SIZE) continue;
      if (dx * dx + dy * dy <= r * r) canvas[y][x] = 255;
    }
  }
}

void canvas_stroke(int x0, int y0, int x1, int y1)
{
  int dx = x1 - x0, dy = y1 - y0;
  int adx = dx < 0 ? -dx : dx, ady = dy < 0 ? -dy : dy;
  int steps = adx > ady ? adx : ady;
  if (steps == 0)
  {
    stamp_disc(x0, y0);
    return;
  }
  for (int i = 0; i <= steps; i++)
    stamp_disc(x0 + (dx * i) / steps, y0 + (dy * i) / steps);
}

int canvas_is_empty(void)
{
  for (int y = 0; y < CANVAS_SIZE; y++)
    for (int x = 0; x < CANVAS_SIZE; x++)
      if (canvas[y][x]) return 0;
  return 1;
}

int digit_preprocess(uint8_t out[MNIST_SIZE * MNIST_SIZE])
{
  int x_min = CANVAS_SIZE, x_max = -1, y_min = CANVAS_SIZE, y_max = -1;

  /* 1) bounding box del tratto */
  for (int y = 0; y < CANVAS_SIZE; y++)
    for (int x = 0; x < CANVAS_SIZE; x++)
      if (canvas[y][x])
      {
        if (x < x_min) x_min = x;
        if (x > x_max) x_max = x;
        if (y < y_min) y_min = y;
        if (y > y_max) y_max = y;
      }
  if (x_max < 0) return -1;

  int bw = x_max - x_min + 1;
  int bh = y_max - y_min + 1;
  int side = bw > bh ? bw : bh;

  /* 2) ridimensiona il lato maggiore a MNIST_BOX (area averaging) */
  float scale = (float)MNIST_BOX / (float)side;
  int rw = (int)(bw * scale + 0.5f); if (rw < 1) rw = 1; if (rw > MNIST_BOX) rw = MNIST_BOX;
  int rh = (int)(bh * scale + 0.5f); if (rh < 1) rh = 1; if (rh > MNIST_BOX) rh = MNIST_BOX;

  float small[MNIST_BOX][MNIST_BOX];
  float inv = (float)side / (float)MNIST_BOX; /* pixel canvas per pixel di uscita */
  for (int oy = 0; oy < rh; oy++)
  {
    float sy0 = y_min + oy * inv, sy1 = sy0 + inv;
    for (int ox = 0; ox < rw; ox++)
    {
      float sx0 = x_min + ox * inv, sx1 = sx0 + inv;
      float acc = 0.0f, area = 0.0f;
      for (int y = (int)sy0; y < (int)(sy1 + 0.999f) && y < CANVAS_SIZE; y++)
      {
        float wy = (y + 1 < sy1 ? y + 1 : sy1) - (y > sy0 ? y : sy0);
        if (wy <= 0.0f) continue;
        for (int x = (int)sx0; x < (int)(sx1 + 0.999f) && x < CANVAS_SIZE; x++)
        {
          float wx = (x + 1 < sx1 ? x + 1 : sx1) - (x > sx0 ? x : sx0);
          if (wx <= 0.0f) continue;
          acc  += wx * wy * canvas[y][x];
          area += wx * wy;
        }
      }
      small[oy][ox] = area > 0.0f ? acc / area : 0.0f;
    }
  }

  /* 3) baricentro dell'immagine ridotta -> centratura in 28x28 */
  float m = 0.0f, mx = 0.0f, my = 0.0f;
  for (int y = 0; y < rh; y++)
    for (int x = 0; x < rw; x++)
    {
      m  += small[y][x];
      mx += small[y][x] * x;
      my += small[y][x] * y;
    }
  float cx = (m > 0.0f) ? mx / m : rw / 2.0f;
  float cy = (m > 0.0f) ? my / m : rh / 2.0f;

  int off_x = (int)(MNIST_SIZE / 2.0f - cx + 0.5f);
  int off_y = (int)(MNIST_SIZE / 2.0f - cy + 0.5f);
  /* il box non deve uscire dall'immagine */
  if (off_x < 0) off_x = 0;
  if (off_y < 0) off_y = 0;
  if (off_x + rw > MNIST_SIZE) off_x = MNIST_SIZE - rw;
  if (off_y + rh > MNIST_SIZE) off_y = MNIST_SIZE - rh;

  memset(out, 0, MNIST_SIZE * MNIST_SIZE);
  for (int y = 0; y < rh; y++)
    for (int x = 0; x < rw; x++)
    {
      float v = small[y][x];
      out[(off_y + y) * MNIST_SIZE + (off_x + x)] = (uint8_t)(v > 255.0f ? 255 : (v + 0.5f));
    }
  return 0;
}
