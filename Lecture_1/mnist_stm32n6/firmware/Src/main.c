/*
 * MNIST_STM32 - riconoscimento di cifre disegnate sul touch screen
 * Board: STM32N6570-DK  (Cortex-M55 @ 600 MHz + NPU Neural-ART)
 *
 * Flusso:
 *   touch (GT911) -> tratto spesso su canvas 220x220 -> pre-processing stile MNIST
 *   -> immagine 28x28 uint8 -> scelta CPU / NPU -> CNN INT8 -> cifra + probabilita'
 *   + tempo di inferenza sul display
 *
 * ~0.7 s dopo aver sollevato il dito (cosi' si possono fare cifre a piu' tratti,
 * es. 4 o 7) compare l'immagine 28x28 e si sceglie con i tasti CPU / NPU dove
 * eseguire la rete. Premendo poi l'altro tasto la stessa immagine viene rieseguita
 * sull'altro backend e i due tempi vengono messi a confronto.
 * Il tasto CANCELLA pulisce.
 */
#include <stdio.h>
#include <string.h>

#include "main.h"
#include "digit_preprocess.h"
#include "digit_nn.h"
#include "test_samples.h"

/* ---------------------------------------------------------------- Layout UI */
#define SCREEN_W            800
#define SCREEN_H            480

#define CANVAS_X0        20                              /* area di disegno sullo schermo */
#define CANVAS_Y0        20
#define CANVAS_PX        (CANVAS_SIZE * CANVAS_SCALE)    /* 440 x 440 */

#define PANEL_X          480                             /* pannello a destra */
#define PREVIEW_X        PANEL_X
#define PREVIEW_Y        34
#define PREVIEW_SCALE    4                               /* 28x28 -> 112x112 */
#define DIGIT_X          620
#define DIGIT_Y          30
#define DIGIT_SCALE      5                               /* Font24 17x24 -> 85x120 */
#define BARS_Y           166
#define BARS_ROW         16
#define BAR_X            (PANEL_X + 20)
#define BAR_W_MAX        200
#define STATUS_Y         (BARS_Y + NN_CLASSES * BARS_ROW + 4)
#define TIMES_Y          350                             /* confronto tempi CPU / NPU */
#define TIMES_ROW        18
#define TBAR_X           (PANEL_X + 40)
#define TBAR_W_MAX       150
#define TTXT_X           (TBAR_X + TBAR_W_MAX + 10)
#define BTN_Y            412
#define BTN_H            60
#define BTN_CPU_X        PANEL_X
#define BTN_NPU_X        (PANEL_X + 110)
#define BTN_RUN_W        100
#define BTN_CLR_X        (PANEL_X + 220)
#define BTN_CLR_W        90

#define INFER_DELAY_MS   700

#define COL_BG           UTIL_LCD_COLOR_WHITE
#define COL_CANVAS       UTIL_LCD_COLOR_BLACK
#define COL_TEXT         UTIL_LCD_COLOR_DARKBLUE
#define COL_BAR          UTIL_LCD_COLOR_BLUE
#define COL_BAR_BEST     UTIL_LCD_COLOR_GREEN
#define COL_BTN          UTIL_LCD_COLOR_RED
#define COL_BTN_OFF      UTIL_LCD_COLOR_GRAY
#define COL_CPU          UTIL_LCD_COLOR_ORANGE
#define COL_NPU          UTIL_LCD_COLOR_DARKGREEN

static uint16_t *const fb = (uint16_t *)LCD_LAYER_0_ADDRESS;   /* RGB565 */

static const char *const backend_name[NN_BACKENDS] = { "CPU", "NPU" };
static const uint32_t backend_color[NN_BACKENDS] = { COL_CPU, COL_NPU };
static const uint32_t backend_btn_x[NN_BACKENDS] = { BTN_CPU_X, BTN_NPU_X };

/* Stato della cifra corrente: immagine 28x28 e tempi gia' misurati su di essa */
static uint8_t  img[28 * 28];
static int      img_valid;                  /* img corrisponde a cio' che c'e' sul canvas */
static int      time_valid[NN_BACKENDS];
static uint32_t time_us[NN_BACKENDS];

static void SystemClock_Config(void);
static void System_RAM_Enable(void);
static void RIF_Config(void);
static void NPU_Config(void);
static void COM_Init(void);

/* ------------------------------------------------------------ Disegno UI */
static inline uint16_t gray565(uint8_t g)
{
  return (uint16_t)(((g >> 3) << 11) | ((g >> 2) << 5) | (g >> 3));
}

/* Ricopia sullo schermo la porzione [cx0..cx1]x[cy0..cy1] del canvas */
static void canvas_blit(int cx0, int cy0, int cx1, int cy1)
{
  if (cx0 < 0) cx0 = 0;
  if (cy0 < 0) cy0 = 0;
  if (cx1 >= CANVAS_SIZE) cx1 = CANVAS_SIZE - 1;
  if (cy1 >= CANVAS_SIZE) cy1 = CANVAS_SIZE - 1;
  for (int cy = cy0; cy <= cy1; cy++)
    for (int cx = cx0; cx <= cx1; cx++)
    {
      uint16_t c = canvas[cy][cx] ? 0xFFFF : 0x0000;
      int sx = CANVAS_X0 + cx * CANVAS_SCALE, sy = CANVAS_Y0 + cy * CANVAS_SCALE;
      for (int k = 0; k < CANVAS_SCALE; k++)
        for (int j = 0; j < CANVAS_SCALE; j++)
          fb[(sy + k) * SCREEN_W + sx + j] = c;
    }
}

static void draw_preview(const uint8_t img[28 * 28])
{
  for (int y = 0; y < 28; y++)
    for (int x = 0; x < 28; x++)
    {
      uint16_t c = gray565(img ? img[y * 28 + x] : 0);
      for (int k = 0; k < PREVIEW_SCALE; k++)
        for (int j = 0; j < PREVIEW_SCALE; j++)
          fb[(PREVIEW_Y + y * PREVIEW_SCALE + k) * SCREEN_W + PREVIEW_X + x * PREVIEW_SCALE + j] = c;
    }
}

/* Carattere di Font24 ingrandito DIGIT_SCALE volte */
static void draw_big_char(uint32_t x, uint32_t y, char ch, uint32_t color)
{
  const sFONT *f = &Font24;
  const uint32_t bpr = (f->Width + 7U) / 8U;
  const uint8_t *glyph = &f->table[(uint32_t)(ch - ' ') * f->Height * bpr];
  const uint32_t offset = 8U * bpr - f->Width;

  UTIL_LCD_FillRect(x, y, f->Width * DIGIT_SCALE, f->Height * DIGIT_SCALE, COL_BG);
  for (uint32_t r = 0; r < f->Height; r++)
  {
    const uint8_t *p = glyph + r * bpr;
    uint32_t line = (bpr == 1) ? p[0] : (bpr == 2) ? ((p[0] << 8) | p[1])
                                                   : ((p[0] << 16) | (p[1] << 8) | p[2]);
    for (uint32_t c = 0; c < f->Width; c++)
      if (line & (1UL << (f->Width - c + offset - 1U)))
        UTIL_LCD_FillRect(x + c * DIGIT_SCALE, y + r * DIGIT_SCALE, DIGIT_SCALE, DIGIT_SCALE, color);
  }
}

static void draw_bars(const float *probs, int best)
{
  char txt[16];
  UTIL_LCD_SetFont(&Font12);
  UTIL_LCD_SetBackColor(COL_BG);
  for (int i = 0; i < NN_CLASSES; i++)
  {
    uint32_t y = BARS_Y + i * BARS_ROW;
    UTIL_LCD_FillRect(PANEL_X, y, SCREEN_W - PANEL_X, BARS_ROW - 2, COL_BG);
    UTIL_LCD_SetTextColor(COL_TEXT);
    snprintf(txt, sizeof(txt), "%d", i);
    UTIL_LCD_DisplayStringAt(PANEL_X + 5, y + 1, (uint8_t *)txt, LEFT_MODE);
    if (probs)
    {
      uint32_t w = (uint32_t)(probs[i] * BAR_W_MAX + 0.5f);
      if (w) UTIL_LCD_FillRect(BAR_X, y + 2, w, BARS_ROW - 6, i == best ? COL_BAR_BEST : COL_BAR);
      snprintf(txt, sizeof(txt), "%3d%%", (int)(probs[i] * 100.0f + 0.5f));
      UTIL_LCD_DisplayStringAt(BAR_X + BAR_W_MAX + 8, y + 1, (uint8_t *)txt, LEFT_MODE);
    }
  }
}

static void draw_status(const char *msg)
{
  UTIL_LCD_FillRect(PANEL_X, STATUS_Y, SCREEN_W - PANEL_X, 16, COL_BG);
  UTIL_LCD_SetFont(&Font12);
  UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_DARKGRAY);
  UTIL_LCD_SetBackColor(COL_BG);
  UTIL_LCD_DisplayStringAt(PANEL_X, STATUS_Y + 2, (uint8_t *)msg, LEFT_MODE);
}

static void draw_button(uint32_t x, uint32_t w, uint32_t color, const char *label, sFONT *font)
{
  UTIL_LCD_FillRect(x, BTN_Y, w, BTN_H, color);
  UTIL_LCD_SetFont(font);
  UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_WHITE);
  UTIL_LCD_SetBackColor(color);
  UTIL_LCD_DisplayStringAt(x + (w - strlen(label) * font->Width) / 2, BTN_Y + (BTN_H - font->Height) / 2,
                           (uint8_t *)label, LEFT_MODE);
}

/* Tasti CPU / NPU: grigi finche' non c'e' una cifra da riconoscere */
static void draw_run_buttons(int enabled)
{
  for (int b = 0; b < NN_BACKENDS; b++)
    draw_button(backend_btn_x[b], BTN_RUN_W, enabled ? backend_color[b] : COL_BTN_OFF,
                backend_name[b], &Font24);
}

/* Tempi di inferenza misurati sulla cifra corrente: una barra per backend
   (in scala fra loro) e, quando ci sono entrambi, di quanto e' piu' veloce il migliore */
static void draw_times(void)
{
  char txt[40];
  uint32_t tmax = 1;

  for (int b = 0; b < NN_BACKENDS; b++)
    if (time_valid[b] && time_us[b] > tmax) tmax = time_us[b];

  UTIL_LCD_FillRect(PANEL_X, TIMES_Y, SCREEN_W - PANEL_X, BTN_Y - TIMES_Y - 4, COL_BG);
  UTIL_LCD_SetBackColor(COL_BG);
  UTIL_LCD_SetTextColor(COL_TEXT);
  UTIL_LCD_SetFont(&Font16);
  for (int b = 0; b < NN_BACKENDS; b++)
  {
    uint32_t y = TIMES_Y + b * TIMES_ROW;
    UTIL_LCD_DisplayStringAt(PANEL_X, y, (uint8_t *)backend_name[b], LEFT_MODE);
    if (time_valid[b])
    {
      uint32_t w = (uint32_t)(((uint64_t)time_us[b] * TBAR_W_MAX) / tmax);
      UTIL_LCD_FillRect(TBAR_X, y + 2, w < 3 ? 3 : w, 12, backend_color[b]);
      snprintf(txt, sizeof(txt), "%lu.%02lu ms", (unsigned long)(time_us[b] / 1000U),
               (unsigned long)((time_us[b] % 1000U) / 10U));
    }
    else
      snprintf(txt, sizeof(txt), "--");
    UTIL_LCD_DisplayStringAt(TTXT_X, y, (uint8_t *)txt, LEFT_MODE);
  }

  uint32_t y = TIMES_Y + NN_BACKENDS * TIMES_ROW + 2;
  if (time_valid[NN_BACKEND_CPU] && time_valid[NN_BACKEND_NPU])
  {
    int fast = time_us[NN_BACKEND_NPU] <= time_us[NN_BACKEND_CPU] ? NN_BACKEND_NPU : NN_BACKEND_CPU;
    uint32_t tf = time_us[fast] ? time_us[fast] : 1, ts = time_us[!fast];
    uint32_t x10 = (uint32_t)(((uint64_t)ts * 10U + tf / 2U) / tf);
    snprintf(txt, sizeof(txt), "%s %lu.%lux piu' veloce", backend_name[fast],
             (unsigned long)(x10 / 10U), (unsigned long)(x10 % 10U));
    UTIL_LCD_SetTextColor(backend_color[fast]);
    UTIL_LCD_DisplayStringAt(PANEL_X, y, (uint8_t *)txt, LEFT_MODE);
  }
  else if (time_valid[NN_BACKEND_CPU] || time_valid[NN_BACKEND_NPU])
  {
    snprintf(txt, sizeof(txt), "Premi %s per confrontare i tempi",
             backend_name[time_valid[NN_BACKEND_CPU] ? NN_BACKEND_NPU : NN_BACKEND_CPU]);
    UTIL_LCD_SetFont(&Font12);
    UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_DARKGRAY);
    UTIL_LCD_DisplayStringAt(PANEL_X, y + 2, (uint8_t *)txt, LEFT_MODE);
  }
}

/* Azzera risultato e tempi (il canvas e' cambiato o e' stato cancellato) */
static void results_clear(void)
{
  img_valid = 0;
  for (int b = 0; b < NN_BACKENDS; b++) time_valid[b] = 0;
  draw_big_char(DIGIT_X, DIGIT_Y, '?', UTIL_LCD_COLOR_LIGHTGRAY);
  draw_bars(NULL, -1);
  draw_times();
  draw_run_buttons(0);
}

static void ui_reset(void)
{
  canvas_clear();
  UTIL_LCD_FillRect(CANVAS_X0, CANVAS_Y0, CANVAS_PX, CANVAS_PX, COL_CANVAS);
  draw_preview(NULL);
  results_clear();
  draw_status("Disegna una cifra nel riquadro nero");
}

static void ui_init(void)
{
  UTIL_LCD_Clear(COL_BG);
  UTIL_LCD_SetBackColor(COL_BG);
  UTIL_LCD_SetTextColor(COL_TEXT);
  UTIL_LCD_SetFont(&Font20);
  UTIL_LCD_DisplayStringAt(PANEL_X, 8, (uint8_t *)"MNIST: CPU vs NPU", LEFT_MODE);
  UTIL_LCD_SetFont(&Font12);
  UTIL_LCD_DisplayStringAt(PREVIEW_X, PREVIEW_Y + 28 * PREVIEW_SCALE + 4, (uint8_t *)"input 28x28", LEFT_MODE);
  UTIL_LCD_DrawRect(CANVAS_X0 - 1, CANVAS_Y0 - 1, CANVAS_PX + 2, CANVAS_PX + 2, UTIL_LCD_COLOR_GRAY);

  draw_button(BTN_CLR_X, BTN_CLR_W, COL_BTN, "CANCELLA", &Font12);
  ui_reset();
}

/* Canvas -> immagine 28x28: da qui in poi si puo' scegliere CPU o NPU */
static int prepare_image(void)
{
  if (digit_preprocess(img) != 0) return -1;
  img_valid = 1;
  draw_preview(img);
  draw_run_buttons(1);
  draw_status("Scegli dove eseguire la rete: CPU o NPU");
  return 0;
}

/* Esegue la rete sul backend scelto e aggiorna cifra, probabilita' e tempi */
static void classify_and_show(nn_backend_t backend)
{
  float probs[NN_CLASSES];
  uint32_t t_us = 0;
  char msg[64];

  if (!img_valid && prepare_image() != 0)
  {
    draw_status("Prima disegna una cifra nel riquadro nero");
    return;
  }

  int digit = nn_classify(backend, img, probs, &t_us);
  if (digit < 0)
  {
    draw_status("Errore durante l'inferenza");
    return;
  }
  time_us[backend] = t_us;
  time_valid[backend] = 1;

  draw_big_char(DIGIT_X, DIGIT_Y, (char)('0' + digit), COL_BAR_BEST);
  draw_bars(probs, digit);
  draw_times();
  snprintf(msg, sizeof(msg), "Cifra %d (%d%%) su %s - inferenza %lu us",
           digit, (int)(probs[digit] * 100.0f + 0.5f), backend_name[backend], (unsigned long)t_us);
  draw_status(msg);
  printf("%s\r\n", msg);
}

/* All'avvio: le 10 cifre di test di train.py su entrambi i backend, esito su seriale */
static void boot_selftest(void)
{
  float probs[NN_CLASSES];

  for (int b = 0; b < NN_BACKENDS; b++)
  {
    uint32_t t_us = 0, t_sum = 0;
    int ok = 0;
    for (int i = 0; i < 10; i++)
    {
      if (nn_classify((nn_backend_t)b, test_images[i], probs, &t_us) == test_labels[i]) ok++;
      t_sum += t_us;
    }
    printf("Autotest %s: %d/10 corrette, inferenza media %lu us\r\n", backend_name[b], ok,
           (unsigned long)(t_sum / 10U));
  }
}

/* ------------------------------------------------------------------- main */
int main(void)
{
  /* SCB->VTOR e' gia' impostato correttamente da SystemInit() (chiamata dallo
     startup prima di main) in base a VECT_TAB_OFFSET: 0 se caricato in RAM dal
     debugger, 0x400 se avviato dall'FSBL da flash (vedi Makefile/Makefile.flash) */
  HAL_Init();
  SystemClock_Config();
  System_RAM_Enable();
  RIF_Config();

  /* I-cache si, D-cache no: CPU, NPU, LTDC e DMA2D condividono le stesse RAM,
     cosi' non servono operazioni di coerenza della cache */
  SCB_EnableICache();
  SCB_DisableDCache();

  BSP_LED_Init(LED_GREEN);
  BSP_LED_Init(LED_RED);
  COM_Init();
  printf("\r\n=== MNIST_STM32 - STM32N6570-DK ===\r\n");

  NPU_Config();
  if (nn_init() != 0)
  {
    printf("Inizializzazione rete FALLITA\r\n");
    Error_Handler();
  }
  boot_selftest();

  if (BSP_LCD_Init(0, LCD_ORIENTATION_LANDSCAPE) != BSP_ERROR_NONE) Error_Handler();
  UTIL_LCD_SetFuncDriver(&LCD_Driver);

  TS_Init_t ts_init = { .Width = SCREEN_W, .Height = SCREEN_H, .Orientation = TS_SWAP_NONE, .Accuracy = 0 };
  if (BSP_TS_Init(0, &ts_init) != BSP_ERROR_NONE) Error_Handler();

  ui_init();
  BSP_LED_On(LED_GREEN);
  printf("Pronto: disegna una cifra\r\n");

  int prev_valid = 0, prev_cx = 0, prev_cy = 0;
  int pending = 0, touching_button = 0, cleared = 1;
  uint32_t last_draw = 0;

  while (1)
  {
    TS_State_t ts;
    uint32_t now = HAL_GetTick();

    if (BSP_TS_GetState(0, &ts) == BSP_ERROR_NONE && ts.TouchDetected)
    {
      int x = (int)ts.TouchX, y = (int)ts.TouchY;

      if (y >= BTN_Y && y < BTN_Y + BTN_H && x >= PANEL_X)
      {
        /* I tasti agiscono una volta sola, al primo contatto */
        if (!touching_button)
        {
          if (x >= BTN_CLR_X && x < BTN_CLR_X + BTN_CLR_W)
          {
            ui_reset();
            pending = 0;
            cleared = 1;
          }
          else
            for (int b = 0; b < NN_BACKENDS; b++)
              if (x >= (int)backend_btn_x[b] && x < (int)(backend_btn_x[b] + BTN_RUN_W))
              {
                pending = 0;
                classify_and_show((nn_backend_t)b);
                cleared = 0;
              }
        }
        touching_button = 1;
        prev_valid = 0;
      }
      else if (x >= CANVAS_X0 && x < CANVAS_X0 + CANVAS_PX && y >= CANVAS_Y0 && y < CANVAS_Y0 + CANVAS_PX)
      {
        int cx = (x - CANVAS_X0) / CANVAS_SCALE, cy = (y - CANVAS_Y0) / CANVAS_SCALE;
        int x0 = prev_valid ? prev_cx : cx, y0 = prev_valid ? prev_cy : cy;
        /* Un nuovo tratto cambia la cifra: risultato e tempi di prima non valgono piu' */
        if (!cleared)
        {
          results_clear();
          draw_status("Disegna una cifra nel riquadro nero");
          cleared = 1;
        }
        canvas_stroke(x0, y0, cx, cy);
        canvas_blit((x0 < cx ? x0 : cx) - BRUSH_RADIUS, (y0 < cy ? y0 : cy) - BRUSH_RADIUS,
                    (x0 > cx ? x0 : cx) + BRUSH_RADIUS, (y0 > cy ? y0 : cy) + BRUSH_RADIUS);
        prev_cx = cx; prev_cy = cy; prev_valid = 1;
        pending = 1;
        last_draw = now;
      }
      else
      {
        prev_valid = 0;
      }
    }
    else
    {
      prev_valid = 0;
      touching_button = 0;
      if (pending && (now - last_draw) > INFER_DELAY_MS)
      {
        pending = 0;
        if (prepare_image() == 0) cleared = 0;
      }
    }
    HAL_Delay(10);
  }
}

/* ------------------------------------------------------- Configurazione */

/* CPU 600 MHz, AXI 400 MHz, NPU 300 MHz, AXISRAM3-6 400 MHz (da esempio BSP ST),
   + PLL4 = 50 MHz per il clock pixel dell'LCD (IC16 /2 = 25 MHz) */
static void SystemClock_Config(void)
{
  RCC_OscInitTypeDef osc = {0};
  RCC_ClkInitTypeDef clk = {0};

  if (HAL_PWREx_ConfigSupply(PWR_EXTERNAL_SOURCE_SUPPLY) != HAL_OK) Error_Handler();

  /* Se la CPU gira gia' sui PLL passa temporaneamente a HSI */
  HAL_RCC_GetClockConfig(&clk);
  if (clk.CPUCLKSource == RCC_CPUCLKSOURCE_IC1 || clk.SYSCLKSource == RCC_SYSCLKSOURCE_IC2_IC6_IC11)
  {
    clk.ClockType = RCC_CLOCKTYPE_CPUCLK | RCC_CLOCKTYPE_SYSCLK;
    clk.CPUCLKSource = RCC_CPUCLKSOURCE_HSI;
    clk.SYSCLKSource = RCC_SYSCLKSOURCE_HSI;
    if (HAL_RCC_ClockConfig(&clk) != HAL_OK) Error_Handler();
  }

  osc.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  osc.HSIState = RCC_HSI_ON;
  osc.HSIDiv = RCC_HSI_DIV1;
  osc.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  /* PLL1: 64 MHz / 4 * 75 = 1200 MHz */
  osc.PLL1.PLLState = RCC_PLL_ON;
  osc.PLL1.PLLSource = RCC_PLLSOURCE_HSI;
  osc.PLL1.PLLM = 4;
  osc.PLL1.PLLN = 75;
  osc.PLL1.PLLFractional = 0;
  osc.PLL1.PLLP1 = 1;
  osc.PLL1.PLLP2 = 1;
  osc.PLL2.PLLState = RCC_PLL_NONE;
  osc.PLL3.PLLState = RCC_PLL_NONE;
  /* PLL4: 64 MHz / 4 * 75 = 1200 MHz / (6*4) = 50 MHz */
  osc.PLL4.PLLState = RCC_PLL_ON;
  osc.PLL4.PLLSource = RCC_PLLSOURCE_HSI;
  osc.PLL4.PLLM = 4;
  osc.PLL4.PLLN = 75;
  osc.PLL4.PLLFractional = 0;
  osc.PLL4.PLLP1 = 6;
  osc.PLL4.PLLP2 = 4;
  if (HAL_RCC_OscConfig(&osc) != HAL_OK) Error_Handler();

  clk.ClockType = RCC_CLOCKTYPE_CPUCLK | RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK |
                  RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2 | RCC_CLOCKTYPE_PCLK5 | RCC_CLOCKTYPE_PCLK4;
  clk.CPUCLKSource = RCC_CPUCLKSOURCE_IC1;
  clk.SYSCLKSource = RCC_SYSCLKSOURCE_IC2_IC6_IC11;
  clk.AHBCLKDivider = RCC_HCLK_DIV2;
  clk.APB1CLKDivider = RCC_APB1_DIV1;
  clk.APB2CLKDivider = RCC_APB2_DIV1;
  clk.APB4CLKDivider = RCC_APB4_DIV1;
  clk.APB5CLKDivider = RCC_APB5_DIV1;
  clk.IC1Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;   /* CPU  600 MHz */
  clk.IC1Selection.ClockDivider = 2;
  clk.IC2Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;   /* AXI  400 MHz */
  clk.IC2Selection.ClockDivider = 3;
  clk.IC6Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;   /* NPU  300 MHz */
  clk.IC6Selection.ClockDivider = 4;
  clk.IC11Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;  /* AXISRAM3-6 400 MHz */
  clk.IC11Selection.ClockDivider = 3;
  if (HAL_RCC_ClockConfig(&clk) != HAL_OK) Error_Handler();
}

/* Accende AXISRAM2 (framebuffer) e AXISRAM3..6 (RAM dell'NPU), spente al reset */
static void System_RAM_Enable(void)
{
  __HAL_RCC_SYSCFG_CLK_ENABLE();
  __HAL_RCC_RAMCFG_CLK_ENABLE();
  RCC->MEMENR |= RCC_MEMENR_AXISRAM3EN | RCC_MEMENR_AXISRAM4EN |
                 RCC_MEMENR_AXISRAM5EN | RCC_MEMENR_AXISRAM6EN;
  RAMCFG_SRAM2_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  RAMCFG_SRAM3_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  RAMCFG_SRAM4_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  RAMCFG_SRAM5_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  RAMCFG_SRAM6_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  /* Consente l'attivazione delle cache (il boot ROM le lascia disattivabili) */
  MEMSYSCTL->MSCR |= MEMSYSCTL_MSCR_DCACTIVE_Msk | MEMSYSCTL_MSCR_ICACTIVE_Msk;
}

/* LTDC, DMA2D e NPU accedono alla memoria come master secure/privileged (CID 1) */
static void RIF_Config(void)
{
  RIMC_MasterConfig_t m = {0};
  __HAL_RCC_RIFSC_CLK_ENABLE();
  m.MasterCID = RIF_CID_1;
  m.SecPriv = RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV;
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_DMA2D, &m);
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_LTDC1, &m);
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_LTDC2, &m);
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_NPU, &m);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_DMA2D, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDC, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDCL1, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_LTDCL2, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_NPU, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
}

/* Callback weak di npu_cache.c */
void npu_cache_enable_clocks_and_reset(void)
{
  __HAL_RCC_CACHEAXI_CLK_ENABLE();
  __HAL_RCC_CACHEAXI_FORCE_RESET();
  __HAL_RCC_CACHEAXI_RELEASE_RESET();
}

void npu_cache_disable_clocks_and_reset(void)
{
  __HAL_RCC_CACHEAXI_FORCE_RESET();
  __HAL_RCC_CACHEAXI_RELEASE_RESET();
  __HAL_RCC_CACHEAXI_CLK_DISABLE();
}

static void NPU_Config(void)
{
  __HAL_RCC_NPU_CLK_ENABLE();
  __HAL_RCC_NPU_FORCE_RESET();
  __HAL_RCC_NPU_RELEASE_RESET();
  npu_cache_disable();   /* modello tutto in RAM interna: cache NPU non necessaria */
}

/* printf -> USART1 (ST-LINK VCP), 115200 8N1 */
static void COM_Init(void)
{
  COM_InitTypeDef com = {
    .BaudRate = 115200, .WordLength = COM_WORDLENGTH_8B, .StopBits = COM_STOPBITS_1,
    .Parity = COM_PARITY_NONE, .HwFlowCtl = COM_HWCONTROL_NONE
  };
  if (BSP_COM_Init(COM1, &com) == BSP_ERROR_NONE) BSP_COM_SelectLogPort(COM1);
}

void Error_Handler(void)
{
  __disable_irq();
  BSP_LED_Off(LED_GREEN);
  BSP_LED_On(LED_RED);
  while (1) {}
}

#ifdef USE_FULL_ASSERT
void assert_failed(uint8_t *file, uint32_t line)
{
  printf("assert: %s:%lu\r\n", file, (unsigned long)line);
  Error_Handler();
}
#endif
