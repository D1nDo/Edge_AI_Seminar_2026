/**
  * Configurazione BSP STM32N6570-DK per MNIST_STM32.
  * Derivata da stm32n6570_discovery_conf_template.h (STM32CubeN6 v1.4.1).
  */
#ifndef STM32N6570_DISCOVERY_CONF_H
#define STM32N6570_DISCOVERY_CONF_H

#ifdef __cplusplus
extern "C" {
#endif

#include "stm32n6xx_hal.h"

#define STM32N6570_DK_A01 0
#define STM32N6570_DK_B01 1
#define STM32N6570_DK_C01 2
#ifndef STM32N6570_DK_REV
#define STM32N6570_DK_REV STM32N6570_DK_C01
#endif

/* printf -> USART1 -> ST-LINK Virtual COM Port */
#define USE_COM_LOG                         1U
#define USE_BSP_COM_FEATURE                 1U

/* Touch GT911: un solo dito, niente gesture */
#define USE_TS_GESTURE                      0U
#define USE_TS_MULTI_TOUCH                  0U
#define TS_TOUCH_NBR                        1U

/* Framebuffer 800x480 RGB565 (768000 B) in AXISRAM2 (0x34100000, 1 MB).
   AXISRAM1 (0x34000000) contiene il programma, AXISRAM4/5 la rete neurale. */
#define LCD_LAYER_0_ADDRESS                 0x34100000U
#define LCD_LAYER_1_ADDRESS                 0x34100000U

#define BSP_BUTTON_USER1_IT_PRIORITY        15U
#define BSP_BUTTON_USER2_IT_PRIORITY        15U
#define BSP_BUTTON_TAMP_IT_PRIORITY         15U
#define BSP_TS_IT_PRIORITY                  15U

#ifdef __cplusplus
}
#endif

#endif /* STM32N6570_DISCOVERY_CONF_H */
