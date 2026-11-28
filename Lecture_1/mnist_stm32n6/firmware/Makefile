##############################################################################
# MNIST_STM32 - firmware STM32N6570-DK
#
#   make            compila build/mnist_stm32.elf (+ .bin/.hex)
#   make clean
#
# Percorsi dei pacchetti ST (modificabili da riga di comando):
#   N6_FW     STM32CubeN6 (HAL, CMSIS, BSP, font LCD)
#   STEDGEAI  ST Edge AI Core (runtime NPU ll_aton + API stai)
#   GCC_PATH  toolchain arm-none-eabi (default: quella inclusa in STM32CubeIDE)
##############################################################################

# FLASH_BOOT=1 : build per l'avvio autonomo da flash esterna (avviato dall'FSBL,
#                vedi fsbl/), invece del normale caricamento in RAM da debugger.
FLASH_BOOT ?= 0
ifeq ($(FLASH_BOOT),1)
TARGET    = mnist_stm32_flash
BUILD_DIR = build_flash
LDSCRIPT  = STM32N657xx_flash_boot.ld
FLASH_BOOT_DEFS = -DVECT_TAB_OFFSET=0x400
else
TARGET    = mnist_stm32
BUILD_DIR = build
LDSCRIPT  = STM32N657xx_axisram.ld
FLASH_BOOT_DEFS =
endif

N6_FW    ?= C:/Users/MNS/STM32Cube/Repository/STM32Cube_FW_N6_V1.4.1
STEDGEAI ?= C:/ST/STEdgeAI/4.0
GCC_PATH ?= $(wildcard C:/ST/STM32CubeIDE_2.2.0/STM32CubeIDE/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_*/tools/bin)

PREFIX = arm-none-eabi-
ifneq ($(strip $(GCC_PATH)),)
CC = $(GCC_PATH)/$(PREFIX)gcc
CP = $(GCC_PATH)/$(PREFIX)objcopy
SZ = $(GCC_PATH)/$(PREFIX)size
else
CC = $(PREFIX)gcc
CP = $(PREFIX)objcopy
SZ = $(PREFIX)size
endif

HAL  = $(N6_FW)/Drivers/STM32N6xx_HAL_Driver
CMSIS= $(N6_FW)/Drivers/CMSIS
BSP  = $(N6_FW)/Drivers/BSP
UTIL = $(N6_FW)/Utilities
AI   = $(STEDGEAI)/Middlewares/ST/AI
ATON = $(AI)/Npu/ll_aton

########################################################################## sorgenti
C_SOURCES = \
  Src/main.c \
  Src/digit_preprocess.c \
  Src/digit_nn.c \
  Src/network_weights.c \
  Src/stm32n6xx_it.c \
  Src/syscalls.c \
  Src/sysmem.c \
  ai_model/network.c \
  ai_model/stai_network.c \
  ai_model_cpu/network_cpu.c \
  ai_model_cpu/network_cpu_data.c \
  $(CMSIS)/Device/ST/STM32N6xx/Source/Templates/system_stm32n6xx_fsbl.c \
  $(HAL)/Src/stm32n6xx_hal.c \
  $(HAL)/Src/stm32n6xx_hal_cacheaxi.c \
  $(HAL)/Src/stm32n6xx_hal_cortex.c \
  $(HAL)/Src/stm32n6xx_hal_dma.c \
  $(HAL)/Src/stm32n6xx_hal_dma_ex.c \
  $(HAL)/Src/stm32n6xx_hal_dma2d.c \
  $(HAL)/Src/stm32n6xx_hal_exti.c \
  $(HAL)/Src/stm32n6xx_hal_gpio.c \
  $(HAL)/Src/stm32n6xx_hal_i2c.c \
  $(HAL)/Src/stm32n6xx_hal_i2c_ex.c \
  $(HAL)/Src/stm32n6xx_hal_ltdc.c \
  $(HAL)/Src/stm32n6xx_hal_ltdc_ex.c \
  $(HAL)/Src/stm32n6xx_hal_pwr.c \
  $(HAL)/Src/stm32n6xx_hal_pwr_ex.c \
  $(HAL)/Src/stm32n6xx_hal_ramcfg.c \
  $(HAL)/Src/stm32n6xx_hal_rcc.c \
  $(HAL)/Src/stm32n6xx_hal_rcc_ex.c \
  $(HAL)/Src/stm32n6xx_hal_rif.c \
  $(HAL)/Src/stm32n6xx_hal_uart.c \
  $(HAL)/Src/stm32n6xx_hal_uart_ex.c \
  $(BSP)/STM32N6570-DK/stm32n6570_discovery.c \
  $(BSP)/STM32N6570-DK/stm32n6570_discovery_bus.c \
  $(BSP)/STM32N6570-DK/stm32n6570_discovery_lcd.c \
  $(BSP)/STM32N6570-DK/stm32n6570_discovery_ts.c \
  $(BSP)/Components/gt911/gt911.c \
  $(BSP)/Components/gt911/gt911_reg.c \
  $(UTIL)/lcd/stm32_lcd.c \
  $(AI)/Npu/Devices/STM32N6xx/npu_cache.c \
  $(AI)/Npu/Devices/STM32N6xx/mcu_cache.c \
  $(ATON)/ll_aton.c \
  $(ATON)/ll_aton_cipher.c \
  $(ATON)/ll_aton_dbgtrc.c \
  $(ATON)/ll_aton_debug.c \
  $(ATON)/ll_aton_lib.c \
  $(ATON)/ll_aton_lib_sw_operators.c \
  $(ATON)/ll_aton_rt_main.c \
  $(ATON)/ll_aton_runtime.c \
  $(ATON)/ll_aton_stai_internal.c \
  $(ATON)/ll_aton_util.c \
  $(ATON)/ll_sw_float.c \
  $(ATON)/ll_sw_integer.c \
  $(ATON)/ecloader.c

ASM_SOURCES = startup_stm32n657xx.s

########################################################################## flag
MCU = -mcpu=cortex-m55 -mthumb -mfpu=auto -mfloat-abi=hard -mcmse

C_DEFS = \
  -DSTM32N657xx \
  -DUSE_STM32N6570_DK \
  -DUSE_FULL_ASSERT \
  -DVECT_TAB_SRAM \
  -DUSER_VECT_TAB_ADDRESS \
  -DLL_ATON_PLATFORM=LL_ATON_PLAT_STM32N6 \
  -DLL_ATON_OSAL=LL_ATON_OSAL_BARE_METAL \
  -DLL_ATON_RT_MODE=LL_ATON_RT_POLLING \
  -DLL_ATON_SW_FALLBACK \
  -DLL_ATON_DBG_BUFFER_INFO_EXCLUDED=1 \
  $(FLASH_BOOT_DEFS)

C_INCLUDES = \
  -IInc \
  -Iai_model \
  -Iai_model_cpu \
  -I../training/models \
  -I$(HAL)/Inc \
  -I$(CMSIS)/Core/Include \
  -I$(CMSIS)/Device/ST/STM32N6xx/Include \
  -I$(BSP)/STM32N6570-DK \
  -I$(BSP)/Components/Common \
  -I$(BSP)/Components/gt911 \
  -I$(BSP)/Components/rk050hr18 \
  -I$(UTIL)/lcd \
  -I$(UTIL)/Fonts \
  -I$(AI)/Inc \
  -I$(AI)/Npu/Devices/STM32N6xx \
  -I$(ATON)

OPT ?= -O2 -g3
CFLAGS  = $(MCU) $(C_DEFS) $(C_INCLUDES) $(OPT) -std=gnu11 -Wall -fdata-sections -ffunction-sections
CFLAGS += -MMD -MP
ASFLAGS = $(MCU) $(OPT) -x assembler-with-cpp

# NetworkRuntime: kernel SW di ST Edge AI, usati dalla rete CPU (ai_model_cpu) e
# dalle epoch SW della rete NPU (softmax, conversioni)
LIBS     = -l:NetworkRuntime1201_CM55_GCC.a -lc -lm -lnosys
LDFLAGS  = $(MCU) -specs=nano.specs -specs=nosys.specs -T$(LDSCRIPT) -L$(AI)/Lib/GCC/ARMCortexM55 $(LIBS) \
           -Wl,-Map=$(BUILD_DIR)/$(TARGET).map,--cref -Wl,--gc-sections -Wl,--print-memory-usage \
           -u _printf_float

########################################################################## regole
OBJECTS  = $(addprefix $(BUILD_DIR)/,$(notdir $(C_SOURCES:.c=.o)))
OBJECTS += $(addprefix $(BUILD_DIR)/,$(notdir $(ASM_SOURCES:.s=.o)))
vpath %.c $(sort $(dir $(C_SOURCES)))
vpath %.s $(sort $(dir $(ASM_SOURCES)))

all: $(BUILD_DIR)/$(TARGET).elf $(BUILD_DIR)/$(TARGET).hex $(BUILD_DIR)/$(TARGET).bin

$(BUILD_DIR)/%.o: %.c Makefile | $(BUILD_DIR)
	$(CC) -c $(CFLAGS) $< -o $@

$(BUILD_DIR)/%.o: %.s Makefile | $(BUILD_DIR)
	$(CC) -c $(ASFLAGS) $< -o $@

$(BUILD_DIR)/$(TARGET).elf: $(OBJECTS) $(LDSCRIPT) Makefile
	$(CC) $(OBJECTS) $(LDFLAGS) -o $@
	$(SZ) $@

$(BUILD_DIR)/%.hex: $(BUILD_DIR)/%.elf
	$(CP) -O ihex $< $@

$(BUILD_DIR)/%.bin: $(BUILD_DIR)/%.elf
	$(CP) -O binary -S $< $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
-include $(wildcard $(BUILD_DIR)/*.d)
