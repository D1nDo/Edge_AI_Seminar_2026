##############################################################################
# FSBL (First Stage Boot Loader) - copia l'applicazione dalla flash esterna
# alla RAM interna a ogni accensione, poi ci salta dentro.
#
# E' generico: non dipende dal contenuto della rete neurale, va ricompilato
# solo se cambia la dimensione massima dell'applicazione (vedi
# EXTMEM_LRUN_SOURCE_SIZE in Inc/stm32_extmem_conf.h) o la board.
#
#   make            -> build/fsbl.elf/.bin
##############################################################################
TARGET    = fsbl
BUILD_DIR = build

N6_FW    ?= C:/Users/MNS/STM32Cube/Repository/STM32Cube_FW_N6_V1.4.1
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
EXTM = $(N6_FW)/Middlewares/ST/STM32_ExtMem_Manager

C_SOURCES = \
  Src/main.c \
  Src/extmem.c \
  Src/stm32n6xx_hal_msp.c \
  Src/stm32n6xx_it.c \
  Src/sysmem.c \
  Src/syscalls.c \
  Src/system_stm32n6xx_fsbl.c \
  $(HAL)/Src/stm32n6xx_hal.c \
  $(HAL)/Src/stm32n6xx_hal_bsec.c \
  $(HAL)/Src/stm32n6xx_hal_cortex.c \
  $(HAL)/Src/stm32n6xx_hal_dma.c \
  $(HAL)/Src/stm32n6xx_hal_gpio.c \
  $(HAL)/Src/stm32n6xx_hal_pwr.c \
  $(HAL)/Src/stm32n6xx_hal_pwr_ex.c \
  $(HAL)/Src/stm32n6xx_hal_rcc.c \
  $(HAL)/Src/stm32n6xx_hal_rcc_ex.c \
  $(HAL)/Src/stm32n6xx_hal_xspi.c \
  $(EXTM)/boot/stm32_boot_lrun.c \
  $(EXTM)/nor_sfdp/stm32_sfdp_data.c \
  $(EXTM)/nor_sfdp/stm32_sfdp_driver.c \
  $(EXTM)/sal/stm32_sal_xspi.c \
  $(EXTM)/stm32_extmem.c

ASM_SOURCES = startup_stm32n657xx_fsbl.s

MCU = -mcpu=cortex-m55 -mthumb -mfpu=auto -mfloat-abi=hard -mcmse
# NO_OTP_FUSE: non brucia i fusibili OTP dello speed-boost della flash (irreversibili).
# La lettura all'avvio e' un po' piu' lenta ma e' un'unica volta per accensione.
C_DEFS = -DSTM32N657xx -DNO_OTP_FUSE

C_INCLUDES = \
  -IInc \
  -I$(HAL)/Inc \
  -I$(CMSIS)/Core/Include \
  -I$(CMSIS)/Device/ST/STM32N6xx/Include \
  -I$(EXTM) -I$(EXTM)/boot -I$(EXTM)/nor_sfdp -I$(EXTM)/sal

OPT ?= -Os -g3
CFLAGS  = $(MCU) $(C_DEFS) $(C_INCLUDES) $(OPT) -std=gnu11 -Wall -fdata-sections -ffunction-sections -MMD -MP
ASFLAGS = $(MCU) $(OPT) -x assembler-with-cpp

LDSCRIPT = STM32N657XX_AXISRAM2_fsbl.ld
LDFLAGS  = $(MCU) -specs=nano.specs -specs=nosys.specs -T$(LDSCRIPT) -lc -lm -lnosys \
           -Wl,-Map=$(BUILD_DIR)/$(TARGET).map,--cref -Wl,--gc-sections -Wl,--print-memory-usage

OBJECTS  = $(addprefix $(BUILD_DIR)/,$(notdir $(C_SOURCES:.c=.o)))
OBJECTS += $(addprefix $(BUILD_DIR)/,$(notdir $(ASM_SOURCES:.s=.o)))
vpath %.c $(sort $(dir $(C_SOURCES)))
vpath %.s $(sort $(dir $(ASM_SOURCES)))

all: $(BUILD_DIR)/$(TARGET).elf $(BUILD_DIR)/$(TARGET).bin

$(BUILD_DIR)/%.o: %.c Makefile | $(BUILD_DIR)
	$(CC) -c $(CFLAGS) $< -o $@
$(BUILD_DIR)/%.o: %.s Makefile | $(BUILD_DIR)
	$(CC) -c $(ASFLAGS) $< -o $@
$(BUILD_DIR)/$(TARGET).elf: $(OBJECTS) $(LDSCRIPT) Makefile
	$(CC) $(OBJECTS) $(LDFLAGS) -o $@
	$(SZ) $@
$(BUILD_DIR)/%.bin: $(BUILD_DIR)/%.elf
	$(CP) -O binary -S $< $@
$(BUILD_DIR):
	mkdir -p $@
clean:
	rm -rf $(BUILD_DIR)
.PHONY: all clean
-include $(wildcard $(BUILD_DIR)/*.d)
