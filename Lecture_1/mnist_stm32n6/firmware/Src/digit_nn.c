/*
 * Inferenza della CNN MNIST tramite API ST Edge AI (stai_*), a scelta su:
 *   - NPU Neural-ART: ai_model/     (stedgeai, profilo internal-memories-only)
 *   - CPU Cortex-M55: ai_model_cpu/ (stedgeai senza --st-neural-art, kernel SW)
 * Il modello di partenza e' lo stesso .tflite INT8, quindi cambia solo chi fa i conti.
 */
#include <stdio.h>
#include <string.h>

#include "stm32n6xx_hal.h"
#include "digit_nn.h"
#include "network_weights.h"
#include "stai.h"
#include "stai_network.h"
#include "network_cpu.h"

STAI_NETWORK_CONTEXT_DECLARE(network, STAI_NETWORK_CONTEXT_SIZE)
STAI_NETWORK_CONTEXT_DECLARE(network_cpu, STAI_NETWORK_CPU_CONTEXT_SIZE)

static stai_ptr in_ptr[STAI_NETWORK_IN_NUM];
static stai_ptr out_ptr[STAI_NETWORK_OUT_NUM];
static uint8_t cpu_activations[STAI_NETWORK_CPU_ACTIVATIONS_SIZE_BYTES] __attribute__((aligned(32)));
static stai_ptr cpu_in_ptr[STAI_NETWORK_CPU_IN_NUM];
static stai_ptr cpu_out_ptr[STAI_NETWORK_CPU_OUT_NUM];

int nn_init(void)
{
  stai_size n;

  /* Contatore di cicli CPU (PMU Cortex-M55) per misurare l'inferenza */
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  ARM_PMU_CNTR_Enable(PMU_CNTENSET_CCNTR_ENABLE_Msk);
  ARM_PMU_Enable();

  /* Pesi -> RAM dell'NPU (AXISRAM5), che al reset e' spenta e viene
     accesa in system_init_post() */
  for (uint32_t i = 0; i < network_weights_blobs_count; i++)
  {
    const network_weights_blob_t *b = &network_weights_blobs[i];
    memcpy((void *)b->dst_addr, b->data, b->size);
    SCB_CleanDCache_by_Addr((void *)b->dst_addr, (int32_t)b->size);
    if (memcmp((const void *)b->dst_addr, b->data, b->size) != 0)
    {
      printf("ERRORE: copia pesi %s fallita\r\n", b->mem_name);
      return -1;
    }
    printf("Pesi %s: %lu B -> 0x%08lX\r\n", b->mem_name, (unsigned long)b->size,
           (unsigned long)b->dst_addr);
  }

  if (stai_runtime_init() != STAI_SUCCESS) return -2;
  if (stai_network_init(network) != STAI_SUCCESS) return -3;
  if (stai_network_get_inputs(network, in_ptr, &n) != STAI_SUCCESS || n != 1) return -4;
  if (stai_network_get_outputs(network, out_ptr, &n) != STAI_SUCCESS || n != 1) return -5;

  printf("Rete NPU pronta: input @%p, output @%p\r\n", (void *)in_ptr[0], (void *)out_ptr[0]);

  /* Rete CPU: pesi in .rodata, non c'e' nulla da copiare. Il buffer delle
     attivazioni (che contiene anche input e output) lo fornisce l'applicazione */
  const stai_ptr cpu_act[STAI_NETWORK_CPU_ACTIVATIONS_NUM] = { cpu_activations };
  if (stai_network_cpu_init(network_cpu) != STAI_SUCCESS) return -6;
  if (stai_network_cpu_set_activations(network_cpu, cpu_act, STAI_NETWORK_CPU_ACTIVATIONS_NUM) != STAI_SUCCESS)
    return -9;
  if (stai_network_cpu_get_inputs(network_cpu, cpu_in_ptr, &n) != STAI_SUCCESS || n != 1) return -7;
  if (stai_network_cpu_get_outputs(network_cpu, cpu_out_ptr, &n) != STAI_SUCCESS || n != 1) return -8;
  printf("Rete CPU pronta: input @%p, output @%p\r\n", (void *)cpu_in_ptr[0], (void *)cpu_out_ptr[0]);
  return 0;
}

static int run_npu(const uint8_t img[28 * 28], float probs[NN_CLASSES], uint32_t *cycles)
{
  uint32_t c0 = ARM_PMU_Get_CCNTR();

  /* Input uint8 [1,28,28,1], scale=1 zero_point=0: pixel copiati cosi' come sono */
  memcpy((void *)in_ptr[0], img, 28 * 28);
  SCB_CleanDCache_by_Addr((void *)in_ptr[0], 28 * 28);

  if (stai_network_run(network, STAI_MODE_SYNC) != STAI_SUCCESS)
  {
    printf("ERRORE inferenza NPU: 0x%x\r\n", (unsigned)stai_network_get_error(network));
    return -1;
  }

  /* Output float32 [1,10] (softmax + dequantize eseguiti in SW dal runtime) */
  SCB_CleanInvalidateDCache_by_Addr((void *)out_ptr[0], NN_CLASSES * sizeof(float));
  memcpy(probs, (const void *)out_ptr[0], NN_CLASSES * sizeof(float));

  *cycles = ARM_PMU_Get_CCNTR() - c0;
  return 0;
}

static int run_cpu(const uint8_t img[28 * 28], float probs[NN_CLASSES], uint32_t *cycles)
{
  int ret = 0;

  /* Il resto del firmware gira senza D-cache (vedi main.c), ma senza la CPU
     sarebbe penalizzata ingiustamente: la si accende solo per l'inferenza.
     Accensione e spegnimento restano fuori dal tempo misurato. */
  SCB_EnableDCache();
  uint32_t c0 = ARM_PMU_Get_CCNTR();

  memcpy((void *)cpu_in_ptr[0], img, 28 * 28);
  if (stai_network_cpu_run(network_cpu, STAI_MODE_SYNC) == STAI_SUCCESS)
    memcpy(probs, (const void *)cpu_out_ptr[0], NN_CLASSES * sizeof(float));
  else
    ret = -1;

  *cycles = ARM_PMU_Get_CCNTR() - c0;
  SCB_DisableDCache();

  if (ret != 0)
    printf("ERRORE inferenza CPU: 0x%x\r\n", (unsigned)stai_network_cpu_get_error(network_cpu));
  return ret;
}

int nn_classify(nn_backend_t backend, const uint8_t img[28 * 28], float probs[NN_CLASSES],
                uint32_t *time_us)
{
  uint32_t t0 = HAL_GetTick();
  uint32_t cycles = 0;

  if ((backend == NN_BACKEND_CPU ? run_cpu(img, probs, &cycles) : run_npu(img, probs, &cycles)) != 0)
    return -1;

  if (time_us)
  {
    uint32_t mhz = HAL_RCC_GetCpuClockFreq() / 1000000U;
    *time_us = mhz ? cycles / mhz : (HAL_GetTick() - t0) * 1000U;
  }

  int best = 0;
  for (int i = 1; i < NN_CLASSES; i++)
    if (probs[i] > probs[best]) best = i;
  return best;
}
