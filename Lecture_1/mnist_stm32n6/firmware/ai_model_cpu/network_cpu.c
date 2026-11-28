/**
  ******************************************************************************
  * @file    network_cpu.c
  * @author  AST Embedded Analytics Research Platform
  * @date    2026-10-05T15:02:38+0200
  * @brief   AI Tool Automatic Code Generator for Embedded NN computing
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  ******************************************************************************
  */

#include "ai_lite_inspect.h"
#include "ai_platform_interface.h"
#include "layers.h"
#include "core_convert.h"
#include "network_cpu.h"
#include "network_cpu_details.h"
#include "network_cpu_data.h"
#include "stai_events.h"

#include "ai_lite_inspect.h"

#include "lite_operators.h"
/*****************************************************************************/
#define STAI_INTERNAL_API_MAJOR               (1)
#define STAI_INTERNAL_API_MINOR               (0)
#define STAI_INTERNAL_API_MICRO               (0)

#define STAI_MAGIC                            (0xB1C00100)

/*****************************************************************************/
#define _STAI_CONCAT_ARG(a, b)     a ## b
#define STAI_CONCAT(a, b)         _STAI_CONCAT_ARG(a, b)

/*!  STAI_CAST SECTION                       *********************************/
#define STAI_CAST(type, expr) \
  ((type)(expr))


/*****************************************************************************/
#define STAI_SIZE(_size) \
  ((stai_size)(_size))

/*****************************************************************************/
#define STAI_INIT_BUFFER(_flags, _size, _address) \
  { \
    .size = (_size), \
    .address = (uintptr_t)(_address), \
    .flags = (_flags), \
  }

#define STAI_INIT_TENSOR(_name, _flags, _fmt, _size_bytes, _shape, _scale, _zeropoint) \
  { \
    .size_bytes = (_size_bytes), \
    .flags = (_flags), \
    .format = (stai_format)(_fmt), \
    .shape = STAI_PACK(_shape), \
    .scale = STAI_PACK(_scale), \
    .zeropoint = STAI_PACK(_zeropoint), \
    .name = (_name) \
  }

#define STAI_INIT_ARRAY(_size, _ptr) \
  { .size = STAI_SIZE(_size), .data = STAI_PACK(_ptr) }


#define STAI_CAST_ARRAY(_type, _size, _ptr) \
  { .size = STAI_SIZE(_size), .data = (_type)STAI_PACK(_ptr) }


#define STAI_DECLARE_ARRAY(_type, _size, ...) \
  { .size = STAI_SIZE(_size), .data = (_type[_size]) { STAI_PACK(__VA_ARGS__) } }


#define STAI_EMPTY_ARRAY() \
  { .size = 0, .data = NULL }


#define STAI_INIT_VERSION(_major, _minor, _micro) \
  { .major = (_major), .minor = (_minor), .micro = (_micro), .reserved = 0x0 }

/*****************************************************************************/
/**  Getters and setters  **/

#define STAI_GET_ARRAY_SIZE(nd_array) \
  (nd_array.size)


#define STAI_GET_ARRAY_ELEM(nd_array, pos) \
  (nd_array.data[(pos)])

#define _STAI_SET_ERROR(net_ctx, cond, value, exit) { \
  if (!(net_ctx)) { return STAI_ERROR_NETWORK_INVALID_CONTEXT_HANDLE; } \
  if (((uintptr_t)net_ctx) & (_STAI_CONTEXT_ALIGNMENT-1)) { return STAI_ERROR_NETWORK_INVALID_CONTEXT_ALIGNMENT; } \
  if (((value) >= STAI_ERROR_GENERIC) && (cond)) { \
    if ((net_ctx)->_return_code == STAI_SUCCESS) { \
      (net_ctx)->_return_code = (value); \
    } \
    return (exit); \
  } \
}

/*****************************************************************************/
/* TODO REMOVE THESE TWO MACROS */
#define STAI_EVENT_NODE_START_CB
#define STAI_EVENT_NODE_STOP_CB

#ifdef STAI_EVENT_NODE_START_CB
#ifndef _STAI_NETWORK_CPU_EVENT_NODE_START_CB
  #define _STAI_NETWORK_CPU_EVENT_NODE_START_CB(_node_id, _buffers_size, ...) \
  if (net_ctx->_callback) { \
    const stai_event_node_start_stop _start_event = { \
      .node_id=(_node_id), \
      .buffers={ \
        .size=(_buffers_size), \
        .data=(stai_ptr const*)(const stai_ptr[_buffers_size])STAI_PACK(__VA_ARGS__) \
      } \
    }; \
    net_ctx->_callback(net_ctx->_callback_cookie, STAI_EVENT_NODE_START, (const void*)&_start_event); \
  }
#endif
#else
  #define _STAI_NETWORK_CPU_EVENT_NODE_START_CB(_node_id, _buffers_size, ...) \
    do { /* _STAI_NETWORK_CPU_EVENT_NODE_START_CB() */ } while(0);
#endif      /* STAI_EVENT_NODE_START_CB */

#ifdef STAI_EVENT_NODE_STOP_CB
#ifndef _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB
  #define _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(_node_id, _buffers_size, ...) \
  if (net_ctx->_callback) { \
    const stai_event_node_start_stop _stop_event = { \
      .node_id=(_node_id), \
      .buffers={ \
        .size=(_buffers_size), \
        .data=(stai_ptr const*)(stai_ptr[_buffers_size])STAI_PACK(__VA_ARGS__) \
      } \
    }; \
    net_ctx->_callback(net_ctx->_callback_cookie, STAI_EVENT_NODE_STOP, (const void*)&_stop_event); \
  }
#endif
#else
  #define _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(_node_id, _buffers_size, ...) \
    do { /* _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB() */ } while(0);
#endif      /* STAI_EVENT_NODE_STOP_CB */


/*****************************************************************************/
#define _STAI_NETWORK_CPU_MODEL_SIGNATURE     "0x3727269ebd546afa5a60c81ff6668940"
#define _STAI_NETWORK_CPU_DATETIME            "2026-10-05T15:02:38+0200"
#define _STAI_NETWORK_CPU_COMPILE_DATETIME    __DATE__ " " __TIME__

#define _STAI_CONTEXT_ALIGNMENT        STAI_NETWORK_CPU_CONTEXT_ALIGNMENT

/*****************************************************************************/
#define g_network_cpu_activations_1     (NULL)




#if defined(HAVE_NETWORK_CPU_INFO)
/*****************************************************************************/
static const stai_network_info g_network_cpu_info = {
  .model_signature = _STAI_NETWORK_CPU_MODEL_SIGNATURE,
  .c_compile_datetime = _STAI_NETWORK_CPU_COMPILE_DATETIME,
  .c_model_name = STAI_NETWORK_CPU_MODEL_NAME,
  .c_model_datetime = _STAI_NETWORK_CPU_DATETIME,
  .c_model_signature = 0x0,
  .runtime_version = STAI_INIT_VERSION(12, 0, 1),
  .tool_version = STAI_INIT_VERSION(4, 0, 1),
  .api_version = STAI_INIT_VERSION(1, 0, 0),
  .n_macc = STAI_NETWORK_CPU_MACC_NUM,
  .n_nodes = STAI_NETWORK_CPU_NODES_NUM,
  .flags = STAI_NETWORK_CPU_FLAGS,
  .n_inputs = STAI_NETWORK_CPU_IN_NUM,
  .n_outputs = STAI_NETWORK_CPU_OUT_NUM,
  .n_activations = STAI_NETWORK_CPU_ACTIVATIONS_NUM,
  .n_weights = STAI_NETWORK_CPU_WEIGHTS_NUM,
  .n_states = STAI_NETWORK_CPU_STATES_NUM,
  .inputs = (stai_tensor[STAI_NETWORK_CPU_IN_NUM]) {
    STAI_INIT_TENSOR(
      STAI_NETWORK_CPU_IN_1_NAME,
      STAI_NETWORK_CPU_IN_1_FLAGS,
      STAI_NETWORK_CPU_IN_1_FORMAT,
      STAI_NETWORK_CPU_IN_1_SIZE_BYTES,
      STAI_DECLARE_ARRAY(int32_t, 4, 1, 28, 28, 1),
      STAI_DECLARE_ARRAY(float, 1, 1.0f),
      STAI_DECLARE_ARRAY(int16_t, 1, 0)),
    },
    .outputs = (stai_tensor[STAI_NETWORK_CPU_OUT_NUM]) {
    STAI_INIT_TENSOR(
      STAI_NETWORK_CPU_OUT_1_NAME,
      STAI_NETWORK_CPU_OUT_1_FLAGS,
      STAI_NETWORK_CPU_OUT_1_FORMAT,
      STAI_NETWORK_CPU_OUT_1_SIZE_BYTES,
      STAI_DECLARE_ARRAY(int32_t, 2, 1, 10),
      STAI_EMPTY_ARRAY(),
      STAI_EMPTY_ARRAY()),
    },
  .activations = (stai_tensor[STAI_NETWORK_CPU_ACTIVATIONS_NUM]) {
    STAI_INIT_TENSOR(
      (NULL),
      STAI_NETWORK_CPU_ACTIVATION_1_FLAGS,
      STAI_FORMAT_U8,
      STAI_NETWORK_CPU_ACTIVATION_1_SIZE_BYTES,
      STAI_DECLARE_ARRAY(int32_t, 1, 6048),
      STAI_EMPTY_ARRAY(),
      STAI_EMPTY_ARRAY()),
    },
  .weights = (stai_tensor[STAI_NETWORK_CPU_WEIGHTS_NUM]) {
    STAI_INIT_TENSOR(
      (NULL),
      STAI_NETWORK_CPU_WEIGHT_1_FLAGS,
      STAI_FORMAT_U8,
      STAI_NETWORK_CPU_WEIGHT_1_SIZE_BYTES,
      STAI_DECLARE_ARRAY(int32_t, 1, 61432),
      STAI_EMPTY_ARRAY(),
      STAI_EMPTY_ARRAY()),
    },

  .states = NULL
};
#endif

#define _STAI_CONTEXT_ACQUIRE(_net_ctx, _net_handle) \
  _stai_network_cpu_context* _net_ctx = (_stai_network_cpu_context*)(_net_handle); \
  STAI_ASSERT(_net_ctx != NULL) \
  _STAI_SET_ERROR(_net_ctx, _net_ctx->_magic != STAI_MAGIC, \
                  STAI_ERROR_NETWORK_INVALID_CONTEXT_HANDLE, _net_ctx->_return_code)


/*****************************************************************************/
static
void _stai_network_cpu_check(_stai_network_cpu_context* net_ctx)
{
  stai_size idx;

// Check activations status
  for (idx=0; idx<STAI_NETWORK_CPU_ACTIVATIONS_NUM; idx++) {
    if (net_ctx->_activations[idx] == NULL) break;
  }
  net_ctx->_flags |= (idx == STAI_NETWORK_CPU_ACTIVATIONS_NUM) ? STAI_FLAG_ACTIVATIONS : STAI_FLAG_NONE;
// Check inputs status
  for (idx=0; idx<STAI_NETWORK_CPU_IN_NUM; idx++) {
    if (net_ctx->_inputs[idx] == NULL) break;
  }
  net_ctx->_flags |= (idx == STAI_NETWORK_CPU_IN_NUM) ? STAI_FLAG_INPUTS : STAI_FLAG_NONE;

  // Check outputs status
  for (idx=0; idx<STAI_NETWORK_CPU_OUT_NUM; idx++) {
    if (net_ctx->_outputs[idx] == NULL) break;
  }
  net_ctx->_flags |= (idx == STAI_NETWORK_CPU_OUT_NUM) ? STAI_FLAG_OUTPUTS : STAI_FLAG_NONE;

// Check weights status
  for (idx=0; idx<STAI_NETWORK_CPU_WEIGHTS_NUM; idx++) {
    if (net_ctx->_weights[idx] == NULL) break;
  }
  net_ctx->_flags |= (idx == STAI_NETWORK_CPU_WEIGHTS_NUM) ? STAI_FLAG_WEIGHTS : STAI_FLAG_NONE;
STAI_PRINT("  [_stai_network_check] flags: 0x%08x\n", net_ctx->_flags)
}


/*****************************************************************************/
STAI_API_ENTRY
stai_return_code stai_network_cpu_init(
  stai_network* network)
{
  /* Memory where to store internal context is provided by applications as a raw byte buffer */
  _stai_network_cpu_context* net_ctx = (_stai_network_cpu_context*)(network);
  net_ctx->_return_code = STAI_SUCCESS;
  STAI_PRINT("[Entering Network Init] network(%p) context_size(%d)\n", net_ctx, (int32_t)sizeof(_stai_network_cpu_context))

  _STAI_SET_ERROR(net_ctx, STAI_NETWORK_CPU_CONTEXT_SIZE != sizeof(_stai_network_cpu_context),
                 STAI_ERROR_NETWORK_INVALID_CONTEXT_SIZE, net_ctx->_return_code)

  {
    const _stai_network_cpu_context _network_cpu_context = {
      ._magic = STAI_MAGIC,
      ._signature = STAI_NETWORK_CPU_MODEL_SIGNATURE,
      ._flags = STAI_NETWORK_CPU_FLAGS,
      ._return_code = STAI_SUCCESS,
      ._callback = NULL,
      ._callback_cookie = NULL,
      ._activations = {
      (stai_ptr)g_network_cpu_activations_1
      },
      ._weights = {
      (stai_ptr)g_network_cpu_weights_array
      },
      ._inputs = {
    NULL},
      ._outputs = {
    NULL},
    };

    // Deep copy of internal context to opaque buffer provided by app
    *net_ctx = _network_cpu_context;

    _stai_network_cpu_check(net_ctx);
  }

  return net_ctx->_return_code;
}


STAI_API_ENTRY
stai_return_code stai_network_cpu_deinit(
  stai_network* network)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)

  /*  Reset flags to initial state  */
  net_ctx->_flags = STAI_NETWORK_CPU_FLAGS;
  return net_ctx->_return_code;
}

/*****************************************************************************/



/* Int quant #0 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conversion_0_output_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(1.0f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #1 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_1_output_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03221758455038071f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #2 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_1_weights_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 16,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(9.311302710557356e-05f, 7.031219865893945e-05f, 7.200311665656045e-05f, 0.00010546318662818521f, 7.114113395800814e-05f, 8.225832425523549e-05f, 0.00012353369675111026f, 7.029157131910324e-05f, 6.964347267057747e-05f, 5.6442844652337953e-05f, 0.00010169684537686408f, 7.850982365198433e-05f, 0.00014743533392902464f, 0.00014551551430486143f, 0.00011570922652026638f, 3.977799860876985e-05f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #3 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_1_scratch1_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03221758455038071f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #4 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_3_pad_before_output_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03221758455038071f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #5 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_3_output_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.04685088247060776f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #6 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_3_weights_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 32,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0033483467996120453f, 0.0020908289588987827f, 0.0020097787491977215f, 0.0015623306389898062f, 0.0030161719769239426f, 0.0044312989339232445f, 0.0024771145544946194f, 0.001762182917445898f, 0.00240590563043952f, 0.0023790530394762754f, 0.0017195803811773658f, 0.0037408056668937206f, 0.002223638817667961f, 0.003554524155333638f, 0.0024195092264562845f, 0.0023811752907931805f, 0.002638968639075756f, 0.0021896997932344675f, 0.004371654242277145f, 0.0030164013151079416f, 0.00127959914971143f, 0.0022021811455488205f, 0.0020215422846376896f, 0.0023474888876080513f, 0.0018106329953297973f, 0.0019428584491834044f, 0.002996600465849042f, 0.002658155979588628f, 0.0016580489464104176f, 0.0019627755973488092f, 0.0016689210897311568f, 0.0021009149495512247f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #7 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_3_scratch1_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.04685088247060776f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #8 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_5_pad_before_output_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.04685088247060776f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #9 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_5_output_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03300980105996132f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #10 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_5_weights_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0016320276772603393f, 0.001713073463179171f, 0.0015223876107484102f, 0.001810251036658883f, 0.0014457820216193795f, 0.0014562896685674787f, 0.001592896063812077f, 0.002165824407711625f, 0.0018207232933491468f, 0.0020704278722405434f, 0.001342764706350863f, 0.0014475620118901134f, 0.0017838617786765099f, 0.0022321422584354877f, 0.0015224670059978962f, 0.0015262990491464734f, 0.0016999419312924147f, 0.0014563171425834298f, 0.0017574931262061f, 0.0016561012016609311f, 0.0014313184656202793f, 0.0015431547071784735f, 0.0015949872322380543f, 0.0015658361371606588f, 0.0016731629148125648f, 0.0017061572289094329f, 0.0024085179902613163f, 0.00130951008759439f, 0.0015839249826967716f, 0.0013835151912644506f, 0.0019370326772332191f, 0.0021037834230810404f, 0.0016368227079510689f, 0.00202240701764822f, 0.0017073465278372169f, 0.0013483556685969234f, 0.001929665100760758f, 0.001958647044375539f, 0.0013119415380060673f, 0.0014091173652559519f, 0.0014512490015476942f, 0.001421234686858952f, 0.0013240919215604663f, 0.0013312946539372206f, 0.0017865188419818878f, 0.001881171716377139f, 0.0016808462096378207f, 0.0016016216250136495f, 0.0020397333428263664f, 0.002145410981029272f, 0.001275738701224327f, 0.001770591246895492f, 0.0011701614130288363f, 0.0015310426242649555f, 0.0013940844219177961f, 0.0017286246875301003f, 0.0012286441633477807f, 0.0014884406700730324f, 0.0015096486313268542f, 0.0014448781730607152f, 0.0024999710731208324f, 0.0015410936903208494f, 0.001571896020323038f, 0.0014374067541211843f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #11 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_5_scratch1_array_intq, AI_STATIC,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03300980105996132f),
    AI_PACK_INTQ_ZP(-128)))



/* Array#0 */
AI_ARRAY_OBJ_DECLARE(
  conversion_0_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 784, AI_STATIC)

/* Array#1 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3136, AI_STATIC)

/* Array#2 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 144, AI_STATIC)

/* Array#3 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 16, AI_STATIC)

/* Array#4 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 192, AI_STATIC)

/* Array#5 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_scratch1_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 896, AI_STATIC)

/* Array#6 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_3_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4096, AI_STATIC)

/* Array#7 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_3_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1568, AI_STATIC)

/* Array#8 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_3_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4608, AI_STATIC)

/* Array#9 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_3_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 32, AI_STATIC)

/* Array#10 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_3_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 832, AI_STATIC)

/* Array#11 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_3_scratch1_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 896, AI_STATIC)

/* Array#12 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_5_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2592, AI_STATIC)

/* Array#13 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_5_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 576, AI_STATIC)

/* Array#14 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_5_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 18432, AI_STATIC)

/* Array#15 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_5_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 64, AI_STATIC)

/* Array#16 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_5_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1664, AI_STATIC)

/* Array#17 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_5_scratch1_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 896, AI_STATIC)



/* Tensor #0 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_bias, AI_STATIC,
  0, 0x0,
  AI_SHAPE_INIT(4, 1, 16, 1, 1), AI_STRIDE_INIT(4, 4, 4, 64, 64),
  1, &conv2d_1_bias_array, NULL)

/* Tensor #1 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_output, AI_STATIC,
  1, 0x1,
  AI_SHAPE_INIT(4, 1, 16, 14, 14), AI_STRIDE_INIT(4, 1, 1, 16, 224),
  1, &conv2d_1_output_array, &conv2d_1_output_array_intq)

/* Tensor #2 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_scratch0, AI_STATIC,
  2, 0x0,
  AI_SHAPE_INIT(4, 1, 192, 1, 1), AI_STRIDE_INIT(4, 1, 1, 192, 192),
  1, &conv2d_1_scratch0_array, NULL)

/* Tensor #3 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_scratch1, AI_STATIC,
  3, 0x1,
  AI_SHAPE_INIT(4, 1, 16, 28, 2), AI_STRIDE_INIT(4, 1, 1, 16, 448),
  1, &conv2d_1_scratch1_array, &conv2d_1_scratch1_array_intq)

/* Tensor #4 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_weights, AI_STATIC,
  4, 0x1,
  AI_SHAPE_INIT(4, 1, 3, 3, 16), AI_STRIDE_INIT(4, 1, 1, 16, 48),
  1, &conv2d_1_weights_array, &conv2d_1_weights_array_intq)

/* Tensor #5 */
AI_TENSOR_OBJ_DECLARE(
  conversion_0_output, AI_STATIC,
  18, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 28, 28), AI_STRIDE_INIT(4, 1, 1, 1, 28),
  1, &conversion_0_output_array, &conversion_0_output_array_intq)

/* Tensor #6 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_3_bias, AI_STATIC,
  5, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &conv2d_3_bias_array, NULL)

/* Tensor #7 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_3_output, AI_STATIC,
  6, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 7, 7), AI_STRIDE_INIT(4, 1, 1, 32, 224),
  1, &conv2d_3_output_array, &conv2d_3_output_array_intq)

/* Tensor #8 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_3_pad_before_output, AI_STATIC,
  7, 0x1,
  AI_SHAPE_INIT(4, 1, 16, 16, 16), AI_STRIDE_INIT(4, 1, 1, 16, 256),
  1, &conv2d_3_pad_before_output_array, &conv2d_3_pad_before_output_array_intq)

/* Tensor #9 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_3_scratch0, AI_STATIC,
  8, 0x0,
  AI_SHAPE_INIT(4, 1, 832, 1, 1), AI_STRIDE_INIT(4, 1, 1, 832, 832),
  1, &conv2d_3_scratch0_array, NULL)

/* Tensor #10 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_3_scratch1, AI_STATIC,
  9, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 14, 2), AI_STRIDE_INIT(4, 1, 1, 32, 448),
  1, &conv2d_3_scratch1_array, &conv2d_3_scratch1_array_intq)

/* Tensor #11 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_3_weights, AI_STATIC,
  10, 0x1,
  AI_SHAPE_INIT(4, 16, 3, 3, 32), AI_STRIDE_INIT(4, 1, 16, 512, 1536),
  1, &conv2d_3_weights_array, &conv2d_3_weights_array_intq)

/* Tensor #12 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_5_bias, AI_STATIC,
  11, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &conv2d_5_bias_array, NULL)

/* Tensor #13 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_5_output, AI_STATIC,
  12, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 3, 3), AI_STRIDE_INIT(4, 1, 1, 64, 192),
  1, &conv2d_5_output_array, &conv2d_5_output_array_intq)

/* Tensor #14 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_5_pad_before_output, AI_STATIC,
  14, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 9, 9), AI_STRIDE_INIT(4, 1, 1, 32, 288),
  1, &conv2d_5_pad_before_output_array, &conv2d_5_pad_before_output_array_intq)

/* Tensor #15 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_5_scratch0, AI_STATIC,
  15, 0x0,
  AI_SHAPE_INIT(4, 1, 1664, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1664, 1664),
  1, &conv2d_5_scratch0_array, NULL)

/* Tensor #16 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_5_scratch1, AI_STATIC,
  16, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 7, 2), AI_STRIDE_INIT(4, 1, 1, 64, 448),
  1, &conv2d_5_scratch1_array, &conv2d_5_scratch1_array_intq)

/* Tensor #17 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_5_weights, AI_STATIC,
  17, 0x1,
  AI_SHAPE_INIT(4, 32, 3, 3, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 6144),
  1, &conv2d_5_weights_array, &conv2d_5_weights_array_intq)


AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_1_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conversion_0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_1_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_1_weights, &conv2d_1_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_1_scratch0, &conv2d_1_scratch1)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_1_layer, 2,
  OPTIMIZED_CONV2D_TYPE, 0x0, NULL,
  conv2d_nl_pool, forward_conv2d_sssa8_ch_nl_pool,
  &conv2d_1_chain,
  NULL, &conv2d_1_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
  .pool_size = AI_SHAPE_2D_INIT(2, 2), 
  .pool_stride = AI_SHAPE_2D_INIT(2, 2), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_func = AI_HANDLE_PTR(pool_func_mp_array_integer_INT8), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_3_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_3_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_3_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_3_weights, &conv2d_3_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_3_scratch0, &conv2d_3_scratch1)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_3_layer, 4,
  OPTIMIZED_CONV2D_TYPE, 0x0, NULL,
  conv2d_nl_pool,  forward_conv2d_deep_3x3_sssa8_ch_nl_pool,
  &conv2d_3_chain,
  NULL, &conv2d_3_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_size = AI_SHAPE_2D_INIT(2, 2), 
  .pool_stride = AI_SHAPE_2D_INIT(2, 2), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_func = AI_HANDLE_PTR(pool_func_mp_array_integer_INT8), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_5_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_5_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_5_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_5_weights, &conv2d_5_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_5_scratch0, &conv2d_5_scratch1)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_5_layer, 6,
  OPTIMIZED_CONV2D_TYPE, 0x0, NULL,
  conv2d_nl_pool,  forward_conv2d_deep_3x3_sssa8_ch_nl_pool,
  &conv2d_5_chain,
  NULL, &conv2d_5_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_size = AI_SHAPE_2D_INIT(2, 2), 
  .pool_stride = AI_SHAPE_2D_INIT(2, 2), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .pool_func = AI_HANDLE_PTR(pool_func_mp_array_integer_INT8), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)
/**  Hybrid layers declarations section  *************************************/
void forward_lite_conv2d_sssa8_ch_nl_pool_conv2d_1(_stai_network_cpu_context* net_ctx)
{
  conversion_0_output_array.data = AI_PTR(net_ctx->_activations[0] + 4016);
  conversion_0_output_array.data_start = AI_PTR(net_ctx->_activations[0] + 4016);
  conv2d_1_weights_array.data = AI_PTR(net_ctx->_weights[0] + 0);
  conv2d_1_weights_array.data_start = AI_PTR(net_ctx->_weights[0] + 0);
  conv2d_1_bias_array.data = AI_PTR(net_ctx->_weights[0] + 144);
  conv2d_1_bias_array.data_start = AI_PTR(net_ctx->_weights[0] + 144);
  conv2d_1_scratch0_array.data = AI_PTR(net_ctx->_activations[0] + 4800);
  conv2d_1_scratch0_array.data_start = AI_PTR(net_ctx->_activations[0] + 4800);
  conv2d_1_scratch1_array.data = AI_PTR(net_ctx->_activations[0] + 4992);
  conv2d_1_scratch1_array.data_start = AI_PTR(net_ctx->_activations[0] + 4992);
  conv2d_1_output_array.data = AI_PTR(net_ctx->_activations[0] + 1184);
  conv2d_1_output_array.data_start = AI_PTR(net_ctx->_activations[0] + 1184);
  _STAI_NETWORK_CPU_EVENT_NODE_START_CB(2, 1, { conversion_0_output.data->data});
  forward_conv2d_sssa8_ch_nl_pool(&conv2d_1_layer);
  _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(2, 1, { conv2d_1_output.data->data});
}
void forward_lite_conv2d_deep_3x3_sssa8_ch_nl_pool_conv2d_3(_stai_network_cpu_context* net_ctx)
{
  conv2d_3_pad_before_output_array.data = AI_PTR(net_ctx->_activations[0] + 224);
  conv2d_3_pad_before_output_array.data_start = AI_PTR(net_ctx->_activations[0] + 224);
  conv2d_3_weights_array.data = AI_PTR(net_ctx->_weights[0] + 208);
  conv2d_3_weights_array.data_start = AI_PTR(net_ctx->_weights[0] + 208);
  conv2d_3_bias_array.data = AI_PTR(net_ctx->_weights[0] + 4816);
  conv2d_3_bias_array.data_start = AI_PTR(net_ctx->_weights[0] + 4816);
  conv2d_3_scratch0_array.data = AI_PTR(net_ctx->_activations[0] + 4320);
  conv2d_3_scratch0_array.data_start = AI_PTR(net_ctx->_activations[0] + 4320);
  conv2d_3_scratch1_array.data = AI_PTR(net_ctx->_activations[0] + 5152);
  conv2d_3_scratch1_array.data_start = AI_PTR(net_ctx->_activations[0] + 5152);
  conv2d_3_output_array.data = AI_PTR(net_ctx->_activations[0] + 0);
  conv2d_3_output_array.data_start = AI_PTR(net_ctx->_activations[0] + 0);
  _STAI_NETWORK_CPU_EVENT_NODE_START_CB(4, 1, { conv2d_3_pad_before_output.data->data});
   forward_conv2d_deep_3x3_sssa8_ch_nl_pool(&conv2d_3_layer);
  _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(4, 1, { conv2d_3_output.data->data});
}
void forward_lite_conv2d_deep_3x3_sssa8_ch_nl_pool_conv2d_5(_stai_network_cpu_context* net_ctx)
{
  conv2d_5_pad_before_output_array.data = AI_PTR(net_ctx->_activations[0] + 1568);
  conv2d_5_pad_before_output_array.data_start = AI_PTR(net_ctx->_activations[0] + 1568);
  conv2d_5_weights_array.data = AI_PTR(net_ctx->_weights[0] + 4944);
  conv2d_5_weights_array.data_start = AI_PTR(net_ctx->_weights[0] + 4944);
  conv2d_5_bias_array.data = AI_PTR(net_ctx->_weights[0] + 23376);
  conv2d_5_bias_array.data_start = AI_PTR(net_ctx->_weights[0] + 23376);
  conv2d_5_scratch0_array.data = AI_PTR(net_ctx->_activations[0] + 4160);
  conv2d_5_scratch0_array.data_start = AI_PTR(net_ctx->_activations[0] + 4160);
  conv2d_5_scratch1_array.data = AI_PTR(net_ctx->_activations[0] + 0);
  conv2d_5_scratch1_array.data_start = AI_PTR(net_ctx->_activations[0] + 0);
  conv2d_5_output_array.data = AI_PTR(net_ctx->_activations[0] + 896);
  conv2d_5_output_array.data_start = AI_PTR(net_ctx->_activations[0] + 896);
  _STAI_NETWORK_CPU_EVENT_NODE_START_CB(6, 1, { conv2d_5_pad_before_output.data->data});
   forward_conv2d_deep_3x3_sssa8_ch_nl_pool(&conv2d_5_layer);
  _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(6, 1, { conv2d_5_output.data->data});
}

/*****************************************************************************/


static const ai_u32 conversion_0_t_in_0_shape_h_w_ch_d_prod_const_u32 = 784;
static const ai_u8 conversion_0_t_in_0_fmt_zero_const_u8 = 0;
static const ai_i8 conversion_0_t_out_0_fmt_zero_const_s8 = -128;


static const ai_i8 conv2d_3_pad_before_v_pad_constant_value_const_s8[] = LITE_ARRAY_VALUES(-128);
static const ai_i16 conv2d_3_pad_before_t_in_0_fmt_bitsize_const_s16 = 8;
static const ai_u32 conv2d_3_pad_before_t_in_0_shape_h_const_u32 = 14;


static const ai_i8 conv2d_5_pad_before_v_pad_constant_value_const_s8[] = LITE_ARRAY_VALUES(-128);
static const ai_i16 conv2d_5_pad_before_t_in_0_fmt_bitsize_const_s16 = 8;
static const ai_u32 conv2d_5_pad_before_t_in_0_shape_h_const_u32 = 7;


static const ai_i8 gemm_8_t_in_0_fmt_zero_const_s8 = -128;
static const ai_i8 gemm_8_t_out_0_fmt_zero_const_s8 = -128;
static const ai_u16 gemm_8_t_in_0_shape_ch_const_u16 = 576;
static const ai_u16 gemm_8_t_out_0_shape_ch_const_u16 = 64;
static const ai_u32 gemm_8_t_out_0_shape_h_w_prod_const_u32 = 1;
static const ai_float gemm_8_t_in_0_fmt_scale_const_f32 = 0.03300980105996132f;
static const ai_float gemm_8_t_out_0_fmt_scale_const_f32 = 0.08224242925643921f;
static const ai_float gemm_8_t_weight_0_fmt_scale_const_f32 = 0.0031833876855671406f;

static const ai_i8 gemm_9_t_in_0_fmt_zero_const_s8 = -128;
static const ai_i8 gemm_9_t_out_0_fmt_zero_const_s8 = -18;
static const ai_u16 gemm_9_t_in_0_shape_ch_const_u16 = 64;
static const ai_u16 gemm_9_t_out_0_shape_ch_const_u16 = 10;
static const ai_u32 gemm_9_t_out_0_shape_h_w_prod_const_u32 = 1;
static const ai_float gemm_9_t_in_0_fmt_scale_const_f32 = 0.08224242925643921f;
static const ai_float gemm_9_t_out_0_fmt_scale_const_f32 = 0.19086973369121552f;
static const ai_float gemm_9_t_weight_0_fmt_scale_const_f32 = 0.0038845096714794636f;

static const ai_u32 nl_10_t_in_0_shape_ch_prod_const_u32 = 10;

static const ai_u32 conversion_11_t_out_0_shape_h_w_ch_d_prod_const_u32 = 10;
static const ai_float conversion_11_t_in_0_fmt_scale_const_f32 = 0.00390625f;
static const ai_i8 conversion_11_t_in_0_fmt_zero_const_s8 = -128;
STAI_API_ENTRY
stai_return_code stai_network_cpu_run(
  stai_network* network,
  const stai_run_mode mode)
{
   STAI_UNUSED(mode)
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)

  _STAI_SET_ERROR(net_ctx, (net_ctx->_flags & STAI_FLAG_ACTIVATIONS) != STAI_FLAG_ACTIVATIONS,
        STAI_ERROR_NETWORK_INVALID_ACTIVATIONS_PTR, net_ctx->_return_code)

  _STAI_SET_ERROR(net_ctx, (net_ctx->_flags & STAI_FLAG_INPUTS) != STAI_FLAG_INPUTS,
                  STAI_ERROR_NETWORK_INVALID_IN_PTR, net_ctx->_return_code)
  _STAI_SET_ERROR(net_ctx, (net_ctx->_flags & STAI_FLAG_OUTPUTS) != STAI_FLAG_OUTPUTS,
                  STAI_ERROR_NETWORK_INVALID_OUT_PTR, net_ctx->_return_code)

  _STAI_SET_ERROR(net_ctx, (net_ctx->_flags & STAI_FLAG_WEIGHTS) != STAI_FLAG_WEIGHTS,
                  STAI_ERROR_NETWORK_INVALID_WEIGHTS_PTR, net_ctx->_return_code)


  /* LITE_KERNEL_SECTION BEGIN conversion_0 */
  {
      const ai_u8* conversion_0_t_in_0_ptr_const_u8 = (ai_u8*)(net_ctx->_inputs[0] + 0);
    ai_i8* conversion_0_t_out_0_ptr_s8 = (ai_i8*)(net_ctx->_activations[0] + 4016);
  
  _STAI_NETWORK_CPU_EVENT_NODE_START_CB(0, 1, {(stai_ptr) conversion_0_t_in_0_ptr_const_u8});
    
  forward_lite_node_convert_integer_iu8os8(conversion_0_t_in_0_ptr_const_u8, conversion_0_t_out_0_ptr_s8, conversion_0_t_in_0_shape_h_w_ch_d_prod_const_u32, 1.0f, conversion_0_t_in_0_fmt_zero_const_u8, conversion_0_t_out_0_fmt_zero_const_s8);
    
  _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(0, 1, {(stai_ptr) conversion_0_t_out_0_ptr_s8});
  }
  /* LITE_KERNEL_SECTION END conversion_0 */
  /* LITE_KERNEL_SECTION BEGIN conv2d_1 */
  {
    
  forward_lite_conv2d_sssa8_ch_nl_pool_conv2d_1(net_ctx);
  }
  /* LITE_KERNEL_SECTION END conv2d_1 */
  /* LITE_KERNEL_SECTION BEGIN conv2d_3_pad_before */
  {
      const ai_ptr conv2d_3_pad_before_t_in_0_ptr_const_ptr = (ai_ptr)(net_ctx->_activations[0] + 1184);
    ai_ptr conv2d_3_pad_before_t_out_0_ptr_ptr = (ai_ptr)(net_ctx->_activations[0] + 224);
  
  _STAI_NETWORK_CPU_EVENT_NODE_START_CB(3, 1, {(stai_ptr) conv2d_3_pad_before_t_in_0_ptr_const_ptr});
    
  forward_lite_pad_constant(conv2d_3_pad_before_t_in_0_ptr_const_ptr, conv2d_3_pad_before_t_out_0_ptr_ptr, (ai_handle)(conv2d_3_pad_before_v_pad_constant_value_const_s8), conv2d_3_pad_before_t_in_0_fmt_bitsize_const_s16, conv2d_3_pad_before_t_in_0_shape_h_const_u32, (ai_i32)(1), (ai_i32)(224), (ai_i32)(256), (ai_i32)(256), (ai_i32)(16), (ai_i32)(16));
    
  _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(3, 1, {(stai_ptr) conv2d_3_pad_before_t_out_0_ptr_ptr});
  }
  /* LITE_KERNEL_SECTION END conv2d_3_pad_before */
  /* LITE_KERNEL_SECTION BEGIN conv2d_3 */
  {
    
  forward_lite_conv2d_deep_3x3_sssa8_ch_nl_pool_conv2d_3(net_ctx);
  }
  /* LITE_KERNEL_SECTION END conv2d_3 */
  /* LITE_KERNEL_SECTION BEGIN conv2d_5_pad_before */
  {
      const ai_ptr conv2d_5_pad_before_t_in_0_ptr_const_ptr = (ai_ptr)(net_ctx->_activations[0] + 0);
    ai_ptr conv2d_5_pad_before_t_out_0_ptr_ptr = (ai_ptr)(net_ctx->_activations[0] + 1568);
  
  _STAI_NETWORK_CPU_EVENT_NODE_START_CB(5, 1, {(stai_ptr) conv2d_5_pad_before_t_in_0_ptr_const_ptr});
    
  forward_lite_pad_constant(conv2d_5_pad_before_t_in_0_ptr_const_ptr, conv2d_5_pad_before_t_out_0_ptr_ptr, (ai_handle)(conv2d_5_pad_before_v_pad_constant_value_const_s8), conv2d_5_pad_before_t_in_0_fmt_bitsize_const_s16, conv2d_5_pad_before_t_in_0_shape_h_const_u32, (ai_i32)(1), (ai_i32)(224), (ai_i32)(288), (ai_i32)(288), (ai_i32)(32), (ai_i32)(32));
    
  _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(5, 1, {(stai_ptr) conv2d_5_pad_before_t_out_0_ptr_ptr});
  }
  /* LITE_KERNEL_SECTION END conv2d_5_pad_before */
  /* LITE_KERNEL_SECTION BEGIN conv2d_5 */
  {
    
  forward_lite_conv2d_deep_3x3_sssa8_ch_nl_pool_conv2d_5(net_ctx);
  }
  /* LITE_KERNEL_SECTION END conv2d_5 */
  /* LITE_KERNEL_SECTION BEGIN gemm_8 */
  {
      ai_i8* gemm_8_t_out_0_ptr_s8 = (ai_i8*)(net_ctx->_activations[0] + 256);
    const ai_i8* gemm_8_t_in_0_ptr_const_s8 = (ai_i8*)(net_ctx->_activations[0] + 896);
    const ai_i8* gemm_8_t_weight_0_ptr_const_s8 = (ai_i8*)(net_ctx->_weights[0] + 23632);
    const ai_i32* gemm_8_t_weight_1_ptr_const_s32 = (ai_i32*)(net_ctx->_weights[0] + 60496);
    ai_i16* gemm_8_t_scratch_0_ptr_s16 = (ai_i16*)(net_ctx->_activations[0] + 0);
  
  _STAI_NETWORK_CPU_EVENT_NODE_START_CB(8, 1, {(stai_ptr) gemm_8_t_in_0_ptr_const_s8});
    
  forward_lite_dense_is8os8ws8(gemm_8_t_out_0_ptr_s8, gemm_8_t_in_0_ptr_const_s8, gemm_8_t_weight_0_ptr_const_s8, gemm_8_t_weight_1_ptr_const_s32, gemm_8_t_in_0_fmt_zero_const_s8, gemm_8_t_out_0_fmt_zero_const_s8, gemm_8_t_in_0_shape_ch_const_u16, gemm_8_t_out_0_shape_ch_const_u16, gemm_8_t_out_0_shape_h_w_prod_const_u32, gemm_8_t_in_0_fmt_scale_const_f32, gemm_8_t_out_0_fmt_scale_const_f32, gemm_8_t_weight_0_fmt_scale_const_f32, gemm_8_t_scratch_0_ptr_s16);
    
  _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(8, 1, {(stai_ptr) gemm_8_t_out_0_ptr_s8});
  }
  /* LITE_KERNEL_SECTION END gemm_8 */
  /* LITE_KERNEL_SECTION BEGIN gemm_9 */
  {
      ai_i8* gemm_9_t_out_0_ptr_s8 = (ai_i8*)(net_ctx->_activations[0] + 40);
    const ai_i8* gemm_9_t_in_0_ptr_const_s8 = (ai_i8*)(net_ctx->_activations[0] + 256);
    const ai_i8* gemm_9_t_weight_0_ptr_const_s8 = (ai_i8*)(net_ctx->_weights[0] + 60752);
    const ai_i32* gemm_9_t_weight_1_ptr_const_s32 = (ai_i32*)(net_ctx->_weights[0] + 61392);
    ai_i16* gemm_9_t_scratch_0_ptr_s16 = (ai_i16*)(net_ctx->_activations[0] + 0);
  
  _STAI_NETWORK_CPU_EVENT_NODE_START_CB(9, 1, {(stai_ptr) gemm_9_t_in_0_ptr_const_s8});
    
  forward_lite_dense_is8os8ws8(gemm_9_t_out_0_ptr_s8, gemm_9_t_in_0_ptr_const_s8, gemm_9_t_weight_0_ptr_const_s8, gemm_9_t_weight_1_ptr_const_s32, gemm_9_t_in_0_fmt_zero_const_s8, gemm_9_t_out_0_fmt_zero_const_s8, gemm_9_t_in_0_shape_ch_const_u16, gemm_9_t_out_0_shape_ch_const_u16, gemm_9_t_out_0_shape_h_w_prod_const_u32, gemm_9_t_in_0_fmt_scale_const_f32, gemm_9_t_out_0_fmt_scale_const_f32, gemm_9_t_weight_0_fmt_scale_const_f32, gemm_9_t_scratch_0_ptr_s16);
    
  _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(9, 1, {(stai_ptr) gemm_9_t_out_0_ptr_s8});
  }
  /* LITE_KERNEL_SECTION END gemm_9 */
  /* LITE_KERNEL_SECTION BEGIN nl_10 */
  {
      ai_i8* nl_10_t_out_0_ptr_s8 = (ai_i8*)(net_ctx->_activations[0] + 0);
    const ai_i8* nl_10_t_in_0_ptr_const_s8 = (ai_i8*)(net_ctx->_activations[0] + 40);
    ai_i32* nl_10_t_scratch_0_ptr_s32 = (ai_i32*)(net_ctx->_activations[0] + 52);
  
  _STAI_NETWORK_CPU_EVENT_NODE_START_CB(10, 1, {(stai_ptr) nl_10_t_in_0_ptr_const_s8});
    
  forward_lite_nl_softmax_is8os8(nl_10_t_out_0_ptr_s8, nl_10_t_in_0_ptr_const_s8, nl_10_t_in_0_shape_ch_prod_const_u32, 1, 10, 1639558528, 24, -124, nl_10_t_scratch_0_ptr_s32);
    
  _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(10, 1, {(stai_ptr) nl_10_t_out_0_ptr_s8});
  }
  /* LITE_KERNEL_SECTION END nl_10 */
  /* LITE_KERNEL_SECTION BEGIN conversion_11 */
  {
      const ai_i8* conversion_11_t_in_0_ptr_const_s8 = (ai_i8*)(net_ctx->_activations[0] + 0);
    ai_float* conversion_11_t_out_0_ptr_f32 = (ai_float*)(net_ctx->_outputs[0] + 0);
  
  _STAI_NETWORK_CPU_EVENT_NODE_START_CB(11, 1, {(stai_ptr) conversion_11_t_in_0_ptr_const_s8});
    
  forward_lite_node_convert_integer_is8of32(conversion_11_t_in_0_ptr_const_s8, conversion_11_t_out_0_ptr_f32, conversion_11_t_out_0_shape_h_w_ch_d_prod_const_u32, conversion_11_t_in_0_fmt_scale_const_f32, conversion_11_t_in_0_fmt_zero_const_s8);
    
  _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB(11, 1, {(stai_ptr) conversion_11_t_out_0_ptr_f32});
  }
  /* LITE_KERNEL_SECTION END conversion_11 */
  return net_ctx->_return_code;
}

/*****************************************************************************/
/*  Getters APIs Section  */
STAI_API_ENTRY
stai_size stai_network_cpu_get_context_size()
{
  return (stai_size)STAI_NETWORK_CPU_CONTEXT_SIZE;
}

#if defined(HAVE_NETWORK_CPU_INFO)
STAI_API_ENTRY
stai_return_code stai_network_cpu_get_info(
  stai_network* network,
  stai_network_info* info)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)
  _STAI_SET_ERROR(net_ctx, info==NULL, STAI_ERROR_NETWORK_INVALID_INFO, net_ctx->_return_code)

  // Copy of network info struct
  *info = g_network_cpu_info;

  return STAI_SUCCESS;
}
#endif


STAI_API_ENTRY
stai_return_code stai_network_cpu_get_activations(
  stai_network* network, stai_ptr* activations, stai_size* n_activations)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)

  _STAI_SET_ERROR(net_ctx, !n_activations, STAI_ERROR_NETWORK_INVALID_API_ARGUMENTS, net_ctx->_return_code)
  *n_activations = STAI_NETWORK_CPU_ACTIVATIONS_NUM;
for (stai_size idx=0; activations && (idx<STAI_NETWORK_CPU_ACTIVATIONS_NUM); idx++) {
    // get address of the activations buffers
    activations[idx] = net_ctx->_activations[idx];
  }return net_ctx->_return_code;
}


STAI_API_ENTRY
stai_return_code stai_network_cpu_get_weights(
  stai_network* network, stai_ptr* weights, stai_size* n_weights)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)
  _STAI_SET_ERROR(net_ctx, !n_weights, STAI_ERROR_NETWORK_INVALID_API_ARGUMENTS, net_ctx->_return_code)
  *n_weights = STAI_NETWORK_CPU_WEIGHTS_NUM;
for (stai_size idx=0; weights && (idx<STAI_NETWORK_CPU_WEIGHTS_NUM); idx++) {
    // get address of the weights buffers
    weights[idx] = net_ctx->_weights[idx];
  }return net_ctx->_return_code;
}


STAI_API_ENTRY
stai_return_code stai_network_cpu_get_inputs(
  stai_network* network, stai_ptr* inputs, stai_size* n_inputs)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)
  _STAI_SET_ERROR(net_ctx, !n_inputs, STAI_ERROR_NETWORK_INVALID_API_ARGUMENTS, net_ctx->_return_code)
  *n_inputs = STAI_NETWORK_CPU_IN_NUM;
  for (stai_size idx=0; inputs && (idx<STAI_NETWORK_CPU_IN_NUM); idx++) {
    inputs[idx] = net_ctx->_inputs[idx];
  }
  return net_ctx->_return_code;
}


STAI_API_ENTRY
stai_return_code stai_network_cpu_get_outputs(
  stai_network* network, stai_ptr* outputs, stai_size* n_outputs)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)
  _STAI_SET_ERROR(net_ctx, !n_outputs, STAI_ERROR_NETWORK_INVALID_API_ARGUMENTS, net_ctx->_return_code)
  *n_outputs = STAI_NETWORK_CPU_OUT_NUM;
  for (stai_size idx=0; outputs && (idx<STAI_NETWORK_CPU_OUT_NUM); idx++) {
    outputs[idx] = net_ctx->_outputs[idx];
  }
  return net_ctx->_return_code;
}


STAI_API_ENTRY
stai_return_code stai_network_cpu_get_error(
  stai_network* network)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)

  /* return 1st generated error or STAI_SUCCESS if no errors so far */
  return net_ctx->_return_code;
}


STAI_API_ENTRY
stai_return_code stai_network_cpu_get_states(
  stai_network* network, stai_ptr* states, stai_size* n_states)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)
  _STAI_SET_ERROR(net_ctx, !n_states, STAI_ERROR_NETWORK_INVALID_API_ARGUMENTS, net_ctx->_return_code)
  /* get the number of internals states (supporting multi-heap also for internal states) */
  *n_states = STAI_NETWORK_CPU_STATES_NUM;

  STAI_UNUSED(states)
return net_ctx->_return_code;
}


/*****************************************************************************/
/*  Setters APIs Section  */

STAI_API_ENTRY
stai_return_code stai_network_cpu_set_activations(
  stai_network* network,
  const stai_ptr* activations,
  const stai_size n_activations)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)
const uintptr_t _activations_alignment[] = STAI_NETWORK_CPU_ACTIVATIONS_ALIGNMENTS;
  STAI_PRINT("  [stai_network_cpu_set_activations] network(%p) activations[%d]: %p\n\n", net_ctx, n_activations, activations)
  _STAI_SET_ERROR(net_ctx, !activations,
                  STAI_ERROR_NETWORK_INVALID_API_ARGUMENTS, net_ctx->_return_code)
  _STAI_SET_ERROR(net_ctx, n_activations!=STAI_NETWORK_CPU_ACTIVATIONS_NUM,
                  STAI_ERROR_NETWORK_INVALID_ACTIVATIONS_NUM, net_ctx->_return_code)

  for (stai_size idx=0; activations && idx<STAI_NETWORK_CPU_ACTIVATIONS_NUM; idx++) {
    STAI_PRINT("  activation[%d]: %p\n", idx, activations[idx])
    _STAI_SET_ERROR(net_ctx, activations[idx]==NULL,
                    STAI_ERROR_NETWORK_INVALID_ACTIVATIONS_PTR, net_ctx->_return_code)
    _STAI_SET_ERROR(net_ctx, ((uintptr_t)activations[idx]) & (_activations_alignment[idx]-1),
                    STAI_ERROR_INVALID_BUFFER_ALIGNMENT, net_ctx->_return_code)
    net_ctx->_activations[idx] = activations[idx];
  }
  net_ctx->_inputs[0] = activations[0] + 4016;

  net_ctx->_outputs[0] = activations[0] + 12;
_stai_network_cpu_check(net_ctx);
  return net_ctx->_return_code;
}


STAI_API_ENTRY
stai_return_code stai_network_cpu_set_weights(
  stai_network* network,
  const stai_ptr* weights,
  const stai_size n_weights)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)
const uintptr_t _weights_alignment[] = STAI_NETWORK_CPU_WEIGHTS_ALIGNMENTS;
  _STAI_SET_ERROR(net_ctx, !weights,
                  STAI_ERROR_NETWORK_INVALID_API_ARGUMENTS, net_ctx->_return_code)
  _STAI_SET_ERROR(net_ctx, n_weights!=STAI_NETWORK_CPU_WEIGHTS_NUM,
                  STAI_ERROR_NETWORK_INVALID_WEIGHTS_NUM, net_ctx->_return_code)
  for (stai_size idx=0; weights && idx<STAI_NETWORK_CPU_WEIGHTS_NUM; idx++) {
    STAI_PRINT("  weight[%d]: %p\n", idx, weights[idx])
    _STAI_SET_ERROR(net_ctx, weights[idx]==NULL,
                    STAI_ERROR_NETWORK_INVALID_WEIGHTS_PTR, net_ctx->_return_code)
    _STAI_SET_ERROR(net_ctx, ((uintptr_t)weights[idx]) & (_weights_alignment[idx]-1),
                    STAI_ERROR_INVALID_BUFFER_ALIGNMENT, net_ctx->_return_code)
    net_ctx->_weights[idx] = weights[idx];
  }_stai_network_cpu_check(net_ctx);
  return net_ctx->_return_code;
}


STAI_API_ENTRY
stai_return_code stai_network_cpu_set_inputs(
  stai_network* network,
  const stai_ptr* inputs,
  const stai_size n_inputs)
{
  const uintptr_t _inputs_alignment[] = STAI_NETWORK_CPU_IN_ALIGNMENTS;
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)
  _STAI_SET_ERROR(net_ctx, !inputs,
                  STAI_ERROR_NETWORK_INVALID_API_ARGUMENTS, net_ctx->_return_code)
  _STAI_SET_ERROR(net_ctx, n_inputs!=STAI_NETWORK_CPU_IN_NUM,
                  STAI_ERROR_NETWORK_INVALID_IN_NUM, net_ctx->_return_code)

  for (stai_size idx=0; inputs && idx<STAI_NETWORK_CPU_IN_NUM; idx++) {
    STAI_PRINT("  input[%d]: %p\n", idx, inputs[idx])
    _STAI_SET_ERROR(net_ctx, inputs[idx]==NULL,
                    STAI_ERROR_NETWORK_INVALID_IN_PTR, net_ctx->_return_code)
    _STAI_SET_ERROR(net_ctx, ((uintptr_t)inputs[idx]) & (_inputs_alignment[idx]-1),
                    STAI_ERROR_INVALID_BUFFER_ALIGNMENT, net_ctx->_return_code)
    net_ctx->_inputs[idx] = inputs[idx];
  }

  _stai_network_cpu_check(net_ctx);
  return net_ctx->_return_code;
}


STAI_API_ENTRY
stai_return_code stai_network_cpu_set_outputs(
  stai_network* network,
  const stai_ptr* outputs,
  const stai_size n_outputs)
{
  const uintptr_t _outputs_alignment[] = STAI_NETWORK_CPU_OUT_ALIGNMENTS;
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)
  _STAI_SET_ERROR(net_ctx, !outputs,
                  STAI_ERROR_NETWORK_INVALID_API_ARGUMENTS, net_ctx->_return_code)
  _STAI_SET_ERROR(net_ctx, n_outputs!=STAI_NETWORK_CPU_OUT_NUM,
                  STAI_ERROR_NETWORK_INVALID_OUT_NUM, net_ctx->_return_code)

  for (stai_size idx=0; outputs && idx<n_outputs; idx++) {
    STAI_PRINT("  output[%d]: %p\n", idx, outputs[idx])
    _STAI_SET_ERROR(net_ctx, outputs[idx]==NULL,
                    STAI_ERROR_NETWORK_INVALID_OUT_PTR, net_ctx->_return_code)
    _STAI_SET_ERROR(net_ctx, ((uintptr_t)outputs[idx]) & (_outputs_alignment[idx]-1),
                    STAI_ERROR_INVALID_BUFFER_ALIGNMENT, net_ctx->_return_code)
    net_ctx->_outputs[idx] = outputs[idx];
  }

  _stai_network_cpu_check(net_ctx);
  return net_ctx->_return_code;
}


STAI_API_ENTRY
stai_return_code stai_network_cpu_set_states(
  stai_network* network,
  const stai_ptr* states,
  const stai_size n_states)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)

  STAI_UNUSED(states)
  STAI_UNUSED(n_states)
_stai_network_cpu_check(net_ctx);
  return net_ctx->_return_code;
}

STAI_API_ENTRY
stai_return_code stai_network_cpu_set_callback(
  stai_network* network, const stai_event_cb cb, void* cb_cookie)
{
  _STAI_CONTEXT_ACQUIRE(net_ctx, network)
  STAI_PRINT("  set_callback %p cb %p cookie %p\n", net_ctx, cb, cb_cookie)
  // _STAI_SET_ERROR(net_ctx, cb==NULL, STAI_ERROR_NETWORK_INVALID_CALLBACK, net_ctx->_return_code)
  net_ctx->_callback = cb;
  net_ctx->_callback_cookie = cb_cookie;
  return net_ctx->_return_code;
}

#undef _STAI_SET_ERROR
#undef _STAI_CONTEXT_ALIGNMENT
#undef _STAI_CONTEXT_ACQUIRE
#undef _STAI_NETWORK_CPU_EVENT_NODE_START_CB
#undef _STAI_NETWORK_CPU_EVENT_NODE_STOP_CB
#undef _STAI_NETWORK_CPU_MODEL_SIGNATURE
#undef _STAI_NETWORK_CPU_DATETIME
#undef _STAI_NETWORK_CPU_COMPILE_DATETIME

