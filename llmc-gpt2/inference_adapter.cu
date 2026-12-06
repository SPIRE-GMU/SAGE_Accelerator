#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>

#include <assert.h>

#include <sys/ioctl.h>
#include "../kernel-module/picoevb-rdma-ioctl.h"


#include "llmc/cuda_common.h"

#include "llmc/cuda_utils.cuh"

#include "llmc/rand.h"

#include "llmc/cublas_common.h"

#include "llmc/tokenizer.h"

#include "llmc/zero.cuh"

#include "llmc/sampler.h"

// --- Inference harness additions -------------------------------------------
// std::vector: prompt/reference token sequences; unordered_map: GPT-2 vocab
// lookup for the byte-level encoder; chrono: TTFT / decode throughput timing;
// cmath: log-sum-exp for the answer-only perplexity.
#include <string>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
// ----------- Layer implementations in CUDA -----------
// defines: encoder_forward, encoder_backward
#include "llmc/encoder.cuh"
// defines: layernorm_forward, residual_forward, fused_residual_forward5, layernorm_backward
#include "llmc/layernorm.cuh"
// defines: matmul_cublaslt, matmul_forward, matmul_backward, gelu_forward, gelu_backward_inplace
#include "llmc/matmul.cuh"

#include "llmc/attention.cuh"
// ----------------------------------------------------------------------------
// global vars for I/O
char filename_buffer[512];

// ----------------------------------------------------------------------------
// global vars containing information about the GPU this process is running on
cudaDeviceProp deviceProp; // fills in common_start()
cudaStream_t main_stream;
// buffer size to use for device <-> disk io
constexpr const size_t IO_BUF_SIZE = 32 * 1024 * 1024;
// ----------------------------------------------------------------------------
// GPT-2 model definition

typedef struct
{
    int max_seq_len;       // max sequence length, e.g. 1024
    int vocab_size;        // vocab size, e.g. 50257
    int padded_vocab_size; // padded to e.g. %128==0, 50304
    int num_layers;        // number of layers, e.g. 12
    int num_heads;         // number of heads in attention, e.g. 12
    int channels;          // number of channels, e.g. 768
} GPT2Config;

// the parameters of the model
constexpr const int NUM_PARAMETER_TENSORS = 16;
typedef struct
{
    floatX *wte;      // (V, C)
    floatX *wpe;      // (maxT, C)
    floatX *ln1w;     // (L, C)
    floatX *ln1b;     // (L, C)
    floatX *qkvw;     // (L, 3*C, C)
    floatX *qkvb;     // (L, 3*C)
    floatX *attprojw; // (L, C, C)
    floatX *attprojb; // (L, C)
    floatX *ln2w;     // (L, C)
    floatX *ln2b;     // (L, C)
    floatX *fcw;      // (L, 4*C, C)
    floatX *fcb;      // (L, 4*C)
    floatX *fcprojw;  // (L, C, 4*C)
    floatX *fcprojb;  // (L, C)
    floatX *lnfw;     // (C)
    floatX *lnfb;     // (C)
} ParameterTensors;
static_assert(sizeof(ParameterTensors) == NUM_PARAMETER_TENSORS * sizeof(void *), "Inconsistent sizes!");

void fill_in_parameter_sizes(size_t *param_sizes, size_t *param_sizeof, GPT2Config config)
{
    size_t Vp = config.padded_vocab_size;
    size_t C = config.channels;
    size_t maxT = config.max_seq_len;
    size_t L = config.num_layers;
    param_sizes[0] = Vp * C;           // wte
    param_sizes[1] = maxT * C;         // wpe
    param_sizes[2] = L * C;            // ln1w
    param_sizes[3] = L * C;            // ln1b
    param_sizes[4] = L * (3 * C) * C;  // qkvw
    param_sizes[5] = L * (3 * C);      // qkvb
    param_sizes[6] = L * C * C;        // attprojw
    param_sizes[7] = L * C;            // attprojb
    param_sizes[8] = L * C;            // ln2w
    param_sizes[9] = L * C;            // ln2b
    param_sizes[10] = L * (4 * C) * C; // fcw
    param_sizes[11] = L * (4 * C);     // fcb
    param_sizes[12] = L * C * (4 * C); // fcprojw
    param_sizes[13] = L * C;           // fcprojb
    param_sizes[14] = C;               // lnfw
    param_sizes[15] = C;               // lnfb

    // populate the parameter sizes in bytes (all the same for now, keeping for future use)
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++)
    {
        param_sizeof[i] = sizeof(floatX);
    }
}

constexpr int NUM_ACTIVATION_TENSORS = 21;
typedef struct
{
    floatX *encoded; // (B, T, C)
    floatX *ln1;     // (L, B, T, C)
    float *ln1_mean; // (L, B, T)
    float *ln1_rstd; // (L, B, T)
    floatX *atty;    // (L, B, T, C)
    // cuDNN saves only some statistics information
#if ENABLE_CUDNN
    float *att; // (L, B, NH, T)
#else
    floatX *att; // (L, B, NH, T, T)
#endif

    floatX *residual2; // (L, B, T, C)
    floatX *ln2;       // (L, B, T, C)
    float *ln2_mean;   // (L, B, T)
    float *ln2_rstd;   // (L, B, T)
    floatX *fch;       // (L, B, T, 4*C)
    floatX *fch_gelu;  // (L, B, T, 4*C)
    floatX *residual3; // (L, B, T, C)
    floatX *lnf;       // (B, T, C);   if LN recomputation is enabled (-r 2 and above), will be used for _all_ layernorms
    float *lnf_mean;   // (B, T)
    float *lnf_rstd;   // (B, T)
    float *losses;     // (B, T), will be accumulated in micro-steps
    // adding these two compared to the CPU .c code, needed for attention kernel as buffers
    floatX *qkvr; // (L, B, T, 3*C)
    // in inference mode, this buffer will store the logits
    // in training mode, this buffer will contain the *gradients* of the logits.
    // during the processing of transformer blocks, we will also use this as a
    // general scratchpad buffer. Allocation is made large enough to hold (B, T, 3C),
    // (B, NH, T, T), and (B, T, V) shaped tensors.
    floatX *output;

    // some additional scratch buffers
    floatX *scratch_bt4c; // (B, T, 4*C)
    floatX *scratch_btc;  // (B, T, C)
} ActivationTensors;



struct TensorSpec
{
    void **ptr;
    size_t size;
    DType type;
};

typedef struct
{
    floatX *down_w;
    floatX *down_b;
    floatX *up_w;
    floatX *up_b;
} AdapterParams;

typedef struct
{
    floatX *h;
} AdapterActs;

typedef struct
{
    floatX *down_w;
    floatX *down_b;
    floatX *up_w;
    floatX *up_b;
} AdapterGrads;

typedef struct
{
    GPT2Config config;
    // the weights of the model, and their sizes
    ParameterTensors params;
    size_t param_elements[NUM_PARAMETER_TENSORS];
    size_t param_sizeof[NUM_PARAMETER_TENSORS];
    void *params_memory;
    size_t num_parameters;
    size_t num_parameters_bytes;
    // gradients of the weights
    ParameterTensors grads;
    void *grads_memory;
    // buffers for the AdamW optimizer
    float *m_memory;
    float *v_memory;
    float *master_weights; // is NULL unless fp32 weights is enabled.
    // the activations of the model, and their sizes
    ActivationTensors acts;
    TensorSpec acts_specs[NUM_ACTIVATION_TENSORS];
    void *acts_memory;
    // other run state configuration
    int batch_size;                           // the batch size (B) of current forward pass
    int seq_len;                              // the sequence length (T) of current forward pass
    int *inputs;                              // the input tokens for the current forward pass
    int *targets;                             // the target tokens for the current forward pass
    float mean_loss;                          // after the last backward micro-batch, will be populated with mean loss across all GPUs and micro-steps
    float *accumulated_mean_loss;             // GPU buffer used to accumulate loss across micro-steps
    float *cpu_losses;                        // CPU buffer to copy the losses to, allocated with cudaMallocHost
    unsigned long long rng_state;             // the RNG state for seeding stochastic rounding etc.
    unsigned long long rng_state_last_update; // RNG before last gpt2_update() to re-round identically from master weights
    int use_master_weights;                   // keep master weights copy in float for optim update? 0|1
    bool init_state;                          // set to true if master weights need to be initialized
    int gelu_fusion;                          // fuse gelu via cuBLASLt (0=none, 1=forward, 2=forward+backward)
    int recompute;                            // recompute gelu | layernorm forward during model backward? 0|1|2
    // todo - if other functions need cpu scratch buffers in the future, reuse as generic scratch?
    int *workload_indices; // encoder_backward, B*T*num_c_groups (int)
    int4 *bucket_info;     // encoder_backward, B*T*num_c_groups (int4) - size for worst case

    int use_adapters; 
    int adapter_dim;  
    int freeze_base;  
    AdapterParams adapter;
    AdapterGrads adapter_grads;
    AdapterActs adapter_acts;
    void *adapter_params_mem;
    void *adapter_grads_mem;
    void *adapter_acts_mem;
    size_t adapter_param_elems;

    // LoRA state (only used with -m lora). B is (L, C, r), A is (L, r, C);
    // lora_h is a (B, T, r) scratch reused by every layer.
    int use_lora;
    int lora_rank;
    float lora_alpha;
    floatX *lora_B;
    floatX *lora_A;
    void *lora_mem;
    floatX *lora_h;
    void *lora_h_mem;
} GPT2;

void gpt2_init_common(GPT2 *model)
{
    // common inits outside of the model weights
    // memory lazily initialized in forward()
    model->acts_memory = NULL;
    model->inputs = NULL;
    model->targets = NULL;
    model->accumulated_mean_loss = NULL;
    model->cpu_losses = NULL;
    // the B,T params are determined and set, fixed on first batch in forward()
    model->batch_size = 0;
    model->seq_len = 0;
    model->mean_loss = -1.0f; // -1.0f designates no loss, set at end of forward()
    model->params_memory = NULL;
    // memory lazily initialized in backward()
    model->grads_memory = NULL;
    model->workload_indices = NULL; // on cpu, for encoder_backward
    model->bucket_info = NULL;      // on cpu, for encoder_backward
    // memory lazily initialized in update()
    model->m_memory = NULL;
    model->v_memory = NULL;
    model->master_weights = NULL;
    // other default settings
    model->rng_state = 13371337 + multi_gpu_config.process_rank; // used in stochastic rounding
    model->use_master_weights = 1;                               // safe default: do keep master weights in fp32
    model->init_state = true;
    model->recompute = 1;   // good default: recompute gelu but not layernorm
    model->gelu_fusion = 0; // deviceProp.major >= 9 ? 2 : 0; // default: off for now (default must match main())

    model->use_adapters = 0;
    model->adapter_dim = 32;
    model->freeze_base = 1;
    model->adapter_params_mem = nullptr;
    model->adapter_grads_mem = nullptr;
    model->adapter_acts_mem = nullptr;

    model->use_lora = 0;
    model->lora_rank = 32;
    model->lora_alpha = 32.0f;
    model->lora_B = nullptr;
    model->lora_A = nullptr;
    model->lora_mem = nullptr;
    model->lora_h = nullptr;
    model->lora_h_mem = nullptr;
}
// allocate memory for the parameters and point the individual tensors to the right places
void *malloc_and_point_parameters(ParameterTensors *params, size_t *param_elements, size_t *param_sizeof)
{
    // calculate the total number of parameters and bytes across all tensors
    size_t num_parameters_bytes = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++)
    {
        num_parameters_bytes += param_elements[i] * param_sizeof[i];
    }
    // malloc all parameters all at once on the device
    void *params_memory;
    cudaCheck(cudaMalloc((void **)&params_memory, num_parameters_bytes));
    // assign all the tensors their place in the array
    floatX **ptrs[] = {
        &params->wte, &params->wpe, &params->ln1w, &params->ln1b, &params->qkvw, &params->qkvb,
        &params->attprojw, &params->attprojb, &params->ln2w, &params->ln2b, &params->fcw, &params->fcb,
        &params->fcprojw, &params->fcprojb, &params->lnfw, &params->lnfb};
    char *params_memory_iterator = (char *)params_memory;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++)
    {
        *(ptrs[i]) = (floatX *)params_memory_iterator;
        params_memory_iterator += param_elements[i] * param_sizeof[i];
    }
    return params_memory;
}
void gpt2_allocate_weights(GPT2 *model)
{
    // fill in all the parameter tensor dimensions and types
    fill_in_parameter_sizes(model->param_elements, model->param_sizeof, model->config);
    model->num_parameters = 0;
    model->num_parameters_bytes = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++)
    {
        model->num_parameters += model->param_elements[i];
        model->num_parameters_bytes += model->param_elements[i] * model->param_sizeof[i];
    }
    // create memory for model parameters on the device
    assert(model->params_memory == nullptr);
    model->params_memory = malloc_and_point_parameters(&model->params, model->param_elements, model->param_sizeof);
}

void gpt2_build_from_checkpoint(GPT2 *model, const char *checkpoint_path, bool weight_init = true)
{
    // read in model from a checkpoint file
    FILE *model_file = fopenCheck(checkpoint_path, "rb");
    int model_header[256];
    freadCheck(model_header, sizeof(int), 256, model_file);
    if (model_header[0] != 20240326)
    {
        printf("Bad magic model file\n");
        exit(EXIT_FAILURE);
    }
    int version = model_header[1];
    if (!(version == 3 || version == 5))
    {
        // 3 = fp32, padded vocab
        // 5 = bf16, padded vocab, layernorms also in bf16
        fprintf(stderr, "Bad version in model file\n");
        fprintf(stderr, "---> HINT: try to re-run `python train_gpt2.py`\n");
        exit(EXIT_FAILURE);
    }

    // check if the precision mode of the checkpoing matches the model precision
    if (weight_init)
    {
        if (PRECISION_MODE == PRECISION_BF16 && version != 5)
        {
            fprintf(stderr, "Precision is configured as BF16 but model at %s is not.\n", checkpoint_path);
            fprintf(stderr, "---> HINT: are you sure you're loading a _bf16.bin file?\n");
            exit(EXIT_FAILURE);
        }
        if (PRECISION_MODE == PRECISION_FP32 && version != 3)
        {
            fprintf(stderr, "Precision is configured as FP32 but model at %s is not.\n", checkpoint_path);
            fprintf(stderr, "---> HINT: to turn on FP32 you have to compile like: `make train_gpt2cu PRECISION=FP32`\n");
            fprintf(stderr, "---> HINT: are you sure you're loading a .bin file without any _bf16 in the name?\n");
            exit(EXIT_FAILURE);
        }
    }

    // read in hyperparameters
    model->config.max_seq_len = model_header[2];
    model->config.vocab_size = model_header[3];
    model->config.num_layers = model_header[4];
    model->config.num_heads = model_header[5];
    model->config.channels = model_header[6];
    model->config.padded_vocab_size = model_header[7];

    // allocate memory for the model parameters
    gpt2_allocate_weights(model);

    // read in the parameters if weight_init is true
    if (weight_init)
    {
        assert(model->params_memory != NULL);
        file_to_device(model->params_memory, model_file, model->num_parameters_bytes, IO_BUF_SIZE, main_stream);
    }
    fcloseCheck(model_file);

    // only return from this function once we are certain the params are ready on the GPU
    cudaCheck(cudaDeviceSynchronize());
}
void common_start(bool override_enable_tf32 = true, bool print_device_info = true)
{

    // get CUDA device infos
    cudaCheck(cudaGetDeviceProperties(&deviceProp, multi_gpu_config.local_device_idx));
    if (print_device_info)
    {
        printf("[System]\n");
        printf("Device %d: %s\n", multi_gpu_config.local_device_idx, deviceProp.name);
    }

    // set up the cuda streams. atm everything is on the single main stream
    cudaCheck(cudaStreamCreate(&main_stream));
    nvtxNameCudaStreamA(main_stream, "main stream");

    // set up cuBLAS and cuBLASLt
    cublasCheck(cublasLtCreate(&cublaslt_handle));
    cudaCheck(cudaMalloc(&cublaslt_workspace, cublaslt_workspace_size));

    // TF32 precision is equivalent to torch.set_float32_matmul_precision('high')
    bool enable_tf32 = PRECISION_MODE == PRECISION_FP32 && deviceProp.major >= 8 && override_enable_tf32;
    cublas_compute = enable_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;

#ifdef ENABLE_CUDNN
    create_cudnn();
#endif
}


#define TENSOR_SPEC(pointer, size) TensorSpec{(void **)(&pointer), (size), dtype_of(pointer)};

void fill_in_activation_sizes(const ActivationTensors *data, TensorSpec (&tensors)[NUM_ACTIVATION_TENSORS], size_t B, size_t T, GPT2Config config, int recompute)
{
    size_t Vp = config.padded_vocab_size;
    size_t L = config.num_layers;
    size_t NH = config.num_heads;
    size_t C = config.channels;
    tensors[0] = TENSOR_SPEC(data->encoded, B * T * C);
    // if recompute >= 1 then we will recompute the layernorm forward activation during backward pass
    tensors[1] = TENSOR_SPEC(data->ln1, (recompute < 2) ? L * B * T * C : 0);
    tensors[2] = TENSOR_SPEC(data->ln1_mean, L * B * T);
    tensors[3] = TENSOR_SPEC(data->ln1_rstd, L * B * T);
    tensors[4] = TENSOR_SPEC(data->atty, L * B * T * C);
#ifdef ENABLE_CUDNN
    // FP32 stats tensor for cuDNN to be passed to backward pass
    tensors[5] = TENSOR_SPEC(data->att, L * B * NH * T);
#else
    tensors[5] = TENSOR_SPEC(data->att, L * B * NH * T * T);
#endif
    tensors[6] = TENSOR_SPEC(data->residual2, L * B * T * C);
    // if recompute >= 1 then we will recompute the layernorm forward activation during backward pass
    tensors[7] = TENSOR_SPEC(data->ln2, (recompute < 2) ? L * B * T * C : 0);
    tensors[8] = TENSOR_SPEC(data->ln2_mean, L * B * T);
    tensors[9] = TENSOR_SPEC(data->ln2_rstd, L * B * T);
    tensors[10] = TENSOR_SPEC(data->fch, L * B * T * 4 * C);
    // if recompute >= 1 then we will recompute gelu_forward during backward and use this as scratch buffer
    tensors[11] = TENSOR_SPEC(data->fch_gelu, (recompute < 1) ? L * B * T * 4 * C : B * T * 4 * C);
    tensors[12] = TENSOR_SPEC(data->residual3, L * B * T * C);
    tensors[13] = TENSOR_SPEC(data->lnf, B * T * C);
    tensors[14] = TENSOR_SPEC(data->lnf_mean, B * T);
    tensors[15] = TENSOR_SPEC(data->lnf_rstd, B * T);
    tensors[16] = TENSOR_SPEC(data->losses, B * T);
    tensors[17] = TENSOR_SPEC(data->qkvr, L * B * T * 3 * C);
    tensors[18] = TENSOR_SPEC(data->output, B * T * max(3 * C, max(NH * T, Vp)));

    tensors[19] = TENSOR_SPEC(data->scratch_bt4c, B * T * 4 * C);
    tensors[20] = TENSOR_SPEC(data->scratch_btc, B * T * C);
}


void *malloc_and_point_activations(TensorSpec (&tensors)[NUM_ACTIVATION_TENSORS])
{
    size_t bytes = 0;
    for (size_t i = 0; i < NUM_ACTIVATION_TENSORS; i++)
    {
        bytes += tensors[i].size * sizeof_dtype(tensors[i].type);
    }

    printf0("allocating %d MiB for activations\n", (int)round(bytes / (1024 * 1024)));

    void *acts_memory;
    cudaCheck(cudaMalloc((void **)&acts_memory, bytes));

    // cudaMalloc does not guarantee initial memory values so we memset the allocation here
    // this matters because e.g. non-cuDNN attention assumes the attention buffer is zeroed
    // todo - up to ~100ms on slow GPUs, could theoretically be more selective, but this is safer
    cudaCheck(cudaMemset(acts_memory, 0, bytes));

    char *acts_memory_iterator = (char *)acts_memory;
    for (size_t i = 0; i < NUM_ACTIVATION_TENSORS; i++)
    {
        // extra protection so we don't accidentally use an empty buffer
        if (tensors[i].size == 0)
        {
            *(tensors[i].ptr) = NULL;
        }
        else
        {
            *(tensors[i].ptr) = acts_memory_iterator;
            acts_memory_iterator += tensors[i].size * sizeof_dtype(tensors[i].type);
        }
    }
    return acts_memory;
}
void gpt2_allocate_state(GPT2 *model, int B, int T)
{
    // Inference-only allocation. Training reserved num_parameters*sizeof(floatX)
    // bytes for parameter gradients plus 2*shard_num_parameters*4 B for AdamW
    // m/v and the same again for FP32 master weights; the forward pass touches
    // none of them, so they are omitted entirely.
    // record the current B,T as well
    model->batch_size = B;
    model->seq_len = T;

    // allocate the space
    fill_in_activation_sizes(&model->acts, model->acts_specs, B, T, model->config, model->recompute);
    model->acts_memory = malloc_and_point_activations(model->acts_specs);
    // also create memory for caching inputs and targets
    // (B,T) int token buffer consumed by gpt2_forward. Targets, loss buffers,
    // workload_indices and bucket_info belong to backward/loss and are skipped.
    cudaCheck(cudaMalloc((void **)&model->inputs, B * T * sizeof(int)));

    // Report device memory usage. The activation set is dominated by
    // acts.output (B*T*max(3C, NH*T, Vp) logits) and the attention buffer
    // (L*B*NH*T*T); no optimizer state is present.
    size_t free_mem, total_mem;
    cudaCheck(cudaMemGetInfo(&free_mem, &total_mem));
    size_t bytes_per_sequence = 0;
    for (size_t i = 0; i < NUM_ACTIVATION_TENSORS; i++)
    {
        bytes_per_sequence += model->acts_specs[i].size * sizeof_dtype(model->acts_specs[i].type) / B;
    }
    printf0("device memory usage: %zu MiB / %zu MiB\n", (total_mem - free_mem) >> 20, total_mem >> 20);
    printf0("memory per sequence: %zu MiB\n", bytes_per_sequence >> 20);
    printf0(" -> estimated maximum batch size: %zu\n", B + free_mem / bytes_per_sequence);
}
static void allocate_adapters(GPT2 *model, int B, int T)
{
    if (!model->use_adapters)
        return;
    int L = model->config.num_layers;
    int C = model->config.channels;
    int r = model->adapter_dim;
    size_t ne_down_w = (size_t)L * C * r;
    size_t ne_down_b = (size_t)L * r;
    size_t ne_up_w = (size_t)L * r * C;
    size_t ne_up_b = (size_t)L * C;
    model->adapter_param_elems = ne_down_w + ne_down_b + ne_up_w + ne_up_b;
    size_t bytes = model->adapter_param_elems * sizeof(floatX);
    // Inference: only the parameter copy is allocated; the equal-sized
    // gradient buffer is a training-only cost and adapter_backward is absent.
    cudaCheck(cudaMalloc(&model->adapter_params_mem, bytes));

    char *p = (char *)model->adapter_params_mem;
    model->adapter.down_w = (floatX *)p;
    p += ne_down_w * sizeof(floatX);
    model->adapter.down_b = (floatX *)p;
    p += ne_down_b * sizeof(floatX);
    model->adapter.up_w = (floatX *)p;
    p += ne_up_w * sizeof(floatX);
    model->adapter.up_b = (floatX *)p;

    // activations
    size_t ne_h = (size_t)L * B * T * r;
    cudaCheck(cudaMalloc(&model->adapter_acts_mem, ne_h * sizeof(floatX)));
    model->adapter_acts.h = (floatX *)model->adapter_acts_mem;

    {
        floatX *tmp_down = (floatX *)mallocCheck(ne_down_w * sizeof(floatX));
        float *tmp_down_f32 = (float *)mallocCheck(ne_down_w * sizeof(float));
        mt19937_state rng;
        manual_seed(&rng, 123);
        normal_(tmp_down_f32, ne_down_w, 0.0f, 0.02f, &rng);
        // Convert float to floatX
        for (size_t i = 0; i < ne_down_w; i++) {
            tmp_down[i] = (floatX)tmp_down_f32[i];
        }
        cudaCheck(cudaMemcpy(model->adapter.down_w, tmp_down, ne_down_w * sizeof(floatX), cudaMemcpyHostToDevice));
        free(tmp_down_f32);
        free(tmp_down);

        cudaCheck(cudaMemset(model->adapter.down_b, 0, ne_down_b * sizeof(floatX)));
        cudaCheck(cudaMemset(model->adapter.up_w, 0, ne_up_w * sizeof(floatX)));
        cudaCheck(cudaMemset(model->adapter.up_b, 0, ne_up_b * sizeof(floatX)));
    }
    printf0("adapters: r=%d params=%.2fM (%.2f MiB)\n",
            r, model->adapter_param_elems / 1e6,
            (double)bytes / 1024.0 / 1024.0);
}


void load_adapter(const char *filename, GPT2 *model, int *B, int *L, int *C, int *r, int *T)
{
    FILE *adapter_file = fopenCheck(filename, "rb");
    freadCheck(B, sizeof(int), 1, adapter_file);
    freadCheck(L, sizeof(int), 1, adapter_file);
    freadCheck(C, sizeof(int), 1, adapter_file);
    freadCheck(r, sizeof(int), 1, adapter_file);
    freadCheck(T, sizeof(int), 1, adapter_file);
    model->adapter_dim = *r;
    size_t nelements = (size_t)(*L) * (*C) * (*r);

    file_to_device(model->adapter.down_w, adapter_file, nelements * sizeof(floatX), IO_BUF_SIZE, main_stream);
    nelements = (size_t)(*L) * (*r);
    file_to_device(model->adapter.down_b, adapter_file, nelements * sizeof(floatX), IO_BUF_SIZE, main_stream);
    nelements = (size_t)(*L) * (*r) * (*C);
    file_to_device(model->adapter.up_w, adapter_file, nelements * sizeof(floatX), IO_BUF_SIZE, main_stream);
    nelements = (size_t)(*L) * (*C);
    file_to_device(model->adapter.up_b, adapter_file, nelements * sizeof(floatX), IO_BUF_SIZE, main_stream);
    // nelements = (size_t)(*L) * (*C) * (*r);
    // file_to_device(model->adapter_grads.down_w, adapter_file, nelements * sizeof(floatX), IO_BUF_SIZE, main_stream);
    // nelements = (size_t)(*L) * (*r);
    // file_to_device(model->adapter_grads.down_b, adapter_file, nelements * sizeof(floatX), IO_BUF_SIZE, main_stream);
    // nelements = (size_t)(*L) * (*r) * (*C);
    // file_to_device(model->adapter_grads.up_w, adapter_file, nelements * sizeof(floatX), IO_BUF_SIZE, main_stream);
    // nelements = (size_t)(*L) * (*C);
    // file_to_device(model->adapter_grads.up_b, adapter_file, nelements * sizeof(floatX), IO_BUF_SIZE, main_stream);
    // nelements = (size_t)(*B) * (*L) * (*T) * (*r);
    // file_to_device(model->adapter_acts.h, adapter_file, nelements * sizeof(floatX), IO_BUF_SIZE, main_stream);
    cudaCheck(cudaStreamSynchronize(main_stream));

    // printf0("Loaded adapter\n");
    // print_adapter_params<<<1, 32>>>(model->adapter_acts.h, 10, "h");
    // print_adapter_params<<<1, 32>>>(model->adapter.down_w, 10, "down_w");
    // print_adapter_params<<<1, 32>>>(model->adapter.down_b, 10, "down_b");
    // print_adapter_params<<<1, 32>>>(model->adapter.up_w, 10, "up_w");
    // print_adapter_params<<<1, 32>>>(model->adapter.up_b, 10, "up_b");
    // print_adapter_params<<<1, 32>>>(model->adapter_grads.down_w, 10, "down_w_grad");
    // print_adapter_params<<<1, 32>>>(model->adapter_grads.down_b, 10, "down_b_grad");
    // print_adapter_params<<<1, 32>>>(model->adapter_grads.up_w, 10, "up_w_grad");
    // print_adapter_params<<<1, 32>>>(model->adapter_grads.up_b, 10, "up_b_grad");
    // cudaCheck(cudaStreamSynchronize(main_stream));
    fcloseCheck(adapter_file);
}
void adapter_forward_add(
    floatX *out_btc, // (B,T,C) output, added to existing value
    floatX *in_btc,  // (B,T,C) input
    floatX *h_btr, // (B,T,r) scratch
    floatX *scratch_btc, // (B,T,C) scratch
    floatX *down_w, floatX *down_b,
    floatX *up_w, floatX *up_b,
    int B, int T, int C, int r)
{
    // printf0("adapter_forward_add B=%d T=%d C=%d r=%d\n", B, T, C, r);
    // Down: (B,T,C)->(B,T,r)
    matmul_forward_cublaslt(h_btr, in_btc, down_w, down_b, B, T, C, r, main_stream);
    gelu_forward(h_btr, h_btr, B * T * r, main_stream);
    // Up: (B,T,r)->scratch (B,T,C)
    matmul_forward_cublaslt(scratch_btc, h_btr, up_w, up_b, B, T, r, C, main_stream);
    // out += scratch
    residual_forward(out_btc, out_btc, scratch_btc, B * T * C, main_stream);
}

// ----------------------------------------------------------------------------
// LoRA offload HAL
// ----------------------------------------------------------------------------
// Weight update, for rank r, scaling alpha and trainable B (C,r) / A (r,C):
//     DeltaW = (alpha / r) * B * A                shape (C,C)
// Applied to an input X (B*T,C):
//     X * DeltaW = (alpha / r) * (X * B) * A
//     (B*T,C) * (C,C) = (B*T,C)
// The intermediate H = X*B is (B*T,r), so the flops are 2*B*T*C*r (down) plus
// 2*B*T*r*C (up) instead of 2*B*T*C*C for a dense update.
// In this program the same B/A pair serves both the Q projection (qkv_offset 0)
// and the V projection (qkv_offset 2C) of the fused (B,T,3C) QKV buffer.
static const char *g_lora_backend = "gpu_mock";
static bool g_fpga_notice_done = false;

// qkv_out[(b*T + t)*3C + qkv_offset + c] += scale * delta_btc[(b*T + t)*C + c]
// Grid: one block per token, one thread per channel c. The destination stride
// is 3C because Q, K and V are interleaved per token in the QKV buffer; the
// source stride is C because delta is a dense (B*T,C) matrix.
__global__ void lora_add_strided_kernel(floatX *qkv_out, const floatX *delta_btc,
                                        int B, int T, int C, float scale, int qkv_offset)
{
    int bt = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (bt >= B * T || c >= C) return;
    size_t src = (size_t)bt * C + c;
    size_t dst = (size_t)bt * 3 * C + qkv_offset + c;
#if defined(ENABLE_BF16)
    qkv_out[dst] = __float2bfloat16(__bfloat162float(qkv_out[dst]) + scale * __bfloat162float(delta_btc[src]));
#elif defined(ENABLE_FP16)
    qkv_out[dst] = __float2half(__half2float(qkv_out[dst]) + scale * __half2float(delta_btc[src]));
#else
    qkv_out[dst] += scale * delta_btc[src];
#endif
}

// Hardware boundary for the future FPGA path: the accelerator exposes a 64 KiB
// AXI-MM BRAM chunk, and one token's delta row is 2C bytes in BF16 (C channels
// for Q plus C for V). Hence one chunk holds 65536 / (2C) tokens; with C=768
// that is 42 tokens per chunk and a 64-token step spans two chunks. This is a
// documentation constant only -- no DMA or ioctl is performed here.
void lora_offload_dispatch(floatX *qkv_out, const floatX *x_in, floatX *h_btr,
                           floatX *delta_btc, const floatX *B_w, const floatX *A_w,
                           int B, int T, int C, int r, float scale, int qkv_offset,
                           const char *backend)
{
    if (strcmp(backend, "fpga_stub") == 0)
    {
        if (!g_fpga_notice_done)
        {
            int tokens_per_chunk = 65536 / (2 * C);
            printf0("[lora] fpga_stub: 64 KiB AXI-MM chunk covers %d tokens (2C=%d B/token); "
                    "real B,A and the DMA/ioctl path are not present, falling back to gpu_mock\n",
                    tokens_per_chunk, 2 * C);
            g_fpga_notice_done = true;
        }
        backend = "gpu_mock";
    }
    if (strcmp(backend, "gpu_mock") != 0)
    {
        fprintf(stderr, "Unknown LoRA backend '%s'\n", backend);
        exit(EXIT_FAILURE);
    }
    // cuBLASLt's descriptor API is non-const even though it only reads the
    // operands, so the HAL's const weight pointers are cast at the boundary.
    floatX *x_nc = const_cast<floatX *>(x_in);
    floatX *bw_nc = const_cast<floatX *>(B_w);
    floatX *aw_nc = const_cast<floatX *>(A_w);
    // H = X * B: (B*T,C) x (C,r) -> (B*T,r)
    matmul_forward_cublaslt(h_btr, x_nc, bw_nc, NULL, B, T, C, r, main_stream);
    // Delta = H * A: (B*T,r) x (r,C) -> (B*T,C), with scale folded in below.
    matmul_forward_cublaslt(delta_btc, h_btr, aw_nc, NULL, B, T, r, C, main_stream);
    // Strided add into the Q or V slice of the interleaved (B,T,3C) buffer.
    dim3 block(C < 256 ? C : 256);
    dim3 grid(B * T, CEIL_DIV(C, block.x));
    lora_add_strided_kernel<<<grid, block, 0, main_stream>>>(qkv_out, delta_btc, B, T, C, scale, qkv_offset);
    cudaCheck(cudaGetLastError());
}

// Host-side float -> floatX conversion for checkpoint/adapter uploads.
static inline floatX to_floatX_host(float v)
{
#if defined(ENABLE_BF16)
    return __float2bfloat16(v);
#elif defined(ENABLE_FP16)
    return __float2half(v);
#else
    return v;
#endif
}

// LoRA parameters: per layer, B is (C,r) and A is (r,C). Following the harness
// spec, B ~ N(0, 0.02^2) and A = 0, so DeltaW = 0 at initialization and the
// mock path is numerically identical to base until A is trained.
static void allocate_lora(GPT2 *model, int B, int T)
{
    const int L = model->config.num_layers;
    const int C = model->config.channels;
    const int r = model->lora_rank;
    size_t ne_B = (size_t)L * C * r;
    size_t ne_A = (size_t)L * r * C;
    size_t ne = ne_B + ne_A;
    cudaCheck(cudaMalloc(&model->lora_mem, ne * sizeof(floatX)));
    model->lora_B = (floatX *)model->lora_mem;
    model->lora_A = model->lora_B + ne_B;

    float *tmp = (float *)mallocCheck(ne * sizeof(float));
    mt19937_state rng_state;
    manual_seed(&rng_state, 1337);
    normal_(tmp, ne_B, 0.0f, 0.02f, &rng_state);
    memset(tmp + ne_B, 0, ne_A * sizeof(float));
    // Convert the FP32 host values to floatX before upload: a float is 4 bytes
    // but BF16/FP16 is 2, so a direct 4-byte copy would overflow the buffer.
    floatX *tmpX = (floatX *)mallocCheck(ne * sizeof(floatX));
    for (size_t i = 0; i < ne; i++) tmpX[i] = to_floatX_host(tmp[i]);
    cudaCheck(cudaMemcpy(model->lora_mem, tmpX, ne * sizeof(floatX), cudaMemcpyHostToDevice));
    free(tmpX);
    free(tmp);

    cudaCheck(cudaMalloc(&model->lora_h_mem, (size_t)B * T * r * sizeof(floatX)));
    model->lora_h = (floatX *)model->lora_h_mem;
    printf0("[lora] r=%d alpha=%.3f scale=alpha/r=%.6f params=%.2fM backend=%s\n",
            r, model->lora_alpha, model->lora_alpha / (float)r,
            (double)ne / 1e6, g_lora_backend);
}
void gpt2_forward(GPT2 *model, const int *inputs, size_t B, size_t T)
{
    NVTX_RANGE_FN();
    // we must be careful and use size_t instead of int, otherwise
    // we could overflow int. E.g. l * B * NH * T * T overflows int at B 16.

    // ensure the model was initialized or error out
    if (model->params_memory == NULL)
    {
        printf("Error: model was not initialized properly.\n");
        exit(EXIT_FAILURE);
    }

    // convenience parameters
    const size_t V = model->config.vocab_size;
    const size_t Vp = model->config.padded_vocab_size;
    const size_t L = model->config.num_layers;
    const size_t NH = model->config.num_heads;
    const size_t C = model->config.channels;

    // validate B,T are not larger than the values used at initialisation
    // (smaller B,T are okay for inference only)
    if (B > model->batch_size || T > model->seq_len)
    {
        printf("Model: B=%d T=%d, Desired: B=%d T=%d\n", model->batch_size, model->seq_len, (int)B, (int)T);
        exit(EXIT_FAILURE);
    }

    // copy inputs/targets to the model
    cudaCheck(cudaMemcpy(model->inputs, inputs, B * T * sizeof(int), cudaMemcpyHostToDevice));
    // validate inputs, all indices must be in the range [0, V)
    // we can do this while the copies are already underway
    tokenCheck(inputs, B * T, V);

    // forward pass
    ParameterTensors params = model->params; // for brevity
    ActivationTensors acts = model->acts;
    encoder_forward(acts.encoded, model->inputs, params.wte, params.wpe, B, T, C, main_stream); // encoding goes into residual[0]

    // first layernorm isn't fused
    layernorm_forward((model->recompute < 2) ? acts.ln1 : acts.lnf, acts.ln1_mean, acts.ln1_rstd, acts.encoded, params.ln1w, params.ln1b, B, T, C, main_stream);

    for (int l = 0; l < L; l++)
    {
        NvtxRange layer_range("Layer", l);

        floatX *residual = l == 0 ? acts.encoded : acts.residual3 + (l - 1) * B * T * C;

        // get the pointers of the weights for this layer
        floatX *l_qkvw = params.qkvw + l * 3 * C * C;
        floatX *l_qkvb = params.qkvb + l * 3 * C;
        floatX *l_attprojw = params.attprojw + l * C * C;
        floatX *l_attprojb = params.attprojb + l * C;
        floatX *l_ln2w = params.ln2w + l * C;
        floatX *l_ln2b = params.ln2b + l * C;
        floatX *l_fcw = params.fcw + l * 4 * C * C;
        floatX *l_fcb = params.fcb + l * 4 * C;
        floatX *l_fcprojw = params.fcprojw + l * C * 4 * C;
        floatX *l_fcprojb = params.fcprojb + l * C;

        // get the pointers of the activations for this layer
        floatX *l_ln1 = (model->recompute < 2) ? acts.ln1 + l * B * T * C : acts.lnf;
        floatX *l_qkvr = acts.qkvr + l * B * T * 3 * C;
        floatX *l_atty = acts.atty + l * B * T * C;
        floatX *l_residual2 = acts.residual2 + l * B * T * C;
        floatX *l_ln2 = (model->recompute < 2) ? acts.ln2 + l * B * T * C : acts.lnf;
        float *l_ln2_mean = acts.ln2_mean + l * B * T;
        float *l_ln2_rstd = acts.ln2_rstd + l * B * T;
        floatX *l_fch = acts.fch + l * B * T * 4 * C;
        // reuse the same activation buffer at each layer, as we'll re-compute the gelu during backward
        // very useful because we dramatically reduce VRAM usage, and may be able to fit larger batch size
        floatX *l_fch_gelu = (model->recompute < 1) ? acts.fch_gelu + l * B * T * 4 * C : acts.fch_gelu;
        floatX *l_residual3 = acts.residual3 + l * B * T * C;
        floatX *scratch = (floatX *)acts.output; // used for non-cudnn attention, fcproj, attproj, etc.

// now do the forward pass
#ifdef ENABLE_CUDNN
        float *l_att = (float *)acts.att + l * B * NH * T; // cuDNN needs a smaller FP32 tensor
        matmul_forward_cublaslt(l_qkvr, l_ln1, l_qkvw, l_qkvb, B, T, C, 3 * C, main_stream);
        if (model->use_lora)
        {
            // Q slice: offset 0; V slice: offset 2C (row layout [Q|K|V]).
            floatX *lb = model->lora_B + (size_t)l * C * model->lora_rank;
            floatX *la = model->lora_A + (size_t)l * model->lora_rank * C;
            float sc = model->lora_alpha / (float)model->lora_rank;
            lora_offload_dispatch(l_qkvr, l_ln1, model->lora_h, acts.scratch_btc,
                                  lb, la, B, T, C, model->lora_rank, sc, 0, g_lora_backend);
            lora_offload_dispatch(l_qkvr, l_ln1, model->lora_h, acts.scratch_btc,
                                  lb, la, B, T, C, model->lora_rank, sc, 2 * C, g_lora_backend);
        }
        attention_forward_cudnn(l_atty, (float *)l_att, l_qkvr, B, T, NH, C, main_stream);
#else
        floatX *l_att = acts.att + l * B * NH * T * T;
        if (T != model->seq_len)
        { // unused parts of attention buffer must be zeroed (T-dependent)
            cudaCheck(cudaMemset(l_att, 0, B * NH * T * T * sizeof(floatX)));
        }
        // these are only needed as scratchpads for the forward pass, but
        // need not be stored for backward
        matmul_forward_cublaslt(scratch, l_ln1, l_qkvw, l_qkvb, B, T, C, 3 * C, main_stream);
        if (model->use_lora)
        {
            // Q slice: offset 0; V slice: offset 2C (row layout [Q|K|V]).
            floatX *lb = model->lora_B + (size_t)l * C * model->lora_rank;
            floatX *la = model->lora_A + (size_t)l * model->lora_rank * C;
            float sc = model->lora_alpha / (float)model->lora_rank;
            lora_offload_dispatch(scratch, l_ln1, model->lora_h, acts.scratch_btc,
                                  lb, la, B, T, C, model->lora_rank, sc, 0, g_lora_backend);
            lora_offload_dispatch(scratch, l_ln1, model->lora_h, acts.scratch_btc,
                                  lb, la, B, T, C, model->lora_rank, sc, 2 * C, g_lora_backend);
        }
        attention_forward(l_atty, l_qkvr, l_att, scratch, B, T, C, NH, main_stream);
#endif
        matmul_forward_cublaslt(scratch, l_atty, l_attprojw, l_attprojb, B, T, C, C, main_stream);
        
        // print_adapter_params<<<1,32>>>(scratch, 10, "sc1");
        if (model->use_adapters)
        {
            // adapter. input is l_ln1, output is added to scratch
            int r = model->adapter_dim;
            floatX *h = model->adapter_acts.h + (size_t)l * B * T * r;
            floatX *dw = model->adapter.down_w + (size_t)l * C * r;
            floatX *db = model->adapter.down_b + (size_t)l * r;
            floatX *uw = model->adapter.up_w + (size_t)l * r * C;
            floatX *ub = model->adapter.up_b + (size_t)l * C;


            adapter_forward_add(scratch, l_ln1, h, acts.scratch_btc, dw, db, uw, ub, B, T, C, r);
        }

        if (model->use_adapters)
        {
            // residual add
            residual_forward(l_residual2, residual, scratch, B * T * C, main_stream);
            layernorm_forward(l_ln2, l_ln2_mean, l_ln2_rstd, l_residual2, l_ln2w, l_ln2b, B, T, C, main_stream);
        }
        else
        {
            fused_residual_forward5(l_residual2, l_ln2, l_ln2_mean, l_ln2_rstd,
                                    residual, scratch, l_ln2w, l_ln2b, B * T, C, main_stream);
        }

        // print_adapter_params<<<1,32>>>(scratch, 10, "sc2");
        matmul_forward_cublaslt(l_fch_gelu, l_ln2, l_fcw, l_fcb, B, T, C, 4 * C, main_stream, l_fch, model->gelu_fusion);
        matmul_forward_cublaslt(scratch, l_fch_gelu, l_fcprojw, l_fcprojb, B, T, 4 * C, C, main_stream);
        // OK, fusion across blocks.
        if (l + 1 != L)
        {
            floatX *l_ln1 = (model->recompute < 2) ? acts.ln1 + (l + 1) * B * T * C : acts.lnf;
            float *l_ln1_mean = acts.ln1_mean + (l + 1) * B * T;
            float *l_ln1_rstd = acts.ln1_rstd + (l + 1) * B * T;
            const floatX *l_ln1w = params.ln1w + (l + 1) * C;
            const floatX *l_ln1b = params.ln1b + (l + 1) * C;
            fused_residual_forward5(l_residual3, l_ln1, l_ln1_mean, l_ln1_rstd, l_residual2, scratch, l_ln1w, l_ln1b,
                                    B * T, C, main_stream);
        }
        else
        {
            fused_residual_forward5(l_residual3, acts.lnf, acts.lnf_mean, acts.lnf_rstd, l_residual2, scratch,
                                    params.lnfw, params.lnfb,
                                    B * T, C, main_stream);
        }
    }

    matmul_forward_cublaslt(acts.output, acts.lnf, params.wte, NULL, B, T, C, Vp, main_stream);
    cudaCheck(cudaDeviceSynchronize());
}

void common_free(GPT2 &model)
{
    cudaCheck(cudaStreamDestroy(main_stream));
    cudaCheck(cudaFree(cublaslt_workspace));
    cublasCheck(cublasLtDestroy(cublaslt_handle));
#ifdef ENABLE_CUDNN
    destroy_cudnn();
#endif
}

// ============================================================================
// Prompt tokenization
// ============================================================================
// GPT-2 maps each raw byte to a printable Unicode codepoint ("byte-level BPE")
// before applying merges. Vocabulary ids 0..255 are exactly that byte alphabet
// in bytes_to_unicode() order. We rebuild the 256 entries, map the input text
// into that alphabet, then greedily match the longest vocabulary string at each
// position. This yields valid GPT-2-style token ids but is not the canonical
// merge-rank BPE, so the Python harness passes exact HF ids via --ids/--ref-ids
// for any number that is reported.
static void gpt2_byte_alphabet(std::string out[256])
{
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; b++) bs.push_back(b);      // 33..126
    for (int b = 161; b <= 172; b++) bs.push_back(b);      // 161..172
    for (int b = 174; b <= 255; b++) bs.push_back(b);      // 174..255
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; b++)
    {
        bool present = false;
        for (size_t i = 0; i < bs.size(); i++) if (bs[i] == b) { present = true; break; }
        if (!present) { bs.push_back(b); cs.push_back(256 + n); n++; } // 256..285
    }
    for (size_t i = 0; i < bs.size(); i++)
    {
        int cp = cs[i];
        std::string s;
        if (cp < 0x80) s.push_back((char)cp);
        else if (cp < 0x800)
        {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        else
        {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        out[bs[i]] = s;
    }
}

static void encode_prompt(const Tokenizer &tok, const char *text, std::vector<int> &ids)
{
    static std::unordered_map<std::string, int> vocab;
    if (vocab.empty())
        for (unsigned int i = 0; i < tok.vocab_size; i++)
            vocab.emplace(tok.token_table[i], (int)i);

    std::string byte_utf8[256];
    gpt2_byte_alphabet(byte_utf8);
    std::string u;
    for (const unsigned char *q = (const unsigned char *)text; *q; q++)
        u += byte_utf8[*q];

    size_t pos = 0;
    while (pos < u.size())
    {
        int best_id = -1;
        size_t best_len = 1;
        size_t max_len = std::min<size_t>(64, u.size() - pos);
        for (size_t len = 1; len <= max_len; len++)
        {
            std::unordered_map<std::string, int>::iterator it = vocab.find(u.substr(pos, len));
            if (it != vocab.end()) { best_id = it->second; best_len = len; }
        }
        if (best_id < 0) { pos++; continue; } // every single byte exists, so unreachable
        ids.push_back(best_id);
        pos += best_len;
    }
}

static std::vector<int> read_token_ids(const char *path)
{
    FILE *f = fopenCheck(path, "r");
    std::vector<int> ids;
    int x;
    while (fscanf(f, "%d", &x) == 1) ids.push_back(x);
    fcloseCheck(f);
    return ids;
}

// Adapter file layout: five int32 values (B, L, C, r, T) followed by the
// floatX weights. Only r is needed before allocation: it is the bottleneck
// width of the down (C,r) and up (r,C) projections.
static void peek_adapter_header(const char *path, int *hB, int *hL, int *hC, int *hr, int *hT)
{
    FILE *f = fopenCheck(path, "rb");
    freadCheck(hB, sizeof(int), 1, f);
    freadCheck(hL, sizeof(int), 1, f);
    freadCheck(hC, sizeof(int), 1, f);
    freadCheck(hr, sizeof(int), 1, f);
    freadCheck(hT, sizeof(int), 1, f);
    fcloseCheck(f);
}

static inline float to_float_host(floatX x)
{
#if defined(ENABLE_BF16)
    return __bfloat162float(x);
#elif defined(ENABLE_FP16)
    return __half2float(x);
#else
    return x;
#endif
}

static void print_usage()
{
    printf("Usage: ./inference_adapter -p <prompt> [options]\n"
           "  -e <checkpoint>       base GPT-2 weights (default gpt2_124M_bf16.bin)\n"
           "  -m <base|parallel|lora>  default base\n"
           "  -a <adapter.bin>      parallel adapter weights (default out_adapter/adapter_params_00001000.bin)\n"
           "  -r_rank <int>         LoRA rank r (default 32)\n"
           "  -alpha <float>        LoRA alpha (default 32.0); scale = alpha/r\n"
           "  --backend <gpu_mock|fpga_stub>  default gpu_mock\n"
           "  -p <text>             prompt text (approximate GPT-2 byte-level tokenizer)\n"
           "  --ids <file>          exact prompt token ids (whitespace-separated ints)\n"
           "  -ref <text>           reference answer for answer-only PPL\n"
           "  --ref-ids <file>      exact reference token ids\n"
           "  -g <int>              max new tokens (default 64)\n"
           "  -t <int>              max sequence length (default 1024)\n"
           "  --greedy              argmax decoding instead of sampling\n"
           "  --rep_penalty <float> repetition penalty rho (default 1.0 = off; 1.15 typical)\n"
           "  --pad <int>           force the forward-pass token multiple for all modes\n"
           "                        (default: auto = 64, or 4096/r for parallel)\n"
           "  -s <int>              sampling seed (default 1337)\n");
}

int main(int argc, char *argv[]) {
    const char *model_path = "gpt2_124M_bf16.bin";
    const char *adapter_path = "out_adapter/adapter_params_00001000.bin";
    const char *mode = "base";
    const char *backend = "gpu_mock";
    const char *prompt_text = NULL;
    const char *ref_text = NULL;
    const char *ids_path = NULL;
    const char *ref_ids_path = NULL;
    int genT = 64;
    int T = 1024;
    int rank = 32;
    int seed = 1337;
    float alpha = 32.0f;
    bool greedy = false;
    // rho = 1.0 disables the penalty; >1.0 discourages tokens already generated.
    float rep_penalty = 1.0f;
    int pad_override = 0; // 0 = auto, else forced forward-length multiple in tokens

    // Non-paired parser: boolean flags (--greedy) coexist with value flags.
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-e") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(a, "-m") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(a, "-a") && i + 1 < argc) adapter_path = argv[++i];
        else if ((!strcmp(a, "-r_rank") || !strcmp(a, "--rank")) && i + 1 < argc) rank = atoi(argv[++i]);
        else if (!strcmp(a, "-alpha") && i + 1 < argc) alpha = (float)atof(argv[++i]);
        else if (!strcmp(a, "--backend") && i + 1 < argc) backend = argv[++i];
        else if (!strcmp(a, "-p") && i + 1 < argc) prompt_text = argv[++i];
        else if (!strcmp(a, "--ids") && i + 1 < argc) ids_path = argv[++i];
        else if (!strcmp(a, "-ref") && i + 1 < argc) ref_text = argv[++i];
        else if (!strcmp(a, "--ref-ids") && i + 1 < argc) ref_ids_path = argv[++i];
        else if (!strcmp(a, "-g") && i + 1 < argc) genT = atoi(argv[++i]);
        else if (!strcmp(a, "-t") && i + 1 < argc) T = atoi(argv[++i]);
        else if (!strcmp(a, "-s") && i + 1 < argc) seed = atoi(argv[++i]);
        else if (!strcmp(a, "--greedy")) greedy = true;
        else if (!strcmp(a, "--rep_penalty") && i + 1 < argc) rep_penalty = (float)atof(argv[++i]);
        else if (!strcmp(a, "--pad") && i + 1 < argc) pad_override = atoi(argv[++i]);
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "Unknown or incomplete argument: %s\n", a); print_usage(); return 1; }
    }
    if (strcmp(mode, "base") && strcmp(mode, "parallel") && strcmp(mode, "lora")) {
        fprintf(stderr, "Bad -m %s (expected base|parallel|lora)\n", mode); return 1;
    }
    if (strcmp(backend, "gpu_mock") && strcmp(backend, "fpga_stub")) {
        fprintf(stderr, "Bad --backend %s (expected gpu_mock|fpga_stub)\n", backend); return 1;
    }
    if (!prompt_text && !ids_path)
        prompt_text = "User: What is George Mason University?\nAssistant:";
    g_lora_backend = backend;
    const bool use_parallel = !strcmp(mode, "parallel");
    const bool use_lora = !strcmp(mode, "lora");

    common_start();
    GPT2 model;
    gpt2_init_common(&model);
    gpt2_build_from_checkpoint(&model, model_path);

    model.use_adapters = use_parallel ? 1 : 0;
    model.use_lora = use_lora ? 1 : 0;
    model.lora_rank = rank;
    model.lora_alpha = alpha;

    // Peek the adapter header so allocate_adapters uses the trained rank r
    // instead of the default 32. Header is (B, L, C, r, T).
    if (use_parallel) {
        int hB = 0, hL = 0, hC = 0, hr = 0, hT = 0;
        peek_adapter_header(adapter_path, &hB, &hL, &hC, &hr, &hT);
        if (hL != model.config.num_layers || hC != model.config.channels) {
            fprintf(stderr, "Adapter header L=%d C=%d does not match model L=%d C=%d\n",
                    hL, hC, model.config.num_layers, model.config.channels);
            return 1;
        }
        model.adapter_dim = hr;
        printf("[adapter] header B=%d L=%d C=%d r=%d T=%d -> adapter_dim=%d\n",
               hB, hL, hC, hr, hT, model.adapter_dim);
    }

    const int B = 1;
    gpt2_allocate_state(&model, B, T);
    if (use_parallel) {
        allocate_adapters(&model, B, T);
        int a_B = 0, a_L = 0, a_C = 0, a_r = 0, a_T = 0;
        load_adapter(adapter_path, &model, &a_B, &a_L, &a_C, &a_r, &a_T);
        printf("Loaded parallel adapter: dim=%d, layers=%d, channels=%d\n", a_r, a_L, a_C);
    }
    if (use_lora) allocate_lora(&model, B, T);

    Tokenizer tokenizer;
    tokenizer_init(&tokenizer, "gpt2_tokenizer.bin");
    if (!tokenizer.init_ok) { fprintf(stderr, "Could not load gpt2_tokenizer.bin\n"); return 1; }
    const int V = model.config.vocab_size;          // 50257 real logits
    const int Vp = model.config.padded_vocab_size;  // 50304 row stride
    const int eot_token = tokenizer.eot_token;      // <|endoftext|> = 50256

    std::vector<int> prompt_ids, ref_ids;
    if (ids_path) prompt_ids = read_token_ids(ids_path);
    else encode_prompt(tokenizer, prompt_text, prompt_ids);
    if (ref_ids_path) ref_ids = read_token_ids(ref_ids_path);
    else if (ref_text) encode_prompt(tokenizer, ref_text, ref_ids);

    if (prompt_ids.empty()) prompt_ids.push_back(eot_token);
    if ((int)prompt_ids.size() > T) {
        fprintf(stderr, "Warning: prompt has %zu tokens; truncating to T=%d\n", prompt_ids.size(), T);
        prompt_ids.resize(T);
    }
    for (size_t i = 0; i < ref_ids.size(); i++)
        if (ref_ids[i] < 0 || ref_ids[i] >= V) {
            fprintf(stderr, "Reference token %d out of vocab range [0,%d)\n", ref_ids[i], V);
            return 1;
        }
    const int P = (int)prompt_ids.size();

    // Forward lengths must satisfy each path's vectorization. The parallel
    // adapter's GELU needs N = B*T*r divisible by block_size*x128::size
    // (512*8 = 4096 elements), so T must be a multiple of 4096/r (128 for
    // r=32). Base and LoRA only need a 64-token GEMM tile alignment.
    //
    // --pad <int> forces the *same* multiple in every mode. Latency scales
    // with the padded token count (each forward does 2*B*T*C matmuls per
    // layer), so comparing base (T=64k) against parallel (T=128k) mixes a
    // padding cost into the adapter overhead. Forcing e.g. 128 in all three
    // modes makes total_ms / decode_tok_s a like-for-like measurement.
    // The override is rounded up to a multiple of the mode's own minimum so
    // the GELU divisibility constraint above can never be violated.
    const int min_mult = use_parallel ? (int)CEIL_DIV(4096, model.adapter_dim) : 64;
    int pad_mult = min_mult;
    if (pad_override > 0) {
        pad_mult = (int)CEIL_DIV(pad_override, min_mult) * min_mult;
        printf("[pad] forced forward multiple %d -> %d (mode minimum %d)\n",
               pad_override, pad_mult, min_mult);
    }

    int *gen_tokens = (int *)mallocCheck((size_t)T * sizeof(int));
    for (int i = 0; i < T; i++) gen_tokens[i] = eot_token; // padding is masked by causality
    for (int i = 0; i < P; i++) gen_tokens[i] = prompt_ids[i];

    floatX *cpu_logits_raw = (floatX *)mallocCheck((size_t)V * sizeof(floatX));
    float *cpu_logits = (float *)mallocCheck((size_t)V * sizeof(float));
    unsigned long long sample_rng_state = (unsigned long long)seed;

    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    // Copy row `row` of the (B,T,Vp) logits to host. Row row holds P(token | positions <= row).
    auto fetch_logits = [&](int row) {
        floatX *src = model.acts.output + (size_t)row * Vp;
        cudaCheck(cudaMemcpy(cpu_logits_raw, src, (size_t)V * sizeof(floatX), cudaMemcpyDeviceToHost));
        for (int i = 0; i < V; i++) cpu_logits[i] = to_float_host(cpu_logits_raw[i]);
    };
    auto sample_next = [&](int row) {
        fetch_logits(row);
        // Repetition penalty (Keskar et al. 2019, "Ctrl": preventing the model
        // from repeating itself; identical to HuggingFace's
        // RepetitionPenaltyLogits). For every token id t that already occurs in
        // gen_tokens[0..row] (the causal prefix, including the prompt):
        //     z'[t] = z[t] / rho    if z[t] > 0
        //     z'[t] = z[t] * rho    if z[t] <= 0
        // with rho = rep_penalty. Why the sign matters: softmax(z)_t is strictly
        // increasing in z_t, so a penalty must *lower* z_t. For z_t > 0 division
        // by rho > 1 shrinks it toward 0. For z_t < 0 that same division would
        // move it toward 0, i.e. *raise* it and boost its probability -- the
        // opposite of a penalty. Multiplying a negative z_t by rho > 1 makes it
        // more negative, which is the intended direction. The two branches are
        // therefore one monotone, sign-aware rule: |z'[t]| = rho * |z_t| with
        // sign preserved. rho = 1.0 is the identity, so the default path is
        // numerically untouched.
        //
        // Each distinct token id is penalized exactly once (HF semantics):
        // re-applying rho per occurrence would compound rho^count and make the
        // penalty depend on how many duplicates the prefix holds.
        if (rep_penalty != 1.0f && row >= 0) {
            static std::vector<char> seen;
            if ((int)seen.size() != V) seen.assign(V, 0);
            int n_seen = 0;
            for (int i = 0; i <= row && i < T; i++) {
                int tok = gen_tokens[i];
                if (tok < 0 || tok >= V || seen[tok]) continue; // skip padding/out-of-range/dupes
                seen[tok] = 1;
                n_seen++;
                float z = cpu_logits[tok];
                cpu_logits[tok] = (z > 0.0f) ? z / rep_penalty : z * rep_penalty;
            }
            // Clear only the marked entries; a full memset per token would cost
            // more than the O(row) scan it replaces.
            for (int i = 0; i <= row && i < T; i++) {
                int tok = gen_tokens[i];
                if (tok >= 0 && tok < V) seen[tok] = 0;
            }
            (void)n_seen; // count kept only for clarity; notice prints before the answer
        }
        if (greedy) {
            int best = 0;
            for (int i = 1; i < V; i++) if (cpu_logits[i] > cpu_logits[best]) best = i;
            return best;
        }
        // sample_softmax: p_i = exp(z_i - max z) / sum_j exp(z_j - max z).
        float coin = random_f32(&sample_rng_state);
        return sample_softmax(cpu_logits, V, coin);
    };

    double t_start = now_ms();
    double t_first_token = t_start;

    // Prefill: one forward over the prompt. Length is rounded up to a multiple
    // of 64 for GEMM tile alignment and capped at T; padded rows are eot and
    // are invisible to the last prompt position because attention is causal.
    int pos = P; // index of the next token to be written
    int prefill_len = CEIL_DIV(P, pad_mult) * pad_mult;
    if (prefill_len > T) prefill_len = T;
    if (prefill_len < P) prefill_len = P;
    gpt2_forward(&model, gen_tokens, B, prefill_len);

    // Printed before the block so the notice never lands inside RESPONSE
    // START/END, which the Python harness parses as the answer text.
    if (rep_penalty != 1.0f)
        printf("[rep_penalty] rho=%.3f applied to each distinct prefix token"
               " (z/rho if z>0, z*rho if z<=0)\n", rep_penalty);
    printf("=== RESPONSE START ===\n");
    int generated = 0;
    while (generated < genT && pos < T) {
        int next_token = sample_next(pos - 1); // logits at the last written token
        if (generated == 0) t_first_token = now_ms(); // TTFT = prefill + first sample
        if (next_token == eot_token) break;
        gen_tokens[pos] = next_token;
        pos++;
        generated++;
        safe_printf(tokenizer_decode(&tokenizer, next_token));
        fflush(stdout);
        if (generated >= genT || pos >= T) break;
        int decode_len = CEIL_DIV(pos, pad_mult) * pad_mult;
        if (decode_len > T) decode_len = T;
        if (decode_len < pos) decode_len = pos;
        gpt2_forward(&model, gen_tokens, B, decode_len);
    }
    double t_end = now_ms();
    printf("\n=== RESPONSE END ===\n");

    // Answer-only perplexity. For reference tokens y_0..y_{M-1} at absolute
    // positions P..P+M-1, the prediction for y_i is the logits row P+i-1.
    //     CE_i = -log softmax(z_{P+i-1})[y_i]
    //          = -(z[y_i] - m) + log sum_v exp(z[v] - m),  m = max_v z[v]
    //     PPL  = exp((1/M) * sum_i CE_i)
    // The shift by m leaves softmax unchanged and avoids overflow; the sum is
    // accumulated in double. No prompt tokens are scored.
    double ppl = -1.0;
    int ref_used = 0;
    if (!ref_ids.empty() && P < T) {
        int M = (int)ref_ids.size();
        if (P + M > T) {
            M = T - P;
            fprintf(stderr, "Warning: reference truncated to %d tokens by T=%d\n", M, T);
        }
        if (M > 0) {
            int ppl_len = CEIL_DIV(P + M, pad_mult) * pad_mult;
            if (ppl_len > T) ppl_len = T;
            if (ppl_len < P + M) ppl_len = P + M;
            std::vector<int> seq(ppl_len, eot_token);
            for (int i = 0; i < P; i++) seq[i] = prompt_ids[i];
            for (int i = 0; i < M; i++) seq[P + i] = ref_ids[i];
            gpt2_forward(&model, seq.data(), B, ppl_len);

            double nll = 0.0;
            for (int i = 0; i < M; i++) {
                fetch_logits(P - 1 + i);
                double m = (double)cpu_logits[0];
                for (int v = 1; v < V; v++) if ((double)cpu_logits[v] > m) m = (double)cpu_logits[v];
                double sum = 0.0;
                for (int v = 0; v < V; v++) sum += exp((double)cpu_logits[v] - m);
                int tgt = ref_ids[i];
                nll += -(double)cpu_logits[tgt] + m + log(sum);
            }
            ref_used = M;
            ppl = exp(nll / (double)M);
        }
    }

    double total_ms = t_end - t_start;
    double ttft_ms = t_first_token - t_start;
    // Decode throughput excludes the first token: generated-1 tokens come from
    // the incremental loop over (t_end - t_first_token) milliseconds.
    double decode_tok_s = (generated > 1 && t_end > t_first_token)
                              ? (double)(generated - 1) / ((t_end - t_first_token) / 1000.0)
                              : 0.0;
    char ppl_buf[64];
    if (ppl >= 0.0) snprintf(ppl_buf, sizeof(ppl_buf), "%.4f", ppl);
    else snprintf(ppl_buf, sizeof(ppl_buf), "n/a");
    printf("METRICS mode=%s backend=%s prompt_tok=%d gen_tok=%d ttft_ms=%.3f "
           "decode_tok_s=%.3f total_ms=%.3f ppl=%s\n",
           mode, backend, P, generated, ttft_ms, decode_tok_s, total_ms, ppl_buf);
    (void)ref_used;

    free(gen_tokens);
    free(cpu_logits_raw);
    free(cpu_logits);
    tokenizer_free(&tokenizer);
    common_free(model);
    return 0;
}