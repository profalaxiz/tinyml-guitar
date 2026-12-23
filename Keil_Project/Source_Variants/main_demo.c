#include <stdint.h>
#include "model_weights.h"
#include "test_samples.h"

#if MODEL_INT8
static int8_t conv1_out[8][126];
static int8_t pool_out[8][63];
static int8_t conv2_out[12][30];
static int8_t features[36];

volatile int8_t c_logits[NUM_SAMPLES][NUM_CLASSES];
volatile int32_t max_logit_error[NUM_SAMPLES];
volatile uint8_t predicted[NUM_SAMPLES];
volatile uint8_t expected[NUM_SAMPLES];
volatile uint8_t true_labels[NUM_SAMPLES];
volatile uint8_t sample_pass[NUM_SAMPLES];
volatile uint32_t pass_count = 0;
volatile uint32_t verification_done = 0;

static int8_t requantize(int32_t acc, int32_t multiplier, int relu)
{
    int64_t p = (int64_t)acc * multiplier;
    int64_t half = (int64_t)1 << (REQUANT_SHIFT - 1);
    int64_t q = p < 0 ? -(((-p) + half) >> REQUANT_SHIFT)
                      : ((p + half) >> REQUANT_SHIFT);
    int32_t low = relu ? 0 : -127;
    if (q < low) q = low;
    if (q > 127) q = 127;
    return (int8_t)q;
}

static void infer_int8(const int8_t *input, int8_t *logits)
{
    int oc, ic, t, k, r, j;
    int32_t acc;
    int8_t a, b;

    /* Conv1: [1,512] -> [8,126], kernel 9, stride 4. */
    for (oc = 0; oc < 8; ++oc) {
        for (t = 0; t < 126; ++t) {
            acc = conv1_b[oc];
            for (k = 0; k < 9; ++k) {
                acc += input[4*t + k] * conv1_w[oc*9 + k];
            }
            conv1_out[oc][t] = requantize(acc, conv1_mult, 1);
        }
    }

    /* Max pooling: [8,126] -> [8,63]. */
    for (oc = 0; oc < 8; ++oc) {
        for (t = 0; t < 63; ++t) {
            a = conv1_out[oc][2*t];
            b = conv1_out[oc][2*t + 1];
            pool_out[oc][t] = a > b ? a : b;
        }
    }

    /* Conv2: [8,63] -> [12,30], kernel 5, stride 2. */
    for (oc = 0; oc < 12; ++oc) {
        for (t = 0; t < 30; ++t) {
            acc = conv2_b[oc];
            for (ic = 0; ic < 8; ++ic) {
                for (k = 0; k < 5; ++k) {
                    acc += pool_out[ic][2*t + k]
                         * conv2_w[(oc*8 + ic)*5 + k];
                }
            }
            conv2_out[oc][t] = requantize(acc, conv2_mult, 1);
        }
    }

    /* Temporal average pooling: [12,30] -> [12,3].     */
    for (oc = 0; oc < 12; ++oc) {
        for (r = 0; r < 3; ++r) {
            acc = 0;
            for (k = 0; k < 10; ++k) {
                acc += conv2_out[oc][r*10 + k];
            }
            features[oc*3 + r] = (int8_t)((acc + 5) / 10);
        }
    }

    /* Fully connected: 36 features -> 3 logits. */
    for (oc = 0; oc < NUM_CLASSES; ++oc) {
        acc = fc_b[oc];
        for (j = 0; j < 36; ++j) {
            acc += features[j] * fc_w[oc*36 + j];
        }
        logits[oc] = requantize(acc, fc_mult, 0);
    }
}

static uint8_t argmax(const int8_t *logits)
{
    uint8_t best = 0;
    uint8_t j;
    for (j = 1; j < NUM_CLASSES; ++j) {
        if (logits[j] > logits[best]) {
            best = j;
        }
    }
    return best;
}

static void run_verification(void)
{
    int s, j;
    int8_t logits[NUM_CLASSES];
    int32_t err, max_err;
    uint8_t pred;

    pass_count = 0;
    verification_done = 0;
    for (s = 0; s < NUM_SAMPLES; ++s) {
        infer_int8(&test_input[s*INPUT_LENGTH], logits);
        pred = argmax(logits);
        predicted[s] = pred;
        expected[s] = test_expected[s];
        true_labels[s] = test_label[s];
        max_err = 0;
        for (j = 0; j < NUM_CLASSES; ++j) {
            c_logits[s][j] = logits[j];
            err = logits[j] - test_logits[s*NUM_CLASSES + j];
            if (err < 0) err = -err;
            if (err > max_err) max_err = err;
        }
        max_logit_error[s] = max_err;
        sample_pass[s] = (uint8_t)((pred == expected[s]) && (max_err == 0));
        pass_count += sample_pass[s];
    }
}

#else
static float conv1_out[8][126];
static float pool_out[8][63];
static float conv2_out[12][30];
static float features[36];

volatile float c_logits[NUM_SAMPLES][NUM_CLASSES];
volatile float max_logit_error[NUM_SAMPLES];
volatile uint8_t predicted[NUM_SAMPLES];
volatile uint8_t expected[NUM_SAMPLES];
volatile uint8_t true_labels[NUM_SAMPLES];
volatile uint8_t sample_pass[NUM_SAMPLES];
volatile uint32_t pass_count = 0;
volatile uint32_t verification_done = 0;

static float relu(float x)
{
    return x > 0.0f ? x : 0.0f;
}

static void infer_fp32(const float *input, float *logits)
{
    int oc, ic, t, k, r, j;
    float acc, a, b;

    /* Conv1: [1,512] -> [8,126], kernel 9, stride 4. */
    for (oc = 0; oc < 8; ++oc) {
        for (t = 0; t < 126; ++t) {
            acc = conv1_b[oc];
            for (k = 0; k < 9; ++k) {
                acc += input[4*t + k] * conv1_w[oc*9 + k];
            }
            conv1_out[oc][t] = relu(acc);
        }
    }

    /* Max pooling: [8,126] -> [8,63]. */
    for (oc = 0; oc < 8; ++oc) {
        for (t = 0; t < 63; ++t) {
            a = conv1_out[oc][2*t];
            b = conv1_out[oc][2*t + 1];
            pool_out[oc][t] = a > b ? a : b;
        }
    }

    /* Conv2: [8,63] -> [12,30], kernel 5, stride 2. */
    for (oc = 0; oc < 12; ++oc) {
        for (t = 0; t < 30; ++t) {
            acc = conv2_b[oc];
            for (ic = 0; ic < 8; ++ic) {
                for (k = 0; k < 5; ++k) {
                    acc += pool_out[ic][2*t + k]
                         * conv2_w[(oc*8 + ic)*5 + k];
                }
            }
            conv2_out[oc][t] = relu(acc);
        }
    }

    /* Temporal average pooling: [12,30] -> [12,3]. */
    for (oc = 0; oc < 12; ++oc) {
        for (r = 0; r < 3; ++r) {
            acc = 0.0f;
            for (k = 0; k < 10; ++k) {
                acc += conv2_out[oc][r*10 + k];
            }
            features[oc*3 + r] = acc / 10.0f;
        }
    }

    /* Fully connected: 36 features -> 3 logits. */
    for (oc = 0; oc < NUM_CLASSES; ++oc) {
        acc = fc_b[oc];
        for (j = 0; j < 36; ++j) {
            acc += features[j] * fc_w[oc*36 + j];
        }
        logits[oc] = acc;
    }
}

static uint8_t argmax(const float *logits)
{
    uint8_t best = 0;
    uint8_t j;
    for (j = 1; j < NUM_CLASSES; ++j) {
        if (logits[j] > logits[best]) {
            best = j;
        }
    }
    return best;
}

static void run_verification(void)
{
    int s, j;
    float logits[NUM_CLASSES];
    float err, max_err;
    uint8_t pred;

    pass_count = 0;
    verification_done = 0;
    for (s = 0; s < NUM_SAMPLES; ++s) {
        infer_fp32(&test_input[s*INPUT_LENGTH], logits);
        pred = argmax(logits);
        predicted[s] = pred;
        expected[s] = test_expected[s];
        true_labels[s] = test_label[s];
        max_err = 0.0f;
        for (j = 0; j < NUM_CLASSES; ++j) {
            c_logits[s][j] = logits[j];
            err = logits[j] - test_logits[s*NUM_CLASSES + j];
            if (err < 0.0f) err = -err;
            if (err > max_err) max_err = err;
        }
        max_logit_error[s] = max_err;
        sample_pass[s] = (uint8_t)((pred == expected[s]) && (max_err <= 0.001f));
        pass_count += sample_pass[s];
    }
}

#endif

#define REG32(a) (*(volatile uint32_t *)(a))
#define RCC_CFGR_REG   REG32(0x40021004u)
#define RCC_APB1ENR_REG REG32(0x4002101Cu)
#define RCC_APB1RSTR_REG REG32(0x40021010u)
#define TIM2_CR1_REG   REG32(0x40000000u)
#define TIM2_SR_REG    REG32(0x40000010u)
#define TIM2_EGR_REG   REG32(0x40000014u)
#define TIM2_CNT_REG   REG32(0x40000024u)
#define TIM2_PSC_REG   REG32(0x40000028u)
#define TIM2_ARR_REG   REG32(0x4000002Cu)
#define TARGET_TICK_HZ 100000u
#define REPEATS_PER_SAMPLE 34u

extern uint32_t SystemCoreClock;
extern void SystemCoreClockUpdate(void);

volatile uint32_t compiled_model_id = 0;
volatile uint32_t compiled_zero_weights = 0;
volatile uint32_t core_clock_hz = 0;
volatile uint32_t timer_clock_hz = 0;
volatile uint32_t timer_prescaler = 0;
volatile uint32_t timer_tick_hz = 0;
volatile uint32_t benchmark_done = 0;
volatile uint32_t benchmark_error = 0;
volatile uint32_t benchmark_count = 0;
volatile uint32_t total_ticks = 0;
volatile uint32_t min_ticks = 0;
volatile uint32_t max_ticks = 0;
volatile float mean_latency_ms = 0.0f;
volatile float min_latency_ms = 0.0f;
volatile float max_latency_ms = 0.0f;
volatile uint8_t benchmark_prediction = 0;
#if MODEL_INT8
typedef int8_t sample_t;
static void (*volatile inference_call)(const sample_t *, sample_t *) = infer_int8;
#else
typedef float sample_t;
static void (*volatile inference_call)(const sample_t *, sample_t *) = infer_fp32;
#endif

static void identify_model(void)
{
    unsigned i;
    compiled_model_id = (uint32_t)(MODEL_NAME[1] - '0');
    for (i = 0; i < 72; ++i) if (conv1_w[i] == 0) ++compiled_zero_weights;
    for (i = 0; i < 480; ++i) if (conv2_w[i] == 0) ++compiled_zero_weights;
    for (i = 0; i < 108; ++i) if (fc_w[i] == 0) ++compiled_zero_weights;
}

static int timer_init(void)
{
    uint32_t ppre, divider, prescale;
    SystemCoreClockUpdate();
    core_clock_hz = SystemCoreClock;
    ppre = (RCC_CFGR_REG >> 8) & 7u;
    divider = ppre < 4u ? 1u : (1u << (ppre - 3u));
    timer_clock_hz = core_clock_hz / divider;
    if (divider != 1u) timer_clock_hz *= 2u;
    if (timer_clock_hz == 0u || timer_clock_hz % TARGET_TICK_HZ != 0u) return 0;
    prescale = timer_clock_hz / TARGET_TICK_HZ;
    if (prescale == 0u || prescale > 65536u) return 0;
    timer_prescaler = prescale - 1u;
    timer_tick_hz = timer_clock_hz / prescale;
    RCC_APB1ENR_REG |= 1u;
    (void)RCC_APB1ENR_REG;
    RCC_APB1RSTR_REG |= 1u;
    RCC_APB1RSTR_REG &= ~1u;
    TIM2_CR1_REG = 0u;
    TIM2_PSC_REG = timer_prescaler;
    TIM2_ARR_REG = 0xFFFFu;
    TIM2_EGR_REG = 1u; 
    TIM2_SR_REG = 0u;
    return 1;
}

static void run_benchmark(void)
{
    uint32_t rep, s, ticks;
    sample_t logits[NUM_CLASSES];
    if (!timer_init()) { benchmark_error = 2; return; }
    for (rep = 0; rep < REPEATS_PER_SAMPLE; ++rep) {
        for (s = 0; s < NUM_SAMPLES; ++s) {
            TIM2_CNT_REG = 0u;
            TIM2_SR_REG = 0u;
            TIM2_CR1_REG = 1u;
            inference_call(&test_input[s*INPUT_LENGTH], logits);
            benchmark_prediction = argmax(logits);
            TIM2_CR1_REG = 0u;
            ticks = TIM2_CNT_REG & 0xFFFFu;
            if (TIM2_SR_REG & 1u) { benchmark_error = 3; return; }
            if (ticks == 0u) { benchmark_error = 4; return; }
            if (benchmark_count == 0u || ticks < min_ticks) min_ticks = ticks;
            if (ticks > max_ticks) max_ticks = ticks;
            total_ticks += ticks;
            ++benchmark_count;
        }
    }
    mean_latency_ms = (float)total_ticks * 1000.0f /
                      ((float)benchmark_count * (float)timer_tick_hz);
    min_latency_ms = (float)min_ticks * 1000.0f / (float)timer_tick_hz;
    max_latency_ms = (float)max_ticks * 1000.0f / (float)timer_tick_hz;
}


#define RCC_APB2ENR_REG REG32(0x40021018u)
#define RCC_APB2RSTR_REG REG32(0x4002100Cu)
#define AFIO_MAPR_REG REG32(0x40010004u)
#define GPIOA_CRH_REG REG32(0x40010804u)
#define USART1_SR_REG REG32(0x40013800u)
#define USART1_DR_REG REG32(0x40013804u)
#define USART1_BRR_REG REG32(0x40013808u)
#define USART1_CR1_REG REG32(0x4001380Cu)
#define USART1_CR2_REG REG32(0x40013810u)
#define USART1_CR3_REG REG32(0x40013814u)
#define UART_BAUD 9600u
#define UART_TIMEOUT 1000000u
volatile uint32_t uart_done = 0;
volatile uint32_t uart_error = 0; 

static void uart_init(void)
{
    uint32_t ppre, divider, pclk, brr;
    SystemCoreClockUpdate();
    ppre = (RCC_CFGR_REG >> 11) & 7u;
    divider = ppre < 4u ? 1u : (1u << (ppre - 3u));
    pclk = SystemCoreClock / divider;
    brr = (pclk + UART_BAUD/2u) / UART_BAUD;
    if (brr < 16u || brr > 65535u) { uart_error = 1; return; }
    RCC_APB2ENR_REG |= (1u << 0) | (1u << 2) | (1u << 14);
    (void)RCC_APB2ENR_REG;
    RCC_APB2RSTR_REG |= (1u << 14);
    RCC_APB2RSTR_REG &= ~(1u << 14);
    AFIO_MAPR_REG &= ~(1u << 2); /* USART1 default mapping. */
    GPIOA_CRH_REG = (GPIOA_CRH_REG & ~(15u << 4)) | (11u << 4);
    USART1_CR1_REG = 0u;
    USART1_CR2_REG = 0u;
    USART1_CR3_REG = 0u;
    USART1_BRR_REG = brr;
    USART1_CR1_REG = (1u << 13) | (1u << 3);
}

static void uart_putc(char c)
{
    uint32_t timeout = UART_TIMEOUT;
    if (uart_error) return;
    while (!(USART1_SR_REG & (1u << 7)) && timeout) --timeout;
    if (!timeout) { uart_error = 2; return; }
    USART1_DR_REG = (uint8_t)c;
}

static void uart_puts(const char *s)
{
    while (*s && !uart_error) uart_putc(*s++);
}

static void uart_uint(uint32_t value)
{
    char digits[10];
    unsigned n = 0;
    do {
        digits[n++] = (char)('0' + value % 10u);
        value /= 10u;
    } while (value);
    while (n) uart_putc(digits[--n]);
}

static void uart_ms(uint32_t ticks)
{
    uart_uint(ticks / 100u);
    uart_putc('.');
    uart_putc((char)('0' + (ticks / 10u) % 10u));
    uart_putc((char)('0' + ticks % 10u));
    uart_puts(" ms\r\n");
}

static const char *class_name(uint8_t c)
{
    return c == 0 ? "PK" : c == 1 ? "MU" : c == 2 ? "FS" : "?";
}

static void print_results(void)
{
    unsigned s;
    uint32_t timeout = UART_TIMEOUT;
    uart_init();
    if (uart_error) return;
    uart_puts("\r\nTinyML Guitar - STM32F103C8\r\nModel: ");
    uart_puts(MODEL_NAME);
#if MODEL_INT8
    uart_puts(" (INT8)\r\n");
#else
    uart_puts(" (FP32)\r\n");
#endif
    uart_puts("Zero weights: "); uart_uint(compiled_zero_weights);
    uart_puts("/660\r\n");
    for (s = 0; s < NUM_SAMPLES; ++s) {
        uart_puts("Sample "); uart_uint(s);
        uart_puts(": true="); uart_puts(class_name(true_labels[s]));
        uart_puts(" predicted="); uart_puts(class_name(predicted[s]));
        uart_puts(" reference="); uart_puts(class_name(expected[s]));
        uart_puts(sample_pass[s] ? " [PASS]\r\n" : " [FAIL]\r\n");
    }
    uart_puts("Verification: "); uart_uint(pass_count);
    uart_putc('/'); uart_uint(NUM_SAMPLES); uart_puts("\r\n");
    uart_puts("Benchmark runs: "); uart_uint(benchmark_count); uart_puts("\r\n");
    uart_puts("Benchmark error: "); uart_uint(benchmark_error); uart_puts("\r\n");
    if (!benchmark_error && benchmark_count && timer_tick_hz == 100000u) {
        uart_puts("Mean latency: "); uart_ms((total_ticks + benchmark_count/2u) / benchmark_count);
        uart_puts("Min latency: "); uart_ms(min_ticks);
        uart_puts("Max latency: "); uart_ms(max_ticks);
    }
    uart_puts("Done (simulator; preprocessed inputs).\r\n");
    if (uart_error) return;
    while (!(USART1_SR_REG & (1u << 6)) && timeout) --timeout;
    if (!timeout) { uart_error = 3; return; }
    uart_done = 1;
}

int main(void)
{
    identify_model();
    run_verification();
    verification_done = 1;
    if (pass_count == NUM_SAMPLES) run_benchmark();
    else benchmark_error = 1;
    benchmark_done = 1;
    print_results(); 
    while (1) { }
}
