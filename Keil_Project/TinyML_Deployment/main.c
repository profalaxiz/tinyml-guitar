#include <stdint.h>
#include "model_weights.h"
#include "test_samples.h"

#if !MODEL_INT8
#error Select M2 or M4 INT8 generated headers.
#endif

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
    int64_t q = p < 0 ? -(((-p) + half) >> REQUANT_SHIFT) : ((p + half) >> REQUANT_SHIFT);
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

    // conv1: [1,512] -> [8,126], kernel 9, stride 4
    for (oc = 0; oc < 8; ++oc) {
        for (t = 0; t < 126; ++t) {
            acc = conv1_b[oc];
            for (k = 0; k < 9; ++k) {
                acc += input[4*t + k] * conv1_w[oc*9 + k];
            }
            conv1_out[oc][t] = requantize(acc, conv1_mult, 1);
        }
    }

    // max pooling: [8,126] -> [8,63]
    for (oc = 0; oc < 8; ++oc) {
        for (t = 0; t < 63; ++t) {
            a = conv1_out[oc][2*t];
            b = conv1_out[oc][2*t + 1];
            pool_out[oc][t] = a > b ? a : b;
        }
    }

    // conv2: [8,63] -> [12,30], kernel 5, stride 2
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

    // temporal avg pooling: [12,30] -> [12,3]
    for (oc = 0; oc < 12; ++oc) {
        for (r = 0; r < 3; ++r) {
            acc = 0;
            for (k = 0; k < 10; ++k) {
                acc += conv2_out[oc][r*10 + k];
            }
            features[oc*3 + r] = (int8_t)((acc + 5) / 10);
        }
    }

    // fully connected: 36 features -> 3 logits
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

int main(void)
{
    run_verification();
    verification_done = 1;  
    while (1) {}
}
