#include <stdint.h>
#include "model_weights.h"
#include "test_samples.h"

#if MODEL_INT8
#error Select the M1 or M3 FP32 generated headers, not M2/M4.
#endif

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

    for (oc = 0; oc < 8; ++oc) {
        for (t = 0; t < 126; ++t) {
            acc = conv1_b[oc];
            for (k = 0; k < 9; ++k) {
                acc += input[4*t + k] * conv1_w[oc*9 + k];
            }
            conv1_out[oc][t] = relu(acc);
        }
    }

    for (oc = 0; oc < 8; ++oc) {
        for (t = 0; t < 63; ++t) {
            a = conv1_out[oc][2*t];
            b = conv1_out[oc][2*t + 1];
            pool_out[oc][t] = a > b ? a : b;
        }
    }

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

    for (oc = 0; oc < 12; ++oc) {
        for (r = 0; r < 3; ++r) {
            acc = 0.0f;
            for (k = 0; k < 10; ++k) {
                acc += conv2_out[oc][r*10 + k];
            }
            features[oc*3 + r] = acc / 10.0f;
        }
    }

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

int main(void)
{
    run_verification();
    verification_done = 1;
    while (1) {

    }
}
