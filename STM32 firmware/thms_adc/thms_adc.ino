// THMS mains measurement for the STM32 (Arduino / STM32duino core).
//
// Replaces the old max-min "peak to peak" sketch. What changes and why:
//  * TRUE RMS instead of max - min. max - min takes the single highest and lowest noisy sample, so
//    noise adds straight into the result and one spike moves it. RMS averages every sample, so noise
//    mostly cancels. This removes the slow up-and-down humps and the high noise floor.
//  * Samples on a fixed clock (1 kHz per channel) instead of "as fast as the loop runs".
//  * 200 ms window = exactly 10 mains cycles at 50 Hz (12 at 60 Hz), so no partial cycle biases the result.
//  * Each reading is averaged 4 times, after one throw-away read that lets the ADC settle when it
//    switches between the voltage and the current channel (the two channels no longer leak into each other).
//  * The DC level of each channel is removed by the maths, so the 1.65 V bias can drift a little.
//  * No delay(): it measures continuously and sends 5 lines per second.
//
// Output (115200 baud, unchanged for the first two fields so the Raspberry Pi code needs no change):
//     VPP:<volts>,IPP:<volts>,VDC:<volts>,IDC:<volts>,CLIP:<0|1>
// VPP / IPP are the true RMS multiplied by 2*sqrt(2). For a sine wave that equals the old peak-to-peak
// value, so the Pi's formula  volts = (VPP / 2) * 0.707 * calibration  gives the RMS directly.
// VDC / IDC are the average voltages at the pins (should be about 1.65 V) and CLIP is 1 if the signal
// touched 0 V or 3.3 V in that window (signal too big: reduce the clamp turns or the load).
//
// After flashing, re-run the dashboard calibration (Zero current, Match voltage, Match current).

#include <Arduino.h>

// Pins, as in the old sketch
static const uint8_t PIN_V   = PA0;  // ZMPT101B voltage output
static const uint8_t PIN_I   = PC1;  // SCT-013-005 current output (tip), sleeve on the 1.65 V bias
static const uint8_t PIN_LED = PA6;  // status LED

static const float    ADC_VREF   = 3.3f;     // supply of the STM32 (the ADC reference)
static const uint32_t ADC_MAX    = 4095;     // 12-bit
static const uint8_t  OVERSAMPLE = 4;        // reads averaged per sample
static const uint32_t SAMPLE_US  = 1000;     // 1 kHz per channel
static const uint16_t N_SAMPLES  = 200;      // 200 ms: whole mains cycles at both 50 and 60 Hz
static const uint32_t RAIL_MARGIN = 8;       // counts from 0 / 4095 that count as "clipping"

static const float TWO_ROOT_TWO = 2.8284271f;

// Sum of OVERSAMPLE reads (0 .. 4*4095) after one dummy read that lets the ADC input settle.
static inline uint16_t readChannel(uint8_t pin) {
  analogRead(pin);
  uint16_t s = 0;
  for (uint8_t k = 0; k < OVERSAMPLE; k++) s += analogRead(pin);
  return s;
}

// NOTE: no function below takes a custom type (struct/class). The Arduino IDE inserts automatic function
// declarations ABOVE any struct defined in the sketch, which makes such functions fail to compile.

// Add one sample to the running sums of a channel.
static inline void accumulate(uint32_t &sum, uint64_t &sumsq, bool &clipped, uint16_t x) {
  sum += x;
  sumsq += (uint64_t)x * x;                 // 64 bit: exact, no rounding
  if (x <= OVERSAMPLE * RAIL_MARGIN || x >= OVERSAMPLE * (ADC_MAX - RAIL_MARGIN)) clipped = true;
}

// mean (volts) and RMS of the AC part (volts) of one channel.
static void finish(uint32_t sum, uint64_t sumsq, float &mean_v, float &rms_v) {
  const float lsb = ADC_VREF / ((float)ADC_MAX * OVERSAMPLE);   // volts per summed count
  const uint64_t n = N_SAMPLES;
  // variance * n^2 = n * sumsq - sum^2: exact integer arithmetic, so no cancellation error.
  const uint64_t num = n * sumsq - (uint64_t)sum * sum;
  const float var = (float)num / (float)(n * n);
  mean_v = ((float)sum / (float)n) * lsb;
  rms_v = sqrtf(var) * lsb;
}

void setup() {
  Serial1.begin(115200);       // PA9 (TX) to Raspberry Pi GPIO 15 (RX)
  analogReadResolution(12);
  pinMode(PIN_V, INPUT_ANALOG);
  pinMode(PIN_I, INPUT_ANALOG);
  pinMode(PIN_LED, OUTPUT);
}

void loop() {
  uint32_t v_sum = 0, i_sum = 0;
  uint64_t v_sumsq = 0, i_sumsq = 0;
  bool clipped = false;

  uint32_t next = micros();
  for (uint16_t n = 0; n < N_SAMPLES; n++) {
    while ((int32_t)(micros() - next) < 0) { }      // wait for the sample instant
    next += SAMPLE_US;
    if ((int32_t)(micros() - next) > (int32_t)SAMPLE_US) next = micros();  // fell behind: resynchronise
    accumulate(v_sum, v_sumsq, clipped, readChannel(PIN_V));
    accumulate(i_sum, i_sumsq, clipped, readChannel(PIN_I));
  }

  float v_mean, v_rms, i_mean, i_rms;
  finish(v_sum, v_sumsq, v_mean, v_rms);
  finish(i_sum, i_sumsq, i_mean, i_rms);

  Serial1.print("VPP:");   Serial1.print(v_rms * TWO_ROOT_TWO, 4);
  Serial1.print(",IPP:");  Serial1.print(i_rms * TWO_ROOT_TWO, 4);
  Serial1.print(",VDC:");  Serial1.print(v_mean, 3);
  Serial1.print(",IDC:");  Serial1.print(i_mean, 3);
  Serial1.print(",CLIP:"); Serial1.println(clipped ? 1 : 0);

  digitalWrite(PIN_LED, !digitalRead(PIN_LED));      // alive
}
