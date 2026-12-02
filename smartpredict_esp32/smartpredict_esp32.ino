/*
  SmartPredict - ESP32 edge node (prototype), v2

  Once per second it publishes ONE JSON message (fields of disabled sensors are left out):
    {"chain":"chain1","machine":7,"t":123456,"rms_g":0.0520,"temp_c":41.30,"current_a":2.40,"rpm":1450}
  Topic: smartpredict/<CHAIN_ID>/<MACHINE_NO>/data    Status (online/offline, retained): .../status
  The message says which production chain and which machine it comes from, so the central
  computer can show "chain, machine number, readings" in the maintenance alert.

  Design (why it is built this way)
    - Core 1, sampler task : woken by a hardware-backed 1 kHz timer; reads the accelerometer
                             (and current ADC) and accumulates sums. Nothing else runs here,
                             so Wi-Fi and MQTT can never disturb the sampling.
    - Core 0, network task : Wi-Fi / MQTT reconnection, publishing, serial log. Blocking here is harmless.
    - Core 0, temp task    : DS18B20 reads (its bit-banged protocol disables interrupts briefly,
                             so it is kept away from the sampling core).
    - Windows go from the sampler to the network task through a queue (oldest dropped if full).
    - Vibration RMS is computed from integer sums (exact, no per-sample floating point).
    - Speed uses pulse timestamps, not pulse counts: ~1 rpm resolution instead of 60 rpm.

  Arduino IDE setup
    Board: "ESP32 Dev Module"   (ESP32 Arduino core 2.0.x or 3.x)
    Libraries (Library Manager): PubSubClient (Nick O'Leary) >= 2.8, OneWire, DallasTemperature

  Wiring (default pins - change below if needed)
    Accelerometer  SDA -> GPIO21, SCL -> GPIO22, VCC -> 3V3, GND -> GND
                   (MPU6050: AD0 -> GND for address 0x68;  ADXL345: SDO -> GND for address 0x53)
    DS18B20        DATA -> GPIO4 with 4.7 kOhm pull-up to 3V3, VCC -> 3V3, GND -> GND
    SCT-013        burden + 1.65 V bias circuit output -> GPIO34
    Speed sensor   OUT -> GPIO27, VCC -> 3V3, GND -> GND
    Status LED     onboard LED on GPIO2: on = connected to the MQTT broker
*/

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include "esp_timer.h"

// ============================ USER SETTINGS ============================
static const char*    WIFI_SSID = "YOUR_WIFI_NAME";
static const char*    WIFI_PASS = "YOUR_WIFI_PASSWORD";
static const char*    MQTT_HOST = "192.168.1.100";   // laptop running Mosquitto
static const uint16_t MQTT_PORT = 1883;
#define CHAIN_ID   "chain1"                          // production chain this machine belongs to
#define MACHINE_NO 7                                 // machine number inside that chain
// topic: smartpredict/chain1/7/data

// Accelerometer: 1 = MPU6050, 2 = ADXL345
#define ACCEL_TYPE 1

// Sensors present (1 = wired, 0 = not wired)
#define USE_TEMP    1
#define USE_CURRENT 0
#define USE_SPEED   0

// Pins
constexpr int PIN_SDA     = 21;
constexpr int PIN_SCL     = 22;
constexpr int PIN_TEMP    = 4;
constexpr int PIN_CURRENT = 34;   // must be an ADC1 pin (32-39); ADC2 does not work with Wi-Fi
constexpr int PIN_SPEED   = 27;
constexpr int PIN_LED     = 2;

// Calibration
constexpr double CURRENT_A_PER_V = 30.0;  // SCT-013-030 (30 A -> 1 V). Check your model.
constexpr double PULSES_PER_REV  = 1.0;   // one strip / one magnet per revolution

// Sampling (leave as is unless you know why)
constexpr uint32_t SAMPLE_PERIOD_US   = 1000;  // 1 kHz
constexpr uint16_t SAMPLES_PER_WINDOW = 1000;  // 1 s window
// ======================================================================

#if ACCEL_TYPE != 1 && ACCEL_TYPE != 2
  #error "ACCEL_TYPE must be 1 (MPU6050) or 2 (ADXL345)"
#endif
#if USE_CURRENT
  static_assert(PIN_CURRENT >= 32 && PIN_CURRENT <= 39, "PIN_CURRENT must be an ADC1 pin (GPIO32-39)");
#endif

#if ACCEL_TYPE == 1
  constexpr uint8_t ACCEL_ADDR = 0x68;
  constexpr double  LSB_PER_G  = 16384.0;   // +/-2 g
#else
  constexpr uint8_t ACCEL_ADDR = 0x53;
  constexpr double  LSB_PER_G  = 256.0;     // full resolution, +/-2 g
#endif

#define STR_(x) #x
#define STR(x) STR_(x)
static const char* TOPIC_DATA   = "smartpredict/" CHAIN_ID "/" STR(MACHINE_NO) "/data";
static const char* TOPIC_STATUS = "smartpredict/" CHAIN_ID "/" STR(MACHINE_NO) "/status";

#ifdef CONFIG_FREERTOS_UNICORE
  constexpr BaseType_t SAMPLER_CORE = 0, NET_CORE = 0;   // single-core chips
#else
  constexpr BaseType_t SAMPLER_CORE = 1, NET_CORE = 0;
#endif
constexpr uint8_t QUEUE_LEN = 10;

struct Window {
  uint32_t tMs;
  float rmsG, tempC, currentA, rpm;      // NAN = not available
  uint16_t overruns, i2cErrors;
};

static QueueHandle_t  windowQueue;
static TaskHandle_t   samplerHandle;
static volatile float latestTempC = NAN;

#if USE_SPEED
static portMUX_TYPE pulseMux = portMUX_INITIALIZER_UNLOCKED;
static volatile uint32_t pCount = 0, pFirstUs = 0, pLastUs = 0;

void IRAM_ATTR onPulse() {
  uint32_t now = micros();
  if (pCount > 0 && (now - pLastUs) < 1000) return;   // debounce: ignore pulses closer than 1 ms
  portENTER_CRITICAL_ISR(&pulseMux);
  if (pCount == 0) pFirstUs = now;
  pLastUs = now;
  pCount++;
  portEXIT_CRITICAL_ISR(&pulseMux);
}
#endif

// ----------------------------- I2C / accelerometer -----------------------------
static bool i2cWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(ACCEL_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

static bool i2cRead(uint8_t reg, uint8_t *buf, uint8_t n) {
  Wire.beginTransmission(ACCEL_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if ((int)Wire.requestFrom((int)ACCEL_ADDR, (int)n) != (int)n) return false;
  for (uint8_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}

static bool accelInit() {
#if ACCEL_TYPE == 1
  bool ok = i2cWrite(0x6B, 0x00);   // wake up
  ok &= i2cWrite(0x1A, 0x01);       // low-pass filter ~184 Hz bandwidth
  ok &= i2cWrite(0x19, 0x00);       // sample rate 1 kHz
  ok &= i2cWrite(0x1C, 0x00);       // +/-2 g
  uint8_t who = 0;
  i2cRead(0x75, &who, 1);
  Serial.printf("MPU6050: WHO_AM_I=0x%02X (clones differ), init %s\n", who, ok ? "ok" : "FAILED");
#else
  uint8_t id = 0;
  i2cRead(0x00, &id, 1);
  bool ok = (id == 0xE5);
  ok &= i2cWrite(0x2D, 0x08);       // measurement mode
  ok &= i2cWrite(0x31, 0x08);       // full resolution, +/-2 g
  ok &= i2cWrite(0x2C, 0x0D);       // 800 Hz output data rate
  Serial.printf("ADXL345: DEVID=0x%02X, init %s\n", id, ok ? "ok" : "FAILED");
#endif
  return ok;
}

// Raw counts, so the sums can be exact integers
static bool accelReadRaw(int16_t &x, int16_t &y, int16_t &z) {
  uint8_t b[6];
#if ACCEL_TYPE == 1
  if (!i2cRead(0x3B, b, 6)) return false;
  x = (int16_t)((b[0] << 8) | b[1]);
  y = (int16_t)((b[2] << 8) | b[3]);
  z = (int16_t)((b[4] << 8) | b[5]);
#else
  if (!i2cRead(0x32, b, 6)) return false;
  x = (int16_t)((b[1] << 8) | b[0]);
  y = (int16_t)((b[3] << 8) | b[2]);
  z = (int16_t)((b[5] << 8) | b[4]);
#endif
  return true;
}

static void i2cBegin() {
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);
  Wire.setTimeOut(5);               // never hang on a stuck bus
}

static void recoverI2C() {
  Serial.println("I2C: no data from accelerometer, resetting the bus");
  Wire.end();
  delay(10);
  i2cBegin();
  accelInit();
}

// ----------------------------- timer tick -----------------------------
static void onTick(void *) {
  xTaskNotifyGive(samplerHandle);   // wake the sampler every SAMPLE_PERIOD_US
}

// ----------------------------- sampler task (core 1) -----------------------------
static void samplerTask(void *) {
  for (;;) {
    int64_t sx = 0, sy = 0, sz = 0, sxx = 0, syy = 0, szz = 0;
    uint32_t nAccel = 0, overruns = 0, i2cErr = 0;
#if USE_CURRENT
    double sMv = 0, sMv2 = 0;
#endif

    ulTaskNotifyTake(pdTRUE, 0);                 // drop ticks that piled up during processing
#if USE_SPEED
    uint32_t t0 = micros();
#endif

    for (uint16_t i = 0; i < SAMPLES_PER_WINDOW; ) {
      uint32_t ticks = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(20));
      if (ticks == 0) continue;                  // timer stalled: keep waiting
      if (ticks > 1) overruns += ticks - 1;      // late wake-up (diagnostic only)
      i++;

      int16_t x, y, z;
      if (accelReadRaw(x, y, z)) {
        sx += x;  sy += y;  sz += z;
        sxx += (int32_t)x * x;
        syy += (int32_t)y * y;
        szz += (int32_t)z * z;
        nAccel++;
      } else {
        i2cErr++;
      }
#if USE_CURRENT
      double mv = analogReadMilliVolts(PIN_CURRENT);
      sMv += mv;
      sMv2 += mv * mv;
#endif
    }

    Window w;
    w.tMs = millis();
    w.overruns  = (uint16_t)(overruns > 65535 ? 65535 : overruns);
    w.i2cErrors = (uint16_t)(i2cErr   > 65535 ? 65535 : i2cErr);

    // vibration RMS of the AC part only (gravity and offset removed)
    w.rmsG = NAN;
    if (nAccel >= (uint32_t)(SAMPLES_PER_WINDOW * 0.9)) {
      double n = (double)nAccel;
      double mx = (double)sx / n, my = (double)sy / n, mz = (double)sz / n;
      double vx = (double)sxx / n - mx * mx;
      double vy = (double)syy / n - my * my;
      double vz = (double)szz / n - mz * mz;
      double v = vx + vy + vz;
      w.rmsG = (float)(sqrt(v > 0 ? v : 0) / LSB_PER_G);
    }

    w.tempC = latestTempC;

    w.currentA = NAN;
#if USE_CURRENT
    {
      double n = (double)SAMPLES_PER_WINDOW;
      double mean = sMv / n;
      double var = sMv2 / n - mean * mean;
      w.currentA = (float)((sqrt(var > 0 ? var : 0) / 1000.0) * CURRENT_A_PER_V);
    }
#endif

    w.rpm = NAN;
#if USE_SPEED
    {
      uint32_t c, f, l;
      portENTER_CRITICAL(&pulseMux);
      c = pCount;  f = pFirstUs;  l = pLastUs;
      pCount = 0;
      portEXIT_CRITICAL(&pulseMux);
      double windowSec = (micros() - t0) / 1e6;
      if (c >= 2)      w.rpm = (float)((c - 1) * 60e6 / ((double)(uint32_t)(l - f) * PULSES_PER_REV));
      else if (c == 1) w.rpm = (float)(60.0 / (PULSES_PER_REV * windowSec));   // slow: at most one pulse
      else             w.rpm = 0.0f;                                           // stopped / stalled
    }
#endif

    if (xQueueSend(windowQueue, &w, 0) != pdTRUE) {      // queue full: drop the oldest
      Window dropped;
      xQueueReceive(windowQueue, &dropped, 0);
      xQueueSend(windowQueue, &w, 0);
    }

    if (nAccel == 0) recoverI2C();
  }
}

// ----------------------------- temperature task (core 0) -----------------------------
#if USE_TEMP
static OneWire oneWire(PIN_TEMP);
static DallasTemperature tempSensor(&oneWire);

static void tempTask(void *) {
  tempSensor.begin();
  tempSensor.setResolution(11);                // 375 ms conversion
  tempSensor.setWaitForConversion(false);
  if (tempSensor.getDeviceCount() == 0) Serial.println("DS18B20: not found (check wiring and pull-up)");
  for (;;) {
    tempSensor.requestTemperatures();
    vTaskDelay(pdMS_TO_TICKS(400));
    float t = tempSensor.getTempCByIndex(0);
    latestTempC = (t != DEVICE_DISCONNECTED_C && t > -50.0f && t < 150.0f) ? t : NAN;
    vTaskDelay(pdMS_TO_TICKS(600));
  }
}
#endif

// ----------------------------- network task (core 0) -----------------------------
static WiFiClient   wifiClient;
static PubSubClient mqtt(wifiClient);

static int buildJson(char *b, size_t cap, const Window &w) {
  int n = snprintf(b, cap, "{\"chain\":\"%s\",\"machine\":%d,\"t\":%lu,\"rms_g\":%.4f",
                   CHAIN_ID, (int)MACHINE_NO, (unsigned long)w.tMs, (double)w.rmsG);
  if (!isnan(w.tempC)    && n < (int)cap) n += snprintf(b + n, cap - n, ",\"temp_c\":%.2f",    (double)w.tempC);
  if (!isnan(w.currentA) && n < (int)cap) n += snprintf(b + n, cap - n, ",\"current_a\":%.2f", (double)w.currentA);
  if (!isnan(w.rpm)      && n < (int)cap) n += snprintf(b + n, cap - n, ",\"rpm\":%.0f",       (double)w.rpm);
  if (n < (int)cap) n += snprintf(b + n, cap - n, "}");
  return n;
}

static void connectMqtt() {
  String id = String("smartpredict-") + String((uint32_t)(ESP.getEfuseMac() >> 24), HEX);
  Serial.print("MQTT: connecting... ");
  // Last Will: the broker publishes "offline" by itself if this node disappears
  if (mqtt.connect(id.c_str(), nullptr, nullptr, TOPIC_STATUS, 1, true, "offline")) {
    mqtt.publish(TOPIC_STATUS, "online", true);
    Serial.println("ok");
  } else {
    Serial.printf("failed (rc=%d)\n", mqtt.state());
  }
}

static void netTask(void *) {
  WiFi.mode(WIFI_STA);
  WiFi.persistent(false);
  WiFi.setAutoReconnect(true);
  WiFi.setSleep(false);                          // lower latency, steadier link
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setKeepAlive(15);
  mqtt.setSocketTimeout(2);
  mqtt.setBufferSize(256);

  uint32_t wifiUpAt = millis(), lastMqttTry = 0;
  for (;;) {
    uint32_t now = millis();

    if (WiFi.status() == WL_CONNECTED) {
      wifiUpAt = now;
      if (!mqtt.connected() && now - lastMqttTry >= 5000) {
        lastMqttTry = now;
        connectMqtt();
      }
    } else if (now - wifiUpAt > 30000) {         // auto-reconnect failed for 30 s: restart the attempt
      Serial.println("Wi-Fi: restarting connection");
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASS);
      wifiUpAt = now;
    }

    mqtt.loop();
    digitalWrite(PIN_LED, mqtt.connected() ? HIGH : LOW);

    Window w;
    if (xQueueReceive(windowQueue, &w, pdMS_TO_TICKS(50)) == pdTRUE) {
      // serial CSV: backup log if the network is down
      Serial.printf("%lu,%.4f,%.2f,%.2f,%.0f,%u,%u\n", (unsigned long)w.tMs, (double)w.rmsG,
                    (double)w.tempC, (double)w.currentA, (double)w.rpm, w.overruns, w.i2cErrors);
      if (!isnan(w.rmsG) && mqtt.connected()) {
        char buf[200];
        buildJson(buf, sizeof(buf), w);
        mqtt.publish(TOPIC_DATA, buf);
      }
    }
  }
}

// ----------------------------- Arduino entry points -----------------------------
void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\nSmartPredict ESP32 node v2");
  Serial.printf("Production chain: %s, machine no. %d\n", CHAIN_ID, (int)MACHINE_NO);
  Serial.printf("Sensors: accel=%s temp=%d current=%d speed=%d\n",
                ACCEL_TYPE == 1 ? "MPU6050" : "ADXL345", USE_TEMP, USE_CURRENT, USE_SPEED);
  Serial.println("t_ms,rms_g,temp_c,current_a,rpm,overruns,i2c_err");

  pinMode(PIN_LED, OUTPUT);
  i2cBegin();
  accelInit();

#if USE_CURRENT
  analogSetPinAttenuation(PIN_CURRENT, ADC_11db);
#endif
#if USE_SPEED
  pinMode(PIN_SPEED, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_SPEED), onPulse, FALLING);
#endif

  windowQueue = xQueueCreate(QUEUE_LEN, sizeof(Window));
  xTaskCreatePinnedToCore(samplerTask, "sampler", 4096, nullptr, 5, &samplerHandle, SAMPLER_CORE);
  xTaskCreatePinnedToCore(netTask,     "net",     6144, nullptr, 2, nullptr,        NET_CORE);
#if USE_TEMP
  xTaskCreatePinnedToCore(tempTask,    "temp",    3072, nullptr, 1, nullptr,        NET_CORE);
#endif

  esp_timer_create_args_t args = {};
  args.callback = onTick;
  args.name = "sample_tick";
  esp_timer_handle_t timer;
  ESP_ERROR_CHECK(esp_timer_create(&args, &timer));
  ESP_ERROR_CHECK(esp_timer_start_periodic(timer, SAMPLE_PERIOD_US));
}

void loop() {
  vTaskDelay(pdMS_TO_TICKS(1000));               // all work happens in the tasks above
}
