#include <WiFi.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <ArduinoMqttClient.h>
#include <Wire.h>


// CHANGE FOR EACH BOT. Match with specific AprilTag ID
constexpr uint8_t BOT_ID = 1;

// ---- Network configuration (Router specific) ----
const char *ssid = "GL-MT3000-969";
const char *pass = "tanwifi123";

// ---- MQTT configuration ----
// broker is PC-specific (the machine running the broker, assigned on your router's LAN)
// make sure to reserve a static IP for that machine in your router settings
constexpr char broker[] = "192.168.8.214";
constexpr uint16_t port = 1883;
constexpr char publishTopic[] = "/angular";
char subscribeTopic[20];

WiFiClient wifiClient;
MqttClient mqttClient(wifiClient);

// ---- Publish timing ----
constexpr unsigned long publishInterval = 500;
unsigned long lastPublishTime = 0;

// ---- Motor control GPIO (Google: ESP32 Arduino Nano Pinout) ----
constexpr uint8_t enable_b = D1;
constexpr uint8_t input_three = D0;
constexpr uint8_t input_four = D4;

// ---- PWM configuration ----
constexpr uint8_t PWM_CHANNEL_B = 1;
constexpr uint32_t PWM_FREQUENCY = 5000;
constexpr uint8_t PWM_RESOLUTION = 8; // 8-bit duty cycle: 0-255 range
constexpr uint8_t LOWER_BOUND = 0;
constexpr uint8_t UPPER_BOUND = 255;

// ---- Status LED fault codes. RGB LED is active LOW (LOW = on) ----
constexpr uint8_t COLOR_RED = 0;   // MPU
constexpr uint8_t COLOR_GREEN = 1; // WiFi
constexpr uint8_t COLOR_BLUE = 2;  // MQTT

// ---- Peripherals ----
Adafruit_MPU6050 mpu;

// ---- Runtime state ----
uint8_t motorSpeed = 0;

// ---- Forward declarations (definitions are below loop()) ----
bool mpuReady();
bool wifiReady();
bool mqttReady();
void showColor(uint8_t color, bool on);
void waitFor(const char *label, bool (*ready)(), uint8_t color);
void sendSensorData();
void onMqttMessage(int messageSize);

void setup()
{
  Serial.begin(115200);

  // Status LED pins
  pinMode(LED_RED, OUTPUT);
  pinMode(LED_GREEN, OUTPUT);
  pinMode(LED_BLUE, OUTPUT);

  // Build the per-bot subscribe topic
  snprintf(subscribeTopic, sizeof(subscribeTopic), "/commands/bot%d", BOT_ID);

  // Motor control pins
  pinMode(enable_b, OUTPUT);
  pinMode(input_three, OUTPUT);
  pinMode(input_four, OUTPUT);
  digitalWrite(input_three, LOW);
  digitalWrite(input_four, HIGH);

  // PWM (core 2.x API; on a 3.x core use ledcAttach() instead)
  ledcSetup(PWM_CHANNEL_B, PWM_FREQUENCY, PWM_RESOLUTION);
  ledcAttachPin(enable_b, PWM_CHANNEL_B);

  // Bring up each subsystem; LED blinks its color until connected
  WiFi.begin(ssid, pass);
  waitFor("WiFi", wifiReady, COLOR_GREEN);

  waitFor("MQTT", mqttReady, COLOR_BLUE);
  mqttClient.onMessage(onMqttMessage);
  mqttClient.subscribe(subscribeTopic);

  waitFor("MPU6050", mpuReady, COLOR_RED);
  mpu.setAccelerometerRange(MPU6050_RANGE_16_G);
  mpu.setGyroRange(MPU6050_RANGE_250_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
}

void loop()
{
  mqttClient.poll();

  unsigned long now = millis();
  if (now - lastPublishTime >= publishInterval)
  {
    lastPublishTime = now;
    sendSensorData();
  }
}

// ---- Connection checks ----
bool mpuReady() { return mpu.begin(); }
bool wifiReady() { return WiFi.status() == WL_CONNECTED; }
bool mqttReady() { return mqttClient.connect(broker, port) == 1; }

// ---- Status RGB LED (active LOW: LOW = on) ----
void showColor(uint8_t color, bool on)
{
  digitalWrite(LED_RED, HIGH); // all off first
  digitalWrite(LED_GREEN, HIGH);
  digitalWrite(LED_BLUE, HIGH);

  if (!on)
    return;

  switch (color)
  {
    case COLOR_RED:
      digitalWrite(LED_RED, LOW);
      break;
    case COLOR_GREEN:
      digitalWrite(LED_GREEN, LOW);
      break;
    case COLOR_BLUE:
      digitalWrite(LED_BLUE, LOW);
      break;
  }
}

// Blinks `color` at 2 Hz until ready() returns true. A stuck component keeps
// blinking its color, so faults are visible with no serial:
// red = MPU, green = WiFi, blue = MQTT.
void waitFor(const char *label, bool (*ready)(), uint8_t color)
{
  Serial.print(label);
  Serial.print(" connecting");

  const unsigned long halfPeriod = 250;   // 2 Hz blink
  const unsigned long checkPeriod = 1000; // re-test once a second
  unsigned long lastToggle = millis();
  unsigned long lastCheck = millis();
  bool on = false;

  while (true)
  {
    unsigned long now = millis();
    if (now - lastToggle >= halfPeriod)
    {
      lastToggle = now;
      on = !on;
      showColor(color, on);
    }
    if (now - lastCheck >= checkPeriod)
    {
      lastCheck = now;
      Serial.print('.');
      if (ready())
        break;
    }
  }
  showColor(color, false); // off once connected
  Serial.println(" OK");
}

// ---- Sensor publish ----
void sendSensorData()
{
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);
  String payload = "{\"id\": " + String(BOT_ID) + ", \"angular\": " + String(g.gyro.z) + "}";
  Serial.println(payload);

  mqttClient.beginMessage(publishTopic);
  mqttClient.print(payload.c_str());
  mqttClient.endMessage();
}

// ---- MQTT command handler ----
void onMqttMessage(int messageSize)
{
  Serial.print("Received a message on topic '");
  Serial.print(mqttClient.messageTopic());
  Serial.print("': ");

  String message;
  while (mqttClient.available())
  {
    message += (char)mqttClient.read();
  }
  Serial.println(message);

  motorSpeed = message.toInt();
  motorSpeed = constrain(motorSpeed, LOWER_BOUND, UPPER_BOUND);
  ledcWrite(PWM_CHANNEL_B, motorSpeed);
}