#include <WiFi.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <ArduinoMqttClient.h>
#include <Wire.h>

// Network credentials
const char* ssid = "LAPTOP-8Q3DQ891 3820";
const char* pass = "kittyCat8";

WiFiClient wifiClient;
MqttClient mqttClient(wifiClient);

const char broker[] = "192.168.137.1";
const int  port     = 1883;
const char publishTopic[]  = "/angular";
const char subscribeTopic[] = "/commands/bot1";

const long publishInterval = 500;
long lastPublishTime = 0;

// MPU6050 setup
Adafruit_MPU6050 mpu;

// Motor speed variable
int motorSpeed = 0;

// GPIO pins
const int enable_b = 9;
const int input_three = 11;
const int input_four = 12;

// PWM settings
#define PWM_CHANNEL_B 1
#define PWM_FREQUENCY 5000
#define PWM_RESOLUTION 8  // This gives you a range of 0-255 for duty cycle

void setup() {
  Serial.begin(115200);

  // Setup GPIO pins as outputs
  pinMode(enable_b, OUTPUT);
  pinMode(input_three, OUTPUT);
  pinMode(input_four, OUTPUT);

  // Initialize outputs and motor control pins
  digitalWrite(input_three, LOW);
  digitalWrite(input_four, HIGH);

  // Initialize PWM for motor control
  ledcSetup(PWM_CHANNEL_B, PWM_FREQUENCY, PWM_RESOLUTION);
  ledcAttachPin(enable_b, PWM_CHANNEL_B);

  // Connect to Wi-Fi network with SSID and password
  Serial.print("Setting AP (Access Point)…");
    WiFi.begin(ssid, pass);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("You're connected to the network");
  Serial.println();

  Serial.print("Attempting to connect to the MQTT broker: ");
  Serial.println(broker);

  if (!mqttClient.connect(broker, port)) {
    Serial.print("MQTT connection failed! Error code = ");
    Serial.println(mqttClient.connectError());

    while (1);
  }

  Serial.println("You're connected to the MQTT broker!");
  Serial.println();

  mqttClient.onMessage(onMqttMessage); 

  Serial.print("Subscribing to topic: ");
  Serial.println(subscribeTopic);
  mqttClient.subscribe(subscribeTopic);

  // Initialize MPU6050
  // if (!mpu.begin()) {
  //   Serial.println("Failed to find MPU6050 chip");
  //   while (1) {
  //     delay(10);
  //   }
  // }
  // mpu.setAccelerometerRange(MPU6050_RANGE_16_G);
  // mpu.setGyroRange(MPU6050_RANGE_250_DEG);
  // mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
}

// void sendSensorData() {
//   sensors_event_t a, g, temp;
//   mpu.getEvent(&a, &g, &temp);
//   String payload = "{\"id\": 1, \"angular\": " + String(g.gyro.z) + "}";

//   mqttClient.beginMessage(publishTopic);
//   mqttClient.print(payload.c_str());
//   mqttClient.endMessage();
// }

void loop() {
  mqttClient.poll();
  long now = millis();
  if (now - lastPublishTime >= publishInterval) {
    lastPublishTime = now;
    // sendSensorData();
  }
}

void onMqttMessage(int messageSize) {
  Serial.println("Received a message with topic '");
  Serial.print(mqttClient.messageTopic());
  String message;

  // use the Stream interface to print the contents
  while (mqttClient.available()) {
    message += (char) mqttClient.read();
  }
  motorSpeed = message.toInt();
  ledcWrite(PWM_CHANNEL_B, motorSpeed);
}