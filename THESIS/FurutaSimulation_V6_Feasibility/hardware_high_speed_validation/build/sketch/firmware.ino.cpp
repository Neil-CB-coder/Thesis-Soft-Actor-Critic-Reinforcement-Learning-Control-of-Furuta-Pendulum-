#include <Arduino.h>
#line 1 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
#include <Wire.h>
#include <string.h>

// High-speed identification V1. Run profiles in ascending order.
const int THETA_ZERO_COUNT = 2832;
const float THETA_DIRECTION = -1.0;
const int ALPHA_DOWN_COUNT = 2924;
const int ALPHA_CLOCKWISE_SIGN = 1;
const int MOTOR_DIRECTION = -1;
const int IN1 = 9, IN2 = 10;
const float THETA_CUTOFF_DEG = 25.0;
const unsigned long RECORD_US = 4000000UL;

bool streaming = false, running = false;
unsigned long started = 0, lastSample = 0;
int activePWM = 0;
unsigned long pulseDurationUS = 0;
char activeProfile[8] = "NONE";
char command[24];
uint8_t commandLength = 0;

#line 22 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
void motor(int logical);
#line 36 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
bool encoder(uint8_t channel, uint16_t &value);
#line 48 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
float thetaDegrees(uint16_t raw);
#line 55 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
void stopTest(const char *reason);
#line 63 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
void info();
#line 74 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
bool selectProfile(const char *name);
#line 87 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
void dispatch();
#line 127 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
void setup();
#line 140 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
void loop();
#line 22 "C:\\Users\\Neil Christian\\Documents\\Codex\\2026-09-03\\i-w\\FurutaSimulation_V6_Feasibility\\hardware_high_speed_validation\\firmware\\firmware.ino"
void motor(int logical) {
  int value = constrain(MOTOR_DIRECTION * logical, -255, 255);
  if (value > 0) {
    digitalWrite(IN2, LOW);
    analogWrite(IN1, value);
  } else if (value < 0) {
    digitalWrite(IN1, LOW);
    analogWrite(IN2, -value);
  } else {
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, LOW);
  }
}

bool encoder(uint8_t channel, uint16_t &value) {
  Wire.beginTransmission(0x70);
  Wire.write(1 << channel);
  if (Wire.endTransmission() != 0) return false;
  Wire.beginTransmission(0x36);
  Wire.write(0x0C);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)0x36, (uint8_t)2) != 2) return false;
  value = ((Wire.read() & 15) << 8) | Wire.read();
  return true;
}

float thetaDegrees(uint16_t raw) {
  int delta = (int)raw - THETA_ZERO_COUNT;
  if (delta > 2048) delta -= 4096;
  if (delta < -2048) delta += 4096;
  return THETA_DIRECTION * delta * 360.0 / 4096.0;
}

void stopTest(const char *reason) {
  motor(0);
  running = false;
  streaming = false;
  Serial.print("STOP,");
  Serial.println(reason);
}

void info() {
  Serial.print("READY,HIGH_SPEED_ID_V1,");
  Serial.print(THETA_ZERO_COUNT);
  Serial.print(',');
  Serial.print((int)THETA_DIRECTION);
  Serial.print(',');
  Serial.print(ALPHA_DOWN_COUNT);
  Serial.print(',');
  Serial.println(ALPHA_CLOCKWISE_SIGN);
}

bool selectProfile(const char *name) {
  if (!strcmp(name, "P120")) { activePWM = 120; pulseDurationUS = 120000UL; }
  else if (!strcmp(name, "N120")) { activePWM = -120; pulseDurationUS = 120000UL; }
  else if (!strcmp(name, "P160")) { activePWM = 160; pulseDurationUS = 100000UL; }
  else if (!strcmp(name, "N160")) { activePWM = -160; pulseDurationUS = 100000UL; }
  else if (!strcmp(name, "P200")) { activePWM = 200; pulseDurationUS = 80000UL; }
  else if (!strcmp(name, "N200")) { activePWM = -200; pulseDurationUS = 80000UL; }
  else return false;
  strncpy(activeProfile, name, sizeof(activeProfile) - 1);
  activeProfile[sizeof(activeProfile) - 1] = 0;
  return true;
}

void dispatch() {
  if (!strcmp(command, "STOP")) {
    stopTest("USER");
    return;
  }
  if (running) return;
  if (!strcmp(command, "INFO")) {
    info();
    return;
  }
  if (!strcmp(command, "STREAM")) {
    motor(0);
    streaming = true;
    started = micros();
    lastSample = started;
    Serial.println("BEGIN,STREAM");
    return;
  }
  if (!strncmp(command, "RUN_", 4) && selectProfile(command + 4)) {
    uint16_t thetaRaw, alphaRaw;
    motor(0);
    if (!encoder(0, thetaRaw) || !encoder(1, alphaRaw)) {
      stopTest("ENCODER_ERROR");
      return;
    }
    if (abs(thetaDegrees(thetaRaw)) > 5.0) {
      stopTest("RETURN_THETA_ZERO");
      return;
    }
    running = true;
    streaming = true;
    started = micros();
    lastSample = started;
    Serial.print("BEGIN,RUN_");
    Serial.println(activeProfile);
    return;
  }
  stopTest("UNKNOWN_COMMAND");
}

void setup() {
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  motor(0);
  Serial.begin(115200);
  Wire.begin();
  Wire.setClock(400000);
#ifdef WIRE_HAS_TIMEOUT
  Wire.setWireTimeout(3000, true);
#endif
  info();
}

void loop() {
  while (Serial.available()) {
    char character = Serial.read();
    if (character == '\n') {
      command[commandLength] = 0;
      dispatch();
      commandLength = 0;
    } else if (character != '\r') {
      if (commandLength < sizeof(command) - 1) command[commandLength++] = character;
      else {
        commandLength = 0;
        stopTest("COMMAND_ERROR");
      }
    }
  }
  if (!streaming) return;
  unsigned long now = micros();
  unsigned long elapsed = now - started;
  if (running && elapsed >= RECORD_US) {
    stopTest("COMPLETE");
    return;
  }
  if (now - lastSample < 10000UL) return;
  lastSample = now;
  uint16_t thetaRaw, alphaRaw;
  if (!encoder(0, thetaRaw) || !encoder(1, alphaRaw)) {
    stopTest("ENCODER_ERROR");
    return;
  }
  if (running && abs(thetaDegrees(thetaRaw)) >= THETA_CUTOFF_DEG) {
    stopTest("THETA_LIMIT");
    return;
  }
  int pwm = 0;
  if (running && elapsed >= 750000UL && elapsed < 750000UL + pulseDurationUS) {
    pwm = activePWM;
  }
  motor(pwm);
  Serial.print(micros() - started);
  Serial.print(',');
  Serial.print(thetaRaw);
  Serial.print(',');
  Serial.print(alphaRaw);
  Serial.print(',');
  Serial.println(pwm);
}


