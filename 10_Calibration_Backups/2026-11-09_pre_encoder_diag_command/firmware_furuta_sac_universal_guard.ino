#include <Wire.h>
#include <stdlib.h>
#include <string.h>

// Policy-neutral Furuta safety firmware for V8 unloaded and V11 weighted runs.
// The Raspberry Pi selects the policy and its tighter software theta limit.
// This Nano independently enforces the final hardware cutoff.
const char FIRMWARE_ID[] = "FURUTA_SAC_UNIVERSAL_GUARD_V1";

const int THETA_ZERO_COUNT = 3427;
const float THETA_DIRECTION = -1.0f;
const int ALPHA_DOWN_COUNT = 2924;  // Equivalent upright-zero count: 876.
const int ALPHA_CLOCKWISE_SIGN = 1;
const int MOTOR_DIRECTION = -1;

const int IN1 = 9;
const int IN2 = 10;
const uint8_t TCA9548A_ADDRESS = 0x70;
const uint8_t AS5600_ADDRESS = 0x36;
const uint8_t THETA_CHANNEL = 0;
const uint8_t ALPHA_CHANNEL = 1;

const unsigned long SAMPLE_PERIOD_US = 10000UL;   // 100 Hz.
const unsigned long COMMAND_TIMEOUT_US = 60000UL; // Six missed cycles.
const float ARM_THETA_TOLERANCE_DEG = 5.0f;
const float ARM_ALPHA_TOLERANCE_DEG = 15.0f;
const float THETA_CUTOFF_DEG = 170.0f;
const int HARD_PWM_LIMIT = 255;

enum FaultCode : uint8_t {
  FAULT_NONE = 0,
  FAULT_WATCHDOG = 1,
  FAULT_THETA_LIMIT = 2,
  FAULT_ENCODER = 3,
  FAULT_COMMAND = 4,
  FAULT_START_POSE = 5
};

bool streaming = false;
bool armed = false;
FaultCode fault = FAULT_NONE;
int appliedPWM = 0;
unsigned long lastCommandUS = 0;
unsigned long lastSampleUS = 0;
unsigned long lastSequence = 0;
char commandBuffer[48];
uint8_t commandLength = 0;

int wrappedCount(int delta) {
  while (delta > 2047) delta -= 4096;
  while (delta < -2048) delta += 4096;
  return delta;
}

float thetaDegrees(uint16_t raw) {
  return THETA_DIRECTION * wrappedCount((int)raw - THETA_ZERO_COUNT)
         * 360.0f / 4096.0f;
}

float alphaDownErrorDegrees(uint16_t raw) {
  return ALPHA_CLOCKWISE_SIGN * wrappedCount((int)raw - ALPHA_DOWN_COUNT)
         * 360.0f / 4096.0f;
}

void motor(int logicalPWM) {
  int value = constrain(MOTOR_DIRECTION * logicalPWM, -HARD_PWM_LIMIT, HARD_PWM_LIMIT);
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

void stopMotor(FaultCode reason) {
  motor(0);
  appliedPWM = 0;
  armed = false;
  fault = reason;
}

bool encoder(uint8_t channel, uint16_t &value) {
  Wire.beginTransmission(TCA9548A_ADDRESS);
  Wire.write(1 << channel);
  if (Wire.endTransmission() != 0) return false;

  Wire.beginTransmission(AS5600_ADDRESS);
  Wire.write(0x0C);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(AS5600_ADDRESS, (uint8_t)2) != 2) return false;
  value = ((Wire.read() & 15) << 8) | Wire.read();
  return true;
}

bool readBothEncoders(uint16_t &thetaRaw, uint16_t &alphaRaw) {
  return encoder(THETA_CHANNEL, thetaRaw) && encoder(ALPHA_CHANNEL, alphaRaw);
}

bool safeStartPose(uint16_t thetaRaw, uint16_t alphaRaw) {
  return abs(thetaDegrees(thetaRaw)) <= ARM_THETA_TOLERANCE_DEG
         && abs(alphaDownErrorDegrees(alphaRaw)) <= ARM_ALPHA_TOLERANCE_DEG;
}

void printInfo() {
  Serial.print("READY,");
  Serial.print(FIRMWARE_ID);
  Serial.print(','); Serial.print(THETA_ZERO_COUNT);
  Serial.print(','); Serial.print((int)THETA_DIRECTION);
  Serial.print(','); Serial.print(ALPHA_DOWN_COUNT);
  Serial.print(','); Serial.print(ALPHA_CLOCKWISE_SIGN);
  Serial.print(','); Serial.print(MOTOR_DIRECTION);
  Serial.print(','); Serial.print(THETA_CUTOFF_DEG, 1);
  Serial.print(','); Serial.print(HARD_PWM_LIMIT);
  Serial.println(",100");
}

bool parsePWMCommand(char *text, unsigned long &sequence, int &pwm) {
  if (strncmp(text, "PWM,", 4) != 0) return false;
  char *cursor = text + 4;
  char *comma = strchr(cursor, ',');
  if (comma == NULL) return false;
  *comma = '\0';
  char *endSequence = NULL;
  char *endPWM = NULL;
  unsigned long parsedSequence = strtoul(cursor, &endSequence, 10);
  long parsedPWM = strtol(comma + 1, &endPWM, 10);
  if (endSequence == cursor || *endSequence != '\0') return false;
  if (endPWM == comma + 1 || *endPWM != '\0') return false;
  sequence = parsedSequence;
  pwm = constrain((int)parsedPWM, -HARD_PWM_LIMIT, HARD_PWM_LIMIT);
  return true;
}

void dispatchCommand() {
  if (!strcmp(commandBuffer, "INFO")) {
    printInfo();
    return;
  }

  if (!strcmp(commandBuffer, "STOP")) {
    stopMotor(FAULT_NONE);
    streaming = true;
    Serial.println("STOP,USER");
    return;
  }

  if (!strcmp(commandBuffer, "STREAM")) {
    stopMotor(FAULT_NONE);
    streaming = true;
    Serial.println("BEGIN,STREAM");
    return;
  }

  if (!strcmp(commandBuffer, "RESET")) {
    uint16_t thetaRaw, alphaRaw;
    stopMotor(FAULT_NONE);
    if (!readBothEncoders(thetaRaw, alphaRaw)) {
      stopMotor(FAULT_ENCODER);
      Serial.println("FAULT,ENCODER");
      return;
    }
    if (!safeStartPose(thetaRaw, alphaRaw)) {
      stopMotor(FAULT_START_POSE);
      Serial.println("FAULT,START_POSE");
      return;
    }
    fault = FAULT_NONE;
    streaming = true;
    Serial.println("RESET,OK");
    return;
  }

  if (!strcmp(commandBuffer, "ARM")) {
    uint16_t thetaRaw, alphaRaw;
    motor(0);
    appliedPWM = 0;
    if (fault != FAULT_NONE) {
      Serial.println("FAULT,RESET_REQUIRED");
      return;
    }
    if (!readBothEncoders(thetaRaw, alphaRaw)) {
      stopMotor(FAULT_ENCODER);
      Serial.println("FAULT,ENCODER");
      return;
    }
    if (!safeStartPose(thetaRaw, alphaRaw)) {
      stopMotor(FAULT_START_POSE);
      Serial.println("FAULT,START_POSE");
      return;
    }
    armed = true;
    streaming = true;
    lastCommandUS = micros();
    Serial.println("ARMED");
    return;
  }

  unsigned long sequence;
  int pwm;
  if (parsePWMCommand(commandBuffer, sequence, pwm)) {
    if (!armed || fault != FAULT_NONE) {
      Serial.println("FAULT,NOT_ARMED");
      return;
    }
    lastSequence = sequence;
    appliedPWM = pwm;
    lastCommandUS = micros();
    motor(appliedPWM);
    return;
  }

  stopMotor(FAULT_COMMAND);
  Serial.println("FAULT,COMMAND");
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
  printInfo();
}

void loop() {
  while (Serial.available()) {
    char character = Serial.read();
    if (character == '\n') {
      commandBuffer[commandLength] = '\0';
      if (commandLength > 0) dispatchCommand();
      commandLength = 0;
    } else if (character != '\r') {
      if (commandLength < sizeof(commandBuffer) - 1) {
        commandBuffer[commandLength++] = character;
      } else {
        commandLength = 0;
        stopMotor(FAULT_COMMAND);
        Serial.println("FAULT,COMMAND_LENGTH");
      }
    }
  }

  unsigned long now = micros();
  if (armed && now - lastCommandUS > COMMAND_TIMEOUT_US) {
    stopMotor(FAULT_WATCHDOG);
    Serial.println("FAULT,WATCHDOG");
  }
  if (!streaming || now - lastSampleUS < SAMPLE_PERIOD_US) return;
  lastSampleUS = now;

  uint16_t thetaRaw, alphaRaw;
  if (!readBothEncoders(thetaRaw, alphaRaw)) {
    stopMotor(FAULT_ENCODER);
    Serial.println("FAULT,ENCODER");
    return;
  }
  if (armed && abs(thetaDegrees(thetaRaw)) >= THETA_CUTOFF_DEG) {
    stopMotor(FAULT_THETA_LIMIT);
    Serial.println("FAULT,THETA_LIMIT");
  }

  Serial.print("DATA,");
  Serial.print(now);
  Serial.print(','); Serial.print(thetaRaw);
  Serial.print(','); Serial.print(alphaRaw);
  Serial.print(','); Serial.print(appliedPWM);
  Serial.print(','); Serial.print(armed ? 1 : 0);
  Serial.print(','); Serial.print((int)fault);
  Serial.print(','); Serial.println(lastSequence);
}
