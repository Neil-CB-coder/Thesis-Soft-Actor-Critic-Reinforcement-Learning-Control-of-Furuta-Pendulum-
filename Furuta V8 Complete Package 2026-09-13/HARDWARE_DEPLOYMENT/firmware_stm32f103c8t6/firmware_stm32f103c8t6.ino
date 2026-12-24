#include <Wire.h>
#include <IWatchdog.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Furuta V8 STM32F103C8T6 hardware commissioning firmware.
// Runtime link: Raspberry Pi UART at 115200 baud.
// Motor commands are intentionally capped for the first hardware stage.
const char FIRMWARE_ID[] = "V8_SAC_STM32F103_COMMISSION_V1";

const int THETA_ZERO_COUNT = 2832;
const float THETA_DIRECTION = -1.0f;
const int ALPHA_DOWN_COUNT = 2924;  // Equivalent upright-zero count: 876.
const int ALPHA_CLOCKWISE_SIGN = 1;
const int MOTOR_DIRECTION = -1;

const uint32_t IN1 = PA0;  // DRV8871 IN1, TIM2_CH1 PWM.
const uint32_t IN2 = PA1;  // DRV8871 IN2, TIM2_CH2 PWM.
const uint32_t I2C_SCL_PIN = PB6;
const uint32_t I2C_SDA_PIN = PB7;
const uint32_t PI_UART_TX_PIN = PA9;
const uint32_t PI_UART_RX_PIN = PA10;
const uint8_t TCA9548A_ADDRESS = 0x70;
const uint8_t AS5600_ADDRESS = 0x36;
const uint8_t THETA_CHANNEL = 0;
const uint8_t ALPHA_CHANNEL = 1;

const unsigned long SAMPLE_PERIOD_US = 10000UL;   // 100 Hz.
const unsigned long COMMAND_TIMEOUT_US = 60000UL; // Six missed cycles.
const float ARM_THETA_TOLERANCE_DEG = 5.0f;
const float ARM_ALPHA_TOLERANCE_DEG = 15.0f;
const float THETA_CUTOFF_DEG = 25.0f;
const int HARD_PWM_LIMIT = 60;
const uint32_t PWM_FREQUENCY_HZ = 1000;
const uint32_t MCU_WATCHDOG_US = 250000;

// STM32duino's concrete UART class is Uart; constructor order is RX, TX.
// USART1 connects directly to the Raspberry Pi GPIO UART.
Uart PiSerial(PI_UART_RX_PIN, PI_UART_TX_PIN);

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
    analogWrite(IN1, value);
    analogWrite(IN2, 0);
  } else if (value < 0) {
    analogWrite(IN1, 0);
    analogWrite(IN2, -value);
  } else {
    analogWrite(IN1, 0);
    analogWrite(IN2, 0);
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
  return fabsf(thetaDegrees(thetaRaw)) <= ARM_THETA_TOLERANCE_DEG
         && fabsf(alphaDownErrorDegrees(alphaRaw)) <= ARM_ALPHA_TOLERANCE_DEG;
}

void printInfo() {
  PiSerial.print("READY,");
  PiSerial.print(FIRMWARE_ID);
  PiSerial.print(','); PiSerial.print(THETA_ZERO_COUNT);
  PiSerial.print(','); PiSerial.print((int)THETA_DIRECTION);
  PiSerial.print(','); PiSerial.print(ALPHA_DOWN_COUNT);
  PiSerial.print(','); PiSerial.print(ALPHA_CLOCKWISE_SIGN);
  PiSerial.print(','); PiSerial.print(MOTOR_DIRECTION);
  PiSerial.print(','); PiSerial.print(THETA_CUTOFF_DEG, 1);
  PiSerial.print(','); PiSerial.print(HARD_PWM_LIMIT);
  PiSerial.println(",100");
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
    PiSerial.println("STOP,USER");
    return;
  }

  if (!strcmp(commandBuffer, "STREAM")) {
    stopMotor(FAULT_NONE);
    streaming = true;
    PiSerial.println("BEGIN,STREAM");
    return;
  }

  if (!strcmp(commandBuffer, "RESET")) {
    uint16_t thetaRaw, alphaRaw;
    stopMotor(FAULT_NONE);
    if (!readBothEncoders(thetaRaw, alphaRaw)) {
      stopMotor(FAULT_ENCODER);
      PiSerial.println("FAULT,ENCODER");
      return;
    }
    if (!safeStartPose(thetaRaw, alphaRaw)) {
      stopMotor(FAULT_START_POSE);
      PiSerial.println("FAULT,START_POSE");
      return;
    }
    fault = FAULT_NONE;
    streaming = true;
    PiSerial.println("RESET,OK");
    return;
  }

  if (!strcmp(commandBuffer, "ARM")) {
    uint16_t thetaRaw, alphaRaw;
    motor(0);
    appliedPWM = 0;
    if (fault != FAULT_NONE) {
      PiSerial.println("FAULT,RESET_REQUIRED");
      return;
    }
    if (!readBothEncoders(thetaRaw, alphaRaw)) {
      stopMotor(FAULT_ENCODER);
      PiSerial.println("FAULT,ENCODER");
      return;
    }
    if (!safeStartPose(thetaRaw, alphaRaw)) {
      stopMotor(FAULT_START_POSE);
      PiSerial.println("FAULT,START_POSE");
      return;
    }
    armed = true;
    streaming = true;
    lastCommandUS = micros();
    PiSerial.println("ARMED");
    return;
  }

  unsigned long sequence;
  int pwm;
  if (parsePWMCommand(commandBuffer, sequence, pwm)) {
    if (!armed || fault != FAULT_NONE) {
      PiSerial.println("FAULT,NOT_ARMED");
      return;
    }
    lastSequence = sequence;
    appliedPWM = pwm;
    lastCommandUS = micros();
    motor(appliedPWM);
    return;
  }

  stopMotor(FAULT_COMMAND);
  PiSerial.println("FAULT,COMMAND");
}

void setup() {
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  analogWriteResolution(8);
  analogWriteFrequency(PWM_FREQUENCY_HZ);
  motor(0);
  PiSerial.begin(115200);
  Wire.setSCL(I2C_SCL_PIN);
  Wire.setSDA(I2C_SDA_PIN);
  Wire.begin();
  Wire.setClock(400000);
  IWatchdog.begin(MCU_WATCHDOG_US);
  printInfo();
}

void loop() {
  IWatchdog.reload();
  while (PiSerial.available()) {
    char character = PiSerial.read();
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
        PiSerial.println("FAULT,COMMAND_LENGTH");
      }
    }
  }

  unsigned long now = micros();
  if (armed && now - lastCommandUS > COMMAND_TIMEOUT_US) {
    stopMotor(FAULT_WATCHDOG);
    PiSerial.println("FAULT,WATCHDOG");
  }
  if (!streaming || now - lastSampleUS < SAMPLE_PERIOD_US) return;
  lastSampleUS = now;

  uint16_t thetaRaw, alphaRaw;
  if (!readBothEncoders(thetaRaw, alphaRaw)) {
    stopMotor(FAULT_ENCODER);
    PiSerial.println("FAULT,ENCODER");
    return;
  }
  if (armed && fabsf(thetaDegrees(thetaRaw)) >= THETA_CUTOFF_DEG) {
    stopMotor(FAULT_THETA_LIMIT);
    PiSerial.println("FAULT,THETA_LIMIT");
  }

  PiSerial.print("DATA,");
  PiSerial.print(now);
  PiSerial.print(','); PiSerial.print(thetaRaw);
  PiSerial.print(','); PiSerial.print(alphaRaw);
  PiSerial.print(','); PiSerial.print(appliedPWM);
  PiSerial.print(','); PiSerial.print(armed ? 1 : 0);
  PiSerial.print(','); PiSerial.print((int)fault);
  PiSerial.print(','); PiSerial.println(lastSequence);
}

