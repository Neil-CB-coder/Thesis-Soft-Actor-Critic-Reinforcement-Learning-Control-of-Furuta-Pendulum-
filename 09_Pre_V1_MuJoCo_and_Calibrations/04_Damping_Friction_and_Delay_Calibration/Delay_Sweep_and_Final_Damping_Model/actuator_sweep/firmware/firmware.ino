#include <Wire.h>
#include <string.h>

// Single-pulse actuator characterization with the pendulum free.
const int THETA_ZERO_COUNT = 2832;
const float THETA_DIRECTION = -1.0;
const int MOTOR_DIRECTION = -1;
const int IN1 = 9, IN2 = 10;
bool streaming = false, running = false;
unsigned long started = 0, lastSample = 0;
int selectedPWM = 0;
char command[24];
uint8_t commandLength = 0;

int testPWM(unsigned long elapsed) {
  if (elapsed >= 750000UL && elapsed < 900000UL) return selectedPWM;
  return 0;
}

void info() {
  Serial.print("READY,ACTUATOR_SWEEP_V1,");
  Serial.print(THETA_ZERO_COUNT);
  Serial.print(',');
  Serial.println((int)THETA_DIRECTION);
}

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

void stop(const char *reason) {
  motor(0);
  running = false;
  streaming = false;
  Serial.print("STOP,");
  Serial.println(reason);
}

bool selectProfile() {
  if (!strcmp(command, "RUN_P60")) selectedPWM = 60;
  else if (!strcmp(command, "RUN_P80")) selectedPWM = 80;
  else if (!strcmp(command, "RUN_P100")) selectedPWM = 100;
  else if (!strcmp(command, "RUN_N60")) selectedPWM = -60;
  else if (!strcmp(command, "RUN_N80")) selectedPWM = -80;
  else if (!strcmp(command, "RUN_N100")) selectedPWM = -100;
  else return false;
  return true;
}

void dispatch() {
  if (!strcmp(command, "STOP")) {
    stop("USER");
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
  if (selectProfile()) {
    uint16_t thetaRaw, alphaRaw;
    motor(0);
    if (!encoder(0, thetaRaw) || !encoder(1, alphaRaw)) {
      stop("ENCODER_ERROR");
      return;
    }
    if (abs(thetaDegrees(thetaRaw)) > 5.0) {
      stop("RETURN_THETA_ZERO");
      return;
    }
    running = true;
    streaming = true;
    started = micros();
    lastSample = started;
    Serial.print("BEGIN,");
    Serial.println(command);
    return;
  }
  stop("UNKNOWN_COMMAND");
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
        stop("COMMAND_ERROR");
      }
    }
  }
  if (!streaming) return;
  unsigned long now = micros();
  unsigned long elapsed = now - started;
  if (running && elapsed >= 4000000UL) {
    stop("COMPLETE");
    return;
  }
  if (now - lastSample < 10000UL) return;
  lastSample = now;
  uint16_t thetaRaw, alphaRaw;
  if (!encoder(0, thetaRaw) || !encoder(1, alphaRaw)) {
    stop("ENCODER_ERROR");
    return;
  }
  if (running && abs(thetaDegrees(thetaRaw)) >= 30.0) {
    stop("THETA_LIMIT");
    return;
  }
  int pwm = running ? testPWM(elapsed) : 0;
  unsigned long timestamp = micros() - started;
  motor(pwm);
  Serial.print(timestamp);
  Serial.print(',');
  Serial.print(thetaRaw);
  Serial.print(',');
  Serial.print(alphaRaw);
  Serial.print(',');
  Serial.println(pwm);
}
