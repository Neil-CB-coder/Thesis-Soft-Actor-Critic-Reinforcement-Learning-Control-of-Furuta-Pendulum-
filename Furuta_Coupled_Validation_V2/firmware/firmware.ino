#include <Wire.h>
#include <string.h>

// Arduino Nano + TCA9548A + two AS5600 encoders + DRV8871.
// STREAM is motor-off encoder inspection. Each RUN_* executes one trial.
const int THETA_ZERO_COUNT = 2832;
const float THETA_DIRECTION = -1.0;
const int MOTOR_DIRECTION = -1;
const int IN1 = 9, IN2 = 10;
bool streaming = false, running = false;
unsigned long started = 0, lastSample = 0;
char command[24];
uint8_t commandLength = 0;
enum Profile { FORWARD, POSITIVE, NEGATIVE, REVERSED };
Profile profile = FORWARD;

int testPWM(unsigned long elapsed) {
  if (elapsed >= 750000UL && elapsed < 950000UL)
    return (profile == NEGATIVE || profile == REVERSED) ? -100 : 100;
  if (elapsed >= 2000000UL && elapsed < 2200000UL) {
    if (profile == FORWARD) return -100;
    if (profile == REVERSED) return 100;
  }
  return 0;
}

void info() {
  Serial.print("READY,COUPLED_V3,"); Serial.print(THETA_ZERO_COUNT);
  Serial.print(','); Serial.println((int)THETA_DIRECTION);
}

void motor(int logical) {
  int value = constrain(MOTOR_DIRECTION * logical, -255, 255);
  if (value > 0) { digitalWrite(IN2, LOW); analogWrite(IN1, value); }
  else if (value < 0) { digitalWrite(IN1, LOW); analogWrite(IN2, -value); }
  else { digitalWrite(IN1, LOW); digitalWrite(IN2, LOW); }
}

bool encoder(uint8_t channel, uint16_t &value) {
  Wire.beginTransmission(0x70); Wire.write(1 << channel);
  if (Wire.endTransmission() != 0) return false;
  Wire.beginTransmission(0x36); Wire.write(0x0C);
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
  motor(0); running = false; streaming = false;
  Serial.print("STOP,"); Serial.println(reason);
}

void dispatch() {
  if (!strcmp(command, "STOP")) { stop("USER"); return; }
  if (running) return;
  if (!strcmp(command, "INFO")) { info(); return; }
  if (!strcmp(command, "STREAM")) {
    motor(0); streaming = true; started = micros(); lastSample = started;
    Serial.println("BEGIN,STREAM");
  } else if (!strcmp(command, "RUN") || !strcmp(command, "RUN_FORWARD") ||
             !strcmp(command, "RUN_POSITIVE") || !strcmp(command, "RUN_NEGATIVE") ||
             !strcmp(command, "RUN_REVERSED")) {
    uint16_t t, a;
    motor(0);
    if (!encoder(0, t) || !encoder(1, a)) { stop("ENCODER_ERROR"); return; }
    if (abs(thetaDegrees(t)) > 5.0) { stop("RETURN_THETA_ZERO"); return; }
    profile = FORWARD;
    if (!strcmp(command, "RUN_POSITIVE")) profile = POSITIVE;
    if (!strcmp(command, "RUN_NEGATIVE")) profile = NEGATIVE;
    if (!strcmp(command, "RUN_REVERSED")) profile = REVERSED;
    running = true; streaming = true; started = micros(); lastSample = started;
    Serial.print("BEGIN,"); Serial.println(command);
  } else {
    stop("UNKNOWN_COMMAND");
  }
}

void setup() {
  pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT); motor(0);
  Serial.begin(115200); Wire.begin(); Wire.setClock(400000);
#ifdef WIRE_HAS_TIMEOUT
  Wire.setWireTimeout(3000, true);
#endif
  info();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') { command[commandLength] = 0; dispatch(); commandLength = 0; }
    else if (c != '\r') {
      if (commandLength < sizeof(command)-1) command[commandLength++] = c;
      else { commandLength = 0; stop("COMMAND_ERROR"); }
    }
  }
  if (!streaming) return;
  unsigned long now = micros(), elapsed = now - started;
  if (running && elapsed >= 5000000UL) { stop("COMPLETE"); return; }
  if (now - lastSample < 10000UL) return;
  lastSample = now;
  uint16_t t, a;
  if (!encoder(0, t) || !encoder(1, a)) { stop("ENCODER_ERROR"); return; }
  if (running && abs(thetaDegrees(t)) >= 30.0) { stop("THETA_LIMIT"); return; }
  int pwm = 0;
  if (running) pwm = testPWM(elapsed);
  // Stamp immediately before applying the command. Each row's input holds
  // until the next row; raw absolute counts are preserved without re-zeroing.
  unsigned long timestamp = micros() - started;
  motor(pwm);
  Serial.print(timestamp); Serial.print(','); Serial.print(t);
  Serial.print(','); Serial.print(a); Serial.print(','); Serial.println(pwm);
}
