#include <Wire.h>

// Arduino Nano + TCA9548A + two AS5600 connection diagnostic.
// Keep the motor PSU disconnected while running this test.

const uint8_t TCA_ADDRESS = 0x70;
const uint8_t AS5600_ADDRESS = 0x36;

bool deviceResponds(uint8_t address) {
  Wire.beginTransmission(address);
  return Wire.endTransmission() == 0;
}

bool selectTcaChannel(uint8_t channel) {
  if (channel > 7) return false;
  Wire.beginTransmission(TCA_ADDRESS);
  Wire.write((uint8_t)(1U << channel));
  return Wire.endTransmission() == 0;
}

bool readRegister(uint8_t address, uint8_t reg, uint8_t *data, uint8_t count) {
  Wire.beginTransmission(address);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;

  if (Wire.requestFrom(address, count) != count) return false;
  for (uint8_t i = 0; i < count; ++i) data[i] = Wire.read();
  return true;
}

void printMagnetStatus(uint8_t status) {
  if (status & 0x20) Serial.print(F("DETECTED"));
  else Serial.print(F("NOT DETECTED"));

  if (status & 0x10) Serial.print(F(" (TOO WEAK)"));
  if (status & 0x08) Serial.print(F(" (TOO STRONG)"));
}

void testEncoder(uint8_t channel, const __FlashStringHelper *name) {
  Serial.print(F("TCA channel "));
  Serial.print(channel);
  Serial.print(F(" - "));
  Serial.print(name);
  Serial.print(F(": "));

  if (!selectTcaChannel(channel)) {
    Serial.println(F("FAIL: TCA did not accept channel selection"));
    return;
  }

  if (!deviceResponds(AS5600_ADDRESS)) {
    Serial.println(F("FAIL: no AS5600 response at 0x36"));
    return;
  }

  uint8_t angleBytes[2];
  uint8_t status;
  if (!readRegister(AS5600_ADDRESS, 0x0C, angleBytes, 2)) {
    Serial.println(F("FAIL: AS5600 raw-angle read failed"));
    return;
  }
  if (!readRegister(AS5600_ADDRESS, 0x0B, &status, 1)) {
    Serial.println(F("FAIL: AS5600 status read failed"));
    return;
  }

  uint16_t raw = ((uint16_t)(angleBytes[0] & 0x0F) << 8) | angleBytes[1];
  Serial.print(F("OK, raw="));
  Serial.print(raw);
  Serial.print(F(", magnet="));
  printMagnetStatus(status);
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  Wire.begin();
  Wire.setClock(100000);  // Conservative speed for wiring diagnosis.
#ifdef WIRE_HAS_TIMEOUT
  Wire.setWireTimeout(3000, true);
#endif
  delay(1000);
  Serial.println(F("Nano/TCA9548A/AS5600 connection test"));
}

void loop() {
  Serial.println(F("----------------------------------------"));
  Serial.print(F("TCA9548A at 0x70: "));
  if (!deviceResponds(TCA_ADDRESS)) {
    Serial.println(F("FAIL"));
    Serial.println(F("Check Nano A4->SDA, A5->SCL, 5V, GND, and RST->5V."));
  } else {
    Serial.println(F("OK"));
    testEncoder(0, F("THETA"));
    testEncoder(1, F("ALPHA"));
  }
  delay(1000);
}
