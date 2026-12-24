#include <Wire.h>

// ============================================================
// I2C SETTINGS
// ============================================================

const uint8_t TCA_ADDR = 0x70;
const uint8_t AS5600_ADDR = 0x36;

const uint8_t THETA_CHANNEL = 0;
const uint8_t ALPHA_CHANNEL = 1;


// ============================================================
// CALIBRATION VARIABLES
// ============================================================

int thetaZeroCount = 0;
int alphaZeroCount = 0;

float thetaDirection = 1.0;
float alphaDirection = 1.0;

bool thetaZeroSet = false;
bool alphaZeroSet = false;


// ============================================================
// TCA9548A CHANNEL SELECT
// ============================================================

void selectTCAChannel(uint8_t channel) {

  if (channel > 7) {
    return;
  }

  Wire.beginTransmission(TCA_ADDR);
  Wire.write(1 << channel);
  Wire.endTransmission();
}


// ============================================================
// READ 8-BIT AS5600 REGISTER
// ============================================================

int readRegister8(
  uint8_t channel,
  uint8_t reg
) {

  selectTCAChannel(channel);

  Wire.beginTransmission(AS5600_ADDR);
  Wire.write(reg);

  if (Wire.endTransmission(false) != 0) {
    return -1;
  }

  Wire.requestFrom(
    AS5600_ADDR,
    (uint8_t)1
  );

  if (Wire.available() < 1) {
    return -1;
  }

  return Wire.read();
}


// ============================================================
// READ 16-BIT AS5600 REGISTER
// ============================================================

int readRegister12(
  uint8_t channel,
  uint8_t highRegister
) {

  selectTCAChannel(channel);

  Wire.beginTransmission(AS5600_ADDR);
  Wire.write(highRegister);

  if (Wire.endTransmission(false) != 0) {
    return -1;
  }

  Wire.requestFrom(
    AS5600_ADDR,
    (uint8_t)2
  );

  if (Wire.available() < 2) {
    return -1;
  }

  int highByte = Wire.read();
  int lowByte = Wire.read();

  return (
    (highByte << 8) |
    lowByte
  ) & 0x0FFF;
}


// ============================================================
// READ RAW ANGLE
// ============================================================

int readAS5600Raw(uint8_t channel) {

  // RAW ANGLE starts at register 0x0C
  return readRegister12(
    channel,
    0x0C
  );
}


// ============================================================
// SHORTEST COUNT DIFFERENCE
// ============================================================

int countDifference(
  int currentCount,
  int referenceCount
) {

  int difference =
    currentCount - referenceCount;

  if (difference > 2048) {
    difference -= 4096;
  }

  if (difference < -2048) {
    difference += 4096;
  }

  return difference;
}


// ============================================================
// COUNT -> ANGLE
// ============================================================

float getAngle(
  int rawCount,
  int zeroCount,
  float direction
) {

  int difference =
    countDifference(
      rawCount,
      zeroCount
    );

  return
    direction *
    difference *
    (2.0 * PI / 4096.0);
}


// ============================================================
// ZERO CALIBRATION
// ============================================================

void calibrateThetaZero() {

  int raw =
    readAS5600Raw(
      THETA_CHANNEL
    );

  if (raw < 0) {
    Serial.println(
      "Theta encoder error."
    );
    return;
  }

  thetaZeroCount = raw;
  thetaZeroSet = true;

  Serial.println();
  Serial.println(
    "THETA ZERO SAVED"
  );

  Serial.print(
    "THETA_ZERO_COUNT = "
  );

  Serial.println(
    thetaZeroCount
  );
}


void calibrateAlphaZero() {

  int raw =
    readAS5600Raw(
      ALPHA_CHANNEL
    );

  if (raw < 0) {
    Serial.println(
      "Alpha encoder error."
    );
    return;
  }

  alphaZeroCount = raw;
  alphaZeroSet = true;

  Serial.println();
  Serial.println(
    "ALPHA ZERO SAVED"
  );

  Serial.print(
    "ALPHA_ZERO_COUNT = "
  );

  Serial.println(
    alphaZeroCount
  );
}


// ============================================================
// THETA DIRECTION CALIBRATION
// ============================================================

void calibrateThetaDirection() {

  if (!thetaZeroSet) {

    Serial.println(
      "Set theta zero first."
    );

    return;
  }

  Serial.println();
  Serial.println(
    "Move THETA COUNTERCLOCKWISE"
  );

  Serial.println(
    "when viewed from ABOVE."
  );

  Serial.println(
    "Move 10-20 degrees."
  );

  Serial.println(
    "Then type T."
  );

  while (true) {

    if (Serial.available()) {

      char command =
        Serial.read();

      if (
        command == 'T' ||
        command == 't'
      ) {
        break;
      }
    }
  }

  int raw =
    readAS5600Raw(
      THETA_CHANNEL
    );

  int difference =
    countDifference(
      raw,
      thetaZeroCount
    );

  if (difference > 0) {
    thetaDirection = 1.0;
  }
  else {
    thetaDirection = -1.0;
  }

  Serial.println();

  Serial.print(
    "THETA_DIRECTION = "
  );

  Serial.println(
    thetaDirection,
    1
  );

  Serial.println(
    "CCW will now be +theta."
  );
}


// ============================================================
// ALPHA DIRECTION CALIBRATION
// ============================================================

void calibrateAlphaDirection() {

  if (!alphaZeroSet) {

    Serial.println(
      "Set alpha zero first."
    );

    return;
  }

  Serial.println();
  Serial.println(
    "Move ALPHA in the"
  );

  Serial.println(
    "MuJoCo +alpha direction."
  );

  Serial.println(
    "Move 10-20 degrees."
  );

  Serial.println(
    "Then type A."
  );

  while (true) {

    if (Serial.available()) {

      char command =
        Serial.read();

      if (
        command == 'A' ||
        command == 'a'
      ) {
        break;
      }
    }
  }

  int raw =
    readAS5600Raw(
      ALPHA_CHANNEL
    );

  int difference =
    countDifference(
      raw,
      alphaZeroCount
    );

  if (difference > 0) {
    alphaDirection = 1.0;
  }
  else {
    alphaDirection = -1.0;
  }

  Serial.println();

  Serial.print(
    "ALPHA_DIRECTION = "
  );

  Serial.println(
    alphaDirection,
    1
  );
}


// ============================================================
// MAGNET CHECK
// ============================================================

void checkMagnet(
  uint8_t channel,
  const char* encoderName
) {

  // STATUS register
  int status =
    readRegister8(
      channel,
      0x0B
    );

  // AGC register
  int agc =
    readRegister8(
      channel,
      0x1A
    );

  // MAGNITUDE registers
  int magnitude =
    readRegister12(
      channel,
      0x1B
    );

  if (
    status < 0 ||
    agc < 0 ||
    magnitude < 0
  ) {

    Serial.print(
      encoderName
    );

    Serial.println(
      ": I2C READ ERROR"
    );

    return;
  }

  // STATUS bits
  bool magnetDetected =
    status & (1 << 5);

  bool magnetTooWeak =
    status & (1 << 4);

  bool magnetTooStrong =
    status & (1 << 3);


  Serial.println();

  Serial.print(
    "----- "
  );

  Serial.print(
    encoderName
  );

  Serial.println(
    " MAGNET -----"
  );


  if (!magnetDetected) {

    Serial.println(
      "STATUS: MAGNET NOT DETECTED"
    );

    Serial.println(
      "Check alignment and reduce distance."
    );
  }

  else if (magnetTooWeak) {

    Serial.println(
      "STATUS: MAGNET TOO WEAK"
    );

    Serial.println(
      "Move magnet CLOSER to sensor."
    );
  }

  else if (magnetTooStrong) {

    Serial.println(
      "STATUS: MAGNET TOO STRONG"
    );

    Serial.println(
      "Move magnet FARTHER from sensor."
    );
  }

  else {

    Serial.println(
      "STATUS: MAGNET GOOD"
    );

    Serial.println(
      "Distance / field strength is acceptable."
    );
  }


  Serial.print(
    "AGC = "
  );

  Serial.println(
    agc
  );


  Serial.print(
    "Magnitude = "
  );

  Serial.println(
    magnitude
  );
}


// ============================================================
// CHECK BOTH MAGNETS
// ============================================================

void checkBothMagnets() {

  Serial.println();
  Serial.println(
    "============================"
  );

  Serial.println(
    "MAGNET POSITION CHECK"
  );

  Serial.println(
    "============================"
  );

  checkMagnet(
    THETA_CHANNEL,
    "THETA"
  );

  checkMagnet(
    ALPHA_CHANNEL,
    "ALPHA"
  );

  Serial.println();

  Serial.println(
    "Adjust magnet position and"
  );

  Serial.println(
    "press M again to recheck."
  );
}


// ============================================================
// PRINT CURRENT ANGLES
// ============================================================

void printAngles() {

  int thetaRaw =
    readAS5600Raw(
      THETA_CHANNEL
    );

  int alphaRaw =
    readAS5600Raw(
      ALPHA_CHANNEL
    );

  Serial.print(
    "Theta raw = "
  );

  Serial.print(
    thetaRaw
  );

  Serial.print(
    " | Alpha raw = "
  );

  Serial.print(
    alphaRaw
  );


  if (
    thetaZeroSet &&
    alphaZeroSet
  ) {

    float theta =
      getAngle(
        thetaRaw,
        thetaZeroCount,
        thetaDirection
      );

    float alpha =
      getAngle(
        alphaRaw,
        alphaZeroCount,
        alphaDirection
      );

    Serial.print(
      " | Theta = "
    );

    Serial.print(
      theta * 180.0 / PI,
      2
    );

    Serial.print(
      " deg"
    );

    Serial.print(
      " | Alpha = "
    );

    Serial.print(
      alpha * 180.0 / PI,
      2
    );

    Serial.print(
      " deg"
    );
  }

  Serial.println();
}


// ============================================================
// PRINT FINAL VALUES
// ============================================================

void printCalibration() {

  Serial.println();

  Serial.println(
    "============================"
  );

  Serial.println(
    "FINAL CALIBRATION"
  );

  Serial.println(
    "============================"
  );

  Serial.print(
    "THETA_ZERO_COUNT = "
  );

  Serial.println(
    thetaZeroCount
  );

  Serial.print(
    "ALPHA_ZERO_COUNT = "
  );

  Serial.println(
    alphaZeroCount
  );

  Serial.print(
    "THETA_DIRECTION = "
  );

  Serial.println(
    thetaDirection,
    1
  );

  Serial.print(
    "ALPHA_DIRECTION = "
  );

  Serial.println(
    alphaDirection,
    1
  );

  Serial.println(
    "============================"
  );
}


// ============================================================
// SETUP
// ============================================================

void setup() {

  Serial.begin(115200);

  Wire.begin();

  delay(1000);

  Serial.println();
  Serial.println(
    "FURUTA ENCODER CALIBRATION"
  );

  Serial.println();

  Serial.println(
    "COMMANDS:"
  );

  Serial.println(
    "M = Check magnet distance"
  );

  Serial.println(
    "Z = Set THETA zero"
  );

  Serial.println(
    "X = Set ALPHA zero"
  );

  Serial.println(
    "D = Determine THETA direction"
  );

  Serial.println(
    "F = Determine ALPHA direction"
  );

  Serial.println(
    "R = Read current angles"
  );

  Serial.println(
    "P = Print final calibration"
  );
}


// ============================================================
// LOOP
// ============================================================

void loop() {

  if (Serial.available()) {

    char command =
      Serial.read();


    if (
      command == 'M' ||
      command == 'm'
    ) {

      checkBothMagnets();
    }


    else if (
      command == 'Z' ||
      command == 'z'
    ) {

      calibrateThetaZero();
    }


    else if (
      command == 'X' ||
      command == 'x'
    ) {

      calibrateAlphaZero();
    }


    else if (
      command == 'D' ||
      command == 'd'
    ) {

      calibrateThetaDirection();
    }


    else if (
      command == 'F' ||
      command == 'f'
    ) {

      calibrateAlphaDirection();
    }


    else if (
      command == 'R' ||
      command == 'r'
    ) {

      printAngles();
    }


    else if (
      command == 'P' ||
      command == 'p'
    ) {

      printCalibration();
    }
  }
}