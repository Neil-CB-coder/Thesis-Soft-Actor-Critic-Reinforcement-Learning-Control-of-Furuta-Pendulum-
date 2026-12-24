#include <Wire.h>

// =====================================================
// HARDWARE CONFIGURATION
// =====================================================

const uint8_t TCA_ADDRESS = 0x70;
const uint8_t AS5600_ADDRESS = 0x36;

const uint8_t THETA_CHANNEL = 0;
const uint8_t ALPHA_CHANNEL = 1;

const uint8_t RAW_ANGLE_HIGH = 0x0C;

// DRV8871 control pins on classic Arduino Nano.
const uint8_t DRV_IN1_PIN = 9;
const uint8_t DRV_IN2_PIN = 10;


// =====================================================
// ENCODER CONSTANTS
// =====================================================

const float COUNTS_PER_REV = 4096.0;
const float TWO_PI_F = 6.28318530718;
const float PI_F = 3.14159265359;


// =====================================================
// ENCODER CALIBRATION
// =====================================================

// REPLACE THESE after your encoder calibration.
//
// THETA_ZERO_COUNT:
// raw AS5600 count when the rotating arm is at theta = 0.
//
// ALPHA_ZERO_COUNT:
// raw AS5600 count when the pendulum is upright.
// Thesis convention: alpha = 0 at upright.
int THETA_ZERO_COUNT = 2832;
int ALPHA_ZERO_COUNT = 876;

// Change to -1.0 if an encoder runs opposite your chosen positive direction.
const float THETA_DIRECTION = -1.0;
const float ALPHA_DIRECTION = 1.0;


// =====================================================
// SAMPLING AND FILTERING
// =====================================================

const unsigned long SAMPLE_PERIOD_US = 10000UL;  // 100 Hz
const float FILTER_CUTOFF_HZ = 15.0;


// =====================================================
// EXPERIMENT SETTINGS
// =====================================================

// Alpha free-decay:
// motor remains at zero for the entire test.
// 12 s leaves time to press START while holding the pendulum,
// release it, and still retain roughly 10 s of decay data.
const unsigned long ALPHA_EXPERIMENT_DURATION_MS = 12000UL;

// Theta pulse experiment:
// use only after the motor-input/torque mapping is calibrated.
const unsigned long THETA_EXPERIMENT_DURATION_MS = 5000UL;

// Start conservatively and increase only after verifying safe motion.
const int TEST_PWM = 40;


// =====================================================
// EXPERIMENT MODE
// =====================================================

enum ExperimentMode
{
    MODE_NONE,
    MODE_ALPHA_FREE_DECAY,
    MODE_THETA_PULSE
};

ExperimentMode experimentMode = MODE_NONE;


// =====================================================
// STATE VARIABLES
// =====================================================

float previousThetaWrapped = 0.0;
float previousAlphaWrapped = 0.0;

float thetaContinuous = 0.0;
float alphaContinuous = 0.0;

float previousThetaContinuous = 0.0;
float previousAlphaContinuous = 0.0;

float thetaDotFiltered = 0.0;
float alphaDotFiltered = 0.0;

bool firstSample = true;


// =====================================================
// EXPERIMENT TIMING
// =====================================================

bool experimentRunning = false;

unsigned long experimentStartUs = 0;
unsigned long previousMeasurementUs = 0;


// =====================================================
// TCA9548A
// =====================================================

bool selectTCAChannel(uint8_t channel)
{
    if (channel > 7)
    {
        return false;
    }

    Wire.beginTransmission(TCA_ADDRESS);
    Wire.write(1 << channel);

    return Wire.endTransmission() == 0;
}


// =====================================================
// AS5600 READ
// =====================================================

bool readAS5600Raw(
    uint8_t channel,
    uint16_t &rawAngle
)
{
    if (!selectTCAChannel(channel))
    {
        return false;
    }

    Wire.beginTransmission(AS5600_ADDRESS);
    Wire.write(RAW_ANGLE_HIGH);

    if (Wire.endTransmission(false) != 0)
    {
        return false;
    }

    uint8_t received = Wire.requestFrom(
        AS5600_ADDRESS,
        (uint8_t)2
    );

    if (received < 2)
    {
        return false;
    }

    uint8_t highByte = Wire.read();
    uint8_t lowByte = Wire.read();

    rawAngle =
        ((uint16_t)(highByte & 0x0F) << 8)
        | lowByte;

    return true;
}


// =====================================================
// ANGLE PROCESSING
// =====================================================

float countToWrappedAngle(
    uint16_t rawCount,
    int zeroCount,
    float direction
)
{
    int difference =
        (int)rawCount - zeroCount;

    if (difference > 2048)
    {
        difference -= 4096;
    }

    if (difference < -2048)
    {
        difference += 4096;
    }

    return (
        direction
        * difference
        * TWO_PI_F
        / COUNTS_PER_REV
    );
}


float unwrapDelta(
    float currentWrapped,
    float previousWrapped
)
{
    float delta =
        currentWrapped
        - previousWrapped;

    if (delta > PI_F)
    {
        delta -= TWO_PI_F;
    }
    else if (delta < -PI_F)
    {
        delta += TWO_PI_F;
    }

    return delta;
}


// =====================================================
// MOTOR CONTROL
// =====================================================

// Signed PWM:
// +255 = full forward
// -255 = full reverse
//    0 = coast / disabled
//
// DRV8871 drive/coast implementation:
// forward -> PWM on IN1, IN2 LOW
// reverse -> IN1 LOW, PWM on IN2
// zero    -> both LOW

void setMotorPWM(int signedPWM)
{
    signedPWM = constrain(
        signedPWM,
        -255,
        255
    );

    if (signedPWM > 0)
    {
        analogWrite(
            DRV_IN1_PIN,
            signedPWM
        );

        digitalWrite(
            DRV_IN2_PIN,
            LOW
        );
    }
    else if (signedPWM < 0)
    {
        digitalWrite(
            DRV_IN1_PIN,
            LOW
        );

        analogWrite(
            DRV_IN2_PIN,
            -signedPWM
        );
    }
    else
    {
        digitalWrite(
            DRV_IN1_PIN,
            LOW
        );

        digitalWrite(
            DRV_IN2_PIN,
            LOW
        );
    }
}


// =====================================================
// EXCITATION
// =====================================================

int getThetaExcitationPWM(
    unsigned long elapsedMs
)
{
    // 0.00 - 0.50 s : 0
    // 0.50 - 1.00 s : +TEST_PWM
    // 1.00 - 1.50 s : 0
    // 1.50 - 2.00 s : -TEST_PWM
    // 2.00 - 5.00 s : 0

    if (elapsedMs < 500UL)
    {
        return 0;
    }
    else if (elapsedMs < 1000UL)
    {
        return TEST_PWM;
    }
    else if (elapsedMs < 1500UL)
    {
        return 0;
    }
    else if (elapsedMs < 2000UL)
    {
        return -TEST_PWM;
    }

    return 0;
}


unsigned long currentExperimentDurationMs()
{
    if (experimentMode == MODE_ALPHA_FREE_DECAY)
    {
        return ALPHA_EXPERIMENT_DURATION_MS;
    }

    if (experimentMode == MODE_THETA_PULSE)
    {
        return THETA_EXPERIMENT_DURATION_MS;
    }

    return 0;
}


int currentAppliedPWM(
    unsigned long elapsedMs
)
{
    if (experimentMode == MODE_ALPHA_FREE_DECAY)
    {
        // IMPORTANT:
        // Free-decay damping identification must have zero motor command.
        return 0;
    }

    if (experimentMode == MODE_THETA_PULSE)
    {
        return getThetaExcitationPWM(
            elapsedMs
        );
    }

    return 0;
}


// =====================================================
// STATE RESET
// =====================================================

void resetStateProcessing()
{
    previousThetaWrapped = 0.0;
    previousAlphaWrapped = 0.0;

    thetaContinuous = 0.0;
    alphaContinuous = 0.0;

    previousThetaContinuous = 0.0;
    previousAlphaContinuous = 0.0;

    thetaDotFiltered = 0.0;
    alphaDotFiltered = 0.0;

    firstSample = true;
}


// =====================================================
// START / STOP
// =====================================================

void startExperiment(
    ExperimentMode mode
)
{
    setMotorPWM(0);

    experimentMode = mode;
    resetStateProcessing();

    experimentStartUs = micros();
    previousMeasurementUs = experimentStartUs;

    experimentRunning = true;

    Serial.println("BEGIN");

    Serial.println(
        "timestamp_ms,theta,alpha,theta_dot,alpha_dot,input"
    );
}


void stopExperiment()
{
    setMotorPWM(0);

    experimentRunning = false;
    experimentMode = MODE_NONE;

    Serial.println("END");
}


void failExperiment(
    const char *message
)
{
    // Stop the motor immediately if sensing fails.
    setMotorPWM(0);

    experimentRunning = false;
    experimentMode = MODE_NONE;

    Serial.print("ERROR,");
    Serial.println(message);
}


// =====================================================
// SETUP
// =====================================================

void setup()
{
    pinMode(
        DRV_IN1_PIN,
        OUTPUT
    );

    pinMode(
        DRV_IN2_PIN,
        OUTPUT
    );

    setMotorPWM(0);

    Serial.begin(115200);

    Wire.begin();
    Wire.setClock(400000);

    delay(1000);

    Serial.println("READY");
    Serial.println(
        "Commands: START_ALPHA or START_THETA"
    );
}


// =====================================================
// MAIN LOOP
// =====================================================

void loop()
{
    // -------------------------------------------------
    // RECEIVE COMMAND
    // -------------------------------------------------

    if (!experimentRunning && Serial.available())
    {
        char command[20];

        size_t length = Serial.readBytesUntil(
            '\n',
            command,
            sizeof(command) - 1
        );

        command[length] = '\0';

        if (
            length > 0
            && command[length - 1] == '\r'
        )
        {
            command[length - 1] = '\0';
        }

        if (strcmp(command, "START_ALPHA") == 0)
        {
            startExperiment(
                MODE_ALPHA_FREE_DECAY
            );
        }
        else if (strcmp(command, "START_THETA") == 0)
        {
            startExperiment(
                MODE_THETA_PULSE
            );
        }

        return;
    }


    if (!experimentRunning)
    {
        return;
    }


    unsigned long nowUs = micros();

    unsigned long elapsedUs =
        nowUs - experimentStartUs;

    unsigned long elapsedMs =
        elapsedUs / 1000UL;


    if (
        elapsedMs
        >= currentExperimentDurationMs()
    )
    {
        stopExperiment();
        return;
    }


    // -------------------------------------------------
    // WAIT UNTIL NEXT SAMPLE
    // -------------------------------------------------

    if (
        nowUs - previousMeasurementUs
        < SAMPLE_PERIOD_US
    )
    {
        return;
    }


    // -------------------------------------------------
    // APPLY INPUT
    // -------------------------------------------------

    int appliedPWM =
        currentAppliedPWM(
            elapsedMs
        );

    setMotorPWM(
        appliedPWM
    );


    // -------------------------------------------------
    // READ ENCODERS
    // -------------------------------------------------

    uint16_t thetaRaw;
    uint16_t alphaRaw;

    if (
        !readAS5600Raw(
            THETA_CHANNEL,
            thetaRaw
        )
    )
    {
        failExperiment(
            "THETA_ENCODER_READ"
        );

        return;
    }

    if (
        !readAS5600Raw(
            ALPHA_CHANNEL,
            alphaRaw
        )
    )
    {
        failExperiment(
            "ALPHA_ENCODER_READ"
        );

        return;
    }


    // Timestamp the measurement AFTER the I2C reads.
    unsigned long measurementUs =
        micros();

    float dt =
        (
            measurementUs
            - previousMeasurementUs
        )
        / 1000000.0;

    previousMeasurementUs =
        measurementUs;


    // -------------------------------------------------
    // ANGLES
    // -------------------------------------------------

    float thetaWrapped =
        countToWrappedAngle(
            thetaRaw,
            THETA_ZERO_COUNT,
            THETA_DIRECTION
        );

    float alphaWrapped =
        countToWrappedAngle(
            alphaRaw,
            ALPHA_ZERO_COUNT,
            ALPHA_DIRECTION
        );


    // -------------------------------------------------
    // VELOCITIES
    // -------------------------------------------------

    if (firstSample)
    {
        thetaContinuous =
            thetaWrapped;

        alphaContinuous =
            alphaWrapped;

        previousThetaWrapped =
            thetaWrapped;

        previousAlphaWrapped =
            alphaWrapped;

        previousThetaContinuous =
            thetaContinuous;

        previousAlphaContinuous =
            alphaContinuous;

        thetaDotFiltered = 0.0;
        alphaDotFiltered = 0.0;

        firstSample = false;
    }
    else
    {
        float thetaDelta =
            unwrapDelta(
                thetaWrapped,
                previousThetaWrapped
            );

        float alphaDelta =
            unwrapDelta(
                alphaWrapped,
                previousAlphaWrapped
            );

        thetaContinuous +=
            thetaDelta;

        alphaContinuous +=
            alphaDelta;


        float thetaDotRaw =
            (
                thetaContinuous
                - previousThetaContinuous
            )
            / dt;

        float alphaDotRaw =
            (
                alphaContinuous
                - previousAlphaContinuous
            )
            / dt;


        float RC =
            1.0
            / (
                TWO_PI_F
                * FILTER_CUTOFF_HZ
            );

        float filterCoefficient =
            dt
            / (
                RC + dt
            );


        thetaDotFiltered +=
            filterCoefficient
            * (
                thetaDotRaw
                - thetaDotFiltered
            );

        alphaDotFiltered +=
            filterCoefficient
            * (
                alphaDotRaw
                - alphaDotFiltered
            );


        previousThetaWrapped =
            thetaWrapped;

        previousAlphaWrapped =
            alphaWrapped;

        previousThetaContinuous =
            thetaContinuous;

        previousAlphaContinuous =
            alphaContinuous;
    }


    // -------------------------------------------------
    // STREAM CSV ROW
    // -------------------------------------------------

    float timestampMs =
        (
            measurementUs
            - experimentStartUs
        )
        / 1000.0;

    float normalizedInput =
        appliedPWM / 255.0;


    Serial.print(
        timestampMs,
        3
    );

    Serial.print(",");

    Serial.print(
        thetaContinuous,
        6
    );

    Serial.print(",");

    Serial.print(
        alphaContinuous,
        6
    );

    Serial.print(",");

    Serial.print(
        thetaDotFiltered,
        6
    );

    Serial.print(",");

    Serial.print(
        alphaDotFiltered,
        6
    );

    Serial.print(",");

    Serial.println(
        normalizedInput,
        6
    );
}
