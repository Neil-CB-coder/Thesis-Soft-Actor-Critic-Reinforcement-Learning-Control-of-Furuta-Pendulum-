#include <Wire.h>

const uint8_t TCA_ADDRESS = 0x70;
const uint8_t AS5600_ADDRESS = 0x36;
const uint8_t THETA_CHANNEL = 0;
const uint8_t RAW_ANGLE_HIGH = 0x0C;

const uint8_t DRV_IN1_PIN = 9;
const uint8_t DRV_IN2_PIN = 10;

// Replace this with your calibrated theta zero count.
int THETA_ZERO_COUNT = 2832;

// Your calibrated encoder direction.
const float THETA_DIRECTION = -1.0;

// Your motor test showed physical negative PWM = CCW.
// This makes logical +PWM = CCW = +theta.
const int MOTOR_DIRECTION = -1;

const float COUNTS_PER_REV = 4096.0;
const float TWO_PI_F = 6.28318530718;
const float PI_F = 3.14159265359;

const unsigned long SAMPLE_PERIOD_US = 10000UL;
const float FILTER_CUTOFF_HZ = 15.0;

// 60/255 = about 23.5% duty.
const int TEST_PWM = 100;

const unsigned long TEST_DURATION_MS = 4000UL;
const float START_MAX_ANGLE_DEG = 5.0;
const float SAFETY_LIMIT_DEG = 30.0;

bool testRunning = false;

unsigned long testStartUs = 0;
unsigned long previousSampleUs = 0;

float previousThetaWrapped = 0.0;
float thetaContinuous = 0.0;
float previousThetaContinuous = 0.0;
float thetaDotFiltered = 0.0;

bool firstSample = true;


bool selectTCAChannel(uint8_t channel)
{
    if (channel > 7)
        return false;

    Wire.beginTransmission(TCA_ADDRESS);
    Wire.write(1 << channel);

    return Wire.endTransmission() == 0;
}


bool readAS5600Raw(uint8_t channel, uint16_t &rawAngle)
{
    if (!selectTCAChannel(channel))
        return false;

    Wire.beginTransmission(AS5600_ADDRESS);
    Wire.write(RAW_ANGLE_HIGH);

    if (Wire.endTransmission(false) != 0)
        return false;

    uint8_t received =
        Wire.requestFrom(AS5600_ADDRESS, (uint8_t)2);

    if (received < 2)
        return false;

    uint8_t highByte = Wire.read();
    uint8_t lowByte = Wire.read();

    rawAngle =
        ((uint16_t)(highByte & 0x0F) << 8)
        | lowByte;

    return true;
}


float countToWrappedTheta(uint16_t rawCount)
{
    int difference =
        (int)rawCount - THETA_ZERO_COUNT;

    if (difference > 2048)
        difference -= 4096;

    if (difference < -2048)
        difference += 4096;

    return (
        THETA_DIRECTION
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
        currentWrapped - previousWrapped;

    if (delta > PI_F)
        delta -= TWO_PI_F;
    else if (delta < -PI_F)
        delta += TWO_PI_F;

    return delta;
}


// logicalPWM:
//   + = desired CCW / +theta
//   - = desired CW  / -theta
void setMotorPWM(int logicalPWM)
{
    int signedPWM =
        MOTOR_DIRECTION * logicalPWM;

    signedPWM =
        constrain(signedPWM, -255, 255);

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

int getTestPWM(unsigned long elapsedMs)
{
    // 0.00 - 0.75 s : 0
    // 0.75 - 0.95 s : +100
    // 0.95 - 2.00 s : 0
    // 2.00 - 2.20 s : -100
    // 2.20 - 4.00 s : 0

    if (elapsedMs < 750UL)
        return 0;

    if (elapsedMs < 950UL)
        return TEST_PWM;

    if (elapsedMs < 2000UL)
        return 0;

    if (elapsedMs < 2200UL)
        return -TEST_PWM;

    return 0;
}


void stopTest(const char *reason)
{
    setMotorPWM(0);
    testRunning = false;

    Serial.print("STOP,");
    Serial.println(reason);
}


void startTest()
{
    setMotorPWM(0);

    uint16_t thetaRaw;

    if (!readAS5600Raw(
        THETA_CHANNEL,
        thetaRaw
    ))
    {
        Serial.println(
            "ERROR,THETA_ENCODER_READ"
        );

        return;
    }

    float thetaStart =
        countToWrappedTheta(thetaRaw);

    float thetaStartDeg =
        thetaStart * 180.0 / PI_F;

    Serial.print(
        "Theta before start = "
    );

    Serial.print(
        thetaStartDeg,
        2
    );

    Serial.println(" deg");

    if (
        abs(thetaStartDeg)
        > START_MAX_ANGLE_DEG
    )
    {
        Serial.println(
            "ERROR,RETURN_ARM_TO_THETA_ZERO"
        );

        return;
    }

    previousThetaWrapped =
        thetaStart;

    thetaContinuous =
        thetaStart;

    previousThetaContinuous =
        thetaStart;

    thetaDotFiltered = 0.0;
    firstSample = true;

    testStartUs = micros();
    previousSampleUs = testStartUs;

    testRunning = true;

    Serial.println("BEGIN");
    Serial.println(
        "timestamp_ms,theta_deg,theta_dot_deg_s,pwm"
    );
}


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

    Serial.println();
    Serial.println(
        "FURUTA THETA MOTOR DIRECTION TEST"
    );

    Serial.println(
        "Send START"
    );

    Serial.println(
        "+60 logical PWM should be CCW / +theta"
    );

    Serial.println(
        "-60 logical PWM should be CW / -theta"
    );
}


void loop()
{
    if (Serial.available())
    {
        char command[16];

        size_t length =
            Serial.readBytesUntil(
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

        if (strcmp(command, "STOP") == 0)
        {
            stopTest("USER_STOP");
            return;
        }

        if (
            !testRunning
            && strcmp(command, "START") == 0
        )
        {
            startTest();
            return;
        }
    }

    if (!testRunning)
        return;

    unsigned long nowUs =
        micros();

    unsigned long elapsedUs =
        nowUs - testStartUs;

    unsigned long elapsedMs =
        elapsedUs / 1000UL;

    if (
        elapsedMs >= TEST_DURATION_MS
    )
    {
        stopTest("COMPLETE");
        return;
    }

    if (
        nowUs - previousSampleUs
        < SAMPLE_PERIOD_US
    )
    {
        return;
    }

    float dt =
        (
            nowUs - previousSampleUs
        )
        / 1000000.0;

    previousSampleUs =
        nowUs;

    uint16_t thetaRaw;

    if (!readAS5600Raw(
        THETA_CHANNEL,
        thetaRaw
    ))
    {
        stopTest(
            "THETA_ENCODER_ERROR"
        );

        return;
    }

    float thetaWrapped =
        countToWrappedTheta(thetaRaw);

    if (firstSample)
    {
        previousThetaWrapped =
            thetaWrapped;

        thetaContinuous =
            thetaWrapped;

        previousThetaContinuous =
            thetaContinuous;

        thetaDotFiltered = 0.0;

        firstSample = false;
    }
    else
    {
        float thetaDelta =
            unwrapDelta(
                thetaWrapped,
                previousThetaWrapped
            );

        thetaContinuous +=
            thetaDelta;

        float thetaDotRaw =
            (
                thetaContinuous
                - previousThetaContinuous
            )
            / dt;

        float RC =
            1.0
            / (
                TWO_PI_F
                * FILTER_CUTOFF_HZ
            );

        float filterCoefficient =
            dt / (RC + dt);

        thetaDotFiltered +=
            filterCoefficient
            * (
                thetaDotRaw
                - thetaDotFiltered
            );

        previousThetaWrapped =
            thetaWrapped;

        previousThetaContinuous =
            thetaContinuous;
    }

    float thetaDeg =
        thetaContinuous
        * 180.0
        / PI_F;

    float thetaDotDegS =
        thetaDotFiltered
        * 180.0
        / PI_F;

    if (
        abs(thetaDeg)
        >= SAFETY_LIMIT_DEG
    )
    {
        stopTest(
            "THETA_SAFETY_LIMIT"
        );

        return;
    }

    int appliedPWM =
        getTestPWM(elapsedMs);

    setMotorPWM(appliedPWM);

    Serial.print(
        elapsedUs / 1000.0,
        3
    );

    Serial.print(",");

    Serial.print(
        thetaDeg,
        3
    );

    Serial.print(",");

    Serial.print(
        thetaDotDegS,
        3
    );

    Serial.print(",");

    Serial.println(
        appliedPWM
    );
}
