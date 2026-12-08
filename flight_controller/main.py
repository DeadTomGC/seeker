import machine
import math
from machine import Pin, UART
import time
from bno055 import *
from control import *
from uart_wrapper import *
import radio_rx


# --- RC channel mapping (standard AIL/ELE/THR/RUD) -----------------------
CH_ROLL = 0
CH_PITCH = 1
CH_THROTTLE = 2
CH_YAW = 3
CH_MODE = 4     # 2-position switch: low = MANUAL, high = AUTOMATIC
CH_SUBMODE = 5  # 3-position switch (automatic mode): standby / search / seek
# Flip any of these if an axis moves the wrong way.
ROLL_SIGN = 1.0
PITCH_SIGN = 1.0
YAW_SIGN = 1.0

SWITCH_THRESHOLD = 25.0  # +-25% bands around switch detents
SUB_STANDBY = 0
SUB_SEARCH = 1
SUB_SEEK = 2

# --- blending ------------------------------------------------------------
RPI_TIMEOUT_MS = 500    # no RPi frames for this long -> seeker commands stale
SEEK_CMD_SCALE = 1.0   # gain on RPi seek offsets added to pilot sticks
CRSF_TELEM_PERIOD = 10 # send each telemetry type every N loop iterations

# --- camera mount offset --------------------------------------------------
# The camera is rolled 45 deg relative to the airframe, so its pitch and
# yaw axes are rotated about the roll axis (roll itself is unaffected).
# These 2x2 matrices are pre-calculated once at startup so the real-time
# paths below only ever multiply and add -- no transcendental functions.
CAMERA_ROLL_OFFSET_DEG = 45.0
_COS_OFF = math.cos(math.radians(CAMERA_ROLL_OFFSET_DEG))
_SIN_OFF = math.sin(math.radians(CAMERA_ROLL_OFFSET_DEG))
# Airframe rates -> camera frame (rotate by -offset).
GYRO_TO_CAMERA = (
    (_COS_OFF,  _SIN_OFF),
    (-_SIN_OFF, _COS_OFF),
)
# Camera-frame commands -> airframe (rotate by +offset).
CMD_TO_AIRFRAME = (
    (_COS_OFF, -_SIN_OFF),
    (_SIN_OFF,  _COS_OFF),
)

def rotate_pitch_yaw(pitch, yaw, matrix):
    """Rotate a (pitch, yaw) pair through a pre-calculated 2x2 matrix.

    Only used on the RPi link paths, where a 45 deg camera roll offset
    has to be undone in both directions."""
    return (matrix[0][0] * pitch + matrix[0][1] * yaw,
            matrix[1][0] * pitch + matrix[1][1] * yaw)

crsf = radio_rx.create_csrf()
uart = UART(1, baudrate=115200, tx=Pin(4), rx=Pin(5),timeout = 0)

rx = Receiver(uart)

# Pyboard hardware I2C
i2c = machine.I2C(1)
imu = BNO055(i2c,address=0x29)

# --- loop state ----------------------------------------------------------
count = 0
calibrated = False
imu_fail = False       # BNO055 not responding (cause bit for telemetry)
error_count = 0
gyro_data = (0.0, 0.0, 0.0)
euler = (0.0, 0.0, 0.0)
tracking_command = 0   # last reported RPi tracker state (TRACKING_*)
pitch_command = 0
yaw_command = 0
roll_command = 0
rpi_cmd_ms = None
rpi_flags = 0
armed = False
seek_active = False
pi_standby = False
hello_seq = 0
# Dummy battery values for CRSF telemetry (Pico has no fuel gauge)
BATTERY_NOMINAL_V = 12.4
BATTERY_CURRENT_A = 2.0
BATTERY_CAPACITY_MAH = 2200
BATTERY_REMAINING_PCT = 75


# --- helpers ---------------------------------------------------------------
# The main loop below reads top to bottom: read inputs (CRSF link, IMU,
# RPi messages, switches, pilot sticks), decide (one bitwise failsafe
# word, mode, blending), act (servo/motor output), report (telemetry,
# debug).

def read_imu():
    """Sample the IMU.  Repeated read failures raise the failsafe."""
    global gyro_data, euler, error_count, imu_fail
    try:
        gyro_data = imu.gyro()
        error_count = 0
    except:
        error_count += 1
        if error_count > 20:
            imu_fail = True  # IMU disconnected: failsafe disables motor
    try:
        euler = imu.euler()  # (heading, roll, pitch) degrees
    except:
        euler = (0.0, 0.0, 0.0)


def rpi_commands(now_ms):
    """Latest RPi steering commands plus link freshness.

    Returns (roll, pitch, yaw, tracking, fresh); no mode gating happens
    here — the caller decides whether to accept the offsets.  Raw
    frames keep arriving from process_rpi_messages; acceptance is
    simply recomputed every loop, which is all the "zeroing" the old
    code did in three different places."""
    fresh = (rpi_cmd_ms is not None and
             time.ticks_diff(now_ms, rpi_cmd_ms) <= RPI_TIMEOUT_MS)
    return (roll_command * SEEK_CMD_SCALE,
            pitch_command * SEEK_CMD_SCALE,
            yaw_command * SEEK_CMD_SCALE,
            tracking_command == TRACKING_LOCKED,
            fresh)


def read_switches():
    """Mode and submode switch positions from the RC receiver."""
    mode_manual = crsf.channel_percent(CH_MODE) <= SWITCH_THRESHOLD
    sub_pct = crsf.channel_percent(CH_SUBMODE)
    if sub_pct > SWITCH_THRESHOLD:
        submode = SUB_SEEK
    elif sub_pct >= -SWITCH_THRESHOLD:
        submode = SUB_SEARCH
    else:
        submode = SUB_STANDBY
    return mode_manual, submode


def update_mode(mode_manual, submode, rpi_tracking, failsafe):
    """Mode state machine: sets pi_standby / seek_active / armed.

    `failsafe` is the bitwise OR of every failure flag, so a function
    handed it can pick out exactly the flags it cares about.

    MANUAL keeps the motor armed through any failure short of losing
    the RC link (the pilot is flying the surfaces directly, so an
    IMU or RPi failure must not cut power).  Every AUTOMATIC submode
    disarms on any failure at all: there the RPi is (or is about to
    be) steering, so the whole chain has to be healthy to keep power
    on.

    MANUAL (mode switch low): pilot sticks only, RPi input ignored
    entirely (including a bad RPi link), and the RPi is told to
    stand by so it keeps resetting its tracks.
    AUTOMATIC (mode switch high), controlled by the 3-position switch:
      standby -> RPi stands by (resets tracks), motor armed unless
                 in failsafe
      search  -> RPi may track and steer, motor armed unless in
                 failsafe
      seek    -> engaged only while a track exists: RPi steers and the
                 RPi 'go' function is activated; motor armed unless
                 in failsafe, disarmed if the track is lost
    """
    global pi_standby, seek_active, armed
    rc_failsafe = bool(failsafe & STATUS_RC_FAILSAFE)
    if mode_manual:
        pi_standby = True
        seek_active = False
        armed = not rc_failsafe
    elif submode == SUB_STANDBY:
        pi_standby = True
        seek_active = False
        armed = not failsafe
    elif submode == SUB_SEARCH:
        pi_standby = False
        seek_active = False
        armed = not failsafe
    else:  # SUB_SEEK: only engaged while the RPi reports a live track
        pi_standby = False
        seek_active = rpi_tracking
        armed = seek_active and not failsafe


def read_pilot(rc_failsafe):
    """Pilot stick inputs in percent; RC link lost -> surfaces neutral."""
    if rc_failsafe:
        return 0.0, 0.0, 0.0, 0.0
    return (ROLL_SIGN * crsf.channel_percent(CH_ROLL),
            PITCH_SIGN * crsf.channel_percent(CH_PITCH),
            YAW_SIGN * crsf.channel_percent(CH_YAW),
            (crsf.channel_percent(CH_THROTTLE) + 100.0) / 2.0)


def blend_commands(pilot_roll, pilot_pitch, pilot_yaw,
                   rpi_roll, rpi_pitch, rpi_yaw):
    """Mix pilot sticks with the accepted RPi offsets, clamped to +-100.

    Whether the RPi offsets are live or zero is decided upstream in
    rpi_commands; this function just adds and clamps."""
    roll_cmd = max(-100.0, min(100.0, pilot_roll + rpi_roll))
    pitch_cmd = max(-100.0, min(100.0, pilot_pitch + rpi_pitch))
    yaw_cmd = max(-100.0, min(100.0, pilot_yaw + rpi_yaw))
    return roll_cmd, pitch_cmd, yaw_cmd


def drive_outputs(roll_cmd, pitch_cmd, yaw_cmd, throttle, failsafe):
    """Run the rate PID and drive the control surface servos and ESC.

    `failsafe` is the bitwise OR of the failure flags; only the
    STATUS_IMU_FAIL flag matters here.  With the IMU dead there is no
    gyro to close the rate loop on, so the PID is skipped and the
    commands drive mix_controls directly (open loop)."""
    if failsafe & STATUS_IMU_FAIL:
        pyr_output = (pitch_cmd, yaw_cmd, roll_cmd)
    else:
        pyr_output = update_pid(gyro_data, pitch_cmd, yaw_cmd, roll_cmd)
    servo_outputs = mix_controls(pyr_output[2], pyr_output[0], pyr_output[1])
    control_servos(servo_outputs)
    # While disarmed the ESC is held at a 1000 us idle pulse.
    control_throttle(throttle, armed)
    return pyr_output


def status_bits(failsafe):
    """Status byte reported to the RPi.

    The failure-cause bits are carried straight over from the overall
    failsafe word, so every cause (IMU, RC, stale RPi link) is reported
    bit-by-bit even after they have been merged into one flag."""
    status = failsafe & (STATUS_IMU_FAIL | STATUS_RC_FAILSAFE |
                         STATUS_RPI_STALE)
    if armed:
        status |= STATUS_MOTOR_ARMED
    if seek_active:
        status |= STATUS_SEEKING
        status |= STATUS_PI_GO
    if pi_standby:
        status |= STATUS_PI_STANDBY
    return status


def flight_mode_string(mode_manual, submode, rpi_tracking):
    """Flight mode string reported to the TX."""
    if mode_manual:
        return "MANUAL"
    if submode == SUB_STANDBY:
        return "STANDBY"
    if seek_active:
        return "SEEK"
    if rpi_tracking:
        return "TRACKING"
    return "SEARCH"


def send_telemetry(mode_str, failsafe):
    """Telemetry to the RPi over the serial link and to the TX over CRSF.

    Gyro rates are rotated into the camera frame before being sent to the
    RPi so its tracking math sees the same axes the camera does."""
    cam_pitch_dps, cam_yaw_dps = rotate_pitch_yaw(
        gyro_data[0], gyro_data[1], GYRO_TO_CAMERA)
    send_msg(uart, MSG_TELEMETRY,
             pack_telemetry(status_bits(failsafe),
                            euler[1], euler[2], euler[0],
                            cam_pitch_dps, cam_yaw_dps, gyro_data[2],
                            BATTERY_NOMINAL_V))
    if count % CRSF_TELEM_PERIOD == 0:
        crsf.send_attitude(euler[2], euler[1], euler[0])
        crsf.send_battery(BATTERY_NOMINAL_V, BATTERY_CURRENT_A,
                          BATTERY_CAPACITY_MAH, BATTERY_REMAINING_PCT)
    if count % (2 * CRSF_TELEM_PERIOD) == 0:
        crsf.send_flight_mode(mode_str)


def process_rpi_messages(now_ms):
    """Drain every pending message from the RPi link.

    Control frames update the steering commands and HELLO is answered
    to keep the handshake alive; anything else on the wire is ignored.
    Draining the whole buffer keeps a burst of frames from staling the
    link, and the newest control frame simply wins."""
    global tracking_command, roll_command, pitch_command, yaw_command
    global rpi_flags, rpi_cmd_ms, hello_seq
    while True:
        res = rx.poll()
        if res is None:
            return
        if res[0] == MSG_CONTROL:
            data = unpack_control(res[1])
            if data is None:
                continue  # malformed frame: drop it, keep draining
            # The RPi steers in the camera frame; rotate its pitch/yaw
            # commands back into the airframe before blending.  Roll is
            # about the offset axis and passes through unchanged.
            air_pitch, air_yaw = rotate_pitch_yaw(
                data[3], data[4], CMD_TO_AIRFRAME)
            rpi_flags = data[0]
            tracking_command = data[1]
            roll_command = data[2]
            pitch_command = air_pitch
            yaw_command = air_yaw
            rpi_cmd_ms = now_ms
        elif res[0] == MSG_HELLO:
            hello_seq += 1
            send_msg(uart, MSG_HELLO, pack_hello(hello_seq))


def debug_print(mode_str, failsafe, channels, pyr_output):
    """Periodic console dump for bench debugging."""
    global calibrated
    print(channels)
    print('Mode      {}{}{}{} armed {}'.format(
        mode_str,
        ' IMU-FAIL' if failsafe & STATUS_IMU_FAIL else '',
        ' RC-FAILSAFE' if failsafe & STATUS_RC_FAILSAFE else '',
        ' RPI-STALE' if failsafe & STATUS_RPI_STALE else '',
        armed))
    print('Controls  r {:5.0f}     p {:5.0f}     y {:5.0f}'.format(
        pyr_output[2], pyr_output[0], pyr_output[1]))
    try:
        if not calibrated:
            calibrated = imu.calibrated()
            print('Calibration required: sys {} gyro {} accel {} mag {}'.format(*imu.cal_status()))
        print('Temperature {}°C'.format(imu.temperature()))
        print('Mag       x {:5.0f}    y {:5.0f}     z {:5.0f}'.format(*imu.mag()))
        print('Gyro      x {:5.0f}    y {:5.0f}     z {:5.0f}'.format(*imu.gyro()))
        print('Accel     x {:5.1f}    y {:5.1f}     z {:5.1f}'.format(*imu.accel()))
        print('Lin acc.  x {:5.1f}    y {:5.1f}     z {:5.1f}'.format(*imu.lin_acc()))
        print('Gravity   x {:5.1f}    y {:5.1f}     z {:5.1f}'.format(*imu.gravity()))
        print('Heading     {:4.0f} roll {:4.0f} pitch {:4.0f}'.format(*imu.euler()))
    except:
        print('IMU read failed')


# --- main loop -------------------------------------------------------------
# Reads first (switches, CRSF link, IMU, RPi messages), then one overall
# failsafe word, then status/mode decisions and blending, then actions
# (servos, ESC), then telemetry and debug output.

while True:
    # --- read inputs -------------------------------------------------------
    # Every device is sampled before any decision is made, so the mode
    # logic below always sees a complete, consistent snapshot.
    crsf.process_frames()
    channels = crsf.channels
    now_ms = time.ticks_ms()
    read_imu()
    process_rpi_messages(now_ms)
    rc_failsafe = crsf.failsafe
    mode_manual, submode = read_switches()
    pilot_roll, pilot_pitch, pilot_yaw, throttle = read_pilot(rc_failsafe)
    rpi_roll, rpi_pitch, rpi_yaw, rpi_tracking, fresh = rpi_commands(now_ms)

    # --- check status / decide ---------------------------------------------
    # One overall failsafe word: the bitwise OR of every failure flag.
    # Each flag keeps its own bit, so a function handed `failsafe` can
    # test for any single cause (or the whole word) with `&`.
    failsafe = ((STATUS_IMU_FAIL if imu_fail else 0) |
                (STATUS_RC_FAILSAFE if rc_failsafe else 0) |
                (STATUS_RPI_STALE if not fresh else 0))
    # Any failure hands steering back to the pilot: no RPi blending and
    # the mode switches are overridden.
    if failsafe:
        mode_manual = True
    # The RPi steers only in AUTOMATIC, outside standby, with no failures;
    # anything else zeroes its offsets (freshness is reported
    # either way, so the stale bit above stays truthful).
    if mode_manual or submode == SUB_STANDBY or not fresh:
        rpi_roll, rpi_pitch, rpi_yaw, rpi_tracking = 0.0, 0.0, 0.0, False
    update_mode(mode_manual, submode, rpi_tracking, failsafe)
    roll_cmd, pitch_cmd, yaw_cmd = blend_commands(
        pilot_roll, pilot_pitch, pilot_yaw,
        rpi_roll, rpi_pitch, rpi_yaw)

    # --- act ---------------------------------------------------------------
    pyr_output = drive_outputs(roll_cmd, pitch_cmd, yaw_cmd, throttle,
                               failsafe)

    # --- report ------------------------------------------------------------
    mode_str = flight_mode_string(mode_manual, submode, rpi_tracking)
    send_telemetry(mode_str, failsafe)
    count += 1
    if count % (5*CRSF_TELEM_PERIOD) == 0:
        debug_print(mode_str, failsafe, channels, pyr_output)
