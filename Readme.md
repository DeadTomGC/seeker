# Seeker

License: MIT

Seeker is a lightweight computer-vision system that visually tracks and pursues model aircraft and drones, built to run on a Raspberry Pi 3 B+,4,5,or Zero 2 W.

The idea: tracking an RC aircraft visually from the ground in daylight is trivially easy. Pursue it at speed while nulling lateral velocity — fly a "constant bearing" intercept — and you catch the snitch. (Blame James May for the constant-bearing comment.)

<img width="300" height="300" alt="wing_long" src="https://github.com/user-attachments/assets/3fd262d8-623f-400a-9a74-8dc874cb48af" />
<img width="300" height="300" alt="tiny_background" src="https://github.com/user-attachments/assets/b2eef743-aec2-4988-850b-7e79848a7e6e" />
<img width="300" height="300" alt="drone" src="https://github.com/user-attachments/assets/fe9b7bb5-09c9-4e0a-a6c7-01a5df7712ec" />
<img width="300" height="300" alt="cross_trees" src="https://github.com/user-attachments/assets/78712a2a-7041-49ba-8362-dc56f1635eaf" />

<img width="200" height="200" alt="arial" src="https://github.com/user-attachments/assets/ce805006-b508-4534-9a51-fca1a11fe264" />


## How It Works

Four pieces talk to each other:

1. **Vision node (Raspberry Pi)** — `main.py` grabs frames from the Pi Camera (or a video file), `seeker.py` detects and tracks targets and produces a search location + velocity estimate, and `main.py` turns that into PID steering commands. Commands go out over UART (`pico_link.py`) at ~30 Hz, and status plus a live thumbnail are streamed to the ground station (`client.py`).
2. **Flight controller (RP2040 Pico)** — `flight_controller/` contains the MicroPython firmware. The Pico is the primary controller: it reads the CRSF RC receiver and BNO055 IMU, decides the flight mode and motor arming from the pilot's switches, and *blends* pilot stick input with the RPi's seek commands.
3. **Ground station (any PC)** — `seekerServer.py` displays every connected seeker's camera view in a pygame window for live monitoring.
4. **RC receiver (ELRS CRSF RX)** — wired to the Pico, it feeds the pilot's stick and switch inputs into the flight controller over the CRSF link and carries flight-mode and attitude telemetry back out to the transmitter, closing the RC loop. (Battery telemetry is currently a placeholder — the Pico has no fuel gauge, so `flight_controller/main.py` reports fixed dummy values.)

## Command and Control

The pilot's transmitter, connected over the CRSF RC link, is the single point of command: two switches on the TX drive the mode state machine in `flight_controller/main.py`.

| Mode switch (2-pos) | Submode switch (3-pos) | Behaviour |
|---|---|---|
| MANUAL (low) | — | The Pico flies the aircraft straight from the pilot's sticks. The motor stays armed through any failure short of losing the RC link; the RPi's tracker stays in standby, continuously resetting its tracks. |
| AUTOMATIC (high) | standby | The seeker's steering is locked out, so the pilot flies the surfaces while the RPi's tracker resets and waits. The motor disarms on any failure. |
| AUTOMATIC (high) | search | The RPi tracks the target and steers the control surfaces while the pilot keeps the throttle. The motor disarms on any failure. |
| AUTOMATIC (high) | seek | While the RPi reports a live track, it steers the aircraft for pursuit and the pilot keeps the throttle. Losing the track or any failure disarms the motor and hands steering back. |

In every mode any failure (RC link lost, IMU dead, or a stale RPi link) sets a single overall failsafe word — a bitwise OR of the individual failure flags — which immediately hands steering back to the pilot: the mode switches are overridden into MANUAL and the RPi's offsets are dropped, so the pilot flies the surfaces directly. The motor then depends on the mode: in MANUAL it stays armed through any failure short of an RC failsafe (the pilot is flying the surfaces directly, so an IMU or RPi failure must not cut power), while in every AUTOMATIC submode any failure disarms it (`update_mode()` in `flight_controller/main.py` picks the flags it cares about out of the word). With the IMU dead there is no gyro to close the rate loop on, so `drive_outputs()` skips the PID and feeds the pilot's commands straight into the mixing matrix. Flight mode and attitude telemetry are reported back to the pilot's TX over CRSF.

The RPi ↔ Pico UART link (`flight_controller/uart_wrapper.py`, shared by both ends) uses fixed-format frames (`HELLO` / `CONTROL` / `TELEMETRY`) with a CRC-16 checksum; corrupted frames are discarded and the parser resynchronises on the next start byte. Tracker state rides redundantly in every control frame, so missed messages self-heal — and if no control frame arrives for 500 ms, the Pico zeroes the seeker's commands.

![System Diagram](System_Diagram.svg)

## Repository Layout

| Path | What it is |
|------|------------|
| `main.py` | Main vision loop on the Pi (camera or video file input); also holds the pursuit/steering PIDs |
| `seeker.py` | Target detection / tracking (`Seeker` class): edge/contour detection, track history, velocity fit |
| `pico_link.py` | UART link to the Pico (control out at ~30 Hz, telemetry in) |
| `client.py` | Streams status + preview frames to the ground station over TCP |
| `seekerServer.py` | pygame ground station: multi-client monitoring view |
| `flight_controller/` | MicroPython firmware for the Pico (RC RX, IMU, control blending, UART protocol) |
| `flight_controller/uart_wrapper.py` | Shared UART framing used by both ends of the RPi ↔ Pico link |
| `flight_controller/crsf/` | CRSF protocol implementation (see `flight_controller/CRSF_README.md`) |
| `uart_test.py` | RPi-side UART smoke test (send control, print telemetry) |
| `test_edge_angle.py` | Standalone experiment: Sobel edge-angle filtering of contour candidates |
| `requirements.txt` | Python dependencies for non-Pi systems (the Pi adds `picamera2`) |


## Installation

On the Raspberry Pi (Python 3.9+):

```bash
pip install -r requirements.txt
```

`requirements.txt` covers everything except the Pi camera: it deliberately omits `picamera2` so the same file works on non-Pi systems. `main.py` falls back to video-file input automatically when `picamera2` is missing; on the aircraft, install it using the Raspberry Pi's recommended method:

```bash
sudo apt install -y python3-picamera2
```

- On a bench or test rig, `main.py` plays a video file (`--video`, defaulting to `short_video.mp4`) in place of a live camera.
- The ground station needs `pygame-ce` (or `pygame`) plus `numpy`, all in `requirements.txt`.
- Firmware is deployed to the Pico with MicroPython; `rshell` or `mpremote` are convenient ways to push `flight_controller/` onto it.

## Usage

### Vision node (on the Pi)

```bash
# Live camera mode (default)
python main.py

# Test against a video file
python main.py --video path/to/clip.mp4

# Point at a ground station other than the default in client.py
python main.py --host 192.168.1.190
```

In video-file mode the tracker runs fully offline: the Pico UART link and the ground-station client are not started, and playback begins paused. Note that `--video` with no filename defaults to `short_video.mp4`.

Useful keyboard controls while a video file is loaded:

| Key | Action |
|-----|--------|
| `space` | pause / resume |
| `n` | step one frame (while paused) |
| `r` | reset the tracker (while paused) |

While running live, `main.py` prints tracker status every 10 frames, including Pico telemetry (mode bits, arming, attitude, battery, link age) when the UART link is up.

### Ground station

```bash
python seekerServer.py
```

Open a window showing all connected seekers in a grid (up to four clients): camera thumbnail, search box and bounding boxes for each. Disconnected clients keep their slot (red highlight) for 30 seconds before it expires. Clicking a client's tile queues a `go` command to that seeker, which engages pursuit the same way the SEEK switch does. All mode changes, arming and pursuit are commanded from the pilot's transmitter over the CRSF link; the ground station keeps a live picture of every seeker in the field.

### Flight controller

Copy `flight_controller/` to a Pico running MicroPython. Channel mapping, the mode/submode switch channels and axis signs are configured at the top of `flight_controller/main.py` (`CH_*`, `*_SIGN`) — flip a sign if an axis moves the wrong way. The Pico flies the rate PID off the BNO055 gyro, blends pilot sticks with the RPi's steering offsets, and streams attitude/flight-mode telemetry back to the TX over CRSF (ELRS RX on UART0 at 420000 baud).

Wiring, as pinned in the firmware:

| Peripheral | Pico pins | Notes |
|---|---|---|
| ELRS CRSF receiver | UART0: GP0 (TX), GP1 (RX) | 420000 baud |
| RPi UART link | UART1: GP4 (TX), GP5 (RX) | 115200 baud |
| Control surface servos | GP8, GP9, GP12, GP13 | 50 Hz, "+" tail configuration |
| ESC / motor | GP15 | 50 Hz, 1000–2000 µs, gated by arming |
| BNO055 IMU | I2C1, address 0x29 | gyro + Euler angles |

### Hardware links

- UART to the Pico: `/dev/serial0` at 115200 baud (see `pico_link.py`).
- Status server: TCP port `65432`, host configured in `client.py` (`SERVER_HOST`) or via `--host`.


## Everything Is Trivial

In the spirit of Jeremy Clarkson: let's see how EASILY we can do cool things!
