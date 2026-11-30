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

Three pieces talk to each other:

1. **Vision node (Raspberry Pi)** — `main.py` grabs frames from the Pi Camera (or a video file), `seeker.py` detects and tracks targets and produces a steering location + velocity estimate. Steering commands go out over UART (`pico_link.py`) at ~30 Hz, and status is streamed to the ground station (`client.py`).
2. **Flight controller (RP2040 Pico)** — `flight_controller/` contains the MicroPython firmware. The Pico is the primary controller: it reads the CRSF RC receiver and BNO055 IMU, arms from the RC switch, and *blends* pilot sticks with the RPi's seek commands. The RPi never arms anything.
3. **Ground station (any PC)** — `seekerServer.py` displays every connected seeker's camera view in a pygame window and can send a "GO" command.

The RPi <-> Pico UART link (`uart_wrapper.py`) uses simple fixed-length frames (`HELLO` / `CONTROL` / `TELEMETRY`) with CRC-16. Tracker state rides redundantly in every control frame, so missed messages self-heal.

![System Diagram](System_Diagram.svg)

## Repository Layout

| Path | What it is |
|------|------------|
| `main.py` | Main vision loop on the Pi (camera or video file input) |
| `seeker.py` | Target detection / tracking / steering logic |
| `pico_link.py` | UART link to the Pico (control out, telemetry in) |
| `client.py` | Streams status + preview frames to the ground station |
| `seekerServer.py` | pygame ground station: multi-client view + GO button |
| `flight_controller/` | MicroPython firmware for the Pico (RC RX, IMU, control blending, UART protocol) |
| `uart_test.py` | RPi-side UART smoke test (send control, print telemetry) |


## Installation

On the Raspberry Pi (Python 3.9+):

use rpi recommended method of installing: `opencv-python numpy pyserial picamera2`

- No Pi Camera handy? `picamera2` is optional — without it, `main.py` falls back to playing a video file.
- The ground station only needs `pygame` (+ `numpy`).
- Firmware is deployed to the Pico with MicroPython; `rshell` is a convenient way to push `flight_controller/` onto it.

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

Useful keyboard controls while a video file is loaded:

| Key | Action |
|-----|--------|
| `space` | pause / resume |
| `n` | step one frame (while paused) |
| `r` | reset the tracker (while paused) |

### Ground station

```bash
python seekerServer.py
```

Open a window showing all connected seekers in a grid; click a frame to send GO. The Pi also engages pursuit from the RC switch — the Pico decides arming, not the server.

### Flight controller

Copy `flight_controller/` to a Pico running MicroPython. Channel mapping and axis signs are configured at the top of `flight_controller/main.py` (`CH_*`, `*_SIGN`) — flip a sign if an axis moves the wrong way.

### Hardware links

- UART to the Pico: `/dev/serial0` at 115200 baud (see `pico_link.py`).
- Status server: TCP port `65432`, host configured in `client.py` (`SERVER_HOST`) or via `--host`.


## Everything Is Trivial

In the spirit of Jeremy Clarkson: let's see how EASILY we can do cool things!
