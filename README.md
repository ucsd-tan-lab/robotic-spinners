# Robotic Spinners

This repository is maintained by the [Active & Living Matter Lab](https://www.tzerhan.com/) for tracking positions and sending commands to robotic spinners.

---

## Table of Contents
- [Style Guidelines](#style-guidelines)
- [Project Overview](#project-overview)
- [Hardware Requirements](#hardware-requirements)
- [Setup Instructions](#setup-instructions)
  - [Server](#server)
  - [React Webpage](#react-webpage)
  - [MQTT Broker](#mqtt-broker)
  - [ESP32](#esp32)
- [Contributors](#contributors)

---

## Style Guidelines

Development is done in Python and follows [PEP8](https://pep8.org) standards:
- Use 4 spaces per indentation level (no tabs).
- Use [autopep8](https://pypi.org/project/autopep8/) for automatic code formatting.

---

## Project Overview

This system consists of a Python server, a React-based control interface, MQTT communication, and ESP32 microcontrollers to control individual robotic spinners.

![high_level_overview](https://github.com/user-attachments/assets/e3acf4c6-e014-4909-898f-310f65377e1d)

---

## Hardware Requirements

To run the system, you will need:

- A computer to host the server and MQTT broker
- A mobile router or hotspot to create a local network for the computer and ESP32s
- One ESP32 microcontroller per spinner
- A camera capable of capturing at least 30 FPS for reliable visual tracking

---

## Setup Instructions

### Server

From the project root directory, install Python dependencies:

```bash
pip install -r requirements.txt
```

Then start the server:

```bash
python main.py
```

---

### React Webpage

Navigate to the React app directory:

```bash
cd app/react_app
```

Install dependencies (first time only):

```bash
npm install
```

Run the application:

```bash
npm start
```

---

### MQTT Broker

1. Install [Eclipse Mosquitto](https://mosquitto.org/).
2. Navigate to the installation directory. On Windows:

```bash
cd "C:\Program Files\mosquitto"
```

3. Ensure the `mosquitto.conf` file is configured to listen on port `1883`.
4. Start the broker:

```bash
mosquitto -c mosquitto.conf -v
```

---

### ESP32

Upload `esp32.ino` to each robot using the Arduino IDE or your preferred method.

> **Important:**  
> Modify the `ID` macro in the script to match the AprilTag ID assigned to each robot.

---

## Contributors

**Logan Wong**  
Computer Engineering, UCSD  
Graduation: 2028  
Email: [lhw002@ucsd.edu](mailto:lhw002@ucsd.edu)

If you contributed, feel free to add yourself below!
