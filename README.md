# Swearing AI on an ESP32-S3 (the gaali bot)

A tiny chatbot that roasts you in Roman Urdu. The whole AI model, about **6 million weights**, runs on an ESP32-S3 microcontroller. It needs no internet, no cloud and no PC once it is flashed.

You type with a joystick on one small screen, and the reply appears on the other, letter by letter.

![The gaali bot running: the chat on the top screen, the joystick keyboard on the bottom screen](docs/images/gaali-bot.jpg)

> **Warning:** this is a joke project. Mode 2 uses strong language in Urdu. Use mode 0 around family.

## What it does

- Runs a 6M-parameter transformer on the chip, at about 10.5 to 11 characters per second.
- Has three moods: polite, taunts, and full gaali.
- Uses two 1.8 inch colour screens: one for the chat, one for an on-screen keyboard.
- Plays a boot animation while the model loads.
- Can also be used from a PC over USB.

Each message is answered on its own. The bot does not remember earlier messages.

## Hardware

| Part | Qty | Notes |
| --- | --- | --- |
| ESP32-S3 N16R8 development board | 1 | Must have 16 MB flash and 8 MB PSRAM |
| 1.8 inch TFT screen, ST7735, 128 x 160, SPI | 2 | 8 pins: LED, SCK, SDA, A0, RESET, CS, GND, VCC |
| Analog joystick module | 1 | 5 pins: GND, +5V, VRx, VRy, SW |
| Breadboard and jumper wires | 1 set | |
| USB cable | 1 | It must carry data, not only power |

## Schematic

![Wiring schematic](docs/images/schematic.svg)

| ESP32-S3 pin | Chat screen | Keyboard screen | Joystick |
| --- | --- | --- | --- |
| GPIO 12 | SCK | SCK | |
| GPIO 11 | SDA | SDA | |
| GPIO 9 | A0 | A0 | |
| GPIO 8 | RESET | RESET | |
| GPIO 10 | CS | | |
| GPIO 14 | | CS | |
| GPIO 1 | | | VRx |
| GPIO 2 | | | VRy |
| GPIO 4 | | | SW |
| 3V3 | VCC and LED | VCC and LED | +5V |
| GND | GND | GND | GND |

**Connect the joystick's `+5V` pin to 3V3, not to 5V.** At 5V it could send up to 5V into the ESP32 pins and damage them.

The pins are set in [main/pins.h](main/pins.h).

## Tools used

| Tool | Used for |
| --- | --- |
| [ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/get-started/) v6.1 | Building and flashing the firmware |
| VS Code with the ESP-IDF extension | Editing (optional) |
| C | Firmware and the code that runs the model |
| Python 3.12 and PyTorch | Training the model and converting it |
| GCC (MSYS2 UCRT64 on Windows) | Running the same model code on a PC |
| HTML, CSS and JavaScript | The interactive learning page |

## Build and flash

The trained models are included, so you do not need to train anything.

1. Install ESP-IDF v6.1 and open its terminal.

2. Download the project:

   ```
   git clone https://github.com/freefall-labs/Swearing-ai-on-esp32s3n16r8.git
   cd Swearing-ai-on-esp32s3n16r8
   ```

3. Build it. The chip type and memory settings are already in `sdkconfig.defaults`.

   ```
   idf.py build
   ```

4. Connect the board through its **native USB port** and flash it. Replace `COM9` with your port.

   ```
   idf.py -p COM9 flash
   ```

5. Press RESET on the board if the screens stay blank.

The first flash takes longer because it also writes the 6.7 MB model.

### Use a different model

Change this line in [main/CMakeLists.txt](main/CMakeLists.txt) to `300k`, `1m`, `3m` or `6m`, then build and flash again:

```cmake
set(GBOT_MODEL "6m")
```

| Model | Weights | File size | Speed on the board |
| --- | --- | --- | --- |
| 300k | 321,600 | 0.4 MB | Not measured |
| 1m | 1,010,432 | 1.1 MB | 18 to 20 characters/s (older one-core version) |
| 3m | 3,146,624 | 3.9 MB | 17 to 18 characters/s |
| **6m** (default) | 5,988,096 | 6.7 MB | 10.5 to 11 characters/s |

## How to use it

Do not touch the joystick while the board starts, because it measures the centre position then.

| Action | What happens |
| --- | --- |
| Move the stick | Moves the yellow highlight |
| Press the stick | Types the highlighted key |
| Hold the stick for 0.7 seconds | Sends the message |
| `mode` key | Changes the mood: 0, 1, 2, then 0 again |
| `del` key | Deletes the last letter |
| `send` key | Sends the message |

| Mode | Mood |
| --- | --- |
| 0 | Polite, for when family is around |
| 1 | Taunts |
| 2 | Full gaali (default) |

A message can have up to 60 characters. Capital letters become small letters.

### Use it from a PC

Open a serial terminal, type a message and press Enter:

```
python -m pip install pyserial
python -m serial.tools.miniterm COM9 115200
```

Press `Ctrl` + `]` to leave. Close the terminal before you flash again, because only one program can use the port.

| Command | What it does |
| --- | --- |
| `/0` `/1` `/2` | Change the mode |
| `/temp 0.7` | Set the randomness. `0` always gives the same reply |
| `/screen 1` or `/screen 2` | Choose the screen for the next four commands |
| `/test` | Show a test picture |
| `/flip` | Turn the picture upside down |
| `/bgr` | Swap red and blue |
| `/shift X Y` | Move the picture by 0 to 4 pixels |
| `/look 1` to `/look 5` | Try different contrast settings |
| `/joy` | Show live joystick readings for 5 seconds |
| `/joyx` `/joyy` `/joyswap` | Reverse or swap the joystick directions |
| `/redraw` | Restore both screens |
| `/boot` | Play the boot animation again |

Screen and joystick changes made with these commands are lost when the board restarts.

### Run the model on a PC, without a board

```
gcc -O2 -o llm/run llm/run.c llm/gbot.c -lm
./llm/run training/model_6m.bin
```

## Troubleshooting

| Problem | Try this |
| --- | --- |
| The board will not flash | Hold BOOT, tap RESET, release BOOT, then flash again |
| `Access is denied` on the port | Close any serial terminal or monitor that uses the port |
| Nothing runs after flashing | Press RESET |
| One screen is blank | Check its CS wire (chat 10, keyboard 14), then its VCC and LED wires |
| Colours look washed out | Try `/look 1` to `/look 5` |
| Red and blue are swapped | Use `/bgr` |
| The highlight moves the wrong way | Use `/joyx`, `/joyy` or `/joyswap` |
| The highlight moves by itself | Restart without touching the stick |

## Train your own

1. Set up Python:

   ```
   cd training
   python -m pip install torch
   ```

2. Add your own lines to `make_data.py`, then make the training data:

   ```
   python make_data.py
   ```

3. Train one size: `300k`, `1m`, `3m` or `6m`. A GPU helps a lot with the big ones.

   ```
   python train.py 300k
   python train.py chat 300k
   ```

4. Convert the result for the chip. This replaces the included `model_300k.bin`:

   ```
   python export.py model_300k.pt
   ```

5. Set `GBOT_MODEL`, build and flash.

The larger included models were trained with a newer list of lines than the `make_data.py` in this repository, so training again will not give exactly the same bot.

## How it works

```mermaid
flowchart LR
    A["make_data.py<br>example chats"] --> B["train.py<br>PyTorch training"]
    B --> C["export.py<br>4 bytes to 1 byte per weight"]
    C --> D["Flash, 16 MB"]
    D --> E["PSRAM, 8 MB"]
    F["Joystick keyboard"] --> G["gbot.c<br>predicts the next letter"]
    E --> G
    G --> H["Chat screen"]
    G -- "letter goes back in" --> G
```

The model is a small transformer that reads and writes one character at a time. Its layers follow the design of [llama2.c](https://github.com/karpathy/llama2.c). These steps made it fit and run fast enough:

- **int8 weights:** each weight takes about 1 byte instead of 4.
- **16-bit KV cache:** half the memory of the usual 32-bit one. Without it, the 6M model did not fit.
- **Both CPU cores:** each core calculates half of every matrix.
- **SIMD instructions:** 16 multiplications at a time.

With randomness off, the 6M model on the board gave exactly the same reply as on the PC for all 10 test messages.

## Learn how it works

- **[Study guide](docs/STUDY_GUIDE.md):** 16 short parts, from bits and bytes to the full transformer, with sums you can do by hand, practice questions and a glossary.
- **[Interactive neural network](learn/neural_network.html):** watch a real network learn, step by step. GitHub shows only its code, so download the file and open it in a browser. It works offline.

## Project layout

```
main/        ESP32-S3 firmware: screens, joystick, keyboard, boot animation, chat
llm/         Model code in plain C, shared by the board and the PC
training/    Training data, training, conversion and the ready-made .bin models
learn/       Interactive neural network page
docs/        Study guide, schematic and pictures
```
