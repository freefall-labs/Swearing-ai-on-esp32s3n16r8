# How the gaali bot works: a study guide

[Back to the project README](../README.md)

![The gaali bot running: chat on the top screen, joystick keyboard on the bottom screen](images/gaali-bot.jpg)

This guide explains how this machine works, from a single bit up to a whole reply.

## Contents

- [1. The big picture](#1-the-big-picture)
- [2. Numbers in a computer](#2-numbers-in-a-computer)
- [3. Vectors, matrices and the dot product](#3-vectors-matrices-and-the-dot-product)
- [4. One neuron, then a network](#4-one-neuron-then-a-network)
- [5. How training works](#5-how-training-works)
- [6. Turning text into numbers](#6-turning-text-into-numbers)
- [7. The transformer](#7-the-transformer)
- [8. Choosing the next character](#8-choosing-the-next-character)
- [9. The training script and four model sizes](#9-the-training-script-and-four-model-sizes)
- [10. Shrinking the model: int8 and the .bin file](#10-shrinking-the-model-int8-and-the-bin-file)
- [11. The C program and the KV cache](#11-the-c-program-and-the-kv-cache)
- [12. The ESP32-S3 chip](#12-the-esp32-s3-chip)
- [13. Screens, joystick and boot animation](#13-screens-joystick-and-boot-animation)
- [14. One message, from joystick to reply](#14-one-message-from-joystick-to-reply)
- [15. Problems we hit and what they teach](#15-problems-we-hit-and-what-they-teach)
- [16. Practice questions and glossary](#16-practice-questions-and-glossary)

## 1. The big picture

The gaali bot is a program that does one thing: **it guesses the next character**. Give it `2hello` and a new line, and it guesses `a`, then `b`, then `a`, then `y`, until a whole reply is written. Everything else in this project exists to make that guess good, small and fast enough for a chip.

The project has three stages:

1. **Train (PC, Python).** Show a neural network thousands of example chats until its guesses are good. The result is a `.pt` file full of numbers called weights.
2. **Shrink (PC, Python).** Squeeze each weight from 4 bytes to about 1 byte. The result is a `.bin` file.
3. **Run (ESP32-S3, C).** The chip loads the `.bin`, reads your message from the joystick keyboard, and writes the reply on the screen.

The chip never learns. All learning happened on the PC, and the chip only uses the finished weights.

### How to study this guide

- Read in order. Each part uses only ideas from the parts before it.
- Do the small sums by hand. They are short, and they are where it clicks.
- Keep [`learn/neural_network.html`](../learn/neural_network.html) open next to parts 4 and 5. Download it and open it in a browser: it shows a real network learning, live.
- Words in **bold** are explained where they first appear, and again in the glossary at the end.

## 2. Numbers in a computer

A neural network is only numbers, so how a number is stored decides how big and how fast the model is.

**Bit:** the smallest piece of memory, a 0 or a 1. **Byte:** 8 bits. With 8 bits you can make 2 × 2 × 2 × 2 × 2 × 2 × 2 × 2 = 256 different patterns.

**KB and MB:** 1 KB is 1,024 bytes, and 1 MB is 1,024 KB. The 6M model file is 6,747,488 bytes, which is about 6.4 MB.

| Type | Size | What it can hold | Where we use it |
| --- | --- | --- | --- |
| int8 | 1 byte | Whole numbers from -128 to 127 | Weights in the `.bin` |
| int16 | 2 bytes | Whole numbers from -32,768 to 32,767 | The KV cache on the chip |
| int32 | 4 bytes | Whole numbers up to about 2.1 billion | Adding up int8 products |
| float32 | 4 bytes | Decimals, with about 7 correct digits | Training, and the sums between layers |

**Integer (int):** a whole number. Computers handle small integers very quickly.

**Float:** a decimal number such as 0.0371. It stores some digits plus where the decimal point goes, so the point can “float”. Floats cover tiny and huge values but are rounded slightly.

**Hexadecimal:** a way to write bytes using 16 digits, 0 to 9 then A to F. `0x` marks it. `0xFF` is 255. In this project, flash addresses are written this way: the model starts at `0x210000`.

**Why it matters:** 6 million weights as float32 need about 24 MB. The chip has 8 MB of working memory. As int8 they need about 6 MB, so they fit.

## 3. Vectors, matrices and the dot product

Almost all the work in this project is one small operation repeated millions of times: multiply pairs of numbers and add them up.

**Vector:** a list of numbers, such as \[1, 2, 3\]. Inside the 6M model, each character is a vector of 288 numbers.

**Matrix:** a grid of numbers with rows and columns. A matrix with 2 rows and 3 columns is called “2 by 3”.

**Dot product:** multiply two lists pair by pair, then add.

```math
[1,2,3] \cdot [4,5,6] = 1 \times 4 + 2 \times 5 + 3 \times 6 = 4 + 10 + 18 = 32
```

The dot product measures **how well two lists agree**. It is large when big numbers line up with big numbers of the same sign. It is negative when they point in opposite directions. Attention, in part 7, depends on this.

**Matrix times vector:** do one dot product per row. Each row gives one output number.

```math
\begin{bmatrix} 1 & 0 & 2 \\ 0 & 3 & 1 \end{bmatrix} \begin{bmatrix} 4 \\ 5 \\ 6 \end{bmatrix} = \begin{bmatrix} 1\times4 + 0\times5 + 2\times6 \\ 0\times4 + 3\times5 + 1\times6 \end{bmatrix} = \begin{bmatrix} 16 \\ 21 \end{bmatrix}
```

So a 2 by 3 matrix turns 3 numbers into 2 numbers. That is all a layer of a neural network does before its activation function.

In our code this is the function `matmul` in `llm/gbot.c`. For each character the 6M model writes, it does about 6 million multiply-and-add steps. At roughly 10.7 characters per second, that is about 64 million per second.

## 4. One neuron, then a network

A **neuron** is a tiny calculator: it takes some numbers in, does a dot product, and gives one number out.

- **Inputs:** the numbers coming in.
- **Weights:** one number per input. A weight says how much that input matters, and whether it pushes the answer up or down.
- **Bias:** one extra number added at the end. It shifts the answer.
- **Activation function:** a simple curve applied to the result.

### A neuron by hand

Inputs \[0.5, -1.0, 2.0\], weights \[0.8, 0.2, -0.5\], bias 0.1:

```math
z = 0.5 \times 0.8 + (-1.0) \times 0.2 + 2.0 \times (-0.5) + 0.1 = 0.4 - 0.2 - 1.0 + 0.1 = -0.7
```

Then the activation bends -0.7 into the final output.

| Activation | Rule | Output for -0.7 | Used in |
| --- | --- | --- | --- |
| ReLU | Negative becomes 0, positive stays | 0 | Many networks |
| Sigmoid | Squeezes anything into 0 to 1 | 0.33 | The demo’s output: a yes/no chance |
| Tanh | Squeezes anything into -1 to 1 | -0.60 | The demo’s hidden layers |
| SiLU | The number times its own sigmoid | -0.23 | The gaali bot |

### Why the bend is needed

Multiplying and adding alone can only draw straight lines. Stack ten such layers and the result is still one straight line. The activation adds a bend, and many bends together can make any shape. **This is why a network can learn complicated things.**

### Layers

A **layer** is a group of neurons that all see the same inputs. Its weights form a matrix, with one row per neuron, so a layer is a matrix times a vector, then the activation.

- **Input layer:** the numbers you give it.
- **Hidden layers:** the layers in the middle. Early ones find simple patterns, later ones combine them.
- **Output layer:** the answer.

**Forward pass:** sending numbers from input to output. **Parameters:** all the weights and biases together. “6M” means about 6 million of them. **Deep learning** just means many layers.

Our model uses no biases at all. It works well without them and is simpler.

**Try it:** open the demo and hover over any line or circle. You will see its weight, or its sum and output, change while it learns.

## 5. How training works

Training is four steps repeated thousands of times: **guess, measure the mistake, find which way to nudge each weight, nudge**. The weights start as small random numbers, so the first guesses are rubbish.

### Step 1 and 2: guess and measure

**Loss** is one number that says how wrong the guess was. Zero is perfect. A simple one is the squared error: (guess - correct answer)².

### Step 3: the gradient

The **gradient** of a weight answers one question: “If I raise this weight a tiny bit, does the loss go up or down, and how fast?”

- Positive gradient: raising the weight makes things worse, so lower it.
- Negative gradient: raising it helps, so raise it.

Imagine standing on a hill in fog. You can’t see the bottom, but you can feel the slope under your feet. Step downhill, feel again, repeat. This is **gradient descent**.

### Step 4: nudge

```math
w_{new} = w_{old} - learning\ rate \times gradient
```

The **learning rate** is the step size. Too small and learning takes forever. Too big and you jump over the bottom and the loss goes wild. Try both in the demo.

### Training one weight by hand

The model is guess = w × x. We give it x = 2 and want 10, so the perfect w is 5. Start at w = 3 with learning rate 0.1. The gradient of the squared error here is 2 × (guess - 10) × x.

| Step | w | Guess | Loss | Gradient | New w |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.00 | 6.00 | 16.00 | -16.0 | 4.60 |
| 2 | 4.60 | 9.20 | 0.64 | -3.2 | 4.92 |
| 3 | 4.92 | 9.84 | 0.03 | -0.6 | 4.98 |

Nobody told it “5”. It slid there by following the slope. The gaali bot learned the same way, with 6 million weights at once.

### Backpropagation

With many layers, how do we find the gradient of a weight deep inside? We work backwards from the loss, passing the blame from layer to layer. This is **backpropagation**, and it uses the **chain rule**: if A changes B and B changes C, multiply the two effects.

Take two weights in a row: a = w1 × x, then guess = w2 × a. Let x = 2, w1 = 3, w2 = 0.5, and the correct answer be 5.

1. Forward: a = 6, guess = 3, loss = (3 - 5)² = 4.
2. Blame on the guess: 2 × (3 - 5) = -4.
3. Blame on w2: -4 × a = -4 × 6 = -24.
4. Blame passed back to a: -4 × w2 = -2.
5. Blame on w1: -2 × x = -4.

Nudge both with learning rate 0.01: w1 becomes 3.04 and w2 becomes 0.74. The new guess is about 4.50 and the loss falls from 4 to 0.25.

In PyTorch, `loss.backward()` does all of this for every weight.

### Words you will meet

- **Example:** one question with its correct answer.
- **Batch:** a group of examples used for one nudge. Ours is 128 by default. The average of many is steadier than one.
- **Step:** one nudge of all weights. The script’s default is 3,000 steps.
- **Epoch:** one pass over all the training data.
- **Optimizer:** the rule for nudging. Plain gradient descent is the simplest. We use **AdamW**, which remembers recent gradients, gives each weight its own step size, and gently pulls weights toward zero so none grows too large.
- **Overfitting:** memorising the training examples instead of learning the pattern. To catch it, we keep 5% of the data aside and measure the **test loss** on it.
- **Gradient clipping:** if the gradients are suddenly huge, shrink them. It stops one bad batch from wrecking the model.

## 6. Turning text into numbers

A network only understands numbers, so every character gets an ID.

**Token:** one piece of text the model reads at a time. Large chatbots use word pieces. Ours uses single characters, which keeps the list tiny. **Vocabulary:** all the tokens the model knows. Ours has 43:

| Characters | IDs |
| --- | --- |
| New line | 0 |
| Space | 1 |
| a to z | 2 to 27 |
| 0 to 9 | 28 to 37 |
| , . ? ! ‘ | 38 to 42 |

### The exact input format

Every message becomes: mode digit, your text, new line. Then the model writes the reply and ends it with another new line.

For “hello” in mode 2, the model receives `2hello` plus a new line:

| 2 | h | e | l | l | o | new line |
| --- | --- | --- | --- | --- | --- | --- |
| 30 | 9 | 6 | 13 | 13 | 16 | 0 |

Your text is first lowercased and trimmed. Unknown characters are dropped, and only the first 60 are kept. The model was trained on this exact format, so the chip must copy it exactly.

**Context length:** the most characters the model can see at once, question and reply together. Ours is 160.

### The training data

`make_data.py` builds the examples from lists of lines. It picks a topic, a question and a matching reply, then adds an opener, a name and a closing. By default it makes 60,000 examples.

- **Modes:** about 8% are mode 0 (polite), 25% mode 1 (taunts) and 67% mode 2 (gaali).
- **Typos on purpose:** some questions lose a letter or repeat one, because real people type badly.
- **Off-topic questions:** 15% use general questions and general replies.

**The model learns only what the data shows.** Polite mode gives nearly the same few lines whatever you ask, because that is what the data does. To make the bot funnier, add better lines, not more weights.

The bigger models give some lines that aren’t in the copy of `make_data.py` on this PC, such as the “240 mhz” reply. They were trained on a newer version of the data.

### What the model is graded on

At each position, the correct answer is simply the next character. Only the reply is graded, not your question, because the bot doesn’t need to learn to write questions.

## 7. The transformer

A **transformer** is a neural network that lets every character look back at earlier characters before guessing the next one. ChatGPT and Claude are transformers too, only enormously bigger.

![Each character passes through six identical blocks to predict the next](images/transformer.png)

The numbers below are for the 6M model. The other sizes have the same parts with different sizes.

### Embedding

The ID 9 for “h” is only a label. The **embedding** is a table with one row of 288 numbers per character. To embed “h”, copy its row. These numbers are learned, so characters used in similar ways can end up with similar rows.

### Attention

To guess what follows “shukri”, the model must remember the earlier letters. **Attention** decides which earlier characters matter right now, and mixes in their information.

From its list, each character makes three new vectors, using three weight matrices:

- **Query (q):** what am I looking for?
- **Key (k):** what do I contain?
- **Value (v):** what will I pass on if chosen?

It is like a library. Your query is your question, the keys are the titles on the spines, and the values are what’s inside the books.

1. Dot product of my query with every earlier key, and my own. A high score is a good match.
2. Divide by the square root of the vector length, so the scores stay moderate.
3. Softmax turns the scores into shares that add up to 100% (part 8 explains softmax).
4. Add up the values, each multiplied by its share.

```math
Attention(Q, K, V) = softmax\left(\frac{Q K^T}{\sqrt{d}}\right) V
```

**By hand:** my query is \[1, 0\]. Two characters have keys \[1, 0\] and \[0, 1\], and values 10 and 20. The scores are 1 and 0. Skipping step 2, softmax gives 73% and 27%. The result is 0.73 × 10 + 0.27 × 20 = 12.7, mostly from the better match.

**Causal:** a character may only look back, never ahead. Otherwise, during training it could cheat by seeing the answer.

**Heads:** instead of one attention over 288 numbers, we run 8 smaller ones over 36 numbers each. Each head can learn to look for something different. A fourth matrix, `wo`, mixes their results.

### Position: RoPE

Attention alone doesn’t know order, so “ab” and “ba” would look alike. **RoPE** (rotary position embedding) turns pairs of numbers in q and k by an angle that grows with position, like clock hands. The dot product of two turned vectors then depends on how far apart they are.

### Feed-forward

After looking back, each character is processed by itself. The list grows from 288 to 768 numbers and shrinks back to 288. One path goes through SiLU and works like a gate that multiplies the other path. This design is called **SwiGLU**. It holds about two thirds of all the weights.

### Two helpers that keep it stable

- **RMSNorm:** before each part, rescale the list to a normal size, so numbers don’t grow or fade from layer to layer.
- **Residual connection:** each part *adds* its result to the list instead of replacing it. Nothing already learned is lost, and the training blame flows easily back through all layers.

### Output

The final list is compared with the embedding row of all 43 characters by dot product. The best match gets the highest score. Using the same table for input and output is called **weight tying**, and it saves memory.

## 8. Choosing the next character

The model gives 43 raw scores, called **logits**. We turn them into chances, then pick one.

### Softmax

**Softmax** makes every score positive and makes them add up to 100%. Raise e (about 2.718) to the power of each score, then divide by the total.

For scores 2, 1 and 0: e² = 7.39, e¹ = 2.72, e⁰ = 1, total 11.11. The chances are 67%, 24% and 9%.

### Temperature

Divide the scores by the **temperature** before softmax. Low temperature makes the favourite even stronger. High temperature makes the chances more equal.

These are the real chances from your 6M model for the first letter of its reply to “hello” in mode 2:

| Temperature | a | s | h | Effect |
| --- | --- | --- | --- | --- |
| 0.3 | 91% | 2% | 2% | Safe and repetitive |
| 0.7 (ours) | 46% | 10% | 9% | Varied but sensible |
| 1.5 | 20% | 10% | 10% | Wild, more mistakes |

That is why many replies start with “abay” or “arre”.

**Temperature 0**, also called **greedy**, always takes the top character. The same message then always gives the same reply. We used it to compare the PC and the chip.

### Top-k

Before picking, throw away everything except the **k** best characters. Ours keeps 12. This stops a very unlikely letter from ruining a word.

### Near-ties

Sometimes two characters are almost equal, such as 49.8% and 49.9%. A tiny rounding difference can then flip the choice, and the rest of the reply follows a different path. That is why a few greedy replies differed between PyTorch and the C program, without either being wrong.

## 9. The training script and four model sizes

`train.py` holds the model and the training loop in about 200 lines. It can build four sizes of the same design:

| Name | Width | Layers | Heads | Hidden | Weights |
| --- | --- | --- | --- | --- | --- |
| 300k | 80 | 4 | 4 | 224 | 321,600 |
| 1m | 128 | 5 | 4 | 352 | 1,010,432 |
| 3m | 208 | 6 | 8 | 560 | 3,146,624 |
| 6m | 288 | 6 | 8 | 768 | 5,988,096 |

- **Width:** how many numbers describe each character.
- **Hidden:** how wide the feed-forward part gets in the middle.

### Counting the 6M weights yourself

| Part | Sum | Weights |
| --- | --- | --- |
| Embedding | 43 × 288 | 12,384 |
| Attention | 6 layers × 4 matrices × 288 × 288 | 1,990,656 |
| Feed-forward | 6 layers × 3 matrices × 288 × 768 | 3,981,312 |
| Norms | 13 × 288 | 3,744 |
| **Total** |  | **5,988,096** |

### Cross-entropy: the loss for choosing

For picking one of many characters, the loss is minus the natural logarithm of the chance given to the correct one. It is called **cross-entropy**.

| Chance given to the correct character | Loss |
| --- | --- |
| 90% | 0.11 |
| 46% | 0.78 |
| 2.3% (pure guessing, 1 in 43) | 3.76 |

So an untrained model starts near 3.76. The loss can’t reach 0 here, because many different replies are correct for the same question.

### The loop, in the script’s own steps

1. `loss = loss_fn(m, xt[pick], yt[pick])`: guess on a random batch and measure the mistake.
2. `loss.backward()`: backpropagation finds every gradient.
3. `clip_grad_norm_`: shrink the gradients if they are huge.
4. `opt.step()`: AdamW nudges every weight.

**Learning rate schedule:** the step size warms up over the first 100 steps, then shrinks slowly to 5% of its peak. Big steps find the right area, and small steps settle into it.

**Checkpoint:** `torch.save` writes the finished weights to a `.pt` file. **PyTorch** is the Python library that does the matrix maths and backpropagation for us. **GPU:** a chip that does thousands of multiplications at once, which makes training much faster.

## 10. Shrinking the model: int8 and the .bin file

**Quantization** means storing numbers with fewer bits. `export.py` turns each 4-byte float weight into a 1-byte int8, which makes the model almost 4 times smaller with almost the same replies.

### How it works

Take a small group of weights. Find the largest one, ignoring its sign, and divide it by 127. That is the group’s **scale**. Then store each weight as weight ÷ scale, rounded to a whole number.

For the group 0.50, -0.20, 0.10, 0.03, the scale is 0.50 ÷ 127 = 0.003937:

| Original | Stored int8 | Read back (int8 × scale) |
| --- | --- | --- |
| 0.50 | 127 | 0.5000 |
| -0.20 | -51 | -0.2008 |
| 0.10 | 25 | 0.0984 |
| 0.03 | 8 | 0.0315 |

The small errors are called **rounding errors**.

### Why use groups

With one scale for the whole model, a single big weight would make every small weight round badly. So each 32 weights (16 in the 300k and 3m models) get their own scale. The group size must divide both the width and the hidden size evenly.

### Activations too

While running, the C code also turns the numbers flowing between layers into int8, group by group. Then the dot product is int8 × int8, which chips do very quickly. One product can be as large as 127 × 127 = 16,129, so the sum is kept in an int32.

### Inside the .bin file

| Part | What it holds |
| --- | --- |
| Header, 64 bytes | The word `GBOT`, a version number, all the sizes, the file length |
| Character list, 43 bytes | Which character each ID stands for |
| Norm weights | Kept as float32, because there are so few |
| Embedding, then each layer | int8 weights followed by their scales |

Empty **padding** bytes make each int8 block start at a multiple of 16. The chip’s fast instructions need that, and it is called **alignment**.

**Check the size yourself:** 5,984,352 int8 weights + 748,044 bytes of scales + 14,976 bytes of norms + 112 bytes of header and characters + 4 bytes of padding = 6,747,488 bytes. That is exactly the file on your PC.

## 11. The C program and the KV cache

The ESP32 can’t run PyTorch, so `llm/gbot.c` does the same forward pass in about 380 lines of C. It only runs the model and can’t train it.

**C** is a language close to the machine. You decide where every byte goes, which makes it small and fast. **Compiler:** the program that turns C into instructions a chip understands. `gcc` does it for the PC, and ESP-IDF has one for the ESP32.

### The main functions

| Function | Job |
| --- | --- |
| `gb_load` | Check the `.bin` and find where each weight table starts |
| `gb_state_init` | Reserve working memory |
| `gb_encode_prompt` | Turn mode and text into IDs |
| `gb_forward` | Run one character through the whole network |
| `gb_sample` | Pick the next character |
| `gb_reply` | Repeat the last two until a new line |

### The KV cache

Attention needs the keys and values of all earlier characters. Those never change, so working them out again for every new character would be wasted effort. The **KV cache** saves them.

Without it, writing character 100 means processing all 100 characters again. With it, only the newest character goes through the network.

The cost is memory. For the 6M model: 2 (k and v) × 6 layers × 160 positions × 288 numbers = 552,960 numbers.

- As float32 that is about 2.1 MB, and the 6M model did not fit on the chip.
- As int16 it is about 1.05 MB, plus a few scales, and it fits.

### One code, two machines

`gbot.c` never touches files, screens or keyboards. `run.c` adds those for the PC, and `main.c` adds them for the chip. So we could test the model on the PC first, and only then flash the chip.

We compared PyTorch with C, then the PC with the chip, always with randomness off. On the chip, all 10 test replies of the 6M model matched the PC exactly.

## 12. The ESP32-S3 chip

The ESP32-S3 is a **microcontroller**: a small computer on one chip, made to run a single program. Ours is the N16R8 version, with 16 MB of flash and 8 MB of PSRAM.

### Three kinds of memory

| Memory | Size | Speed | Kept without power? | What we keep there |
| --- | --- | --- | --- | --- |
| Flash | 16 MB | Slowest | Yes | The program and the model file |
| PSRAM | 8 MB | Medium | No | Model weights and the KV cache |
| Internal RAM | 512 KB | Fastest | No | Small working lists and variables |

Flash is like a bookshelf in another room, PSRAM is your desk, and internal RAM is the page in your hand. At startup the model is copied from flash to PSRAM, which takes 0.36 seconds for the 6M.

**Cache:** a small, very fast copy of recently used memory. The chip keeps 64 KB of it in front of flash and PSRAM and manages it by itself.

**Partitions:** flash is divided into named areas. Ours has 2 MB for the app and 7 MB for the model, so either can be replaced alone.

### How we made it fast

- **Clock:** 240 MHz means 240 million ticks per second. Simple instructions take about one tick.
- **Two cores:** the chip has two processors. Each one computes half of every matrix.
- **SIMD** (single instruction, multiple data): one instruction multiplies 16 pairs of int8 numbers at once.

| Model | Method | Characters per second |
| --- | --- | --- |
| 1M | One core, no SIMD | 18 to 20 |
| 3M | Two cores and SIMD | 17 to 18 |
| 6M | Two cores and SIMD | 10.5 to 11 |

The 3M does three times the work of the 1M at almost the same speed.

### Software words

- **Firmware:** the program stored on a chip.
- **ESP-IDF:** Espressif’s official toolkit for building ESP32 firmware.
- **Flashing:** writing firmware into flash memory over USB.
- **FreeRTOS:** a tiny operating system. It lets several **tasks** run side by side, such as loading the model while the animation plays.
- **Watchdog:** a timer that notices when the program hangs.
- **Serial port (COM9):** a simple text link between the PC and the board over USB.

## 13. Screens, joystick and boot animation

The chip talks to the outside world through **GPIO** pins. Each pin can be set to 0 V or 3.3 V, or read.

![Wiring schematic](images/schematic.svg)

| Part | Pins on the ESP32-S3 |
| --- | --- |
| Both screens, shared | SCK 12, SDA 11, A0 9, RESET 8 |
| Chat screen CS | 10 |
| Keyboard screen CS | 14 |
| Joystick | VRx 1, VRy 2, SW 4 |
| Power | VCC, LED and joystick +5V all go to 3V3; GND to GND |

### Talking to a screen: SPI

**SPI** sends data one bit at a time, very quickly.

- **SCK:** the clock. Each tick means “read the next bit now”.
- **SDA:** the data bits.
- **CS (chip select):** which screen is being spoken to. Only the selected one listens, so two screens can share the other wires.
- **A0:** says whether the bits are a command or picture data.
- **RESET:** restarts the screens.

### Pixels and colour

Each screen has 160 × 128 = 20,480 **pixels**. A colour takes 16 bits: 5 for red, 6 for green and 5 for blue, called **RGB565**. Green gets the extra bit because our eyes see green best.

A full picture is 20,480 × 16 = 327,680 bits. At 20 million bits per second that takes about 16 ms. So we redraw only the parts that change.

**Font:** each letter is a pattern of 5 by 7 dots, stored as 5 bytes in `font5x7.h`. Spacing makes it 6 by 8, so 26 letters fit on a line.

### Joystick

Inside are two **potentiometers**, knobs whose voltage changes as the stick moves. An **ADC** (analog-to-digital converter) turns that voltage into a number from 0 to 4095. Yours rests near 1950.

- **Centre:** measured at startup, so don’t touch the stick then.
- **Dead zone:** movements smaller than 900 are ignored, because a resting stick is never perfectly still.
- **Debounce:** a button’s metal contacts bounce for a few milliseconds. Presses shorter than 25 ms are ignored.
- **Pull-up:** a resistor that holds the button’s pin at 3.3 V until a press connects it to ground.
- **Hold:** pressing for 0.7 seconds sends the message.

### Boot animation

An animation is still pictures shown quickly, here about 50 per second. `splash.c` works out each picture from the time since startup:

- **The G** is a ring with a gap and a bar. Each pixel knows when the “pen” reaches it.
- **The bolt** is a shape with 6 corners, shown from top to bottom, then flashed white.
- **Smooth edges** come from testing 16 points inside every pixel. This is called **anti-aliasing**.
- **The loading dots** use sine and cosine to move around a circle, speeding up and slowing down.

## 14. One message, from joystick to reply

Follow “hello” through the whole system. Every step uses something from the earlier parts.

1. You push the stick. The ADC reading moves more than 900 from its centre, and the yellow highlight moves one key.
2. You press. After the debounce check, the letter is added to the text. Five letters make `hello`.
3. You hold the stick down. After 0.7 seconds the message is sent.
4. The chat screen shows your line in blue, and the keyboard screen shows `wait...`.
5. The text becomes 7 IDs: 30 9 6 13 13 16 0.
6. The IDs go through the network one at a time, filling the KV cache.
7. For each character, both cores split every matrix in half and use SIMD to do about 6 million multiplications.
8. After the last one come 43 scores. Temperature 0.7 and top-k 12 are applied, and one character is picked, perhaps `a`.
9. The `a` is drawn at once, then fed back in as the next input.
10. Steps 7 to 9 repeat, about 10.7 times per second, until the model picks a new line or reaches 160 characters.

Each message starts fresh. The cache is overwritten, so the bot doesn’t remember your earlier messages.

## 15. Problems we hit and what they teach

Real projects are mostly solving problems like these.

| Problem | Cause | Lesson |
| --- | --- | --- |
| First flash failed | The old firmware on the board couldn’t be restarted over USB | Hold BOOT and tap RESET to force download mode |
| The app didn’t start after flashing | The normal restart over USB left the chip in download mode | A watchdog restart fixed it. Read the boot message: it told us |
| A few C replies differed from PyTorch | int8 rounding flipped near-ties | Prove the cause. We checked how close the two choices were |
| Screen looked washed out | Missing gamma setup, and voltage settings that differ between panels | The picture improved but isn’t perfect. Cheap modules vary |
| 6M needed 8.5 MB of an 8 MB memory | The KV cache used 4-byte floats | Halving the cache made it fit. Do the memory sum before building |
| Flashing said “Access is denied” | The chat window was using COM9 | Only one program can use a serial port at a time |

**The habit behind all of them:** change one thing, measure, and compare with a result you trust.

## 16. Practice questions and glossary

Try each question on paper first, then open it to see the answer.

<details>
<summary><b>1.</b> A neuron has inputs [1, 2], weights [0.5, -1], bias 1 and ReLU. What comes out?</summary>

1 × 0.5 + 2 × (-1) + 1 = -0.5. ReLU turns negatives into 0, so the output is 0.

</details>
<details>
<summary><b>2.</b> Guess = w × x, with w = 4, x = 2, correct answer 10, learning rate 0.1. What is the new w after one step?</summary>

The guess is 8. The gradient is 2 × (8 - 10) × 2 = -8. The new w is 4 - 0.1 × (-8) = 4.8, closer to the perfect 5.

</details>
<details>
<summary><b>3.</b> Which IDs does the model receive for "bye" in mode 0?</summary>

28 3 26 6 0: the digit 0, then b, y, e, then the new line.

</details>
<details>
<summary><b>4.</b> The largest weight in a group is 0.254. What int8 number stores the weight 0.1?</summary>

The scale is 0.254 ÷ 127 = 0.002. Then 0.1 ÷ 0.002 = 50.

</details>
<details>
<summary><b>5.</b> How big is the 3M model's KV cache with int16?</summary>

2 × 6 layers × 160 positions × 208 numbers × 2 bytes = 798,720 bytes, about 780 KB, plus the scales.

</details>
<details>
<summary><b>6.</b> Could this chip run a 12M model the same way?</summary>

No. In int8 it needs about 12 MB, and the PSRAM has 8 MB.

</details>
<details>
<summary><b>7.</b> The training loss keeps falling but the test loss starts rising. What is happening?</summary>

Overfitting. The model is memorising its examples. More varied data, a smaller model or fewer steps can help.

</details>
<details>
<summary><b>8.</b> Why does the bot repeat itself at temperature 0.1?</summary>

A low temperature makes the favourite character almost certain, so it takes nearly the same path every time.

</details>

### Glossary

| Word | Meaning |
| --- | --- |
| Activation function | The bend applied after a neuron’s sum |
| Attention | Looking back to collect useful information from earlier characters |
| Backpropagation | Passing the blame for a mistake backwards to find every gradient |
| Batch | A group of examples used for one nudge |
| Context length | The most characters the model can see at once |
| Cross-entropy | The loss for picking one option from many |
| Embedding | The learned list of numbers that stands for a character |
| Flash / PSRAM | The chip’s storage / its large working memory |
| Gradient | Which way, and how strongly, a weight affects the loss |
| Inference | Using a trained model. This is all the chip does |
| KV cache | Saved keys and values, so old characters aren’t processed again |
| Learning rate | The size of each nudge |
| Logits | Raw scores before softmax |
| Loss | How wrong the guess was |
| Overfitting | Memorising instead of learning |
| Quantization | Storing numbers with fewer bits |
| SIMD | One instruction working on many numbers |
| Softmax | Turns scores into chances that add up to 100% |
| Temperature | How adventurous the pick is |
| Token | One piece of text. Here, one character |
| Transformer | A network built from attention and feed-forward blocks |
| Weight | A learned number that says how much an input matters |
