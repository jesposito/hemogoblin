# Benchmarks: hemogoblin and llama.cpp on one RTX 3090

Measured on 1 January 2027. One machine, one card, so treat these as our results and not a promise
for yours. If you run hemogoblin on another card, we would love to see your numbers in an issue.

## Setup

- RTX 3090 with 24 GB on PCIe 3.0, Intel i9-10850K, 62 GB of memory, Linux.
- llama.cpp release b13707, all layers on the card, one chat at a time. The one exception is Qwen4 with
  looped layers, a community fine-tune of it, which ran on a llama.cpp build patched for the loops
  (commit 4066b9d). Both engines had all of its layers on the card, with a context just big enough
  for the test.
- hemogoblin with `--gpu --fast`. Fast mode, now the default, rounds more than `--exact` and can change
  a word. llama.cpp rounds its inputs in a similar way.
- The card's driver still held back its tensor cores that day, for both programs. That limit has since
  been lifted and these races have not been repeated, so both may be faster now.
- Both engines used the same model file and the same prompt, one after the other in the same session.

## Reading and writing speed

🟢 hemogoblin is faster, 🔴 slower, ⚪ level (under 1% apart).

Each number is the middle of three runs through the HTTP server. Reading is the prompt length divided
by the time to the first token. Writing is 128 tokens. llama.cpp ran twice, with its defaults and with
`--cache-ram 0`, and the tables use whichever was faster for that number. Differences under 1% count
as level. [Every run is in this file](benchmarks/speed-2027-01-01.csv), with the start of the checksum
of the hemogoblin build that ran it. Development builds from the same day were used, so the published
source is slightly newer than some of them.

### Reading a prompt of 1,124 tokens, in tokens per second

| Model | hemogoblin | llama.cpp, faster setting | Difference |
|---|---|---|---|
| Qwen3 4B | 8,833 | 8,666 | 🟢 +1.9% |
| Qwen3.5 9B | 4,598 | 4,045 | 🟢 +14% |
| Ornith 1.5 9B | 4,570 | 4,041 | 🟢 +13% |
| Gemma 4 12B | 3,060 | 2,102 | 🟢 +46% |
| Gemma 4 26B A4B | 5,195 | 3,235 | 🟢 +61% |
| Qwen3.8 27B | 1,504 | 1,385 | 🟢 +9% |
| Muse Glimmer 1.5 30B | 1,528 | 1,529 | ⚪ level |
| Qwen4 35B A3B, 3 loops | 2,439 | 1,823 | 🟢 +34% |

### Reading a prompt of 4,096 tokens, in tokens per second

| Model | hemogoblin | llama.cpp, faster setting | Difference |
|---|---|---|---|
| Qwen3 4B | 8,222 | 8,184 | ⚪ level |
| Qwen3.5 9B | 4,839 | 4,788 | 🟢 +1.1% |
| Ornith 1.5 9B | 4,854 | 4,767 | 🟢 +1.8% |
| Gemma 4 12B | 3,098 | 2,793 | 🟢 +11% |
| Gemma 4 26B A4B | 5,648 | 4,701 | 🟢 +20% |
| Qwen3.8 27B | 1,565 | 1,581 | 🔴 -1.0% |
| Muse Glimmer 1.5 30B | 1,553 | 1,572 | 🔴 -1.2% |
| Qwen4 35B A3B, 3 loops | 2,887 | 2,291 | 🟢 +26% |

### Writing after 1,124 tokens, in tokens per second

| Model | hemogoblin | llama.cpp, faster setting | Difference |
|---|---|---|---|
| Qwen3 4B | 213.3 | 207.3 | 🟢 +3% |
| Qwen3.5 9B | 134.3 | 133.9 | ⚪ level |
| Ornith 1.5 9B | 135.4 | 136.3 | ⚪ level |
| Gemma 4 12B | 90.4 | 86.9 | 🟢 +4% |
| Gemma 4 26B A4B | 152.2 | 140.8 | 🟢 +8% |
| Qwen3.8 27B | 48.1 | 47.9 | ⚪ level |
| Muse Glimmer 1.5 30B | 51.2 | 50.2 | 🟢 +2.0% |
| Qwen4 35B A3B, 3 loops | 84.6 | 70.1 | 🟢 +21% |

### Writing after 4,096 tokens, in tokens per second

| Model | hemogoblin | llama.cpp, faster setting | Difference |
|---|---|---|---|
| Qwen3 4B | 184.6 | 185.6 | ⚪ level |
| Qwen3.5 9B | 130.9 | 131.4 | ⚪ level |
| Ornith 1.5 9B | 132.7 | 133.7 | ⚪ level |
| Gemma 4 12B | 87.8 | 85.2 | 🟢 +3% |
| Gemma 4 26B A4B | 147.4 | 137.5 | 🟢 +7% |
| Qwen3.8 27B | 47.1 | 47.3 | ⚪ level |
| Muse Glimmer 1.5 30B | 50.1 | 49.5 | 🟢 +1.2% |
| Qwen4 35B A3B, 3 loops | 81.0 | 68.9 | 🟢 +18% |

**Where we lose.** Qwen3.8 and Muse Glimmer still read long prompts about 1% slower than llama.cpp. We
have not raced prompts longer than 4,096 tokens on this build. The two engines do not always write the
same words, because they round differently.

## The first word of a short message

🟢 hemogoblin is faster, 🔴 slower.

Milliseconds from sending the request to the first word, with Qwen3 4B already on the card. Average of two
runs, against the faster of the two llama.cpp settings.

| Prompt, tokens | hemogoblin | llama.cpp | |
|---|---|---|---|
| 2 | 7.7 | 6.7 | 🔴 slower |
| 4 | 6.0 | 7.4 | 🟢 faster |
| 8 | 6.2 | 7.7 | 🟢 faster |
| 14 | 6.8 | 8.4 | 🟢 faster |
| 24 | 7.4 | 9.1 | 🟢 faster |
| 32 | 11.8 | 9.2 | 🔴 slower |
| 60 | 12.7 | 13.6 | 🟢 faster |

## Many chats at once with Dory 2

Dory 2 runs its middle layers several times for each word, and a request can choose how many times. These
are words per second for all chats together, short chats, fast products. They come from a test program
that calls the engine directly. Running Dory 2 on the card through the HTTP server is not finished yet.

| Loops | 1 chat | 4 chats | 8 chats | 16 chats |
|---|---|---|---|---|
| 1 | 122 | 296 | 440 | 579 |
| 2 | 84 | 206 | 306 | 400 |
| 4 | 52 | 128 | 190 | 247 |

We have not compared this with another engine.

## Where we are well behind

- **Without a graphics card.** Qwen3 0.6B (Q4_K_M, 4 threads, a 300-token prompt) read 104 tokens per
  second against 413 for llama.cpp. That is about twice as fast as our last published version, and
  still four times slower than llama.cpp.
- **The Nano hybrid model.** It is too big for the card, so part of it waits in memory. In exact
  mode it reads about 180 to 210 tokens per second, so a 15,000-token prompt takes over a minute. Faster reading is being built.

## Switching between models

🟢 hemogoblin is faster, 🔴 slower. Compared with the best llama.cpp column.

Seconds from sending a request to the first token of the answer. Both servers ran on the whole
machine at normal priority, with an 8,192 token context and prompts of equal length. llama.cpp used its
own model router. Its best column is the fastest of three loading modes, picked for each model and
for cached or cold files, with its warm-up run, fitting step and prompt cache off. This test used short prompts.

- **Cached** means the model file was already in memory. **Cold** means it came off an NVMe drive.
- **First switch** loads the whole model. On later switches hemogoblin sometimes finds part of a model
  still on the card, and the table says how much had to come back.
- Switches and cold rows are the middle of three, with the range in brackets. First loads and first
  switches are single runs, and so are llama.cpp's cold runs with its defaults.
- When two small models both fit on the card, neither engine loads anything and both answer almost
  at once.

**Where we lose.** Loading Gemma 4 12B from the drive took us 3.18 seconds against 3.05. When Qwen3 4B
and Qwen3.5 9B were both on the card already, llama.cpp answered Qwen3 4B in 0.01 seconds against 0.03.

| Pair | What | Files | Model | hemogoblin | What it loaded | llama.cpp, best | llama.cpp, defaults |
|---|---|---|---|---|---|---|---|
| Qwen3.8 27B and Gemma 4 26B | load | cached | Qwen3.8 27B | 🟢 1.73 s | whole model loaded | 2.84 s | 3.05 s |
| Qwen3.8 27B and Gemma 4 26B | first switch | cached | Gemma 4 26B | 🟢 1.73 s | whole model loaded | 3.01 s | 3.19 s |
| Qwen3.8 27B and Gemma 4 26B | switch | cached | Qwen3.8 27B | 🟢 1.56 s (1.56 to 1.59) | whole model loaded | 3.04 s (3.03 to 3.07) | 3.24 s (3.24 to 3.25) |
| Qwen3.8 27B and Gemma 4 26B | switch | cached | Gemma 4 26B | 🟢 1.67 s (1.67 to 1.68) | whole model loaded | 2.94 s (2.86 to 2.95) | 3.19 s (3.19 to 3.21) |
| Qwen3.8 27B and Gemma 4 26B | load | cold | Qwen3.8 27B | 🟢 4.63 s (4.63 to 4.77) | whole model loaded | 5.61 s (5.60 to 5.67) | 13.07 s |
| Qwen3.8 27B and Gemma 4 26B | switch | cold | Gemma 4 26B | 🟢 5.77 s (5.75 to 5.89) | whole model loaded | 6.17 s (6.16 to 6.18) | 13.18 s |
| Qwen3.8 27B and Gemma 4 26B | load | cold | Gemma 4 26B | 🟢 5.81 s (5.78 to 5.87) | whole model loaded | 5.96 s (5.94 to 6.02) | 13.68 s |
| Qwen3.8 27B and Gemma 4 26B | switch | cold | Qwen3.8 27B | 🟢 4.63 s (4.61 to 4.79) | whole model loaded | 5.85 s (5.85 to 5.90) | 13.09 s |
| Ornith 1.5 9B and Gemma 4 26B | load | cached | Ornith 1.5 9B | 🟢 0.63 s | whole model loaded | 1.21 s | 1.44 s |
| Ornith 1.5 9B and Gemma 4 26B | first switch | cached | Gemma 4 26B | 🟢 1.85 s | whole model loaded | 3.00 s | 3.27 s |
| Ornith 1.5 9B and Gemma 4 26B | switch | cached | Ornith 1.5 9B | 🟢 0.56 s (0.56 to 0.56) | whole model loaded | 1.44 s (1.43 to 1.45) | 1.65 s (1.63 to 1.67) |
| Ornith 1.5 9B and Gemma 4 26B | switch | cached | Gemma 4 26B | 🟢 0.66 s (0.64 to 0.67) | 6.6 GB came back | 2.96 s (2.82 to 3.03) | 3.28 s (3.26 to 3.28) |
| Ornith 1.5 9B and Gemma 4 26B | load | cold | Ornith 1.5 9B | 🟢 1.64 s (1.63 to 1.65) | whole model loaded | 2.37 s (2.34 to 2.39) | 4.94 s |
| Ornith 1.5 9B and Gemma 4 26B | switch | cold | Gemma 4 26B | 🟢 5.78 s (5.77 to 5.92) | whole model loaded | 6.14 s (6.13 to 6.20) | 14.81 s |
| Ornith 1.5 9B and Gemma 4 26B | load | cold | Gemma 4 26B | 🟢 5.81 s (5.78 to 5.84) | whole model loaded | 6.02 s (6.01 to 6.13) | 14.15 s |
| Ornith 1.5 9B and Gemma 4 26B | switch | cold | Ornith 1.5 9B | 🟢 1.59 s (1.59 to 1.62) | whole model loaded | 2.61 s (2.59 to 2.62) | 5.80 s |
| Qwen3 4B and Qwen3.5 9B | load | cached | Qwen3 4B | 🟢 0.37 s | whole model loaded | 0.69 s | 0.83 s |
| Qwen3 4B and Qwen3.5 9B | first switch | cached | Qwen3.5 9B | 🟢 0.59 s | whole model loaded | 1.22 s | 1.43 s |
| Qwen3 4B and Qwen3.5 9B | switch | cached | Qwen3 4B | 🔴 0.03 s (0.03 to 0.03) | nothing loaded | 0.01 s (0.01 to 0.01) | 0.01 s (0.01 to 0.01) |
| Qwen3 4B and Qwen3.5 9B | switch | cached | Qwen3.5 9B | 🟢 0.02 s (0.02 to 0.02) | nothing loaded | 0.04 s (0.04 to 0.04) | 0.05 s (0.05 to 0.05) |
| Qwen3 4B and Qwen3.5 9B | load | cold | Qwen3 4B | 🟢 0.79 s (0.79 to 0.79) | whole model loaded | 1.34 s (1.32 to 1.35) | 2.16 s |
| Qwen3 4B and Qwen3.5 9B | switch | cold | Qwen3.5 9B | 🟢 1.60 s (1.60 to 1.60) | whole model loaded | 2.32 s (2.32 to 2.33) | 4.58 s |
| Qwen3 4B and Qwen3.5 9B | load | cold | Qwen3.5 9B | 🟢 1.64 s (1.64 to 1.64) | whole model loaded | 2.33 s (2.32 to 2.33) | 4.85 s |
| Qwen3 4B and Qwen3.5 9B | switch | cold | Qwen3 4B | 🟢 0.75 s (0.75 to 0.75) | whole model loaded | 1.31 s (1.30 to 1.33) | 2.14 s |
| Muse Glimmer 1.5 30B and Inkling 2 Mini | load | cached | Muse Glimmer 1.5 30B | 🟢 1.74 s | whole model loaded | 2.87 s | 3.04 s |
| Muse Glimmer 1.5 30B and Inkling 2 Mini | first switch | cached | Inkling 2 Mini | 🟢 1.97 s | whole model loaded | 3.07 s | 3.33 s |
| Muse Glimmer 1.5 30B and Inkling 2 Mini | switch | cached | Muse Glimmer 1.5 30B | 🟢 1.63 s (1.63 to 1.63) | whole model loaded | 2.94 s (2.94 to 2.99) | 3.21 s (3.21 to 3.22) |
| Muse Glimmer 1.5 30B and Inkling 2 Mini | switch | cached | Inkling 2 Mini | 🟢 1.94 s (1.94 to 1.94) | 16.4 GB came back | 2.98 s (2.97 to 2.98) | 3.28 s (3.27 to 3.28) |
| Muse Glimmer 1.5 30B and Inkling 2 Mini | load | cold | Muse Glimmer 1.5 30B | 🟢 4.61 s (4.60 to 4.61) | whole model loaded | 5.54 s (5.51 to 5.54) | 11.74 s |
| Muse Glimmer 1.5 30B and Inkling 2 Mini | switch | cold | Inkling 2 Mini | 🟢 5.08 s (5.07 to 5.08) | whole model loaded | 5.96 s (5.96 to 5.98) | 12.81 s |
| Muse Glimmer 1.5 30B and Inkling 2 Mini | load | cold | Inkling 2 Mini | 🟢 5.07 s (5.07 to 5.08) | whole model loaded | 5.74 s (5.73 to 5.77) | 12.53 s |
| Muse Glimmer 1.5 30B and Inkling 2 Mini | switch | cold | Muse Glimmer 1.5 30B | 🟢 4.58 s (4.58 to 4.59) | whole model loaded | 5.74 s (5.72 to 5.75) | 12.49 s |
| Gemma 4 12B and Muse Glimmer 1.5 30B | load | cached | Gemma 4 12B | 🟢 0.94 s | whole model loaded | 1.58 s | 1.92 s |
| Gemma 4 12B and Muse Glimmer 1.5 30B | first switch | cached | Muse Glimmer 1.5 30B | 🟢 1.74 s | whole model loaded | 2.88 s | 3.52 s |
| Gemma 4 12B and Muse Glimmer 1.5 30B | switch | cached | Gemma 4 12B | 🟢 0.83 s (0.79 to 0.84) | whole model loaded | 1.86 s (1.78 to 1.87) | 2.12 s (2.09 to 2.58) |
| Gemma 4 12B and Muse Glimmer 1.5 30B | switch | cached | Muse Glimmer 1.5 30B | 🟢 1.09 s (1.05 to 1.11) | 9.2 GB came back | 2.97 s (2.94 to 3.01) | 3.19 s (3.14 to 3.24) |
| Gemma 4 12B and Muse Glimmer 1.5 30B | load | cold | Gemma 4 12B | 🔴 3.18 s (3.17 to 3.21) | whole model loaded | 3.05 s (3.04 to 3.06) | 5.87 s |
| Gemma 4 12B and Muse Glimmer 1.5 30B | switch | cold | Muse Glimmer 1.5 30B | 🟢 4.58 s (4.57 to 5.25) | whole model loaded | 5.71 s (5.71 to 5.72) | 13.62 s |
| Gemma 4 12B and Muse Glimmer 1.5 30B | load | cold | Muse Glimmer 1.5 30B | 🟢 4.61 s (4.61 to 4.64) | whole model loaded | 5.53 s (5.53 to 5.56) | 12.28 s |
| Gemma 4 12B and Muse Glimmer 1.5 30B | switch | cold | Gemma 4 12B | 🟢 3.15 s (3.14 to 3.17) | whole model loaded | 3.28 s (3.27 to 3.33) | 6.61 s |

[The same table as a file](benchmarks/switching-2027-01-01.csv).
