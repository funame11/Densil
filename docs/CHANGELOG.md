<sub><b>English</b> · <a href="ja/CHANGELOG.md">日本語</a></sub>

# Changelog

## 0.2.5 (2027-01-02)

Long inputs are read faster, and replies are generated faster. The replies do not change. Models set up with 0.2.0 or later keep working as they are. Conversations saved to disk by 0.2.4 are read again once.

- **Long inputs are read 10–15% faster.** A 4,096-token input is read at 445 tokens per second instead of 405 with Qwen3.8 27B, and at 562 instead of 487 with Muse Glimmer 1.5 30B ([measurements](BASELINE.md#speed-of-reading-input-2)).
- **Generation is faster too:** about 8% with Qwen3.8, and about 3% with Muse Glimmer and Gemma 4 12B. As a background process, the gain with Qwen3.8 is smaller, about 4%.
- **Fixed: Densil could switch between using and not using the integrated GPU from one start to the next.** Generation was about 30% slower whenever it was not used.
- Densil measures the speed of the PC again the first time it starts after the update.

## 0.2.4 (2027-01-02)

Long conversations are kept even when little RAM is free. Models set up with 0.2.0 or later keep working as they are. Conversations saved to disk by 0.2.3 are read again once.

- **Long conversations are no longer read again when little RAM is free.** If there was too little at startup (17 GiB or less with Muse Glimmer), conversations could not move to RAM and were not saved to disk either, so every short request in between made Densil read the whole conversation again. At 80,000 tokens, that takes over 5 minutes each time. Room for one conversation is now set aside first; with Muse Glimmer, 13 GiB of free RAM is enough. With less than that, conversations are written to disk before they are dropped.
- **Densil says at startup when there is not enough RAM to keep a conversation,** and how much more to free.
- **RAM that becomes free later is used for conversations too.** The amount used to be set at startup and stayed the same until Densil was restarted.

## 0.2.3 (2026-12-30)

Tool calls work better with Muse Glimmer, and short chats stay fast with a large context limit. Models set up with 0.2.0 or later keep working as they are. Conversations saved to disk by 0.2.2 are read again once.

- **Muse Glimmer can reason again when a tool name starts with "s".** With a tool such as `search_files`, it was kept from starting its reasoning and answered right away. Replies now take longer when it reasons; use `reasoning_effort` to limit that.
- **Tool calls and JSON output are no longer slow in the background on Windows.** When Densil was not started from the app in use, for example by another program, Windows held back the work that checks the output format. Replies with tools now take about as long as when Densil runs in the foreground (4.3 seconds instead of 7.0 for a 70-token reply). The replies do not change.
- **`reasoning_effort: "none"` works with Muse Glimmer.** It answers without reasoning. It used to return an error, as did `minimal`, which now means `low`.
- **A large context limit slows down short chats less.** The KV cache now takes VRAM only as a conversation grows. The rest of the VRAM holds more FFN layers, which move to RAM one at a time when a conversation gets longer, and come back when chats are short again. The replies do not change. In short chats, Muse Glimmer generates 6–8% faster with `-c 131072` and 9–15% faster with `-c 262144`. RAM use grows with the limit: up to 0.7 GiB more with `-c 131072` and 1.6 GiB more with `-c 262144`.
- For developers: the engine ABI is now 13.

## 0.2.2 (2026-12-29)

Long conversations are read again far less often. Models set up with 0.2.0 or later keep working as they are.

- **Long conversations are no longer read again after an interruption.** The KV cache that does not fit in VRAM now moves to RAM instead of being discarded. With Muse Glimmer 1.5 30B, a 4,600-token conversation interrupted by a short request continues in 1.2 seconds instead of 10; the longer the conversation, the larger the difference. Speed, VRAM use and replies do not change. It uses up to 2 GiB of free RAM.
- **Changing the reasoning effort or the date no longer makes Densil read a long conversation again.** This applies to Muse Glimmer. After changing the effort in a 7,200-token conversation, the reply starts in 1.4 to 1.7 seconds. Only the part around the changed setting is recomputed and the rest is reused, so the result differs slightly from reading everything again. On average, the difference is within the tolerance of the quality tests ([measurements](QUALITY.md#approximation-when-the-reasoning-effort-changes)).
- **Conversations continue after `densil serve` restarts.** The computed state of finished conversations is saved to disk, up to 8 GiB. A 7,300-token conversation continued in 1.6 seconds after a restart (Muse Glimmer). With Qwen3.8, a 5,900-token conversation took 2 seconds instead of 18. The files are encrypted. Use `--kv-disk 0` to save nothing ([details](API.md#saved-conversations)).
- **New conversations reuse the same system prompt and tools.**
- **Input that changes partway is reused up to near the change,** for example when a client drops the reasoning from earlier replies. Models with a sliding window (Muse Glimmer, Gemma 4) or with DFlash-2 used to start over in most of these cases. Models without one started over when the change was in an earlier block of 256 tokens.
- Cancelled requests keep what they have computed.
- Fixed an error when continuing a conversation that nearly fills the context.
- For developers: the engine ABI is now 12.

## 0.2.1 (2026-12-28)

Long inputs are read much faster, and models start sooner. Models prepared with 0.2.0 keep working.

- **Long inputs are read 6 to 8 times faster.** Reading 4,096 tokens now takes 10 seconds instead of 63 with Qwen3.8 27B, and 8 instead of 67 with Muse Glimmer 1.5 30B ([measurements](BASELINE.md#speed-of-reading-input)). Short prompts get their first token sooner too. The replies do not change. Input that arrives while another request is generating is read at the same speed as before.
- **Models start 2 to 3 times faster.** On the PC used for the measurements, Qwen3.8 27B is ready in 5 seconds instead of 11–14, and Muse Glimmer 1.5 30B in 5 instead of 13 ([measurements](BASELINE.md#startup-time)). Every weight is still checked against its checksum.
- Fixed a rare case where Densil could hang instead of exiting.
- The download grew from 19 to 32 MB.
- For developers: the engine ABI is now 11.

## 0.2.0 (2026-12-25)

Densil now runs many more models and quantizations, and sets itself up for your PC.

### New

- **Run your own GGUF.** `densil launch my-model.gguf` runs it without copying or changing the weights.
- **Pick models from Hugging Face.** `densil launch hf:<owner>/<name>` lists each file with its size, the speed to expect on your PC, and whether it has been verified against llama.cpp.
- **More model families:** Gemma 4 (12B and 31B), Qwen2.5, Qwen3, Mistral, Ministral 3, Granite 4.1, OLMo 3 and GLM-4 have been tested with real models. Seed-OSS, EXAONE 4 and other Llama-family models should run but have not been tested.
- **More quantizations,** from 1-bit to 8-bit, including files that mix formats: IQ, Q2_K–Q8_0, GSQ-RCO, MXFP4 and NVFP4.
- **More ways to speed up.** Besides DFlash-2, Densil can draft with the MTP that comes with a model, the official MTP of Gemma 4, or a small model from the same family. Replies stay the same.
- **Automatic tuning.** The first start measures your PC for about 30 seconds. Densil then chooses where to place the weights, which drafter to use and whether to use the integrated GPU, and keeps learning while it runs.
- `--gpu` selects a graphics card. `densil doctor --report` writes your PC's hardware and speeds to a file for bug reports, without personal information.

### Changed

- **`qwen3.8` is faster: 20.4 tok/s instead of 13.8.** Most of this comes from a smaller quantization (GSQ-RCO IQ3_S), which also cuts the download from 21.5 to 13.8 GB. The [loss in quality](QUALITY.md#comparing-quantizations) is small. If you already have `qwen3.8`, it stays as it is until you [switch](MODELS.md#qwen38-precision).
- `qwen3.8` answers up to 4 requests at once on 8 GB of VRAM, instead of 1.
- Weights are never converted to a lower precision unless you ask. Files that only contain 16-bit weights are the exception; they become 4-bit.

### Compatibility

- Models prepared with 0.1.0 keep working. Models prepared with 0.2.0 do not open in 0.1.0.
- For developers: the engine ABI is now 9 and `.dnst` is at version 4.

### Known limits

- Tested on one PC only: an RTX 4060 Laptop with a Core i7-13620H. Linux is untested.
- An 8-hour stability test has not been run yet.
- MXFP4 and NVFP4 run, but differ from llama.cpp by [slightly more than the tolerance](QUALITY.md#q4_0-mxfp4-and-nvfp4).
- Long inputs are slow to read, at about 40–50 tokens per second with the 27B–30B models.
- Gemma 4 31B on 8 GB of VRAM uses MTP only with one request at a time.

## 0.1.0 (2026-12-23)

The first release.

- Runs Qwen3.8 27B and Muse Glimmer 1.5 30B, sharing the work between the NVIDIA GPU, the CPU and an Intel integrated GPU
- `densil launch` downloads, checks, converts and starts a model
- Chat in the terminal, or an OpenAI-compatible API with tool calls and JSON Schema
- Messages in English or Japanese
