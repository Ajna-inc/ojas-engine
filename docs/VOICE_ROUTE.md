# Voice route: `GET /v1/voice`

One WebSocket carries a phone-style conversation: the caller's audio goes in, the spoken reply comes
out. Speech to text, the chat model and text to speech are all resident on the card, each in its own
thread with its own stream and decode graph, and a caller who speaks over a reply stops it at once.

## Starting it

```
ojas serve <chat model>.gguf --voice-stt <speech model>.gguf --voice-tts <speech synthesis dir> \
     --device cuda -c 2048 --port 8330
```

* `<chat model>.gguf`: any GGUF the CUDA decoder already runs (Qwen3 0.6B Q8_0 for tests; a Qwen3.8
  27B Q4_K_M runs too, see the memory table). The reply prompt closes the model's thinking block for
  the Qwen3 family, so the first sound is not delayed by reasoning text.
* `--voice-stt`: a Whisper GGUF (`whisper-small`, `whisper-large-v3-turbo`), or a `tinyasr` pack (`.tzf` or `.tzf.gz`, read as published, on the host;
  the voice-activity model `silero_vad.onnx(.gz)` sits beside it). A pack with several languages hears the one `--voice-language` names, else its first.
* `--voice-tts`: a Kokoro directory, or a Veena or Svara directory (the codec sits beside it as `snac_24khz`).
* The single-model modes of `ojas serve` are unchanged; the voice route is on only when `--voice-stt` is given.
* Over TLS the route is refused (the socket is read and written from separate threads; put TLS in front of it).
* One session at a time. A second connection gets `503`; `/health`, `/ready` and `/props` keep answering.

| flag | default | meaning |
| --- | --- | --- |
| `--voice-silence-ms` | 400 | silence after speech that ends an utterance |
| `--voice-early-ms` | 0 | silence at which the reply is started speculatively (see below); 150 to 200 is a good value |
| `--voice-start-ms` | 60 | speech that opens an utterance, and that interrupts a reply |
| `--voice-lead-ms` | 400 | how far ahead of real-time playback reply audio is sent; 0 sends it as it is made |
| `--voice-language` | detect | spoken language code for Whisper (`en`, `hi`, ...) |
| `--voice-max-tokens` | 160 | longest reply, tokens |
| `--tts-frames a,b,c,d` | 2,4,8,4 | Veena and Svara: frames in the first audio piece, in later pieces, and of context before and after. `1,3,8,2` makes the first sound about 100 ms sooner |
| `--tts-quant`, `--snac` | int8 | as for `/v1/audio/speech` |

## Protocol

Client to server

* Text frame, first: `{"type":"start","sample_rate":8000,"system":"...","voice":"kavya","language":"Hindi",
  "stt_language":"en","speed":1.0,"silence_ms":400,"early_ms":200,"start_ms":60}`. Every field is optional;
  `sample_rate` may be 8000 to 48000 (default 16000). Sending `start` empties the conversation.
* Binary frames: 16-bit little-endian mono PCM at that rate, any size (20 ms is typical).
* `{"type":"end_of_speech"}`: close the utterance now instead of waiting for silence.
* `{"type":"text","text":"..."}`: a typed turn in place of speech (skips Whisper).
* `{"type":"reset"}`: forget the conversation.
* Ping, pong and close frames as in RFC 6455. Frames must be masked, as the RFC requires of a client.

Server to client

* Binary frames: 24 kHz 16-bit little-endian mono PCM of the reply, in slices of at most 100 ms.
* Text frames, JSON with a `type`:
  * `ready`: `input_rate`, `output_rate`.
  * `transcript`: `{"final":true,"turn":n,"text":"..."}`. Partial transcripts are not produced: an utterance is transcribed whole.
  * `reply_text`: `{"delta":"..."}` as the chat model writes.
  * `speaking_start`, `speaking_end`: around the audio of one turn.
  * `reply_done`: the whole reply text.
  * `interrupted`: the caller spoke over the reply. `stop_ms` is the time from the frame that completed
    the detection to the moment no more audio could leave (the flag is set under the write lock),
    `discarded_audio_ms` is audio that was made but never sent, `detect_speech_ms` is the speech needed to
    detect it. **The client must discard its own playback buffer on this event.**
  * `metrics`: per turn, `stt_ms`, `llm_first_clause_ms`, `tts_first_audio_ms`, `first_audio_ms` (from the start
    of the turn), `first_byte_after_end_ms` (from the decision that the utterance had ended), `turn_ms`,
    `reply_tokens`, `reply_seconds`.
  * `error`: `{"message":"..."}`.

## How a turn runs

1. The server follows the line's noise floor and finds the start and end of each utterance
   (`endpoint.rs`: 20 ms frames of energy against a floor that is a low percentile of the last two seconds,
   `--voice-start-ms` of speech to open, `--voice-silence-ms` of quiet to close, 300 ms of audio kept from before
   the opening so the first word is whole, utterances shorter than 120 ms of speech are dropped).
2. Early start. At `--voice-early-ms` of silence the utterance so far goes to Whisper and, from its text, to the
   chat model and the voice, before the end of speech is certain. Everything the turn produces is held. If the
   silence reaches `--voice-silence-ms` the held output is released at once; if the caller speaks again the turn is
   dropped without a trace in the conversation. This hides the early mark from the wait, at the cost of wasted card
   work when a pause was only a pause.
3. The chat model's text is cut into clauses at `,` `;` `:` `.` `!` `?` and the danda (after 3 words for the first
   clause, 7 after a comma later, 4 after a full stop later) and each clause goes to the voice as soon as it is
   complete, while the chat model keeps writing. Markup, emoji and `<think>` blocks are stripped first.
4. Reply audio is queued and sent at most `--voice-lead-ms` ahead of real-time playback. The caller's client
   therefore never holds more than that, and an interrupt throws away the rest.
5. Speech from the caller while a reply is under way (`--voice-start-ms` of it) sets the turn's cancel flag under
   the same lock that audio is written under, so no audio follows. The chat model stops at its next token, the voice
   at its next token (`stream_speech` reads the flag every step). The reply text that was actually spoken, not the whole
   reply, enters the conversation.

The conversation (system prompt, turns) is kept per connection; the chat model keeps its KV prefix across
turns, so only the new turn is prefilled.

## Threads and what overlaps

| thread | owns | notes |
| --- | --- | --- |
| reader (per connection) | the socket's read half, end-pointing, interrupts | an interrupt never waits for a model |
| session | the conversation, the pacing queue, all writes except interrupts | |
| `voice-stt` | Whisper (CUDA mel, encoder, graph-recorded decoder), its own stream | |
| main | the chat model and its decode graph | the thread that loaded it |
| `voice-tts` | Kokoro, or Veena/Svara and SNAC, its own stream | |

The three models share one card and one context. Their kernels sit on separate streams, so the chat model
writing clause 2 and the voice speaking clause 1 overlap, but they also compete: with a 27B chat model decoding,
the voice's first sound took about 300 ms against about 190 ms beside a 0.6B model (table below). Within a turn
the stages are in series by nature (the text is needed before the voice starts); the overlap is across clauses and,
with early start, across the end-pointing silence.

## Measured

Setup: RTX card with 24 GB, Qwen3 0.6B Q8_0 unless noted, 8 kHz band-limited, companded, noisy input
(25 dB signal to noise) streamed in real time by `tools/voice_client.py` from a synthetic 3.5 s question,
`--voice-silence-ms 400`. "End of speech" is the last frame with energy in the question (the file's own trailing silence
removed). The card is shared with other jobs on this machine; each turn below started when the card had been idle
for 3 s, and the medians are over those turns. Numbers taken while others were running were 1.5 to 5 times
worse (the speech stage alone went from 200 ms to 1.4 s) and are not in the table.

Time from the end of the question to the first byte of reply audio, milliseconds, median of 8 turns (7 for the
last row marked *), with the stage times the server reported (medians, milliseconds, from the start of the turn's
stage; with early start the stages run during the silence, so they do not add up to the total):

| speech to text | voice | chat model | early start | first reply byte: median (min to max) | speech to text | first clause | voice first audio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Whisper small | Kokoro | Qwen3 0.6B | 200 ms | **398** (396 to 555) | 32 | 118 | 31 |
| Whisper small | Kokoro | Qwen3 0.6B | off | 609* (568 to 900) | 35 | 137 | 39 |
| Whisper small | Veena int8, `--tts-frames 1,3,8,2` | Qwen3 0.6B | 200 ms | **496** (495 to 515) | 29 | 112 | 160 |
| Whisper small | Veena int8, `--tts-frames 1,3,8,2` | Qwen3 0.6B | off | 722 (696 to 739) | 35 | 121 | 167 |
| Whisper large-v3-turbo | Kokoro | Qwen3 0.6B | 200 ms | 704 (603 to 1078) | 264 | 190 | 42 |
| Whisper large-v3-turbo | Kokoro | Qwen3 0.6B | off | 1024 (847 to 1310) | 350 | 240 | 45 |
| Whisper large-v3-turbo | Veena int8, `1,3,8,2` | Qwen3 0.6B | 200 ms | 724 (701 to 1462) | 202 | 138 | 180 |
| Whisper large-v3-turbo | Veena int8, `1,3,8,2` | Qwen3 0.6B | off | 976 (952 to 2204) | 247 | 150 | 183 |
| Whisper large-v3-turbo, speech and Kokoro lanes merged (latest) | Kokoro | Qwen3 0.6B | 200 ms | **478** (475 to 481, 6 turns) | 155 | 113 | 14 |
| Whisper large-v3-turbo, speech lane merged (latest) | Veena int8, `1,3,8,2` | Qwen3 0.6B | 200 ms | **625** (623 to 626) | 155 | 113 | 160 |
| Whisper large-v3-turbo (before the merge) | Veena int8, `1,3,8,2` | **Qwen3.8 27B Q4_K_M** | 200 ms | 1044 (953 to 1183, 6 turns) | 293 | 250 | 318 |

The first nine rows ran before the speech and Kokoro lanes' later commits were merged; the two marked latest ran after (the
speech stage fell from about 260 to 155 ms and the Kokoro first audio from about 42 to 14 ms). The 27B row also predates them.

Reading it: 400 ms of the total is the wait that decides the caller has stopped. With early start the speech,
chat and voice stages (about 180 ms in the first row) finish inside that wait and the first byte leaves the moment
the wait ends, so the total is the wait itself. Where the stages add up to more than the 200 ms the early mark leaves
(Whisper turbo at about 200 to 260 ms, a 27B chat model at about 250 ms to its first clause), the excess shows
as time after the wait. The default setup (small speech model, Kokoro, small chat model) answers in 0.4 s; the
largest tested stack, with a 27B chat model and the large speech model, in about 1.0 s. The Veena first piece of
`1,3,8,2` instead of `2,4,8,4` took the voice's first audio from about 280 ms to about 180 ms; the reply checked by
transcription was still the right words. Silence of 300 ms with an early mark of 120 ms gave a garbled transcript of the test question on every
turn (not isolated; the likely cause is the question being split at its comma), so 400 is the default.

Text turns (`{"type":"text"}`, which skip Whisper and end-pointing) reach the first reply byte in about 450 to 510 ms
with the 27B chat model; the conversation was kept across turns (told a name and a town, it gave both back).

Nobody listened to the reply audio. It was checked by transcribing it with Whisper small, which returned the
expected words ("the capital of France's Paris, and it's famous for being home to the Louvre Museum").

### Barge-in

Interrupting speech (a different question) sent while a reply was playing, Whisper small, Veena, Qwen3 0.6B,
6 interrupts at different points of the reply, `--voice-start-ms 60`, `--voice-lead-ms 400`:

| | measured |
| --- | --- |
| speech needed to detect the interrupt | 60 ms (3 frames of 20 ms; the event reached the client 40 to 42 ms after the first interrupting frame was sent, because a frame is sent when its interval begins) |
| from the detecting frame to no more audio able to leave (flag set under the write lock) | 5 to 23 microseconds (`stop_ms` 0.005 to 0.023 in the event) |
| reply audio bytes received after the `interrupted` event, before the answer to the new speech | 0 in 6 of 6 |
| audio made but never sent, because of pacing | 412 to 1692 ms (about 10 s with Kokoro, which makes a whole reply in about 2 s) |
| chat model and voice stop computing | at their next token by construction (the flag is read every token); not timed separately |

Without pacing (`--voice-lead-ms 0`) a fast voice sends a whole reply within about 2 s of its start, so an interrupt
has nothing left to discard on the server and the client's own playback buffer is all there is to flush.

### Memory

Per-process card memory read from `nvidia-smi` after each stage was loaded and warmed (one CUDA context is counted
once, in the first stage; the card has 24564 MiB):

| stage | MiB |
| --- | --- |
| Whisper small (f32 file) | 906 (including the context) |
| Whisper large-v3-turbo (f32 file) | 1994 (including the context); 1356 after the speech lane's later changes |
| Kokoro | 320 to 350; 582 after the Kokoro lane's later changes |
| Veena int8 with SNAC | 3554 |
| Qwen3 0.6B Q8_0, context 2048 | 806 |
| Qwen3.8 27B UD-Q4_K_M, context 2048 (its vision tower attached by itself, as an `mmproj` file sits beside it) | 16806 |

| stack | card MiB | host RSS MiB |
| --- | --- | --- |
| small + Kokoro + 0.6B | 2032 | 805 |
| turbo + Kokoro + 0.6B | 3152 (2714 with the later speech and Kokoro changes) | 907 |
| small + Veena + 0.6B | 5268 | 467 |
| turbo + Veena + 0.6B | 6354 (5716 with the later speech changes) | 525 |
| **turbo + Veena + Qwen3.8 27B Q4_K_M** | **22354** | 1333 |

The last stack fits and ran (conversation, six timed turns): 22354 of 24564 MiB, about 2.2 GB free at a
context of 2048. It was loaded when no other job held the card; with another job's 3 to 15 GB resident (as for most of
this work) it does not fit, and the 27B model is not a candidate on a shared card. Larger contexts for the 27B model
were not tried. Without the vision tower there would be more room (not measured). A smaller stack for a shared
card: Whisper small and Kokoro take 1.2 GB together, leaving the rest for the chat model; Veena adds 3.5 GB.
Not tested: the 35B mixture-of-experts model, and the 1.7B Q4_K_M Qwen3 file (its embedding is Q6_K, which the CUDA
decoder cannot load yet).

## What is not done

* Partial transcripts while the caller is still speaking (an utterance is transcribed whole, from the early mark).
* End-of-turn is energy only. A pause longer than `--voice-silence-ms` inside a sentence splits it; 300 ms split the test
  question at its comma, 400 ms did not.
* Echo from the caller's own speaker is not removed; a client with an open speaker needs its own echo cancellation or
  a larger `--voice-start-ms`.
* One session at a time; no TLS on this route; 8-bit companded telephone codecs are not decoded (send PCM).
* The speech stage on a long utterance (more than 30 s) runs window by window and is not streamed.
