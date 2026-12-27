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
* `--voice-stt`: a Whisper GGUF (`whisper-small`, `whisper-large-v3-turbo`).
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

RESULTS_TABLE

Nobody listened to the reply audio. It was checked by transcribing it with Whisper small, which returned the
expected words ("the capital of France's Paris, and it's famous for being home to the Louvre Museum").

### Barge-in

BARGE_TABLE

### Memory

MEMORY_TABLE

## What is not done

* Partial transcripts while the caller is still speaking (an utterance is transcribed whole, from the early mark).
* End-of-turn is energy only. A pause longer than `--voice-silence-ms` inside a sentence splits it; 300 ms split the test
  question at its comma, 400 ms did not.
* Echo from the caller's own speaker is not removed; a client with an open speaker needs its own echo cancellation or
  a larger `--voice-start-ms`.
* One session at a time; no TLS on this route; 8-bit companded telephone codecs are not decoded (send PCM).
* The speech stage on a long utterance (more than 30 s) runs window by window and is not streamed.
