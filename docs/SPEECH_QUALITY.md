# Speech quality gate

Every speed change to the speech models (Kokoro, Veena, Svara, Whisper) has to pass `tools/speech_quality.sh`. Nobody
listens to the audio, so the gate uses measurements that move when the speech gets worse: how well Whisper large-v3-turbo
(Ojas's own, on the card) can read the audio back, how far the audio is from the models' own reference pipelines, and a set of
artefact detectors.

```
tools/speech_quality.sh [--quick] [--model kokoro|veena|svara|whisper|all] [--driver vendor|own]
                        [--qualify] [--setting MODEL:NAME] [--weights FILE] [--json FILE] [--refresh-ref] [--write-baseline]
```

It prints a table, writes a JSON result (`--json`, default `~/.ojas/speech-quality-cache/last_result.json`) and exits 1
when a metric is worse than its limit, or when the kernel Xid count rose during the run. `docs/speech_quality_baseline.json`
holds the numbers of the shipped settings the limits are measured from. The binaries are found through `CARGO_TARGET_DIR`
(`ojas` and `examples/stt_batch`); the reference clips live in the cache (`OJAS_SPEECH_CACHE`) and are built once with
`--refresh-ref`.

## What is measured

Corpus: `tools/speech_corpus/corpus.jsonl`, 73 sentences written for this gate: English (short, plain, numbers and dates,
names, punctuation, repeats, long 40 to 80 words), Hindi (the same, plus digits), Hinglish (Roman and mixed script), and
three sentences each of Marathi, Bengali, Tamil and Telugu (Svara only). Kokoro speaks the 30 English ones, Veena the
61 English, Hindi and Hinglish ones, Svara all 73. `calibration.jsonl` (96 other sentences) is used only to calibrate the
four-bit quantiser and is never scored.

Per clip and per group of clips (language):

* Intelligibility: the transcript of Ojas's Whisper (greedy, language set from the text's script) against the input text,
  word error for English, character error for the other languages, after lower-casing, removing punctuation, folding the nukta
  and chandrabindu and spelling out English digits. The same is measured on the reference clips, which is the floor: the gate asks
  for "no worse than the reference by the noise", not zero.
* Spectral distance to the reference clips of the same sentence: mean root-square difference of 80-bin log-mel spectrograms
  (24 kHz, 40 ms frames) along a dynamic-time-warping path, so a different pace does not count; the reference's own value
  (its distance to its other seeds) is the floor.
* Duration ratio to the reference, active-speech level (RMS in dB), F0 spread and voiced share (autocorrelation tracker), the
  share of energy in four bands.
* Artefacts: clipping fraction, DC offset, clicks per second (a sample step ten times the local step), the longest silence
  inside the clip, silence at the start and end, the most similar pair of 1.5 s windows (a looped phrase), and a "bad clip"
  rate: empty, more than 1.6 or less than 0.6 of the reference duration (runaway, truncated), more than half of the
  characters wrong, or stopped by the token limit.
* Stochastic models (Veena, Svara) are run with 3 seeds (1 seed in `--quick`) against 4 reference seeds, and the means and
  worst cases are compared.

Whisper: the engine against the reference Whisper implementation (fp16, greedy) on 24 synthesised sentences clean and phone-quality
(8 kHz, 300 to 3400 Hz band, noise at -20 dB), 26 recorded segments, silence, floor noise, white noise, pink noise and music
(no transcript of three or more words is allowed), a 30 s and a 5 minute clip with timestamps (monotonic, inside the audio, no
looping), and language detection on clean clips.

## Thresholds and noise

The limit of a metric is the larger of three standard deviations of what sampling alone moves the group value by, and a
documented floor. The standard deviation is measured from the reference clips: per sentence, seeds are drawn at random into
two disjoint sets (2 against 2 for the full run, 1 against 3 for `--quick`), the group metric is taken on each, and the
difference is collected over 40 draws. Kokoro is deterministic except for the vocoder's noise: its noise is the spread of the
differences between two runs of the reference. With a baseline checked in, the test is the regression from the baseline (a change
that makes the engine worse than it was, by more than the limit); without one, the test is the excess over the reference.

## Results so far (27 Dec 2026, shared card; the card was not free for timing)

New audio-token int4 kernel (lane/speech-lm 86c94755 and 114a9e09) against the old one, Veena int4, 61 sentences x 3 seeds,
transcribed by Ojas's Whisper large-v3-turbo, spectral distance to the bf16 reference (limits are 3 sigma of sampling
noise or the floor): error rate en 4.4% old, 4.8% new (reference 3.3%, limit on the difference 2.5 points), hi 10.0% / 9.9%
(reference 9.2%), Roman Hinglish 65.6% / 60.0% (reference 56.0%; the judge cannot score Roman Hinglish, only differences count);
spectral distance 1.35 / 1.33 (en), 1.47 / 1.47 (hi), 1.42 / 1.37 (hinglish) against reference-to-reference 1.23 / 1.37 / 1.26;
duration ratio to the reference 1.02 to 1.06; clicks at most 0.02 per second, no clipping, no DC. New minus old is inside the limit on
every metric: PASS. Svara int4 (10 sentences x 3 seeds, no reference): Hindi 26.1% old, 25.0% new, English 68% / 84% on
both builds with clips running to the token limit: plain Svara int4 is not usable for English, with either kernel.

## Bugs found with the corpus

Fixed: Veena stopped every text at 700 tokens (8.5 s of audio), so sentences of 20 or more words were cut mid-way in the CLI
and the server route (error 22 to 62% on the long sentences); the limit is now 2800 tokens with a floor of 16 frames, so a one-word
input is no longer cut at 5 frames. Kokoro read "$249.99" as "249,999" digits without cents; it now says dollars and cents.
Open: Kokoro spells names missing from the lexicon letter by letter (Priya, Rajesh, Aarav: 6 to 8 s instead of 4.5 s); Kokoro
"555 0134" drops the leading zero (the reference does the same); Veena int4 garbles two-word Hindi inputs ("ठीक है", "धन्यवाद");
Svara int4 English (above).

## Calibrated four-bit weights (28 Dec 2026)

Svara and Veena shipped with weights rounded to four bits. Calibrated weights (GPTQ on 96 speech sequences, groups of 64, the
20 most sensitive of 112 matrix units kept in 8 bits; `docs/TTS_CALIBRATED_INT4.md`) bring four-bit speed with eight-bit quality.
Held-out logit error against bfloat16 (16 sequences of the calibration set that were not used to fit), relative L2 / top-1
agreement / KL:

| model | rounded 4-bit | calibrated 4-bit | calibrated, 20 units in 8 bits | calibrated, 40 units | 8-bit |
|---|---|---|---|---|---|
| Svara | 0.125 / 73.2% / 0.1015 | 0.045 / 89.2% / 0.0125 | 0.035 / 91.1% / 0.0071 | 0.032 / 91.7% / 0.0058 | 0.011 / 95.8% / 0.0015 |
| Veena | 0.107 / 77.1% / 0.0917 | 0.048 / 89.1% / 0.0174 | 0.041 / 90.5% / 0.0123 | not run | not run |

Gate, full corpus, 3 seeds, error rate of Ojas's Whisper on the speech (reference: the bfloat16 engine for Svara, the reference framework for
Veena); `ref` is the reference's own error rate:

| model / setting | en | hi | hinglish | bn | mr | ta | te |
|---|---|---|---|---|---|---|---|
| Svara ref | 31.4 | 6.8 | 70.1 | 30.3 | 18.3 | 37.5 | 58.1 |
| Svara int8 | 27.7 | 6.1 | 70.9 | 39.2 | 28.3 | 18.0 | 10.2 |
| Svara int4 (rounded) | 86.4 | 50.2 | 84.8 | 48.0 | 40.0 | 135.5 | 30.5 |
| Svara int4e (rounded, edges 8-bit) | 83.6 | 20.7 | 75.6 | 62.6 | 25.6 | 57.0 | 22.0 |
| Svara calibrated 4-bit | 46.0 | 11.9 | 70.5 | 25.7 | 14.4 | 23.7 | 13.0 |
| Svara calibrated 4-bit + 20 units 8-bit (shipped) | 33.8 | 6.6 | 64.8 | 33.9 | 25.0 | 32.0 | 15.3 |
| Veena ref | 3.3 | 9.2 | 56.0 | | | | |
| Veena int8 | 3.6 | 5.7 | 57.3 | | | | |
| Veena int4 (rounded) | 4.8 | 6.5 | 60.0 | | | | |
| Veena calibrated 4-bit | 3.7 | 6.9 | 60.4 | | | | |
| Veena calibrated 4-bit + 20 units 8-bit (shipped) | 3.3 | 6.4 | 64.4 | | | | |

The groups of nine clips (bn, mr, ta, te) move by 10 points between runs of the same setting; the English, Hindi and
Roman-Hinglish groups (63 to 90 clips) are the ones to read. Rounded four-bit Svara is unusable (English 86%, Hindi 50%, runaway
and cut clips); calibration brings English to the reference's level (33.8 against 31.4) and Hindi to 6.6 (reference 6.8), 8-bit is 27.7
and 6.1. Calibration with no unit in 8 bits is in between (English 46.0, Hindi 11.9): the 20 units cost 6% of the speed
(Svara 4.06x real time rounded 4-bit, 3.86x calibrated with 20 units in 8 bits, 2.65x 8-bit; Veena 4.16x, 3.92x, 2.66x; warm medians
of four runs, one Hindi sentence of 7 s, exclusive card). Calibration does not reach the 8-bit level on every metric: what is left
over, in the gate's artefact metrics (looped phrase, silence gaps and the lead silence), is also what 8-bit shows against the
reference on the small groups. Rumik was not calibrated (a different block layout; the quantiser handles the Llama layout).

## Qualification table

Every format of the audio-token models and the Whisper settings that have been run through the gate in full mode on this
branch (Svara: the bfloat16 engine is the reference; for the formats not listed no run exists). Errors in the table above;
the shipped default of each model:

| model | shipped default | formats run | not run |
|---|---|---|---|
| Kokoro | default | default | sums-f32, sums-f16, hsum-off |
| Veena | calibrated int4 pack (`veena.int4cal.ojpk`) | int8, int4, calibrated int4, calibrated int4 + 20 units 8-bit | bf16 (it is the reference comparison), int4e |
| Svara | calibrated int4 pack (`svara-tts-v1.int4cal.ojpk`) | int8, int4, int4e, calibrated int4, calibrated int4 + 20 units 8-bit | bf16 (it is the reference) |
| Rumik | int8 | see `docs/TTS_RUMIK.md` | calibration |
| Indic-Mio | bf16 | see its baseline | |
| Whisper turbo | packed 8-bit GGUF, default | default | f16-encoder, f16-cross |
| Hindi recogniser (Tara) | packed 8-bit GGUF | default and code-mixed modes | |

Whisper, full mode (`--model whisper`): turbo against the reference framework fp16 on 24 synthesised sentences clean and phone-quality, 26 recorded
segments and the stress clips: word difference to the reference framework 7.4% (clean), 4.6% (phone), 0.0% (recorded), 1.9% (recorded, telephone),
2.2% (5 minute clip); no hallucination on silence, noise or music, language detection 1.0. The Hindi recogniser (84 clips Hindi, 16
code-mixed, 24 Roman Hinglish; clean and telephone), default mode: character error 5.80% (the reference framework 5.84%), 78 of 84 clips with the same
tokens; code-mixed mode: Hindi 15.46% (the reference framework 15.66%), code-mixed sentences 0.0%. Roman Hinglish cannot be scored against Devanagari
and is only compared with the reference framework.

## Runtime of the gate

All models, `--quick` (21 sentences a model at one seed, round-robin over the languages; Whisper on a third of the clips; the
Hindi recogniser in default mode): between 138 s and 464 s on an otherwise idle card (the spread is the time the card lock was held by other jobs' slices). Full mode, all models: 889 s. The baseline
(`docs/speech_quality_baseline.json`) holds quick and full numbers of the shipped settings of Kokoro, Veena, Svara and the two
Whisper models (and Indic-Mio's); `--write-baseline` rewrites the entries of the models that were run.
