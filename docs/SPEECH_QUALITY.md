# Speech quality gate

Every speed change to the speech models (Kokoro, Veena, Svara, Whisper) has to pass `tools/speech_quality.sh`. Nobody
listens to the audio, so the gate uses measurements that move when the speech gets worse: how well Whisper large-v3-turbo
(Ojas's own, on the card) can read the audio back, how far the audio is from the models' own PyTorch pipelines, and a set of
artefact detectors.

```
tools/speech_quality.sh [--quick] [--model kokoro|veena|svara|whisper|all] [--driver vendor|own]
                        [--qualify] [--setting MODEL:NAME] [--weights FILE] [--json FILE] [--refresh-ref] [--write-baseline]
```

It prints a table, writes a JSON result (`--json`, default `~/ajna-cs/speech-quality-cache/last_result.json`) and exits 1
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

Whisper: the engine against PyTorch (openai-whisper, fp16, greedy) on 24 synthesised sentences clean and phone-quality
(8 kHz, 300 to 3400 Hz band, noise at -20 dB), 26 recorded segments, silence, floor noise, white noise, pink noise and music
(no transcript of three or more words is allowed), a 30 s and a 5 minute clip with timestamps (monotonic, inside the audio, no
looping), and language detection on clean clips.

## Thresholds and noise

The limit of a metric is the larger of three standard deviations of what sampling alone moves the group value by, and a
documented floor. The standard deviation is measured from the reference clips: per sentence, seeds are drawn at random into
two disjoint sets (2 against 2 for the full run, 1 against 3 for `--quick`), the group metric is taken on each, and the
difference is collected over 40 draws. Kokoro is deterministic except for the vocoder's noise: its noise is the spread of the
differences between two PyTorch runs. With a baseline checked in, the test is the regression from the baseline (a change
that makes the engine worse than it was, by more than the limit); without one, the test is the excess over the reference.

## Results so far (27 Dec 2026, shared card; the card was not free for timing)

New audio-token int4 kernel (lane/speech-lm 86c94755 and 114a9e09) against the old one, Veena int4, 61 sentences x 3 seeds,
transcribed by Ojas's Whisper large-v3-turbo, spectral distance to the PyTorch bf16 reference (limits are 3 sigma of sampling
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
