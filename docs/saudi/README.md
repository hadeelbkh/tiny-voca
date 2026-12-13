# tiny-voca Saudi

Fine-tuning [tiny-voca-arabic v2.1](https://huggingface.co/oddadmix/tiny-voca-arabic-v2.1) (Modern Standard Arabic,
8 voices) to add two general Saudi voices, while keeping the eight MSA voices.

## Credits

- Architecture and training code: [tiny-voca](https://github.com/n4ze3m/tiny-voca) by Muhammed Nazeem, Apache-2.0.
- Arabic front end (`src/tiny_voca/arabic_frontend.py`, `text.py`, `numbers.py`) and the v2.1 weights:
  [oddadmix/tiny-voca-arabic-v2.1](https://huggingface.co/oddadmix/tiny-voca-arabic-v2.1), Apache-2.0.
- Diacritizer: [CATT](https://github.com/abjadai/catt) by Abjad AI, Apache-2.0, vendored in `src/catt_tashkeel/`.

The English front end is kept as `src/tiny_voca/text_english.py` for reference; it is not used.

## Plan

1. Arabic base: the v2.1 checkpoint runs with this code. **Done**: phoneme durations match the official
   ONNX model exactly.
2. Audit and select Saudi data (Sara, Salman).
3. Saudi front end: new symbols `ɡ eː oː`, no case endings, Saudi lexicon.
4. MSA replay data generated with v2.1.
5. Acoustic features (local CPU).
6. Forced alignment (local GPU), with aligner-chosen pronunciation variants.
7. Checkpoint adapter (49→52 symbols, 8→10 voices) and a local smoke test.
8. Training on a rented GPU.
9. Evaluation: MSA/Saudi voice × MSA/Saudi front end, MSA regression, ASR, listening test.
10. Release.

## Test status

All test files pass (`python -m unittest discover -s tests` with `PYTHONPATH=src:tests`).

* `test_frontend` tests the MSA and Saudi front ends with hand-given diacritics (no CATT needed): the symbol
  order, the voice dialects, the Saudi rules (ق → ɡ, aj/aw → eː/oː), stress, and the lexicon.
* `test_data` checks the pinned English fingerprints with the original English voices (F2, M2), so the feature
  format itself is unchanged.
* `test_infer` uses Arabic sentence splitting (no capitals: any end mark ends a sentence).
* Skipped: two checks of the English browser demo in `web/` (its voices and its splitter).
* Removed: `test_frontend_own` (the switch between the English espeak and own phonemizers, gone in this fork).

## Alignment notes

* Each row is phonemized with its voice's dialect (`VOICE_DIALECTS`); the phoneme cache key is (text, dialect).
* All CATT output is computed in one batch per dialect and saved next to the annotations
  (`diacritized_<dialect>.jsonl`). The MSA replay must be annotated with `TINY_VOCA_DIACRITIZED` pointing at the
  file `make_replay.py` wrote, so its phonemes are the ones the audio was made from.
* Gate limits are set for Arabic: the recogniser is unsure of ʕ ʔ ħ h and the emphatics, so a typical, well-aligned
  Saudi clip has 25–31% weak phones. With `--max-weak-phone-fraction 0.42 --min-token-probability 0.42` 96% of the
  Saudi validation clips pass (the English limits 0.25 / 0.5 kept 35%); alignment plots confirm the boundaries.
