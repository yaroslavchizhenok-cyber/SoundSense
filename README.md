# SoundSense

SoundSense recognizes everyday urban sounds from an uploaded recording or a live microphone. It splits the audio into 2-second windows, scores each one, and averages them into one label for the recording, out of five classes:

**engine idling · air conditioner · dog bark · children playing · street music**

Team project for Artificial Intelligence [SOC4040], IUT, Fall 2026.

## Who it is for and why

- **User:** people who want to know what happens around their home while they are not listening, through a smart-home hub that keeps a log of recognised sounds and notifies the owner.
- **Example:** a dog barks for ten minutes while nobody is home, or an engine idles outside the house at night, and the owner gets an email. Over weeks, the log also shows which noise keeps coming back (for example, street music every night), so the owner can act on it or back up a complaint.
- **Why it matters:** without such a log, the owner only learns about these events afterwards, if at all, and has no record of them. Long-term noise also harms sleep and health (WHO, *Environmental Noise Guidelines for the European Region*, 2018).
- **Why noise robustness is the core problem:** audio at home is never clean. An air conditioner, a TV or people talking are almost always in the background, and a model trained only on clean clips loses 0.184 macro-F1 there, about a quarter of its score (0.705 clean → 0.521 at 0 dB in our experiment). That is why we train on events mixed with our own room recordings.
- **Scope:** SoundSense is the recognition step: it names one of five sounds or answers "not sure". The smart-home connection and email alerts are not built; they show how the output is meant to be used. Sounds outside the five classes, such as a gunshot or a smoke alarm, would need new classes (future work). Known limitations and planned fixes are listed in [RESULTS.md, section 6](RESULTS.md#6-limitations-and-future-work).

## Approach

1. **Data.** Events come from the public [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) dataset. The team recorded its own background noise in five places (house, kitchen, lecture, room, university) and mixed the events over it at controlled noise levels. This gives realistic noisy clips and lets us measure how accuracy falls as noise rises.
2. **Preprocessing.** Every clip becomes 2 s, 16 kHz, mono, peak-normalized audio, then a 64 × 201 log-mel spectrogram, scaled with numbers from the training set.
3. **Model.** A convolutional neural network written from scratch in PyTorch.
4. **Experiment.** The same model is trained on three training sets: original clips only, half original and half mixed, and mixed clips only. Each is scored with macro-F1 on clean test clips and on test mixes at 20, 10 and 0 dB.
5. **App.** A web app (React front end, Go API, Python inference service) that loads the saved final model and classifies uploaded files or live microphone audio, answering "not sure" below 0.6 confidence.

**Final model:** `runs/deep_aug_set3_seed42`, a deep CNN with augmentation trained on mixed clips only. Test macro-F1 0.80 clean, 0.72 at 0 dB, 0.78 overall. Full results and error analysis: [RESULTS.md](RESULTS.md).

## Repository

**Data pipeline**

| Path | Contents |
|---|---|
| `synthesizer.py` | Mixes UrbanSound8K events over the team's background recordings → mixed clips + manifest |
| `adapter.py` | Converts original UrbanSound8K clips to the same format as the mixed clips |
| `make_sets.py` | Builds the training, validation and test lists in `data/` |
| `features.py` | The log-mel spectrogram function used everywhere; computes the scaling numbers |
| `noise/` | The team's five background recordings (`.m4a` originals and 16 kHz `.wav` copies) |
| `data/` | Lists (`trainSet1-3.csv`, `valSet.csv`, `testSet.csv`), scaling numbers (`stats_trainSet#.json`), mix manifest, example clips |
| `data_manual.md` | **Read this before training a model:** what each data file contains and the rules for the experiments |

**Models and experiments**

| Path | Contents |
|---|---|
| `data.py` | Loads the lists, caches log-mels, scales them, applies augmentation (time shift + SpecAugment) |
| `model.py` | The CNNs: small (2 conv blocks) and deep (4 conv blocks + batch norm) |
| `train.py` | Trains one CNN on one training set → `runs/<run>/best.pth`, `history.csv`, `summary.json` |
| `baselines.py` | Majority class and MFCC + logistic regression baselines on all three training sets |
| `evaluate.py` | Scores one finished model on the test set, once → `test_results.json`, `test_predictions.csv`, confusion matrices |
| `summarize.py` | Collects every run into `runs/results.csv` and `runs/results.md` |
| `analysis.py` | Model choice, bootstrap checks (by event and by source recording), error analysis and plots → `runs/analysis/` |
| `predict.py` | Loads a trained model for the app; chooses the "not sure" threshold on validation |
| `background_test.py` | Scores the model on background recordings with no event (false alarms) |
| `dataset_test.py` | Small check that the clips load as a PyTorch dataset |
| `runs/` | One folder per trained model; `best.pth` weights are committed for every CNN, so the app runs without retraining |
| `EXPERIMENT_LOG.md`, `RESULTS.md` | Every run with its settings and scores; final results, error analysis, limitations |
| `requirements.txt` | Python packages for the data pipeline, models and analysis |

**App and presentation**

| Path | Contents |
|---|---|
| `adapter_for_app.py` | App-side preprocessing: files or microphone audio → model input, with input checks and a silence gate |
| `app/backend/` | Go API (`cmd/server`) and Python inference service (`inference_service.py`) |
| `app/frontend/` | React + TypeScript interface (upload and live microphone) |
| `app/README.md` | How to set up and run the app |
| `SoundSense_presentation_v2.pptx` | The 8-slide presentation |
| `SoundSense_report.pdf` | The project report |
| `SoundSense_context.md` | Early planning record (superseded by this README and RESULTS.md) |

## Getting started

Requirements: Python 3.12 and the packages in `requirements.txt` (`pip install -r requirements.txt`; with no GPU, install the CPU build of PyTorch first). ffmpeg is optional (only for non-WAV audio). The app also needs Go 1.26 and Node.js 24.

**To run the demo only,** skip to [Run the app](#run-the-app): the trained model is in the repo.

1. Download UrbanSound8K ([Kaggle: chrisfilo/urbansound8k](https://www.kaggle.com/datasets/chrisfilo/urbansound8k)) and extract it next to this repo, so that `../UrbanSound8K/UrbanSound8K/metadata/UrbanSound8K.csv` exists.
2. From inside this folder, generate the audio:

   ```
   python synthesizer.py     # mixed clips    -> ../data/synth/     (~2 min)
   python adapter.py         # original clips -> ../data/original/  (~1 min)
   ```

3. The lists and scaling numbers in `data/` are already committed. Rebuild them only if the audio changes: `python make_sets.py`, then `python features.py`.

Generated audio (about 700 MB) is written outside the repo and is never committed; the scripts are deterministic, so everyone gets identical files. Each script has more options, listed by `python <script>.py --help`.

### Reproduce the experiments

```
python baselines.py                                       # majority + MFCC baselines, all 3 sets
python train.py --model deep --train-set 3 --augment      # final model (other runs: EXPERIMENT_LOG.md)
python evaluate.py --run runs/deep_aug_set3_seed42        # test set, once per model
python predict.py --run runs/deep_aug_set3_seed42 --tune-threshold   # "not sure" threshold, on validation
python summarize.py                                       # results table
python analysis.py                                        # bootstrap checks, error analysis, plots
python background_test.py                                 # false alarms on background-only audio
```

The first run computes and caches log-mels in `cache/`. Every reported run, with its model, training set and scores, is in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md); the other CNN runs use the same `train.py` command with a different `--model`, `--train-set` or `--augment`.

### Run the app

1. **Backend** (two processes): follow [app/README.md](app/README.md). The Python service loads `runs/deep_aug_set3_seed42` and listens on port 8001; the Go API listens on port 8888.
2. **Front end**, in a third terminal:

   ```
   cd app/frontend
   npm install
   npm run dev
   ```

3. Open http://localhost:5177, then upload a WAV file (for example from `data/examples/`) or turn on the microphone.

## Data at a glance

| Split | UrbanSound8K folds | Original clips | Mixed clips |
|---|---|---|---|
| Train | 1–8 | 3,993 (800 per class; children_playing 793) | 4,000 (0–20 dB) |
| Validation | 9 | 489 | 500 (0–20 dB) |
| Test | 10 | 493 | 1,500 (each event at 20, 10 and 0 dB) |

- **Folds are never reshuffled.** A mixed clip inherits the fold of its source clip.
- **No leakage.** Each background recording is cut into 4 s blocks dealt about 70/15/15 to train/val/test. No source clip and no stretch of background audio is in two splits.
- **Even use.** Each place is used equally often within every split and class, and training SNRs cover 0–20 dB evenly.
- **Same piece in both forms.** An original clip and its mix contain the same 2 s piece of the event at the same position, so the two differ only by the background. Exception: the few events mixed twice (7 in train, 11 in val, 7 engine_idling events in test) get a new background and usually a new crop the second time, so 18 test mixes use a different piece from their clean clip.

## Useful facts for development

- **Feature settings:** 16 kHz, 25 ms Hann window (400 samples), 10 ms hop (160), FFT 400, centred frames, 64 HTK-mel bands from 50 to 8,000 Hz, power in dB with an 80 dB floor below each clip's maximum. The matching PyTorch call is in `features.py`.
- **Scaling numbers depend on the training set.** A model must use the `stats_trainSet#.json` of the set it was trained on, everywhere including the app.
- **Unreadable clips:** 7 children_playing clips (Freesound ID 36429) use MS-ADPCM compression and are skipped by every script.
- **Few clips:** engine_idling has 89 clips in fold 9 and 93 in fold 10; some of its val and test mixes reuse an event.
- **Weak foregrounds:** only 22 of air_conditioner's 100 fold-9 clips are foreground (salience 1).
- **The background recordings are short:** about 1 minute each, 48 kHz AAC, effectively mono. More minutes from the same places would make the mixes more varied.
- **The room recording has a steady fan hum** that resembles air_conditioner.
- **App silence gate:** windows quieter than -50 dBFS are not classified (`adapter_for_app.py`); the backend service currently sets -60 dBFS (`app/backend/inference_service.py`). Tune it on the demo laptop's microphone.
- **No "other" class:** every non-silent sound gets one of the five labels; the app answers "not sure" below 0.6 confidence. Background-only audio is still often called "dog bark" ([RESULTS.md, section 6](RESULTS.md#6-limitations-and-future-work)).
- **Browser microphone audio** usually arrives as `.webm`, which needs ffmpeg on the server; alternatively send raw samples to `adapter_for_app.prepare_samples`.
- **Line endings:** `.gitattributes` keeps text files LF on every OS and marks audio as binary.

## Status

- [x] Background recordings
- [x] Mixing and original-clip conversion
- [x] Training, validation and test lists; scaling numbers
- [x] Preprocessing for the app
- [x] Baselines (majority class, MFCC + logistic regression)
- [x] CNNs, trained on the three training sets
- [x] Evaluation, confusion matrix, error analysis, background-only test
- [x] Web app (upload and live microphone)
- [x] Presentation
- [x] Report (`SoundSense_report.pdf`)

## What we built and what we reused

| Built by the team | Reused |
|---|---|
| Background recordings in five places (`noise/`) | UrbanSound8K sound events (Salamon, Jacoby & Bello, ACM Multimedia 2014; CC BY-NC 3.0, non-commercial use only; clips are excerpts of Freesound recordings, see `FREESOUNDCREDITS.txt` in the dataset) |
| Mixer, format conversion and data splits (NumPy) | NumPy and SciPy (array maths; DCT for the MFCC baseline) |
| Log-mel feature code (NumPy, no audio library) | PyTorch (layers, optimiser, autograd) |
| CNN architectures, training and augmentation code | The SpecAugment idea (Park et al., Interspeech 2019), implemented by us |
| Baselines, evaluation, bootstrap checks, error analysis, background-only test | scikit-learn (logistic regression for the baseline), matplotlib (plots) |
| App preprocessing (`adapter_for_app.py`), inference service, Go API | Gin web framework (Go) |
| Front end: pages, microphone monitor, API client | React, Vite, Tailwind CSS, shadcn/ui and Base UI components, Lucide icons, Geist font |

All mixed clips are synthesized and labelled as such. No pretrained model is used: every CNN is trained from scratch on our data.

**Other sources:** benchmark for UrbanSound8K CNNs: J. Salamon and J. P. Bello, "Deep Convolutional Neural Networks and Data Augmentation for Environmental Sound Classification", IEEE Signal Processing Letters, 2017. Noise and health: WHO, *Environmental Noise Guidelines for the European Region*, 2018.
