# Egyptian VoiceGuard: Spotting Cloned Voices in Egyptian Arabic

DSAI 456 course project (Zewail City). Team: Farah Ahmed, Jana Mahmoud, Soha Essam.

This is an audio deepfake detector, not a speech recogniser. Someone gets a WhatsApp voice note that sounds like their son asking for money. They upload it, or record it, on the **Egyptian VoiceGuard** web page, and it says **REAL** or **FAKE**, with a confidence score and a heatmap of the parts of the audio that looked synthetic.

The main question is the one in our proposal: **how much of a detector's accuracy survives on text-to-speech systems it never saw in training?**

## Run it (Docker, CPU only)

Pull the image:

```bash
docker pull farahahmed11/dsai456-2627-egyptian-deepfake-detection:final
```

Run the evaluation (default command; CPU only, no training, about 2 minutes on 4 CPUs):

```bash
docker run --rm farahahmed11/dsai456-2627-egyptian-deepfake-detection:final
```

This loads the saved weights, evaluates every model on the locked test set, and prints:

* Test EER with 95% bootstrap confidence intervals for Test A and Test B, and the cross-generator drop (B minus A)
* EER per fake generator, and accuracy at the threshold chosen on validation
* Robustness to a simulated phone channel (8 kHz, G.711 mu-law)
* The training curves (loss and validation EER per epoch, as tables and text plots)
* An error analysis: errors by generator, clip length and speaker gender, the most convincing fakes, the real clips that looked most fake, and Grad-CAM heatmaps

There is no training at run time. To keep the figures (`training_curves.png`, `score_distributions.png`, `gradcam_examples.png`), the metrics (`metrics.json`) and the per-clip scores, mount a folder:

```bash
docker run --rm -v "$PWD/results:/app/results" farahahmed11/dsai456-2627-egyptian-deepfake-detection:final
```

The run takes about 2 minutes on a 4-core CPU (2:07 measured with all four models) and roughly 4 to 5 minutes with 2 CPUs and 4 GB of RAM (`--cpus 2 --memory 4g`). Slow laptops can take longer. Give Docker at least 4 GB of memory. Versions are pinned (`requirements.txt`, base image `python:3.11.11-slim-bookworm`, CPU build of PyTorch 2.6.0), the seed is fixed (1234), and the evaluation is deterministic, so the printed numbers are the same on every machine.

## Web demo: Egyptian VoiceGuard

The same image also serves the website:

```bash
docker run --rm -p 8501:8501 farahahmed11/dsai456-2627-egyptian-deepfake-detection:final voiceguard
```

Then open http://localhost:8501. On the page, you can:

| Feature | What it does |
|---|---|
| Upload audio | WAV, MP3, OGG/Opus (WhatsApp voice notes), FLAC |
| Record audio | Record straight from the microphone in the browser |
| Audio playback | Listen to the clip before checking it |
| Deepfake detection | REAL or FAKE from the wav2vec 2.0 XLS-R detector, our best model on unseen generators |
| Confidence score | P(fake), centred on the threshold chosen on validation |
| Heatmap | Grad-CAM from the LFCC-LCNN, shown over the waveform and over the time-frequency features |
| Compare models | Optional table with every model's verdict, including the English zero-shot AASIST baseline |

Long clips are cut into 4 s windows with a 2 s hop, and the window scores are averaged.

## Building and pushing the image (team only)

The test audio (`data/test/`, about 350 MB) is **not in git**: Casablanca's licence forbids redistribution, and this GitHub repo is public.

Unzip `data_test.zip` into the repo root, so that you have `data/test/...` next to `data/manifest.csv`. Then:

```bash
docker build -t farahahmed11/dsai456-2627-egyptian-deepfake-detection:final .
docker run --rm farahahmed11/dsai456-2627-egyptian-deepfake-detection:final      # check the output, about 2-4 min
docker login && docker push farahahmed11/dsai456-2627-egyptian-deepfake-detection:final
```

On Docker Hub, keep the repository private. Then go to Settings, Collaborators, and add the three mentor usernames with read access.

## Data

| Source | Use |
|---|---|
| [Casablanca](https://huggingface.co/datasets/UBC-NLP/Casablanca) (UBC-NLP), **Egypt** subset, 1,692 clips, 2.0 h | all real (bona fide) speech |
| [ArFake](https://huggingface.co/datasets/Mohammed01/ArFake), Egypt part: XTTS-v2, VITS, ArTST, FishSpeech | fake speech generated from those same Casablanca utterances |
| MMS-TTS Arabic (`facebook/mms-tts-ara`), run by us on the Casablanca test transcripts | an extra unseen generator |

Each fake clip is tied to the real Casablanca clip it was made from, so it inherits that clip's split.

**Splits.** Casablanca has no speaker labels, so we use the episode (the prefix of `seg_id`) as a stand-in for the speaker. Episodes are shuffled with a fixed seed and assigned 60/15/25 to train/validation/test. No episode appears in two splits. Clips that are only `[Music]` are dropped.

| Split | Generators | Real | Fake |
|---|---|---|---|
| Train | XTTS-v2, VITS | 996 | 1,992 |
| Validation (model selection) | ArTST | 249 | 249 |
| Test A: unseen speakers | XTTS-v2, VITS | 415 | 829 |
| Test B: unseen speakers **and** unseen generators | FishSpeech, MMS-TTS | 415 | 829 |

The test split was never used for training, tuning or picking thresholds. Only the test clips are shipped in the image.

## Models

1. **AASIST, zero-shot.** The official checkpoint trained on ASVspoof 2019 LA (English), used as released. This is our baseline.
2. **AASIST, fine-tuned.** Starts from that checkpoint and is fine-tuned on the Egyptian training split. It trains on 2 s crops to fit a CPU budget.
3. **LFCC-LCNN.** The ASVspoof 2021 baseline architecture (LFCC + deltas, then a Light CNN), trained from scratch on the Egyptian training split. It runs at about 8 ms per clip, so it is evaluated on the full test set in the container, including the phone-channel test.
4. **wav2vec 2.0 / XLS-R.** `facebook/wav2vec2-xls-r-300m` (multilingual, pre-trained on 128 languages including Arabic), frozen and cut to its first 8 transformer layers so it is practical on a CPU. A back-end with learnable layer weights, mean+std pooling and an MLP is trained on the Egyptian training split. This is the proposal's second architecture. It uses an MLP back-end rather than AASIST, to fit CPU-only training.

All models are trained with phone-codec, noise and volume augmentation. Clips are peak-normalised, so loudness can't be used as a shortcut. AASIST and XLS-R cost about 0.2 to 0.3 s per clip on a laptop CPU, so the container evaluates them on a fixed, seeded sample of 20 clips per generator. That is the same sample for all three, which keeps the 5-minute limit.

## Results

Numbers printed by the container (EER, lower is better; 95% bootstrap CI in the run output).

| Model | Test A (seen generators) | Test B (unseen generators) | Drop B minus A |
|---|---|---|---|
| AASIST zero-shot (ASVspoof 2019 LA)* | 50.00% | 73.75% | +23.8 pp |
| AASIST fine-tuned on Egyptian* | 16.25% | 27.50% | +11.3 pp |
| LFCC-LCNN fine-tuned on Egyptian | 1.87% [0.72, 2.53] | 17.78% [16.03, 20.43] | +15.9 pp |
| **wav2vec 2.0 XLS-R + MLP**\* | **0.00%** | **5.00%** | **+5.0 pp** |

\* These rows use the seeded 20-clips-per-generator sample (60 clips per test set, so their CIs are wide). The LCNN uses all 1,244 clips per test set.

**XLS-R on the full test set** (1,244 clips per set, computed from cached frozen features with `src/dfd/train_xlsr.py`'s model):

Test A **0.00%** [0.00, 0.00], Test B **9.89%** [8.44, 11.76]. Per generator: XTTS-v2 0.00%, VITS 0.00%, FishSpeech 15.18%, MMS-TTS 0.00%.

EER per generator for the LCNN, each generator against all real test clips: XTTS-v2 1.69%, VITS 0.72%, **FishSpeech 27.47%**, MMS-TTS 0.24%.

With a simulated phone channel (8 kHz, G.711), the EER rises to 2.95% on Test A and 24.83% on Test B.

What the results show:

* The English-trained detector does not transfer. Zero-shot AASIST is at or below chance on Egyptian Arabic TV speech, and it tends to call the real Casablanca clips fake. This is the gap the proposal set out to close.
* Fine-tuning on two Egyptian generators reaches the proposal's target on seen generators: 1.9% EER on Test A, against a goal of about 5%.
* Most of that does not carry over to unseen generators. The drop is about 16 points, and it comes almost entirely from **FishSpeech**: 87% of FishSpeech clips pass as real at the validation threshold. FishSpeech re-synthesises the original utterance from codec tokens, so it keeps the recording's channel and prosody. MMS-TTS is a VITS-family model, so it is caught as easily as the VITS clips seen in training. The ArFake paper also found FishSpeech the hardest generator.
* Short clips are harder: the error rate is 39% for clips under 1.5 s and 11% for clips over 6 s. A phone channel costs about 1 point on Test A and 7 points on Test B.
* **AASIST vs. wav2vec 2.0.** The multilingual self-supervised front-end transfers best. XLS-R halves the unseen-generator error of the LCNN (9.9% vs. 17.8% EER on the full Test B; FishSpeech 15% vs. 27%). This supports the proposal's guess that a multilingual model would carry over to Arabic better. FishSpeech is still the hardest generator for every model.
* AASIST fine-tuning was limited by CPU-only compute: 3 epochs on 1,200 clips with 2 s crops. That is why it trails the LCNN. With a GPU, it is the first thing to rerun.

Limitations: episode IDs only stand in for speakers. The validation generator (ArTST) is easy and saturates at about 0% EER, so checkpoints are chosen by validation loss. Real clips are TV audio while the fakes are clean, so part of what the detector learns may be the recording channel. The Grad-CAM maps and the FishSpeech failures point that way.

## Repository layout

```text
src/dfd/        model code (aasist.py vendored from clovaai/aasist, lcnn.py, w2v.py), data, augment, metrics,
                train.py, train_xlsr.py, evaluate.py (default container command), explain.py (Grad-CAM), infer.py
app/            Egyptian VoiceGuard Streamlit web demo (app.py) and its launcher (voiceguard)
scripts/        data preparation: extract_real.py, gen_mms.py, make_splits.py, prepare_data.py, benchmark_cpu.py,
                export_xlsr_frontend.py, extract_xlsr_features.py
configs/        AASIST architecture config
weights/        trained weights + training logs (*_history.json)
data/test/      locked test clips (in the image only), data/manifest.csv lists every clip and its split
```

## Reproducing training (not needed for the demo)

```bash
pip install -r requirements-dev.txt   # PyTorch CPU wheels: --index-url https://download.pytorch.org/whl/cpu
# 1. real speech: download UBC-NLP/Casablanca Egypt/*.parquet into data/casablanca/Egypt
python scripts/extract_real.py data/casablanca/Egypt data/real
python scripts/make_splits.py data/real/meta.csv data/episode_splits.csv
# 2. fakes: ArFake */Egypt/spoofed/*.wav into data/arfake (gated, needs an HF token); MMS fakes for test clips
python scripts/gen_mms.py data/real/meta_test.csv data/fake_mms 50   # repeat until it exits 0
# 3. manifest + test copy (see the docstring for the --fake arguments), then train
python scripts/prepare_data.py data --fake xtts2=...=... --fake vits=... --fake artst=... --fake fishspeech=... --fake mms=...
PYTHONPATH=src python -m dfd.train --model lcnn --out weights/lcnn_egyptian.pth --epochs 20 --patience 6
PYTHONPATH=src python -m dfd.train --model aasist --init weights/aasist_asvspoof19_pretrained.pth \
    --out weights/aasist_egyptian.pth --epochs 3 --lr 5e-5 --bs 16 --train_samp 32000 --patience 2 --max_train 1200
python scripts/export_xlsr_frontend.py weights          # needs internet once (facebook/wav2vec2-xls-r-300m)
PYTHONPATH=src python scripts/extract_xlsr_features.py data data/xlsr_feats.pt
PYTHONPATH=src python -m dfd.train_xlsr --data data --feats data/xlsr_feats.pt --out weights/xlsr_head_egyptian.pth
```

## Licences and ethics

Casablanca is CC BY-NC-ND 4.0, and ArFake is Apache 2.0 (see its dataset card). The audio in this image is used only for non-commercial academic evaluation in this course. It is not redistributed publicly, so keep the Docker Hub repository private.

AASIST code and weights are MIT licensed (see `THIRD_PARTY_LICENSES.md`). The XLS-R weights are Apache 2.0 (Meta AI, facebook/wav2vec2-xls-r-300m). We cloned no real person's voice for this work: all cloned audio comes from the published ArFake benchmark.