"""Before/after preprocessing figure for one example event (street music, test fold 10).

    python data/examples/make_before_after.py        # run from the SoundSense folder

Writes data/examples/preprocessing_before_after.png with three panels:
  1. before: the raw UrbanSound8K file (44.1 kHz, 4 s), as a waveform
  2. after:  the prepared clip (2 s, 16 kHz, mono, peak-normalised) as the model sees it: a 64 x 201 log-mel
  3. mixed:  the same 2 s piece mixed into our university recording at 0 dB SNR (a training-style input)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import features as F                      # noqa: E402
from synthesizer import read_wav          # noqa: E402

EX = ROOT / "data/examples/street_music"
raw, raw_sr = read_wav(EX / "1_original_172519-9-0-8.wav")
clean = F.load_clip(ROOT.parent / "data/original/test/street_music/172519-9-0-8.wav")
mixed = F.load_clip(EX / "5_mixed_snr0dB.wav")
CROP_START = 14400 / 16000      # source_crop_start of this event in data/manifest.csv (16 kHz samples)

NAVY, GREY = "#1F3864", "#595959"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": "#BFBFBF",
                     "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})
fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6), dpi=300, gridspec_kw={"wspace": 0.45})

t = np.arange(len(raw)) / raw_sr
axes[0].plot(t, raw, color=NAVY, linewidth=0.4)
axes[0].axvspan(CROP_START, CROP_START + 2, color="#C55A11", alpha=0.18, linewidth=0)
axes[0].text(CROP_START + 1, 0.86, "2 s kept", ha="center", fontsize=11, color="#C55A11")
axes[0].set_xlim(0, t[-1])
axes[0].set_ylim(-1, 1)
axes[0].set_title(f"Before: raw file\n{raw_sr / 1000:.1f} kHz, {len(raw) / raw_sr:.0f} s",
                  fontsize=12, color=NAVY)
axes[0].set_xlabel("seconds")
axes[0].set_yticks([])

lo = None
for ax, clip, title in ((axes[1], clean, "After: model input\n2 s log-mel, 64 × 201"),
                        (axes[2], mixed, "Mixed: our noise\nuniversity, 0 dB")):
    m = F.log_mel(clip)
    lo = m.min() if lo is None else lo
    ax.imshow(m, origin="lower", aspect="auto", cmap="magma", extent=(0, 2, 0, 64), vmin=lo, vmax=m.max())
    ax.set_title(title, fontsize=12, color=NAVY)
    ax.set_xlabel("seconds")
    ax.set_yticks([0, 32, 64])
axes[1].set_ylabel("mel band")
for ax in axes:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

out = ROOT / "data/examples/preprocessing_before_after.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)
