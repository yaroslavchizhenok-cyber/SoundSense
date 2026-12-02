"""Background-only test: what does the final model say when there is no sound event at all?

    python background_test.py                       # final model, writes runs/analysis/background_only.json
    python background_test.py --run runs/<other run>
    python background_test.py --silence-db -60      # gate used by the deployed backend service

The team's five background recordings (noise/*.wav) are cut by synthesizer.split_segments into 4 s
blocks dealt to train / val / test. This script takes the val and test blocks of every recording
(never mixed into any training clip), cuts them into 2 s windows every 1 s and runs them through the
app's own preprocessing (adapter_for_app: silence gate, peak normalisation, log-mel, scaling), then
the saved model and its "not sure" threshold.

The ideal answer for every window is "not sure" (or "silent"): none of the five sounds is present.
Train blocks are scored too, only for comparison: the model has heard them, mixed under events.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import adapter_for_app as A
from predict import NOT_SURE, load_bundle, predict_scaled
from synthesizer import ROOT, SPLITS, load_backgrounds

FINAL_RUN = "runs/deep_aug_set3_seed42"


def windows_in(audio, segments):
    """2 s windows every 1 s that lie fully inside one segment (no window crosses a block edge)."""
    out = []
    for a, e in segments:
        for s in range(a, e - A.CLIP + 1, A.WINDOW_HOP):
            out.append(audio[s:s + A.CLIP])
    return out


def score(bundle, windows):
    """Counts of answers for a list of raw 2 s windows."""
    mean, std = bundle["mean"], bundle["std"]
    feats, silent = zip(*(A.window_features(w, mean, std) for w in windows))
    probs = predict_scaled(bundle, np.stack(feats))
    answers = []
    for p, quiet in zip(probs, silent):
        if quiet:
            answers.append("silent")
        elif p.max() < bundle["threshold"]:
            answers.append(NOT_SURE)
        else:
            answers.append(bundle["classes"][int(p.argmax())])
    conf = probs.max(axis=1)
    return answers, conf


def summary(answers, conf):
    n = len(answers)
    c = Counter(answers)
    wrong = n - c["silent"] - c[NOT_SURE]
    return {"windows": n, "silent": c["silent"], "not_sure": c[NOT_SURE],
            "false_alarm": wrong, "false_alarm_rate": round(wrong / n, 4) if n else None,
            "answered_as": {k: v for k, v in c.most_common() if k not in ("silent", NOT_SURE)},
            "mean_confidence": round(float(np.mean(conf)), 4) if n else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=FINAL_RUN)
    ap.add_argument("--noise-dir", default=str(ROOT / "noise"))
    ap.add_argument("--silence-db", type=float, default=A.SILENCE_DB,
                    help=f"silence gate in dBFS (default {A.SILENCE_DB}, as in adapter_for_app)")
    ap.add_argument("--out", default=None,
                    help="default runs/analysis/background_only.json (with the gate in the name if not default)")
    args = ap.parse_args()
    A.SILENCE_DB = args.silence_db
    if args.out is None:
        tag = "" if args.silence_db == -50.0 else f"_gate{int(-args.silence_db)}"
        args.out = str(ROOT / f"runs/analysis/background_only{tag}.json")

    bundle = load_bundle(args.run)
    places = load_backgrounds(Path(args.noise_dir))
    groups = {"held_out": ("val", "test"), "test": ("test",), "val": ("val",), "train": ("train",)}

    result = {"run": args.run, "threshold": bundle["threshold"], "silence_db": A.SILENCE_DB,
              "by_place": {}, "total": {}}
    totals = {g: ([], []) for g in groups}
    for place, (_, audio, segs) in places.items():
        result["by_place"][place] = {}
        for g, splits in groups.items():
            wins = [w for s in splits for w in windows_in(audio, segs[s])]
            answers, conf = score(bundle, wins)
            result["by_place"][place][g] = summary(answers, conf)
            totals[g][0].extend(answers)
            totals[g][1].extend(conf)
    for g, (answers, conf) in totals.items():
        result["total"][g] = summary(answers, conf)

    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"\nModel {args.run}, threshold {bundle['threshold']}, silence gate {A.SILENCE_DB} dBFS")
    print(f"{'place':12s} {'group':9s} {'windows':>7s} {'silent':>6s} {'not sure':>8s} {'false alarm':>11s}  answered as")
    for place, rows in result["by_place"].items():
        for g in ("held_out", "train"):
            r = rows[g]
            print(f"{place:12s} {g:9s} {r['windows']:7d} {r['silent']:6d} {r['not_sure']:8d} "
                  f"{r['false_alarm_rate']:11.0%}  {r['answered_as']}")
    for g in groups:
        r = result["total"][g]
        print(f"{'ALL':12s} {g:9s} {r['windows']:7d} {r['silent']:6d} {r['not_sure']:8d} "
              f"{r['false_alarm_rate']:11.0%}  {r['answered_as']}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
