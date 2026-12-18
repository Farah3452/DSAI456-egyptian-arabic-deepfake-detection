"""Container entry point (the default command): evaluate the saved detectors and write everything to /out.

    python -m dfd.run [--data /data] [--out /out]

What it does, in order:
  1. Looks at --data (default /data, mounted read-only by the graders).
     - /data/manifest.csv with test rows and its audio files -> the evaluation runs on that dataset.
     - loose audio files (wav/flac/mp3/ogg/opus) anywhere under /data -> each one is scored by the
       LFCC-LCNN and written to /out/predictions_data.csv (no labels needed).
     - empty or missing /data -> a clear message, then the run carries on.
  2. Always evaluates the locked Egyptian Arabic test set baked into the image (/app/data) unless /data
     held a usable labelled test set, in which case that one is evaluated instead.
  3. Writes /out/report.html (open this first), /out/metrics.json, /out/test_scores_main_model.csv,
     /out/figures/*.png and /out/run_log.txt (a copy of everything printed).
Exit code 0 on success, 1 if the evaluation itself failed.
"""
import argparse
import base64
import contextlib
import html
import io
import json
import os
import sys
import time
import traceback

from .common import ROOT

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".opus")
BAKED = os.path.join(ROOT, "data")


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s); st.flush()
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def writable_out(path):
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".write_test")
        open(probe, "w").close(); os.remove(probe)
        return path
    except OSError as e:
        alt = "/tmp/out"
        print(f"WARNING: cannot write to {path} ({e}). Writing to {alt} instead; mount a writable /out to keep results.")
        os.makedirs(alt, exist_ok=True)
        return alt


def inspect_data(path):
    """Return (kind, info): kind is 'missing', 'empty', 'manifest', 'audio' or 'other'."""
    if not os.path.isdir(path):
        return "missing", None
    try:
        names = [n for n in os.listdir(path) if not n.startswith(".")]
    except OSError as e:
        return "missing", str(e)
    if not names:
        return "empty", None
    man = os.path.join(path, "manifest.csv")
    if os.path.isfile(man):
        try:
            import pandas as pd
            m = pd.read_csv(man)
            need = {"path", "label", "generator", "split"}
            if need <= set(m.columns):
                t = m[m.split == "test"]
                present = sum(os.path.isfile(os.path.join(path, p)) for p in t.path)
                if len(t) and present == len(t):
                    return "manifest", len(t)
                print(f"/data/manifest.csv lists {len(t)} test clips but {present} of them exist under /data.")
            else:
                print(f"/data/manifest.csv is missing columns {sorted(need - set(m.columns))}.")
        except Exception as e:  # noqa: BLE001
            print(f"/data/manifest.csv could not be read: {e}")
    audio = []
    for dp, _, fs in os.walk(path):
        audio += [os.path.join(dp, f) for f in sorted(fs) if f.lower().endswith(AUDIO_EXT)]
    if audio:
        return "audio", sorted(audio)
    return "other", names[:10]


def score_loose_audio(files, data_root, out):
    """Score unlabelled clips from /data with the main model; one row per file."""
    import pandas as pd
    from .infer import Detector, read_audio
    det = Detector("lcnn")
    rows = []
    t0 = time.time()
    for i, f in enumerate(files, 1):
        rel = os.path.relpath(f, data_root)
        try:
            r = det.predict(read_audio(open(f, "rb").read()))
            rows.append(dict(file=rel, verdict=r["verdict"], p_fake=round(r["p_fake"], 4), score=round(r["score"], 4)))
        except Exception as e:  # noqa: BLE001  one bad file must not stop the run
            rows.append(dict(file=rel, verdict="ERROR", p_fake=None, score=None, error=str(e)[:200]))
        if i % 50 == 0 or i == len(files):
            print(f"  scored {i}/{len(files)} files ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "predictions_data.csv"), index=False)
    print(df.verdict.value_counts().to_string())
    return df


def img(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def write_report(out, results, sizes, source_note, preds, seconds):
    pct = lambda x: "n/a" if x is None or x != x else f"{100 * x:.2f}%"  # noqa: E731
    gens = ["xtts2", "vits", "fishspeech", "mms"]
    rows = []
    for r in results:
        ci = lambda k: f" <small>[{pct(r[k][0])}, {pct(r[k][1])}]</small>" if k in r else ""  # noqa: E731
        rows.append(
            f"<tr><td>{html.escape(r['model'])}</td><td>{pct(r.get('Test A'))}{ci('Test A CI')}</td>"
            f"<td>{pct(r.get('Test B'))}{ci('Test B CI')}</td><td>{100 * r['drop B-A']:+.1f} pp</td>"
            + "".join(f"<td>{pct(r.get('EER ' + g))}</td>" for g in gens) + "</tr>")
    pred_html = ""
    if preds is not None:
        counts = preds.verdict.value_counts().to_dict()
        pred_html = (f"<h2>Clips found in /data</h2><p>{len(preds)} audio files scored by the LFCC-LCNN: "
                     + ", ".join(f"{k} {v}" for k, v in counts.items())
                     + ". Full list in <code>predictions_data.csv</code>.</p><table><tr><th>file</th><th>verdict</th>"
                     "<th>P(fake)</th></tr>"
                     + "".join(f"<tr><td>{html.escape(str(x.file))}</td><td>{x.verdict}</td><td>{x.p_fake}</td></tr>"
                               for x in preds.head(50).itertuples()) + "</table>")
    figs = [("Training curves", "training_curves.png"), ("Test score distributions (LFCC-LCNN)", "score_distributions.png"),
            ("Grad-CAM: where the LCNN finds 'fake' evidence", "gradcam_examples.png")]
    fig_html = "".join(f"<h3>{t}</h3><img src='{img(os.path.join(out, 'figures', f))}' alt='{t}'>"
                       for t, f in figs if os.path.exists(os.path.join(out, "figures", f)))
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Egyptian VoiceGuard: evaluation report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;color:#222}}
table{{border-collapse:collapse;margin:1em 0}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:left}}
th{{background:#f3f3f3}}img{{max-width:100%;border:1px solid #ddd}}small{{color:#666}}</style></head><body>
<h1>Spotting cloned voices: Egyptian Arabic deepfake speech detection</h1>
<p>DSAI 456 · Farah Ahmed, Jana Mahmoud, Soha Essam. Evaluation only: saved weights, no training, CPU, seed 1234.</p>
<p><b>Data evaluated:</b> {html.escape(source_note)} ({", ".join(f"{html.escape(k)}: {v} clips" for k, v in sizes.items())}).
Run time {seconds:.0f} s.</p>
<h2>Results (EER, lower is better; 95% bootstrap CI)</h2>
<p>Test A = unseen speakers, generators seen in training (XTTS-v2, VITS). Test B = unseen speakers and
<b>unseen generators</b> (FishSpeech, MMS-TTS). Per-generator columns: that generator against all real test clips.
AASIST and XLS-R rows use a seeded sample of 20 clips per generator to stay within the CPU time budget; the LCNN uses every clip.</p>
<table><tr><th>Model</th><th>Test A</th><th>Test B</th><th>B − A</th>{"".join(f"<th>{g}</th>" for g in gens)}</tr>
{"".join(rows)}</table>
{pred_html}
<h2>Figures</h2>{fig_html}
<h2>Files in /out</h2><ul><li><code>report.html</code>: this page</li>
<li><code>metrics.json</code>: every number above, per model</li>
<li><code>test_scores_main_model.csv</code>: LCNN score and prediction for every test clip</li>
<li><code>figures/</code>: the PNGs above</li><li><code>run_log.txt</code>: the full console output, incl. training logs and error analysis</li>
{"<li><code>predictions_data.csv</code>: verdicts for the audio files found in /data</li>" if preds is not None else ""}</ul>
</body></html>"""
    with open(os.path.join(out, "report.html"), "w", encoding="utf-8") as f:
        f.write(doc)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", "/data"))
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "/out"))
    a, rest = ap.parse_known_args(argv)
    t0 = time.time()
    out = writable_out(a.out)
    log = open(os.path.join(out, "run_log.txt"), "w", encoding="utf-8")
    code = 0
    with contextlib.redirect_stdout(Tee(sys.__stdout__, log)), contextlib.redirect_stderr(Tee(sys.__stderr__, log)):
        print(f"Egyptian VoiceGuard batch evaluation. Input: {a.data}  Output: {out}")
        kind, info = inspect_data(a.data)
        eval_root, preds = BAKED, None
        if kind == "missing":
            note = f"{a.data} does not exist."
        elif kind == "empty":
            note = f"{a.data} is empty."
        elif kind == "manifest":
            eval_root = a.data
            note = f"{a.data}/manifest.csv found with {info} test clips."
        elif kind == "audio":
            note = f"{a.data} holds {len(info)} audio files without a labelled manifest."
        else:
            note = f"{a.data} holds no audio files or manifest.csv (found: {', '.join(info)})."
        print(note)
        if eval_root == BAKED:
            print(f"-> Evaluating the locked test set baked into the image ({BAKED}).")
        if kind == "audio":
            print("\nScoring the audio files found in /data with the LFCC-LCNN ...")
            try:
                preds = score_loose_audio(info, a.data, out)
            except Exception:  # noqa: BLE001
                traceback.print_exc(); print("Scoring /data failed; continuing with the test-set evaluation.")
        from . import evaluate
        try:
            try:
                results, sizes = evaluate.main(["--data", eval_root, "--out", out] + rest)
            except Exception:
                if eval_root == BAKED:
                    raise
                traceback.print_exc()
                print(f"\nEvaluation on {a.data} failed (see above). Falling back to the baked-in test set.")
                eval_root = BAKED
                results, sizes = evaluate.main(["--data", eval_root, "--out", out] + rest)
            source = ("the dataset in " + a.data) if eval_root != BAKED else "the locked Egyptian Arabic test set baked into the image"
            write_report(out, results, sizes, source, preds, time.time() - t0)
            print(f"\nDone in {time.time() - t0:.0f} s. Open {out}/report.html. Files written:")
            for dp, _, fs in os.walk(out):
                for f in sorted(fs):
                    print("  " + os.path.relpath(os.path.join(dp, f), out))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print("EVALUATION FAILED")
            code = 1
    log.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
