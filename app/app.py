"""Egyptian VoiceGuard: upload or record an Egyptian Arabic voice note and check whether it is real or AI-generated.

Run:  streamlit run app/app.py     (inside Docker: see README, "Web demo")
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from dfd.common import SR, set_seed  # noqa: E402
from dfd.infer import MODEL_INFO, Detector, read_audio  # noqa: E402

set_seed(1234)
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
st.set_page_config(page_title="Egyptian VoiceGuard", page_icon="🛡️", layout="centered")


@st.cache_resource(show_spinner="Loading models…")
def get(key):
    return Detector(key)


st.title("🛡️ Egyptian VoiceGuard")
st.write("Got a voice note that sounds like a relative asking for money? Upload it or record it here, and the "
         "detector will estimate whether the voice is **real** or **AI-generated** (cloned / text-to-speech). "
         "It is trained on Egyptian Arabic speech.")

tab_up, tab_rec = st.tabs(["📁 Upload audio", "🎙️ Record"])
data = None
with tab_up:
    f = st.file_uploader("WAV, MP3, OGG/Opus (WhatsApp voice notes), FLAC", type=["wav", "mp3", "ogg", "opus", "flac"])
    if f is not None:
        data = f.getvalue()
with tab_rec:
    rec = st.audio_input("Record a voice clip")
    if rec is not None:
        data = rec.getvalue()

compare = st.checkbox("Also show every model (incl. AASIST and the English zero-shot baseline). This is slower on CPU.")

if data is not None:
    try:
        wav = read_audio(data)
    except Exception as e:  # unsupported codec, corrupt file
        st.error(f"Could not read this audio file ({e}). Try WAV, MP3 or OGG.")
        st.stop()
    if len(wav) < 0.5 * SR:
        st.warning("The clip is shorter than 0.5 s. Please use a longer recording.")
        st.stop()
    st.audio(data)
    st.caption(f"Duration {len(wav) / SR:.1f} s")

    if st.button("🔍 Detect", type="primary"):
        main = get("lcnn")
        with st.spinner("Analysing…"):
            verdict = get("xlsr").predict(wav)      # best model on unseen generators
            res = main.predict(wav)                 # LFCC-LCNN: explanation (Grad-CAM)
            prof, maps = main.heatmap(wav)
        conf = verdict["p_fake"] if verdict["verdict"] == "FAKE" else 1 - verdict["p_fake"]
        if verdict["verdict"] == "FAKE":
            st.error(f"## 🚨 FAKE VOICE\nThe voice is likely **AI-generated**.  \nConfidence: **{conf:.0%}**")
        else:
            st.success(f"## ✅ REAL VOICE\nThe voice is likely **human-recorded**.  \nConfidence: **{conf:.0%}**")
        agree = "agrees" if res["verdict"] == verdict["verdict"] else "disagrees"
        st.caption(f"Verdict from the wav2vec 2.0 XLS-R detector. The LFCC-LCNN model {agree} "
                   f"({res['verdict']}, P(fake) {res['p_fake']:.0%}). The heatmap below comes from the LCNN.")

        # ---- heatmap over the audio timeline
        st.subheader("Audio explanation (heatmap)")
        t = np.arange(len(wav)) / SR
        # weight the Grad-CAM profile by how fake each moment looked, so real clips show little red
        wp = np.interp(np.arange(len(prof)) * 0.01, np.array(res["window_starts"]) + 2.0,
                       res["window_p_fake"]) if len(res["window_p_fake"]) > 1 else np.full(len(prof), res["window_p_fake"][0])
        heat = prof * wp
        fig, ax = plt.subplots(figsize=(9, 2.6))
        ax.plot(t, wav, color="#444", lw=0.5)
        ext = [0, len(heat) * 0.01, -1, 1]
        ax.imshow(heat[None, :], aspect="auto", cmap="Reds", alpha=0.6, extent=ext, vmin=0, vmax=1)
        ax.set_xlim(0, len(wav) / SR); ax.set_ylim(-1, 1); ax.set_yticks([])
        ax.set_xlabel("time (s)"); ax.set_title("Red = regions that pushed the model towards FAKE (Grad-CAM)")
        st.pyplot(fig); plt.close(fig)

        feat, cam = maps[0]
        fig, ax = plt.subplots(figsize=(9, 2.4))
        ax.imshow(feat, aspect="auto", origin="lower", cmap="gray")
        ax.imshow(cam * res["window_p_fake"][0], aspect="auto", origin="lower", cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.set_yticks([]); ax.set_xlabel("frame (10 ms), first 4 s")
        ax.set_title("Time-frequency view: LFCC features (gray) with Grad-CAM (colour)")
        st.pyplot(fig); plt.close(fig)
        st.caption("Rows: 20 LFCC coefficients, then their first and second deltas. Highlighted cells are the "
                   "spectral details the detector found synthetic.")

        if compare:
            st.subheader("All models")
            rows = []
            for key in ["xlsr", "lcnn", "aasist_ft", "aasist_zs"]:
                with st.spinner(f"Running {MODEL_INFO[key][0]}…"):
                    r = get(key).predict(wav)
                rows.append({"model": r["model"], "verdict": r["verdict"], "P(fake)": f"{r['p_fake']:.0%}"})
            st.table(rows)
            st.caption("The zero-shot baseline was trained only on English speech. Its poor answers on Egyptian Arabic are part of our findings.")

st.divider()
st.caption("DSAI 456 course project (Zewail City): Farah Ahmed, Jana Mahmoud, Soha Essam. Research prototype. "
           "The XLS-R detector's error rate is about 0% on generators it was trained on and about 10% on unseen ones (worst on FishSpeech, 15%). "
           "Don't rely on it alone: if in doubt, call the person back on a number you know.")
