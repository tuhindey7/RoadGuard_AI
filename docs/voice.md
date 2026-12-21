# Offline voice alerts

Open **Dashcam** in the [web app](https://roadguard-adas.streamlit.app/) and play the **Voice preview**. It says “Potholes ahead. 50 meters. Hazardous.” The preview demonstrates the phrase order and pace. The website reports severity alone. The local bridge can include a distance when started with an existing measured camera file. Otherwise the same voice says, for example, “Potholes ahead. Moderate.”

The [alert module](../src/alerts.py) joins the introduction, an optional range and a severity with short pauses. The player, video export and camera bridge share the same audio. They need no speech service, browser voice pack or internet connection for speech synthesis. The 50 m example lasts about 3.2 seconds. The introduction and severity together take about 1.8 to 2.1 seconds. A 105 ms pause separates each phrase. Repeat suppression accounts for the duration of the current warning.

## Regenerate the vocabulary

This is an optional maintainer task. The runtime uses only [voice.npz](../assets/voice.npz). It contains 16 kHz mono signed PCM for the introduction, integer distances from 2 to 60 metres and three severity words.

1. Use a separate Python 3.12 environment and install FFmpeg. Download [Oomni Mithi v1 Edge at revision 7daa031](https://huggingface.co/Oomni/mithi-v1-edge/tree/7daa03162a35644293950c8db367d9690e9552ee) and install its documented Python dependencies. The model and its weights are separate from RoadGuard.
2. Set `PYTHONPATH` to the reviewed model folder containing `run.py`. From the RoadGuard root run `python tools/build_voice.py voice-work`. To repack existing WAVs use `python tools/build_voice.py voice-work --pack-only`.
3. Check the lead-in cut against the generated introduction, listen to the assembled examples and run `python -m pytest -q`. Changes to voice, model or seed can move the natural pause, so confirm the opening consonant is intact.

The generator uses the Charvi female voice in English with seed 0. It adjusts the tempo at constant pitch, levels each clip and packs only the finished phrases. The [upstream model](https://huggingface.co/Oomni/mithi-v1-edge) is published by Oomni under Apache 2.0. Its model card credits Maya2-native, Kokoro-82M, IndicBERT, Maya text normalization and Misaki.
