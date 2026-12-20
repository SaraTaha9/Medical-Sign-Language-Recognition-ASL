# V2 additions: live webcam, LLM reasoning, fingerspelling, calibrated confidence

Extract `ASL_v2_update.zip` into the project root and **accept overwriting** these files (all written by me, none are your partner's):
`app_streamlit.py`, `translate_cli.py`, `run_all_experiments.py`, `src/asl_med/inference.py`, `src/asl_med/sign_render.py`.
Everything else is new. Your trained models are not touched (only `temperature.json` + `calibration.json` are added to `landmark_tcn`).

## 1. Check
```bash
cd /app
python -m unittest tests.test_features tests.test_medical_nlp tests.test_llm tests.test_inference -v
```

## 2. Launch (with the same pip fixes as before)
```bash
export ANTHROPIC_API_KEY="sk-ant-..."        # optional but needed for the LLM; never write it in a file you commit
# export ASL_LLM_MODEL=claude-sonnet-5-5     # default is claude-haiku-5-5 (fast, cheap)
streamlit run app_streamlit.py --server.address 0.0.0.0 --server.port 8501
```
No API key? The app still works: the sidebar says "No LLM configured" and rule-based fallbacks are used.
Local/offline alternative: install Ollama on Windows, `ollama pull llama3.1`, then
`export ASL_LLM_PROVIDER=ollama OLLAMA_HOST=http://host.docker.internal:11434` before launching.

## 3. Live webcam (tab "🎥 Live webcam")
1. Open http://localhost:8501 in your Windows browser → tab *Live webcam* → *Enable camera* → allow access.
2. *Start* (3-second countdown) → sign, **drop your hands between signs** (≈ ½ second) → *Stop & translate*.
3. You get: the signs found (with top-3 alternatives), the LLM's full sentence, alternatives, a question to ask the patient,
   and a confidence panel (recognition / LLM / overall level).
How it works: the browser records a clip, the container runs the same MediaPipe pipeline as the training data, splits the clip at the
moments when no hand is visible, classifies every segment, then sends the sequence to the LLM.
Tune "Rest gap between signs" in the sidebar if signs get merged (lower it) or split (raise it).
Command-line equivalent: `python translate_cli.py sign2sentence clip.webm --context "Doctor asked: where does it hurt?"`

## 4. Words that are not in the data → fingerspelling (optional, 10 minutes)
1. On Windows download an alphabet photo dataset (e.g. Kaggle "ASL Alphabet" by *grassknoted*) and copy the folders `A` … `Z`
   (30–50 images each is enough) into `data/fingerspelling_images/` of the project.
2. In the container: `python build_fingerspelling.py data/fingerspelling_images`
3. Restart Streamlit. In tab *Doctor → Patient* the checkbox "Fingerspell medical words that have no sign" is now enabled.
   The LLM maps a sentence to the 27 available signs and everything else (e.g. "appendicitis") is spelled letter by letter.
J and Z are motion letters; only their static start shape is shown (marked in the video caption).

## 5. Calibration
`python calibrate_model.py --model tcn` (also done by `run_all_experiments.py`) fits a temperature on the validation set.
On the test set the calibration error drops 0.271 → 0.106 (the model was *under*-confident because of label smoothing).
It did not help the BiGRU, so the BiGRU is left uncalibrated.

## What was and was not tested
Tested here: webm recording → transcode → landmarks → classifier; multi-sign segmentation with real held-out clips;
LLM prompts/parsing/validation against a fake Anthropic-style server; calibration; the fingerspelling build/render code path;
the app's tabs headlessly.
**Not tested (no browser / key / alphabet data in my environment):** the webcam recorder page in a real browser, a real
LLM call, fingerspelling with real alphabet photos (my test used placeholder images, so letter shapes were not meaningful), voice input.
If the camera page misbehaves, send me the browser console error (F12) and I'll fix it.
