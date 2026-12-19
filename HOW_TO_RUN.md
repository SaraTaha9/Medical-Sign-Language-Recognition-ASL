# How to run the new parts (inside the Docker container in VS Code)

All commands are for the **VS Code terminal that is attached to the container** (prompt starts with `root@…:/app#`).

## 0. Install the additions
Extract `ASL_final_additions.zip` **into the project root** (the folder containing `Dockerfile`, `README.md`).
Windows Explorer → right-click → *Extract All…* → choose the project folder. Only new files are added; nothing of your partner's is overwritten.
Because `docker-compose.yml` mounts `.:/app`, the files appear instantly in the container.

## 1. Check that everything works (≈10 s)
```bash
cd /app
python -m unittest tests.test_paths tests.test_features tests.test_medical_nlp -v
```

## 2. Reproduce all results (≈6 min, CPU)
The zip already contains trained models and results in `outputs/experiments/`; this step is optional but proves reproducibility.
```bash
python run_all_experiments.py --force     # retrain everything
cat outputs/experiments/SUMMARY.md
```

## 3. Try both directions from the command line
```bash
python translate_cli.py vocab
python translate_cli.py text2sign "I have a sore throat and a headache, and I feel dizzy" -o outputs/demo/a.mp4
python translate_cli.py sign2text data/dataset_Aya_ASL/videos/AYA000009.mp4
```
(Open `outputs/demo/a.mp4` in VS Code's file explorer to watch it.)

## 4. Web demo (best for the presentation)
```bash
pip install streamlit faster-whisper      # once; lost if the container is rebuilt
streamlit run app_streamlit.py --server.address 0.0.0.0 --server.port 8501
```
VS Code will pop up "port 8501 is available" → *Open in Browser* (or go to http://localhost:8501).
If it does not, add to `docker-compose.yml` under the service: `ports: ["8501:8501"]`, then `docker compose up -d`.
The browser (not Docker) accesses your microphone, so voice input works on Windows. The first voice use downloads the ~140 MB Whisper model.
Without faster-whisper, use the typed text box.

## 5. 5-minute demo script
1. Tab **Evaluation**: show the table — RGB baseline 18.6 % → landmarks ≈ 83 %.
2. Tab **Patient → Doctor**: pick a held-out test clip, *Translate*, show prediction, top-3, ground truth ✅/❌. Show one UNCERTAIN/wrong case too (honesty scores points).
3. Tab **Doctor → Patient**: type or speak "Do you have a headache? Are you dizzy? Do you take any medicine?" → sign animation. Then type "No vomiting" to show the negation warning.
4. Close with the Limitations slide (section 8 of `docs/FINAL_REPORT.md`).

## Known limits
* Webcam live capture is not possible from Docker on Windows (as the original README says); use uploaded/test clips.
* Recognition covers 10 signs; sign generation covers 27.
