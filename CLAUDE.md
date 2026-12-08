# Agent rules for this repository

- Write everything in English: code, comments, docs, logs, and commit messages. This is the most important rule.
- This repository reproduces the single-GPU claims of FlashMask-3 (arXiv 2610.17901): Table 6, Table 7, and Figure 5, on one NVIDIA H100 on Modal, for the NeurIPS 2026 x ML Intern Repro Hackathon. Context-parallel and end-to-end MoE results are out of scope.
- Keep everything under `third_party/` an exact upstream copy at the pinned commit (see `third_party/PINS.md`). Adaptations live in `scripts/`, never in vendored files. The authors' harness (`third_party/test_flashmask`, no license) is fetched by `scripts/fetch_harness.sh` and never committed.
- The verdict rules live in `scripts/make_report.py` and were committed before the first measurement. Never change them to fit a result; run `python scripts/make_report.py --self-test` after any edit.
- No hand-typed numbers: paper numbers come from `scripts/paper_numbers.py`, ours from `results/`. README sections between `<!-- NAME:START -->` and `<!-- NAME:END -->` are generated.
- Committed evidence is the latest complete run: `results/nvidia_h100_80gb_hbm3/*.json` with `logs/h100/`. Never hand-edit them; re-run instead.
- Estimate the Modal cost before each run; ask the human before any run above $20.
- Never commit tokens, e-mail addresses, home-folder paths, or Modal workspace names. Run `./reproduce.sh --check` before every commit. Do not commit while a Modal run is uploading.
- Nothing is published by the agent: GitHub and Hugging Face repositories stay private until the human flips them.
