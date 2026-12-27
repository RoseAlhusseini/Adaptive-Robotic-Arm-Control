# Full study execution revision log

## 2026-12-02: Windows recovery checkpoint portability

The first full-study runner revision trained completed runs with the source hashes preserved in `provenance_prior.json`. During Push/DDPG training seed 11, Windows returned `PermissionError: [WinError 5] Access is denied` while renaming the fully written `checkpoint_000096000.staging_<pid>` directory to its canonical recovery name. Completed recovery checkpoints through 72,000 interactions and the staging directory were retained. Training resumes from the latest canonical valid checkpoint; the not-yet-committed interval is replayed to the same 300,000-interaction budget.

The runner now retries the rename, uses a verified copy fallback on a persistent transient lock, writes a completion marker, and excludes PID-suffixed staging directories from recovery discovery. The PowerShell driver records native Python stderr without terminating its pipeline and checks the actual Python exit status. Existing per-run protocol files preserve previous implementation hashes under `implementation_sha256_history` when the runner's recovery-only implementation hash changes.

This is an execution/recovery change only. The frozen algorithms, task environments and rewards, interaction budgets, seeds, checkpoint candidates and selection, evaluation sets, statistics, and video rules are unchanged. No final result was removed or relabeled. The implementation hashes before and after the fix are retained in `provenance_prior.json` and `provenance.json`.

## 2026-12-03: Atomic per-case video recovery

During full-study video generation, the prior process ended before finishing the current policy's video batch. Completed batches were already protected by their ideo_cases.csv manifests, but partial batches had no per-case progress record and would replay clips after a restart. The video runner now validates completed clips, commits each completed case to ideo_cases.progress.csv, writes to a temporary MP4 before atomic promotion, and resumes only unfinished cases. Completed batch manifests are still created only after every predeclared fixed/failure case is present. Training, validation, checkpoint selection, final evaluation, task definitions, video case selection, and statistical analysis are unchanged.

This is an execution/artifact-recovery revision made after training and final evaluation; it is not a change to the frozen experimental protocol. The frozen provenance.json records the runner version used for the completed training/evaluation and remains preserved. The exact video-recovery implementation and standalone resume driver hashes are recorded in ideo_artifact_provenance.json. If the active full driver is interrupted, resume the video/report stage using powershell -ExecutionPolicy Bypass -File .\\five_methods_comparison\\resume_video_study.ps1; this avoids rerunning completed training/evaluation and skips completed video cases.

A second transient GLFW `WGL: Failed to make context current` warning was emitted during video capture for Pick-and-Place/PPO/seed 33 on 2026-12-03. The video runner continued recording; progress advanced from case 94 to 95. The affected clip will be included only after the final MP4 is decodable and a nonblank frame is confirmed.

The affected Pick-and-Place/PPO/seed 33 capture for evaluation seed 90,094 completed. Independent decode verification returned an RGB frame of shape 480×640×3 with pixel range 0-255, standard deviation 58.038, and a 2,020,493-byte MP4. The clip is retained in the video manifest.
