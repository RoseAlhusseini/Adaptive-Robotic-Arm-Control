# Installation and dependency status

Python 3.12 is the suggested inspection environment. The standard-library source/scene preflight requires no package installation: `python run_phase.py --phase 5 --check`.

For a separately authorized reproduction environment, create an isolated virtual environment and install requirements.txt only after checking the [recorded production profiles](docs/PHASE5_DEPENDENCIES.md). The requirements are broad historical minimums, not a tested lock; installing them does not restore withheld robot scenes, meshes, checkpoints or calibrations. No package installation or experiment was performed during publication preparation.
