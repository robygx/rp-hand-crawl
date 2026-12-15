# RP Hand prone crawl

Original six-axis open-loop scripts for CPU MuJoCo simulation: v0.3 forward crawl, heading and straightness experiments, independent left/right thumb turns, and zero/50 g replay. Scripted parameter search, not PPO. No physical deployment or continuous forward-to-turn sequence validated. Do not use on hardware.

## Setup and run

From the repository root, obtain pinned models from RoboParty/RP1_description under the upstream terms. Models and meshes are not included.

    git clone https://github.com/Roboparty/RP1_description.git upstream
    git -C upstream checkout --detach 7b7d807e52cbec23f22f36444ed3129f082d76ca
    git -C upstream fetch origin refs/pull/2/head
    git -C upstream worktree add --detach ../fine 3ba4e8264339a0ba1b86df8d5a14a51e6657238f
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python crawl.py --quick --out /tmp/rp-hand-quick
    python gait_opt.py --workers 4 --out optimization_wsl_20261202
    python robust_opt.py
    python straight_opt.py
    python payload_replay.py

Use a disposable copy: scripts can overwrite the archived results. The turn manifest and report are inputs for the last command. Results are historical; MuJoCo 3.3.7 was used for them. The NumPy entry is a compatibility range, not a recovered historical lock. Exact replay depends on the environment.

Forward search: gait_opt.py and robust_opt.py. Turn search: turn_opt.py and turn_thumb_opt.py. Frozen parameters: turn_wsl_20261202/motion_primitives.json. Zero/50 g results: payload_wsl_20261202/report.json. SOURCE_SHA256SUMS records original copied bytes. No models, videos, logs, hardware drivers or credentials are included.