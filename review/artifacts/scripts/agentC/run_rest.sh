#!/bin/bash
# run after v2 finishes: subset with v2_noscanner and v1, 1 torch thread each
cd /home/user/testwork
while pgrep -f "evaluate.py v2$" >/dev/null || pgrep -f "evaluate.py v2 " >/dev/null; do sleep 15; done
AGENTC_THREADS=1 /home/user/venv/bin/python -I scripts/agentC/evaluate.py v2_noscanner scripts/agentC/subset.txt > results/agentC_run_v2_noscanner.log 2>&1
AGENTC_THREADS=1 /home/user/venv/bin/python -I scripts/agentC/evaluate.py v1 scripts/agentC/subset.txt > results/agentC_run_v1.log 2>&1
