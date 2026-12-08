#!/bin/bash
cd /home/user/testwork/scripts/agentD
R=/home/user/testwork/results
while pgrep -f t1_handwriting.py >/dev/null; do sleep 10; done
/home/user/venv/bin/python -I t4_edge.py > $R/agentD_t4.log 2>&1
/home/user/venv/bin/python -I t6_http.py client > $R/agentD_t6c.log 2>&1
AGENTD_THREADS=2 /home/user/venv/bin/python -I t5_cli.py > $R/agentD_t5.log 2>&1
/home/user/venv/bin/python -I t1b_iam_no_orient.py > $R/agentD_t1b.log 2>&1
/home/user/venv/bin/python -I t2_orient_robust.py > $R/agentD_t2.log 2>&1
echo CHAIN_DONE > $R/agentD_chain.done
