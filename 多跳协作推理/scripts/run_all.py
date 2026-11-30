
# -*- coding: utf-8 -*-
"""run_all.py — 复现本报告全部证据。用法：
    D:\Anaconda3\envs\lwpy37\python.exe run_all.py
每个探针的 stdout 落盘到 ../results/NN_name.log
"""
import subprocess, sys, os, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
RES.mkdir(parents=True, exist_ok=True)
PY = r"D:\Anaconda3\envs\lwpy37\python.exe"

SCRIPTS = [
    ("01_form1_answerset.py",        "01_form1_answerset.log"),
    ("02_scoring_bug_audit.py",      "02_scoring_bug_audit.log"),
    ("03_form1_direct_vs_decomp.py", "03_form1_direct_vs_decomp.log"),
    ("04_form2_witness.py",          "04_form2_witness.log"),
    ("05_form2_anytime.py",          "05_form2_anytime.log"),
    ("06_edge_locality.py",          "06_edge_locality.log"),
    ("07_grouping_search.py",        "07_grouping_search.log"),
    ("08_protocol_sim.py",           "08_protocol_sim.log"),
    ("09_cross_dataset.py",          "09_cross_dataset.log"),
]

for script, log in SCRIPTS:
    print("[run] %s" % script, flush=True)
    t0 = time.time()
    p = subprocess.run([PY, str(HERE / script)], capture_output=True, text=True,
                       cwd=str(HERE.parent.parent), encoding="utf-8", errors="replace")
    (RES / log).write_text(p.stdout + ("\n[STDERR]\n" + p.stderr if p.stderr else ""), encoding="utf-8")
    print("      -> %s  (%.0fs, rc=%d)" % (log, time.time() - t0, p.returncode), flush=True)
print("all done ->", RES)