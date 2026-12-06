"""Build every report PDF.
1. Edit student_info.json (name, roll no, section, GitHub username).
2. python tools/build_reports.py            (needs `tectonic` on PATH or TECTONIC env var)
Each <Task>/report/source/report.tex is compiled to <Task>/report/<RollNo>_<TaskID>_Report.pdf
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
info = json.loads((ROOT / "student_info.json").read_text())
TEC = os.environ.get("TECTONIC", "tectonic")
tasks = sys.argv[1:] or sorted(p.parent.parent.parent.name for p in ROOT.glob("*/report/source/report.tex"))
for task in tasks:
    src = ROOT / task / "report" / "source"
    (src / "student_info.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in info.items()))
    shutil.copy(ROOT / "tools" / "preamble.tex", src / "preamble.tex")
    figs = src / "figures"
    if figs.exists(): shutil.rmtree(figs)
    shutil.copytree(ROOT / task / "figures", figs)
    r = subprocess.run([TEC, "-X", "compile", "report.tex"], cwd=src, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); sys.exit(f"failed: {task}")
    out = ROOT / task / "report" / f"{info['RollNo']}_{task.split('_')[0]}_Report.pdf"
    for old in out.parent.glob("*_Report.pdf"): old.unlink()
    shutil.move(src / "report.pdf", out); print("built", out.relative_to(ROOT))
