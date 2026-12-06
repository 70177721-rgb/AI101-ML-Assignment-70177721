# AI-101 ML Assignment: Training Machine Learning Models on Three Data Modalities

| Student name | Roll No. | Section |
|---|---|---|
| [Student Name] | [Roll No.] | [Section] |

Course: Introduction to Artificial Intelligence (AI-101), Fall 2026. Instructor: Dr. Muhammad Awais, The University of Lahore.

## Graded tasks (one per pool)

| Pool | Task | Notebook | Report |
|---|---|---|---|
| A (numerical) | **A1** Breast Cancer Diagnosis | [A1_notebook.ipynb](A1_Breast_Cancer/A1_notebook.ipynb) | [PDF](A1_Breast_Cancer/report/) |
| B (numerical + text) | **B1** Fake Job Postings | [B1_notebook.ipynb](B1_Fake_Job_Postings/B1_notebook.ipynb) | [PDF](B1_Fake_Job_Postings/report/) |
| C (sequence-to-sequence) | **C3** Image Captioning | [C3_notebook.ipynb](C3_Image_Captioning/C3_notebook.ipynb) | [PDF](C3_Image_Captioning/report/) |

## Bonus tasks (all nine attempted)

| Task | Notebook | Report |
|---|---|---|
| A2 Concrete Strength | [A2_notebook.ipynb](A2_Concrete_Strength/A2_notebook.ipynb) | [PDF](A2_Concrete_Strength/report/) |
| A3 Dry Bean Varieties | [A3_notebook.ipynb](A3_Dry_Bean/A3_notebook.ipynb) | [PDF](A3_Dry_Bean/report/) |
| B2 Wine Review Scores | [B2_notebook.ipynb](B2_Wine_Reviews/B2_notebook.ipynb) | [PDF](B2_Wine_Reviews/report/) |
| B3 Clothing Review Ratings | [B3_notebook.ipynb](B3_Clothing_Reviews/B3_notebook.ipynb) | [PDF](B3_Clothing_Reviews/report/) |
| C1 English to Urdu Translation | [C1_notebook.ipynb](C1_English_Urdu_MT/C1_notebook.ipynb) | [PDF](C1_English_Urdu_MT/report/) |
| C2 News Summarisation (XSum) | [C2_notebook.ipynb](C2_News_Summarisation/C2_notebook.ipynb) | [PDF](C2_News_Summarisation/report/) |

## Repository layout

```
<TaskID>_<Name>/
  <TaskID>_notebook.ipynb   executed notebook with all outputs
  <TaskID>_notebook.py      same notebook as a percent-format script (source of the .ipynb)
  results.json              every number used in the report, written by the notebook
  figures/                  figures written by the notebook
  data/README.md            how to obtain the dataset (data is not committed)
  report/<RollNo>_<TaskID>_Report.pdf  and  report/source/report.tex
tools/                      notebook builder, task runner, report builder, shared LaTeX preamble
download_data.py            downloads every dataset into <task>/data/
AI_DISCLOSURE.md            AI-use statement (applies to all tasks)
```

## How to run

```bash
# Python 3.11
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python download_data.py                  # A2 A3 B1 B2 B3 C3 (A1, C1, C2 load inside the notebooks)
bash tools/run_task.sh A1_Breast_Cancer  # builds and executes <ID>_notebook.ipynb; same for every task
```

Reports: put your details in `student_info.json`, then run `python tools/build_reports.py` (needs [Tectonic](https://tectonic-typesetting.github.io)).
It compiles every `report/source/report.tex` into `report/<RollNo>_<TaskID>_Report.pdf`.

Random seed 42 everywhere. Hardware: laptop with an NVIDIA RTX 4060 Laptop GPU (8 GB) and 16 GB RAM; Pool C models were trained locally on this GPU (training times are given in each report).
