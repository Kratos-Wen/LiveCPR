<h1 align="center">LiveCPR</h1>

<p align="center">
  <b>A Benchmark and a Runtime Verifier for Time-Critical Proactive Mistake Correction</b>
</p>

<p align="center">
  Di Wen<sup>1,*</sup>, Jia Fu<sup>2,*</sup>, Sike Xiang<sup>3,*</sup>, Wenhao Guo<sup>4</sup>, Junwei Zheng<sup>1</sup>, Yufan Chen<sup>1</sup>, Ruiping Liu<sup>1</sup>, Chengzhi Wu<sup>1</sup>,<br>
  Fei Teng<sup>5</sup>, Ziwen Qu<sup>6</sup>, Rijun Liao<sup>7</sup>, Amir Atapour-Abarghouei<sup>3</sup>, Danda Pani Paudel<sup>8</sup>, Kailun Yang<sup>5</sup>, Kunyu Peng<sup>1,†</sup>
</p>

<p align="center">
  <sup>1</sup> Karlsruhe Institute of Technology &nbsp; <sup>2</sup> KTH Royal Institute of Technology &nbsp; <sup>3</sup> Durham University &nbsp; <sup>4</sup> Independent Researcher<br>
  <sup>5</sup> Hunan University &nbsp; <sup>6</sup> Chongqing Medical University &nbsp; <sup>7</sup> Guangdong Medical University &nbsp; <sup>8</sup> INSAIT, Sofia University<br>
  <sup>*</sup> equal contribution &nbsp; <sup>†</sup> corresponding author
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/KratosWen/LiveCPR"><img alt="Dataset on Hugging Face" src="https://img.shields.io/badge/dataset-Hugging%20Face-ffcc4d"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-3776ab">
  <a href="LICENSE"><img alt="Code license: MIT" src="https://img.shields.io/badge/code-MIT-2ea44f"></a>
  <img alt="Data license: CC BY-NC-SA 4.0" src="https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-lightgrey">
</p>

<p align="center">
  <img src="assets/teaser.png" alt="A reminder is warranted while the mistake is open: it becomes visible, the instructor intervenes, the trainee corrects it before the deadline. Whether a mistake can be judged depends on the camera." width="100%">
</p>

During cardiopulmonary resuscitation (CPR) a mistake has to be corrected while it can still be
corrected. LiveCPR tests whether a system can do what an instructor does: watch one camera, hear
the rescuer, and give the right reminder in time. A reminder counts only while the mistake it names
is open, that is, visible in the test camera and not yet fixed or past its deadline.

This repository contains

- **data access** for the 380 recordings and their annotations,
- the **scoring protocol** of the benchmark,
- the **model interface**: how a multimodal model is queried on a stream, with one method to implement for your own model,
- **MONITOR**, a training-free runtime verifier that checks a model's answers against the rubric as the stream arrives.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [The dataset](#the-dataset)
- [Scoring a system](#scoring-a-system)
- [Evaluating a multimodal model](#evaluating-a-multimodal-model)
- [MONITOR](#monitor)
- [Repository layout](#repository-layout)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [License](#license)

## Installation

```bash
git clone https://github.com/Kratos-Wen/LiveCPR.git
cd LiveCPR
pip install -e .            # data access, scoring and MONITOR
pip install -e ".[models]"  # adds what is needed to query models and to measure on video
```

Python 3.9 or later is required. The tests run with `pip install -e ".[dev]"` and `pytest`.

## Quick start

```bash
livecpr download --target LiveCPR                 # annotations and hospital videos
livecpr info --data-root LiveCPR                  # what was downloaded
livecpr evaluate --data-root LiveCPR --predictions my_predictions
```

```python
from livecpr.data import Dataset
from livecpr.evaluation import Benchmark, load_predictions

data = Dataset("LiveCPR")
benchmark = Benchmark(data, standard="consensus", window=10.0)
result = benchmark.evaluate(load_predictions("my_predictions"), threshold=0.0, latency=0.5)
print(result["recall_critical"], result["precision"], result["reminders_per_minute"])
```

## The dataset

<p align="center">
  <img src="assets/dataset.png" alt="The three sources of LiveCPR, the annotation layers of one hospital session, and how the dataset was built." width="100%">
</p>

The dataset is hosted on the Hugging Face Hub as
[KratosWen/LiveCPR](https://huggingface.co/datasets/KratosWen/LiveCPR); its card documents every
annotation file. LiveCPR is a test set and has no training split.

| Source | Recordings | Video | Rescuer speech |
|---|---:|---|---|
| `hospital` | 84 | downloaded with the dataset | in the annotations |
| `egoexo4d` | 75 | from the Ego-Exo4D release; set `egoexo_root` | read from the Ego-Exo4D transcriptions |
| `public` | 221 | from the original platform (`origin` in `recordings.jsonl`); save each segment as `videos/public/<sid>.mp4` | in the annotations |

A source is selected with `--source hospital | egoexo4d | public | all`. Settings can be given on the
command line, in a YAML file (`--config configs/default.yaml`), or, for the dataset directory, by
the environment variable `LIVECPR_DATA`.

```python
from livecpr.data import Dataset

data = Dataset("LiveCPR", source="hospital")
recording = data["P03_pre"]
recording.events            # annotated mistakes
recording.phases            # action phases (start, end, code)
recording.rescuer_speech    # (start, end, text)
recording.device_speech     # voice prompts of the defibrillator
recording.video_path()      # video of the benchmark camera
```

## Scoring a system

A system writes one file `<sid>.npz` per recording with three arrays.

| Array | Shape | Content |
|---|---|---|
| `times` | `(n,)` | decision steps in seconds |
| `names` | `(k,)` | what each column scores: corrective actions (`depth`, `interruption`, ...) or rubric items (`14`, `17`, ...) |
| `scores` | `(n, k)` | one score per step and column; `nan` where the system gave none |

An action is raised while its score exceeds the system's threshold. When the system may speak, it
names the highest-scored raised action and then stays silent for the response window. A reminder is
correct if a mistake of its action is open at the moment it is delivered.

```bash
livecpr evaluate --data-root LiveCPR --predictions my_predictions --threshold 0 --latency 0.5
```

The result holds the recall on critical and on important mistakes, the precision, the reminders per
minute, the average precision per severity tier and the AUROC of the compression-rate channel.
`latency` is the system's decision latency in seconds; a decision taken at time `t` is scored at
`t + latency`. `--standard` selects the standard that defines which rubric items count:
`consensus` (default), `hospital`, `cn_public`, `aha_provider` or `aha_lay`.

## Evaluating a multimodal model

Every two seconds a model sees the last four seconds of video at two frames per second and the
rescuer's speech of the last twelve seconds as text. It answers two multiple-choice questions with
one letter each: which correction should be given now, and which step is being performed. The
scores are read from the logits of the option letters, so nothing is generated.

```bash
livecpr query    --data-root LiveCPR --source hospital --model <hub id or directory> --output answers
livecpr predict  --data-root LiveCPR --source hospital --model-outputs answers --output predictions_model
livecpr evaluate --data-root LiveCPR --source hospital --predictions predictions_model
```

`livecpr query` loads models that `transformers` serves through `AutoModelForImageTextToText`. Any
other model takes part by implementing one method:

```python
class MyModel:
    def score(self, clip, speech, query):
        """clip: (frames, height, width, 3) uint8; speech: text; query: the question and its options.
        Returns one score per option: logit of its letter minus the logit of "none"."""
        ...
```

A complete example is in [`examples/evaluate_custom_model.py`](examples/evaluate_custom_model.py).

## MONITOR

<p align="center">
  <img src="assets/monitor.png" alt="MONITOR: perceptual, measured and verbal predicates feed the procedure state and the programs compiled from the rubric; a program is violated where the lower bound of its interval is positive." width="100%">
</p>

MONITOR turns the rubric into formulas of past-time temporal logic and evaluates them on the stream
as it arrives, with interval semantics: an item is raised only where the evidence supports it once
everything uncertain is counted against the alarm. Its evidence is the model's answers, the
compression strokes measured from the motion of the rescuer's upper body, whether the rescuer is in
view, and the rescuer's speech. It needs no training and no labels, and its score at a step depends
on nothing after that step.

```bash
livecpr measure  --data-root LiveCPR --source hospital --output measurements --detector <detector.onnx>
livecpr predict  --data-root LiveCPR --source hospital --model-outputs answers \
                 --measurements measurements --monitor --output predictions_monitor
livecpr evaluate --data-root LiveCPR --source hospital --predictions predictions_monitor
```

`livecpr measure` follows the rescuer with RTMPose (package `rtmlib`) and computes the optical flow
of the upper body. With `--detector`, the ONNX file `deimv2_dinov3_s_wholebody49_boxes_only.onnx`
(DEIMv2-Wholebody49, entry 488 of the PINTO model zoo), it also records in which frames a rescuer is
detected. Both measurements are optional: without them MONITOR runs on the model's answers and the
speech alone.

```python
from livecpr.monitor import Evidence, Monitor

monitor = Monitor(data.rubric)
prediction = monitor.verify(Evidence(sid, times, predicates, judgements, motion, visibility, speech, frame_rate))
```

MONITOR calibrates a model's answers against the answers on the streams it has processed before, so
the streams of a collection are passed in a fixed order; `livecpr predict --monitor` does this.

## Repository layout

| Path | Content |
|---|---|
| `livecpr/data/` | Recordings, annotations, rubric, download |
| `livecpr/evaluation/` | Ground truth of a stream, decision rule, metrics, prediction files |
| `livecpr/models/` | The two queries, the model interface, the stream runner |
| `livecpr/monitor/` | Temporal logic, procedure-state tracker, evidence and calibration, the rubric programs |
| `livecpr/perception/` | Body motion and visibility measured on video |
| `livecpr/pipeline.py`, `livecpr/cli.py` | The steps above as functions and commands |
| `configs/default.yaml` | Default settings |
| `examples/`, `tests/` | A worked example and unit tests |

## Acknowledgements

We thank **Mianyang Hospital of TCM** and **Guangdong Medical University**, where the hospital recordings of LiveCPR were collected, and the instructors, physicians, and course participants who took part in them.

The project is funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – SFB1574 – 471687386. This work was supported in part by the SmartAge project sponsored by the Carl Zeiss Stiftung (P2019-01-003; 2021–2026). The authors gratefully acknowledge the computing time provided on the high-performance computer HoreKa by the National High-Performance Computing Center at KIT (NHR@KIT). This center is jointly supported by the Federal Ministry of Education and Research and the Ministry of Science, Research and the Arts of Baden-Württemberg, as part of the National High-Performance Computing (NHR) joint funding program (https://www.nhr-verein.de/en/our-partners). HoreKa is partly funded by the German Research Foundation (DFG).

LiveCPR includes annotations of the CPR takes of [Ego-Exo4D](https://ego-exo4d-data.org/). The measurements of MONITOR use RTMPose through [rtmlib](https://github.com/Tau-J/rtmlib), a DEIMv2 detector, and the Farnebäck optical flow of OpenCV.

## Citation

```bibtex
@article{wen2026livecpr,
  title   = {LiveCPR: A Benchmark and a Runtime Verifier for Time-Critical Proactive Mistake Correction},
  author  = {Wen, Di and Fu, Jia and Xiang, Sike and Guo, Wenhao and Zheng, Junwei and Chen, Yufan and Liu, Ruiping and Wu, Chengzhi and Teng, Fei and Qu, Ziwen and Liao, Rijun and Atapour-Abarghouei, Amir and Paudel, Danda Pani and Yang, Kailun and Peng, Kunyu},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The dataset is released under
CC BY-NC-SA 4.0; Ego-Exo4D and the public source videos are subject to their own terms. LiveCPR is
intended for research. It is not a medical device.
