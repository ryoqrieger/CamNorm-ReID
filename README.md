# CamNorm-ReID

Camera-normalised person re-identification with pose-diverse frames.

## What it does

You get a short video clip of a person from one camera. The model has to find the same person among 150 clips from the other camera. That is video person re-ID.

The catch: each camera has its own look (light, colour, angle), and models quietly learn that look instead of the person. The idea here is to remove that camera bias by taking out each camera's mean and spread, measured on training people only. Then the model is built around that.

The full model uses:
- pose: picks frames where the person looks different, so the clip is not four copies of the same step
- V-JEPA 2: a video model that reads the frames in time order
- CLIP: an image model that reads the same frames
- a world-model loss: the model has to predict the second half of a clip from the first half
- camera normalisation

Two frame settings:
- **A**: four pose-diverse frames
- **B**: those four plus four evenly spaced frames

## Data and protocol

- iLIDS-VID: 300 people, 2 cameras, 600 clips, 42,459 frames, crops of 128x64
- 10 random splits (seed 0), each with 150 train and 150 test people
- Rank-1 and mAP, camera 1 to 2 and 2 to 1 averaged
- Clean results use splits 1 to 9. Split 0 is not used.

## Results

Main result, splits 1 to 9, Rank-1 / mAP:

| Model | Frames A | Frames B |
|---|---|---|
| CLIP only | 91.2 / 94.7 | 93.5 / 96.2 |
| Full model | 91.6 / 94.9 | 93.4 / 96.1 |

Ablations, splits 1 to 3, Rank-1 / mAP:

| Model | Frames A | Frames B |
|---|---|---|
| Full model | 91.6 / 94.9 | 92.8 / 95.6 |
| CLIP only | 90.7 / 94.5 | 92.3 / 95.3 |
| No camera norm | 90.2 / 93.9 | 92.0 / 95.0 |
| No pose | 91.6 / 94.9 | 93.1 / 95.7 |
| No world model | 91.0 / 94.4 | 92.1 / 95.1 |
| No V-JEPA 2 | 91.3 / 94.7 | 93.3 / 95.8 |
| No CLIP | 67.8 / 77.7 | 75.0 / 82.8 |

Learning curve, split 1, Rank-1 with 50 / 100 / 150 training people:

| Model | 50 | 100 | 150 |
|---|---|---|---|
| CLIP only, A | 81.7 | 89.7 | 91.7 |
| CLIP only, B | 88.7 | 92.0 | 91.7 |
| Full model, A | 78.7 | 87.0 | 90.3 |
| Full model, B | 83.3 | 91.7 | 93.7 |

## The honest reading

- **CLIP does the heavy lifting.** Take it out and Rank-1 drops by 24 points (A) or 18 points (B).
- **The full model ties CLIP only.** Over nine splits, full B vs CLIP B is 93.4 vs 93.5, a gap of -0.1 with a spread of about 1.4. Full A beats CLIP A by 0.4, which is also inside the noise.
- **Pose and V-JEPA 2 add nothing we can measure.** Removing either one changes Rank-1 by less than the noise.
- **Camera norm and the world-model loss might help a little.** Removing them costs 0.6 to 1.3 points, but the spreads are up to 2.9, so we cannot call it proven. Without camera norm the world-model loss collapses to about 0.01, so that task is probably too easy there.
- **More frames help.** Eight frames beat four by about 2 points for CLIP and by a lot for the non-CLIP part (67.8 to 75.0).
- **The models are data-limited.** Scores keep climbing from 50 to 150 people, and the full model needs more data than CLIP only to catch up. One split is about plus or minus 2 points of noise, so the 150-person point for full B on split 1 is partly a lucky split.
- **The errors are lookalikes.** In the demo, the wrong top answers are almost always people in similar clothes or with a similar bag.

## Pipeline

| Notebook | What it does |
|---|---|
| `Part1a_Main` | Pose and frame selection, an untrained V-JEPA 2 check, and the four models on splits 1 to 5. Writes the code files in `code/`. |
| `Part1b_Main` | Splits 6 to 9, then the main result over splits 1 to 9 and a camera-normalisation comparison. |
| `Part2a_Ablations` | Ablations with frames A, splits 1 to 3. |
| `Part2b_Ablations` | Ablations with frames B, splits 1 and 2. |
| `Part2c_Ablations` | Ablations with frames B, split 3, then the final ablation tables and figure. |
| `Part3_Curve_Summary` | Learning curve (50, 100, 150 people) and the summary file. |
| `Part4_Demo` | CPU demo: pick a test person and compare the four models' top answers. |

## Folder layout

```
CamNorm_ReID/
  code/        cnreid.py, cnpose.py, cnfull.py, cnclip.py
  features/    pose.npz, sel_diverse.npy, clips.npz, emb/
  models/      trained weights and checkpoints
  results/     main_summary.json, ablation_A.json, ablation_B.json,
               ablation_summary.json, learning_curve.json, SUMMARY.json
  figures/     ablation_rank1.png, learning_curve.png, demo pictures
  raw/         the iLIDS-VID archive
```