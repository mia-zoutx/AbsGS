# README_IMPROVEMENT

## 1. Project Overview

This repository is based on the original AbsGS codebase and contains my improvement branch for the SLAM Technology final project. The project focuses on 3D Gaussian Splatting (3DGS) reproduction and method-level improvement.

The reproduced baseline is **AbsGS**, and the proposed improvement is referred to as **ZoneGaussian** in the report. The main goal of the improvement is to make local Gaussian densification more spatially focused by introducing matched-view-guided spatial zones.

The experiments in the report are conducted on two scenes:

- `drjohnson`: a real indoor scene from the Deep Blending dataset;
- `lego`: a synthetic object-centric scene with clear geometric structures.

The compared methods are:

- **AbsGS Baseline**: reproduced original AbsGS method;
- **Ablation (w/o Localized Reset)**: zone-guided densification without localized reset;
- **ZoneGaussian (Ours)**: zone-guided densification with localized reset.

---

## 2. Description of the Improvement

The original AbsGS improves 3D Gaussian Splatting by using homodirectional view-space positional gradients to reduce gradient collision during densification. However, its densification process is still mainly driven by gradient-based signals and does not explicitly constrain where local Gaussian updates should be encouraged in 3D space.

To address this limitation, the proposed ZoneGaussian improvement introduces a matched-view-guided local densification strategy. The main steps are:

1. Render the current training view using the current Gaussian model.
2. Compute a rendering error map between the rendered image and the ground-truth image.
3. Use neighboring-view feature matching to associate high-error regions across views.
4. Use the matched-view information to define local 3D spatial zones.
5. Encourage Gaussian densification inside these selected zones.
6. Apply localized opacity reset inside the selected zones in the full version.

The ablation version keeps the zone-guided densification strategy unchanged but disables the localized reset module. This allows the contribution of localized reset to be evaluated separately.

In the experimental results, ZoneGaussian significantly improves the synthetic `lego` scene, while its improvement on the real indoor `drjohnson` scene is limited. This suggests that the proposed method works better when cross-view matching is reliable and the high-error regions mainly correspond to missing local geometry.

---

## 3. Reproduction and Training Commands

The following commands use placeholder paths. Please replace them with the actual dataset path and output path on your machine.

### 3.1 Baseline AbsGS Training

```bash
python train.py --source_path <DATASET_PATH>/<SCENE_NAME> --model_path <OUTPUT_ROOT>/<SCENE_NAME>_baseline --eval
```

Example:

```bash
python train.py --source_path ~/autodl-tmp/data/lego --model_path ~/autodl-tmp/output/lego_baseline --eval
```

### 3.2 ZoneGaussian Improvement Training

Run the following command on the `improvement` branch:

```bash
python train.py --source_path <DATASET_PATH>/<SCENE_NAME> --model_path <OUTPUT_ROOT>/<SCENE_NAME>_zonegaussian --eval
```

Example:

```bash
python train.py --source_path ~/autodl-tmp/data/lego --model_path ~/autodl-tmp/output/lego_zonegaussian --eval
```

### 3.3 Ablation Training

The ablation version disables the localized reset module while keeping zone-guided densification unchanged.

```bash
python train.py --source_path <DATASET_PATH>/<SCENE_NAME> --model_path <OUTPUT_ROOT>/<SCENE_NAME>_ablation --eval
```

Example:

```bash
python train.py --source_path ~/autodl-tmp/data/lego --model_path ~/autodl-tmp/output/lego_ablation --eval
```

---

## 4. Rendering and Evaluation Commands

After training, use the following commands to render the test views and compute quantitative metrics.

### 4.1 Rendering

```bash
python render.py --source_path <DATASET_PATH>/<SCENE_NAME> --model_path <OUTPUT_ROOT>/<SCENE_NAME>_<METHOD_NAME> --eval
```

Example:

```bash
python render.py --source_path ~/autodl-tmp/data/lego --model_path ~/autodl-tmp/output/lego_zonegaussian --eval
```

### 4.2 Metric Evaluation

```bash
python metrics.py --model_path <OUTPUT_ROOT>/<SCENE_NAME>_<METHOD_NAME>
```

Example:

```bash
python metrics.py --model_path ~/autodl-tmp/output/lego_zonegaussian
```

The metric script reports:

- PSNR
- SSIM
- LPIPS

The results are saved in:

```text
<OUTPUT_ROOT>/<SCENE_NAME>_<METHOD_NAME>/results.json
```

---

## 5. Environment Configuration

### 5.1 Hardware Requirements

Recommended hardware:

- GPU: NVIDIA RTX 2080 Ti or higher
- GPU memory: at least 11 GB
- System memory: at least 32 GB

The experiments in the report were run on rented AutoDL cloud GPU instances. Since different runs may use different available GPU types, wall-clock training time is used only as an auxiliary reference rather than a strict efficiency comparison metric.

### 5.2 Software Environment

Recommended software environment:

- Operating system: Ubuntu 20.04 or Ubuntu 22.04
- Python: 3.8-3.10
- CUDA: 11.6 or 11.8
- PyTorch: 1.12.0 or 2.0.0+
- Other dependencies: see `environment.yml`

To create the environment:

```bash
conda env create -f environment.yml
conda activate <ENV_NAME>
```

If some packages are missing, they can be installed manually according to the error messages during training or evaluation.

---

## 6. Experimental Log and Output Location

During training, all outputs are saved under the directory specified by `--model_path`.

A typical output directory contains:

```text
<MODEL_PATH>/
├── cfg_args
├── cameras.json
├── input.ply
├── point_cloud/
├── train/
├── test/
├── results.json
└── events.out.tfevents.*
```

Important output files include:

- `results.json`: quantitative evaluation results;
- `point_cloud/iteration_30000/point_cloud.ply`: final optimized Gaussian point cloud;
- `test/ours_30000/renders/`: rendered test images;
- `test/ours_30000/gt/`: corresponding ground-truth images.

For the experiments reported in the paper, the result directories follow this structure:

```text
<OUTPUT_ROOT>/drjohnson_baseline/
<OUTPUT_ROOT>/drjohnson_ablation/
<OUTPUT_ROOT>/drjohnson_zonegaussian/

<OUTPUT_ROOT>/lego_baseline/
<OUTPUT_ROOT>/lego_ablation/
<OUTPUT_ROOT>/lego_zonegaussian/
```

Large output files such as checkpoints, rendered images, and point clouds are not necessarily included in the GitHub repository. They can be regenerated using the commands above.

---

## 7. Branch Information

The required improvement branch is:

```text
improvement
```

This branch contains the method-level modification for ZoneGaussian. The main modification is the introduction of matched-view-guided local spatial zones for Gaussian densification. The ablation experiment removes localized reset while preserving the zone-guided densification strategy.

---

## 8. Notes

- The baseline reproduction is compared with the original AbsGS result on the Dr Johnson scene.
- The lego scene is not directly compared with the original AbsGS paper because the original paper does not report a corresponding per-scene lego result.
- The proposed method shows strong improvement on lego but limited improvement on Dr Johnson.
- The qualitative examples in the report include both successful and limited cases to avoid cherry-picking.
