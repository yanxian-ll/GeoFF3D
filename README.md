# GeoFF3D: Coordinate-Anchored Feed-Forward Reconstruction for Large-Scale UAV Mapping

[[arXiv Paper](https://arxiv.org/abs/2608.28288)]

![GeoFF3D SLRF qualitative results](assets/images/geoff3d_slrf_qualitative_result.png)

GeoFF3D is a scalable feed-forward framework for large-scale UAV 3D reconstruction. It predicts camera poses and dense geometry directly in a gravity-aligned, Z-up metric frame by anchoring reconstruction to georeferenced camera translations and optional geometric priors. Its Spatial Large-scale Reconstruction Framework (SLRF) partitions images into overlapping spatial chunks, propagates shared-view priors, and hierarchically aggregates local reconstructions.

## Installation

The tested environment uses Python 3.12, PyTorch 2.5.0, and CUDA 12.1 wheels.
The commands below intentionally pin the CUDA-dependent packages to the same
versions as the verified MapAnything environment.

```bash
git clone https://github.com/yanxian-ll/GeoFF3D.git
cd GeoFF3D

# Create and activate the environment.
conda create -n geoff3d python=3.12 -y
conda activate geoff3d

# Build and packaging tools.
conda install -y -c conda-forge git ninja cmake
python -m pip install -U pip setuptools wheel packaging psutil ninja

# Verified PyTorch/CUDA combination.
python -m pip install \
  torch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter==2.1.2 \
  -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
python -m pip install --no-cache-dir \
  --index-url https://download.pytorch.org/whl/cu121 \
  xformers==0.0.28.post2
python -m pip install torch-cluster \
  -f https://data.pyg.org/whl/torch-2.5.0+cu121.html

# Install GeoFF3D and the remaining Python dependencies. The package metadata
# pins torch, torchvision, and xformers, so this keeps the versions above.
pip install -e .
```

Optional development tools can be installed after the main package:

```bash
pip install pre-commit pytest pytest-cov ruff
pre-commit install
```

Place pretrained weights under `checkpoints/`. The default Pi3X path is `checkpoints/pi3x`; override it with `PI3X_BASE_MODEL` if needed.

Configure the data and output paths:

```bash
export DATA_ROOT=/path/to/data
export METADATA_ROOT=/path/to/metadata
export EXPERIMENTS_ROOT=/path/to/experiments
```

Dataset configurations are located in `configs/dataset/`.

## Training

The argument is the number of GPUs.

```bash
# GeoFF3D
bash bash_scripts/train/geoff3d_stage1.sh 2
bash bash_scripts/train/geoff3d_stage2.sh 2

# Baselines
bash bash_scripts/train/pi3_finetuning.sh 2
bash bash_scripts/train/pi3x_finetuning.sh 2
bash bash_scripts/train/vggt_finetuning.sh 2
bash bash_scripts/train/vggt_omega.sh 2
```

Stage 2 loads the default Stage 1 output automatically. To use another checkpoint:

```bash
STAGE1_CHECKPOINT=/path/to/checkpoint-last.pth \
bash bash_scripts/train/geoff3d_stage2.sh 2
```

## Large-scene reconstruction

Each launcher reconstructs one scene directly with `scripts/run_slrf.py`:

```bash
bash bash_scripts/run_slrf/geoff3d.sh \
  /path/to/scene \
  /path/to/output
```

Available scripts:

```text
geoff3d.sh
pi3x.sh
vggt.sh
vggt_omega.sh
```

To avoid GT-depth footprints, set
`FOOTPRINT_ESTIMATION=sequential` on any method script. A preliminary
pass sorts the inputs into non-overlapping sequential chunks and merges a tail
smaller than 8 images into the previous chunk. Its aligned predictions provide
the footprints for the normal spatial chunking pass. GeoFF3D uses
`scale_yaw_translation`; Pi3X, VGGT, and VGGT-Omega use `sim3`.

Each script uses its matching checkpoint by default. A custom checkpoint and
additional Hydra overrides can be supplied with:

```bash
CHECKPOINT=/path/to/checkpoint-best.pth \
bash bash_scripts/run_slrf/geoff3d.sh \
  /path/to/scene \
  /path/to/output \
  max_chunk_size=24
```

## Benchmarking

The private reproducibility workspace under `benchmarking/` contains unified runners
for our SLRF methods, streaming and optimization-based baselines, ablations, and
efficiency/scalability experiments. Dataset, checkpoint, and method paths are configured
in the YAML file beside each runner. Results are written to
`experiments/benchmarking/`.

```bash
# SLRF methods: GeoFF3D, Pi3X + SLRF, VGGT + SLRF, and VGGT-Omega + SLRF.
python benchmarking/bash_scripts/ours/run_all.py
# Streaming baselines: LingBot-Map, STream3R, StreamVGGT, and TTT3R.
bash benchmarking/bash_scripts/stream/run_all.sh
# Optimization baselines: VGGT-Long, VGGT-SLAM 2.0, and VGGT-SLAM (Sim3 / SL4).
bash benchmarking/bash_scripts/optim/run_all.sh
# GeoFF3D ablations: partitioning, alignment, propagation, training stage, pose priors,
# and chunk size; also includes the image-only COLMAP dense baseline.
bash benchmarking/bash_scripts/ablation/run_all.sh
# Efficiency/scalability: GeoFF3D, VGGT-SLAM 2.0, and LingBot-Map.
bash benchmarking/bash_scripts/efficiency_scalability/run_all.sh
```

See [benchmarking/README.md](benchmarking/README.md) for input formats, configuration,
outputs, checkpoints, and result statistics.

## Extended reconstruction and evaluation

SLRF now exposes `pi3x_prior_mode=enabled` (default) to explicitly activate Pi3X
conditioning gates; use `legacy` to reproduce historical task gates. Propagated
Pi3X depth follows the aligned pose scale. `inference_seed=0` controls per-chunk
sampling, and `footprint_axes=xy` fixes footprint partitioning to horizontal axes.
Pi3X additionally supports `align=orientation_scale_yaw_translation` with
`pose_prior=input`.

Optional experiments (configure scene/checkpoint paths in their YAML files):

```bash
# Footprint-source comparison: GeoFF3D, Pi3X, and VGGT; print commands only.
bash benchmarking/bash_scripts/footprint/run_all.sh --dry-run
# Predictor x alignment: Pi3X / GeoFF3D with Sim3 / gravity-aligned backends; print commands only.
bash benchmarking/bash_scripts/crossed/run_all.sh --dry-run
# GeoFF3D prior robustness: synthetic noise, bias, drift, and missing priors; print commands only.
bash benchmarking/bash_scripts/prior_robustness/run_all.sh --dry-run
```

See the experiment READMEs for footprint-source comparison, crossed alignment,
raw-world evaluation, and synthetic prior noise, bias, drift and missing data:
[footprint](benchmarking/bash_scripts/footprint/README.md),
[crossed](benchmarking/bash_scripts/crossed/README.md),
[raw world](benchmarking/bash_scripts/raw_world/README.md),
[prior robustness](benchmarking/bash_scripts/prior_robustness/README.md).
Robustness mode is opt-in; historical pose perturbation remains available.
Runs also export footprint timing and reconstruction resource statistics.

Independent dense N-view model evaluation is documented in
[model_benchmarking/bash_scripts/README.md](model_benchmarking/bash_scripts/README.md).
It supports the existing GeoFF3D, Pi3 and VGGT models without changing the
original Torch/xFormers dependencies.

## Acknowledgements

This project is developed primarily upon [MapAnything](https://github.com/facebookresearch/map-anything). We sincerely thank its authors for releasing their excellent work. We also thank the authors of [Pi3](https://github.com/yyfz/Pi3), [VGGT](https://github.com/facebookresearch/vggt), and the related open-source projects used by this repository.

## License

See [LICENSE](LICENSE).

## Citation

If this repository is useful to your research, please cite the [GeoFF3D paper](https://arxiv.org/abs/2608.28288):

```bibtex
@misc{yang2026geoff3dcoordinateanchoredfeedforwardreconstruction,
  title={GeoFF3D: Coordinate-Anchored Feed-Forward Reconstruction for Large-Scale UAV Mapping},
  author={Xiang Yang and Yongli Wang and Yunsheng Zhang},
  year={2026},
  eprint={2608.28288},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2608.28288},
}
```
