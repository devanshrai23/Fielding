# Performance-Aware Adaptation Gating for Clustered Federated Learning under Data Drift

Repository: https://github.com/devanshrai23/Fielding · Paper: [`paper/main.pdf`](paper/main.pdf)

Devansh Rai, Prince Raj and Rishit Balaji, Department of Information Technology,
IIIT Allahabad. Supervised by Prof. Manish Kumar.

This repository extends [FIELDING](https://github.com/SophiaLi06/FIELDING)
(clustered federated learning under data drift, AISTATS 2026), which is built
on [FedScale](https://fedscale.ai/). FIELDING migrates drifted clients and
selectively re-clusters whenever a client's label distribution changes. We add
a **performance-aware adaptation gate**: an adaptation runs only when the
drifted clients' evaluation accuracy has actually declined.

## Results

From the paper (single runs; see `paper/main.pdf` for details and limitations).

| Cityscapes, round 100 | Ungated FIELDING | With gate (impact + smoothing) |
| --- | --- | --- |
| Final macro accuracy | 71.11% | 71.12% |
| Best macro accuracy | 75.84% | 76.29% |
| Mean accuracy over rounds | 71.59% | 71.02% |
| Client migrations | 1,519 | 0 |

On FMoW, smoothing (W = 3) reduced adaptation approvals from 52 to 13 out of
249 gate checks by filtering transient accuracy drops.

## What this project adds

| Component | Where | What it does |
| --- | --- | --- |
| Model-impact gate | `fedscale/cloud/client_manager.py` (`_check_model_impact`) | Adapt only if the mean rectified evaluation-accuracy drop of the drifted clients is at least `model_impact_threshold` (default 0.05, i.e. 5 percentage points) |
| Adjacent-window smoothing | same function | Compare the mean of the last `W` evaluations with the previous `W` (`model_impact_smoothing_window`, default 3); fall back to the single-step drop until `2W` readings exist |
| Deferred-drift lifecycle | `client_manager.py` | Rejected drift stays pending and is re-checked when a fresh evaluation arrives; repeated calls reuse the cached decision |
| Client validation | `client_manager.py` (`_prepare_active_distributions`), `client_clustering.py` | Removes zero-sample clients from clusters and pending drift; raises on malformed label counts |
| Evaluation history | `fedscale/cloud/aggregation/aggregator.py` | Records each client's accuracy on its assigned model by round, and logs a gate summary |
| Auxo adapter | `fedscale/cloud/auxo/` | Upstream Auxo reward-table clustering, gated by the same check once more than one cohort exists |
| Configuration fixes | `fedscale/cloud/config_parser.py`, `aggregator.py` | `False` in a YAML config really disables a gate (strict boolean parsing); `sample_seed` reaches the client sampler |

When no drifted client has accuracy history yet, or a cluster becomes empty,
the original FIELDING behaviour is used. Design notes are in
[`GATING_VALIDATION.md`](GATING_VALIDATION.md).

## Installation

Follow the FedScale-based setup (Linux or macOS with
[Anaconda](https://www.anaconda.com/download)):

```bash
# Use ~/.bash_profile instead of ~/.bashrc on macOS
FEDSCALE_HOME=$(pwd)
echo export FEDSCALE_HOME=$(pwd) >> ~/.bashrc
echo alias fedscale='bash $FEDSCALE_HOME/fedscale.sh' >> ~/.bashrc
conda init bash
. ~/.bashrc

conda env create -f environment.yml
conda activate fedscale_open
pip install -e .
pip install pyclustering
pip install numpy==1.23.5
```

A CUDA-capable GPU with [CUDA 10.2](https://developer.nvidia.com/cuda-downloads)
or later is required for training. For offline runs with a pretrained ResNet-18
(`pretrained: True`, used by the FMoW configs), copy the bundled weights to the
model cache:

```bash
mkdir -p ~/.torch/models && cp pretrained_models/resnet18-0896-77a56f15.pth ~/.torch/models/
```

## Preparing datasets

### Access Device info
Download the `device_info.zip` from our [asset Google Drive](https://drive.google.com/drive/folders/1KzyvdQzZh2ruRNv9X3vwnbG0v8x_OGWT?usp=sharing) and place the extracted `device_info` folder under `$FEDSCALE_HOME/benchmark/dataset/data/`.

### Access trained models for getting embeddings or gradients as client representations

Download the `checkpoint` folder from our [asset Google Drive](https://drive.google.com/drive/folders/1KzyvdQzZh2ruRNv9X3vwnbG0v8x_OGWT?usp=sharing) and place it under `workspace`.

### Download datasets
#### Functional Map of the World (fMoW) Dataset
##### Download the prepared dataset
Download the `fMoW_data.zip` from our [asset Google Drive](https://drive.google.com/drive/folders/1KzyvdQzZh2ruRNv9X3vwnbG0v8x_OGWT?usp=sharing).
##### Alternatively, you can start from scratch
The original dataset repo is at [Functional Map of the World (fMoW) Dataset](https://github.com/fMoW/dataset). 
```
cd [path_to_your_preferred_dataset_directory (by default it would be "/data")]
aws s3 cp s3://spacenet-dataset/Hosted-Datasets/fmow/fmow-rgb/manifest.json.bz2 ./
bzip2 -dk manifest.json.bz2
aws s3 cp s3://spacenet-dataset/Hosted-Datasets/fmow/fmow-rgb/ . --recursive
```
See the original repo [AWS section](https://github.com/fMoW/dataset?tab=readme-ov-file#aws) for more details. Please make sure that you downloaded `fMoW-rgb`.

Download `country_or_zone_samples_in_2015-2018.json` from our [asset Google Drive](https://drive.google.com/drive/folders/1KzyvdQzZh2ruRNv9X3vwnbG0v8x_OGWT?usp=sharing) into `workspace/scripts/data_prepare`. Then use the following commands to preprocess
```
cd workspace/scripts/data_prepare
python3 prepare_fmow_datasets.py
```

#### Cityscapes
Download the Cityscapes dataset using the instructions on the [website](https://www.cityscapes-dataset.com/) and extract the `leftImg8bit` subdirectories from `leftImg8bit_trainvaltest.zip` into `benchmark/dataset/data/cityscape` (If you prefer extracting the raw data to a different directory, please update `prepare_cityscape_datasets.py` and `benchmark/configs/cityscape/cityscape.yml`accordingly).

After downloading the raw data, use the following commands to preprocess
```
cd workspace/scripts/data_prepare
python3 prepare_cityscape_datasets.py
```
#### Waymo Open
Download the [Ekya](https://github.com/edge-video-services/ekya) preprocessed Waymo dataset (waymo_classification_images.tar) from [here](https://drive.google.com/drive/u/1/folders/1dJjnrHfV86eYB4nuMFrNU_kPUzzSknXb) and extract into `$FEDSCALE_HOME/benchmark/dataset/data/waymo_classified` (If you prefer extracting the data to a different directory, please update `benchmark/configs/waymo_classified/waymo_classified.yml` accordingly).
```
cd benchmark/dataset/data
gdown https://drive.google.com/uc?id=1jAI25zLO_H4UwKFR72gejX7AR1-_NczV
tar -xf waymo_classification_images.tar -C waymo_classified
cd waymo_classified
mv waymo_classification_images/* .
```

#### Open Images
Download the data directly from [FedScale Datasets](https://fedscale.ai/docs/dataset) with the following command
```
cd benchmark/dataset
bash download.sh download open_images
```

### A note on setting the `data_dir` field in config files
By default, this should just be `$FEDSCALE_HOME/benchmark/dataset/data/[fmow|cityscape|openImg|waymo_classified]`. 

For Cityscapes, Open Images,and Waymo Open, if you prefer storing the datasets under a different `data_dir`, please also move the `client_data_mapping` folder under your choice of `data_dir`.

For FMoW, there is no need to touch the `data_dir` field. If your prepared images are not in `<data_dir>/train_cropped`, update the two `img_root` arguments in the FMoW branch of `fedscale/cloud/fllibs.py` to the `output_dir` you used in `prepare_fmow_datasets.py`.


## Running experiments

From the repository root, start one job at a time:

```bash
bash fedscale.sh driver start benchmark/configs/cityscape/cityscape.yml
```

| Config | Setting |
| --- | --- |
| `benchmark/configs/cityscape/cityscape.yml` | Cityscapes, ungated FIELDING baseline |
| `benchmark/configs/cityscape/cityscape_smoothing.yml` | Cityscapes, impact gate + smoothing |
| `benchmark/configs/fmow/fmow.yml` | FMoW, ungated baseline (2001 rounds) |
| `benchmark/configs/fmow/fmow_fast.yml` | FMoW, reduced-scale ungated baseline (500 rounds) |
| `benchmark/configs/fmow/fmow_proposed_200.yml` | FMoW 200 rounds, impact gate + smoothing |
| `benchmark/configs/fmow/fmow_proposed_smoke.yml` | FMoW smoke test, impact gate without smoothing |
| `benchmark/configs/auxo/fmow_{baseline,impact,smoothing}.yml` | Auxo adapter variants (see `fedscale/cloud/auxo/README.md`) |

To enable the gate in another config, add:

```yaml
- model_impact_aware_reclustering: True
- model_impact_threshold: 0.05
- model_impact_smoothing: True
- model_impact_smoothing_window: 3
```

Logs are written to `<log_path>/logs/<job_name>/<time_stamp>/aggregator/log`.
Each gate decision is logged as a `MODEL_IMPACT_CHECK` line, and a summary is
printed at the end of the run.

### Parameter sweep

```bash
bash scripts/run_cityscape_sweep.sh
```

Generates and runs Cityscapes configs for thresholds {0.02, 0.05, 0.10},
windows {2, 3, 5} and seeds {233, 1, 2} plus an ungated baseline per seed
(30 runs, one after another), then writes
`benchmark/cityscape_sweep/sweep_summary.md` with accuracy (mean ± std over
seeds), migrations and global re-clusterings parsed from the real logs. The
pieces are `scripts/generate_cityscape_sweep.py` and
`scripts/summarize_sweep.py`. `scripts/generate_fmow_configs.py` writes matched
FMoW baseline, impact and smoothing configs.

## Tests

```bash
bash tests/run_all.sh
```

Runs 21 regression tests: the gate (5), active-client handling (8), the Auxo
adapter (4) and the sweep tooling (4). They need numpy, scipy, scikit-learn and
PyYAML, but no GPU or PyTorch.

## Repository structure

```
fedscale/                   FedScale and FIELDING source
  cloud/client_manager.py   clustering state, drift handling, adaptation gate
  cloud/aggregation/        aggregator (scheduling, aggregation, evaluation history)
  cloud/auxo/               Auxo adapter and vendored Auxo clustering code
  dataloaders/              dataset loaders and transforms
benchmark/
  configs/                  experiment configs (cityscape, fmow, auxo, ...)
  dataset/                  client data mappings and download script
workspace/
  records/                  client availability and distribution records
  scripts/data_prepare/     FMoW and Cityscapes preprocessing
scripts/                    sweep and config-generation tools
tests/                      regression tests and run_all.sh
paper/                      IEEE paper (main.tex, main.pdf, figures/)
pretrained_models/          ResNet-18 weights for offline runs
docker/                     job driver and container setup
```

## References

### FIELDING: Clustered Federated Learning with Data Drift
```
@inproceedings{li2026fielding,
    author={Minghao Li and Dmitrii Avdiukhin and Rana Shahout and Nikita Ivkin and Vladimir Braverman and Minlan Yu},
    title={{FIELDING}: Clustered Federated Learning with Data Drift},
    booktitle={Proceedings of the 29th International Conference on Artificial Intelligence and Statistics (AISTATS)},
    series={PMLR},
    volume={300},
    pages={811--819},
    year={2026}
}
```
### Ekya: Continuous Learning of Video Analytics Models on Edge Compute Servers
```
@inproceedings {276952,
    author={Romil Bhardwaj and Zhengxu Xia and Ganesh Ananthanarayanan and Junchen Jiang and Yuanchao Shu and Nikolaos Karianakis and Kevin Hsieh and Paramvir Bahl and Ion Stoica}
    title = {{Ekya: Continuous Learning of Video Analytics Models on Edge Compute Servers}},
    booktitle = {USENIX Symposium on Networked Systems Design and Implementation (NSDI 22)},
    year = {2022},
    address = {Renton, WA},
    url = {https://www.usenix.org/conference/nsdi22/presentation/bhardwaj},
    publisher = {USENIX Association},
    month = apr,
}
```
### FedScale: Benchmarking Model and System Performance of Federated Learning at Scale
```
@inproceedings{fedscale-icml22,
    title={FedScale: Benchmarking Model and System Performance of Federated Learning at Scale},
    author={Fan Lai and Yinwei Dai and Sanjay S. Singapuram and Jiachen Liu and Xiangfeng Zhu and Harsha V. Madhyastha and Mosharaf Chowdhury},
    booktitle={International Conference on Machine Learning (ICML)},
    year={2022}
}
```
