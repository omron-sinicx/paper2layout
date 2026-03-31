# Paper2Layout
This repository contains the implementation of our Retrieval-Augmented Poster Layout Generation framework, introduced in the following paper:

**SciPostGen: Bridging the Gap between Scientific Papers and Poster Layouts**, Shun Inadumi, Shohei Tanaka, Tosho Hirasawa, Atsushi Hashimoto, Koichiro Yoshino and Yoshitaka Ushiku.

[![arXiv](https://img.shields.io/badge/arXiv-2505.11726-b31b1b.svg)](https://arxiv.org/abs/2511.22490)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://omron-sinicx.github.io/paper2layout/)

## Requirements
- Docker (tested with: Docker version 24.0.5, build ced0996)
- NVIDIA Container Toolkit
- SciPostGen dataset
    - Please follow the setup instructions in [this repository](https://github.com/omron-sinicx/scipostgen_dataset_construction).
    - Throughout the code, we assume that the dataset is placed under `datasets/scipostgen/`.

## Setup Environment
1. Set environment variables:
```bash
export OPENAI_API_KEY="your_api_key"
export OPENAI_ORGANIZATION_ID="your_organization_id"
export DATASET_ROOT=path/to/datasets
source ~/.bashrc
```

2. Build and start the Docker container:
```bash
docker compose up --build
docker attach <CONTAINER_ID>
```
> [!TIP]
> If you install the *Dev Containers* extension, you can work directly inside the container using VSCode: `Ctrl+Shift+P` → **Dev Containers: Attach to Running Container...** → select **paper2layout**.

3. Set up the Python environment:
```bash
uv sync
source .venv/bin/activate
```
> [!TIP]
> When you modify files under `src/paper2layout`, please reinstall the package: `uv pip install -e . --link-mode=copy`

## Retrieve-Augmented Poster Layout Generation
### Training Layout Retriever
Before training, you need to generate the layout images used by the retriever.
```bash
wandb login
python scripts/preprocess/make_layout_images.py
```
Then, train the dual encoder with contrastive learning:
```bash
# Single GPU training (tested on A100)
python scripts/train/encoder_contrastive.py -cn contrastive total_batch_size=16
# Multi-GPU training (example: 4 GPUs)
torchrun --nproc_per_node=4 scripts/train/encoder_contrastive.py -cn contrastive
```

### Run Layout Retriever
First, generate paper and layout embeddings using the **SciPostGen train split**.  
These embeddings will serve as the Poster Layout Database for retrieval.
```bash
python scripts/preprocess/make_embeddings.py \
    --output-root path/to/embeddings \
    --encoder-path path/to/model.pt
```
Next, retrieve layouts for the SciPostGen test (or dev) split using the paper embeddings.
The following script runs retrieval with automatic setting:
```bash
python scripts/predict/retrieve_auto.py \
    --output-root path/to/layout_dir \
    --vector-store-dir path/to/embeddings \
    --encoder-path path/to/model.pt
```

### Run Layout Generator
Following scripts generate poster layouts using the Layout Generator guided by automatically retrieved layouts and paper structures.
The generator uses **gpt-5-mini** with a **3-shot** prompting setup.

There are two ways to run the Layout Generator:  
(1) sequential inference, or  
(2) batch inference using the OpenAI Batch API.

1. **Sequential inference**
```bash
python scripts/predict/run_layoutprompter_single.py \
    --layout-root path/to/layout_dir \
    --task gen_text_type \
    --num-k 3
```

2. **Batch inference**
- Generate the Batch API input file (`batch_input.jsonl`).
Running this script will create an experiment directory named `gpt-5-mini_3-shot_all-examples`
```bash
python scripts/preprocess/make_layoutprompter_batches.py \
    --layout-root path/to/layout_dir \
    --task gen_text_type \
    --num-k 3
```
- Submit the batch to the OpenAI API and wait for completion.
We recommend running this inside a persistent session such as screen.
```bash
screen -S sample-screen
bash scripts/predict/run_batch.sh \
    path/to/layout_dir/gpt-5-mini_3-shot_all-examples/batches
```

- Process the returned Batch API output file (`batch_output.jsonl`).
```bash
python scripts/predict/run_layoutprompter_batch.py \
    --layout-root path/to/layout_dir \
    --task gen_text_type \
    --exp-name gpt-5-mini_3-shot_all-examples
```

### Evaluation and Visualization
Below is an example directory structure that results from running the retrieval
and layout generation pipelines, assuming:
- `path/to/embeddings` → `outputs/embeddings`
- `path/to/layout_dir` → `outputs/paper2layout`
```text
outputs/
    ├── embeddings/
    │   └── paper2layout_train/
    │       └── ...
    └── paper2layout/
        ├── gen_text_type/
        │   └── gpt-5-mini_3-shot_all-examples/
        │       ├── batches/
        │       ├── top-1/
        │       └── ...
        └── retrieved_test/
            ├── top-1/
            └── ...
```

To evaluate or visualize the results, specify the appropriate experiment directory as follows:
- Retrieval results:
  Set `--exp-dir` to  
  `outputs/paper2layout/retrieved_test`
- Full framework (generation) results:  
  Set `--exp-dir` to  
  `outputs/paper2layout/gen_text_type/gpt-5-mini_3-shot_all-examples`

Run the evaluation or visualization scripts as follows:
```bash
python scripts/evaluate_layout.py --exp-dir path/to/layout_dir/exp-name
python scripts/visualize_layout.py --exp-dir path/to/layout_dir/exp-name
```

### Inference Layout Retriever
Following scripts retrieve top-k poster layouts for papers using the retriever and export retrieved layouts as PPTX files for visualization. 
Input papers should be placed in `demo/paper_input/*.pdf`, and output PPTX files will be saved to `demo/poster_output/pptx/*.pptx`.
```bash
python scripts/demo/inference.py \
    --vector-store-dir path/to/embeddings \
    --encoder-path path/to/model.pt

python scripts/demo/convert_json_to_pptx.py 
```

## Acknowledgement
This work was supported by JST Moonshot R\&D Program, Grant Number JPMJMS2236.

This code uses portions of the following repositories, which are licensed under the MIT License:
- https://github.com/mayu-ot/ltsim
- https://github.com/microsoft/LayoutGeneration

## Citation
```
@inproceedings{Inadumi_2026_SciPostGen,
    title={{SciPostGen}: Bridging the Gap between Scientific Papers and Poster Layouts}, 
    author={Shun Inadumi and Shohei Tanaka and Tosho Hirasawa and Atsushi Hashimoto and Koichiro Yoshino and Yoshitaka Ushiku},
    booktitle = {Findings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
    year={2026}
}
```
