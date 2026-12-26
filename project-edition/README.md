# HamQA · Question answering over knowledge graphs

This Python 3.14 port follows the **public implementation** of [Hierarchy-Aware Multi-Hop Question Answering over Knowledge Graphs](https://doi.org/10.1145/3543507.3583376), Junnan Dong et al., The Web Conference 2023. It scores multiple-choice answers with a BERT or RoBERTa encoder and graph message passing. All computation runs locally.

**Scope.** The active forward path in [the public repository at c4c5f25](https://github.com/DEEP-PolyU/HamQA_TheWebConf23/blob/c4c5f2578e0b44348fe493d832f23c93d065b9ef/modeling/modeling_hamqa.py) adds a graph score to a text score. It uses typed edge features and scalar messages. The separately defined HyperGAT layers and the paper's full hierarchy objective do not enter that path. This release preserves the active path. The published leaderboard score and the project's separate lightweight KG embedding study are independent of these software checks.

## Quick start

Run the commands from the extracted `HamQA/` folder.

All six packages can share one Python 3.14 environment. If you installed the [shared requirements](https://www4.comp.polyu.edu.hk/~xiaohuang/codes/requirements.txt), activate that environment and run `python smoke_test.py` here. To install this package alone, follow the steps below.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
python HamQA.py --help
```

The smoke test runs on a CPU without network access after installation. It creates a tiny, randomly initialized RoBERTa encoder, trains with synthetic questions for two epochs, checks a saved model, and verifies predictions with and without labels. It also checks conversion of synthetic upstream-format graphs.

For Linux CUDA, first install the PyTorch 2.15.0 wheel matching your hardware from the [PyTorch selector](https://pytorch.org/get-started/locally/). Install the remaining requirements, check `python -c "import torch; print(torch.cuda.is_available())"` and specify `--device cuda:0`. Add `--amp` for CUDA mixed precision if appropriate. No GPU index is hard-coded. Use `python HamQA.py train --help` to inspect all options.

## Prepare OpenBookQA

The optional example fetches about 2.6 MB from the publishers. Review the [OpenBookQA data card](https://huggingface.co/datasets/allenai/openbookqa) and [Li et al.'s ConceptNet 100K resource](https://home.ttic.edu/~kgimpel/commonsense.html) before downloading.

```sh
python prepare_obqa.py --download
```

For offline preparation, place [OpenBookQA-V1-Sep2018.zip](https://ai2-public-datasets.s3.amazonaws.com/open-book-qa/OpenBookQA-V1-Sep2018.zip) and [train100k.txt.gz](https://home.ttic.edu/~kgimpel/comsense_resources/train100k.txt.gz) in `data/raw/` and run `python prepare_obqa.py`. Both paths verify SHA-256 and write `data/obqa/{train,dev,test}.jsonl` from the official Main splits. The example uses a compact graph and exact phrase matching. It excludes the solution-specific facts in the Additional split. Use a fresh `--output` directory for a new run.

## Train and evaluate

The example uses a locally available [RoBERTa-Large](https://huggingface.co/FacebookAI/roberta-large) checkpoint directory with a tokenizer, configuration and safetensors weights. A full-size encoder requires substantial disk space and compute. For first tests on a CPU, use a small local BERT or RoBERTa encoder, lower `--mini-batch` and set `--unfreeze-epoch 0` for immediate encoder updates.

```sh
python HamQA.py train --train data/obqa/train.jsonl --dev data/obqa/dev.jsonl --encoder /path/to/roberta-large --local-only --run runs/obqa --device cpu --epochs 75 --unfreeze-epoch 10 --patience 30 --seed 0
python HamQA.py evaluate --input data/obqa/test.jsonl --run runs/obqa --predictions runs/obqa/predictions.jsonl --device cpu
```

Replace the encoder path with the actual directory. To fetch model files through Hugging Face instead, remove `--local-only` and set `--encoder FacebookAI/roberta-large`. This can download over 1 GB. No dataset, model weights or experiment outputs ship in this package.

- Training requires a new run directory. It records settings in `run.json`, epoch metrics in `history.jsonl`, and the best validation epoch in `best.json`. The selected model uses `encoder/` and `decoder.safetensors`. Keep these together. Validation accuracy selects the checkpoint, retaining the earliest tied best epoch.
- Supplying `--test FILE` at training evaluates once after selection and writes `test.jsonl`. Standalone evaluation uses local saved weights. Both write one record per question with `id`, `prediction` and a label-to-logit mapping. The final JSON summary reports total questions, labelled questions, correct answers and accuracy over labelled questions. Accuracy is null for a fully blind split.
- Both training and evaluation take question batches. The training defaults are 128 questions per update, microbatches of 4 and a fixed RAdam schedule. The graph decoder uses 2 propagation steps, width 32, 4 node types and 38 directed relation types. See `--help` for learning rates and scheduling.

## CommonsenseQA and other graph inputs

[CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) supplies [train](https://s3.amazonaws.com/commensenseqa/train_rand_split.jsonl), [dev](https://s3.amazonaws.com/commensenseqa/dev_rand_split.jsonl) and [blind test](https://s3.amazonaws.com/commensenseqa/test_rand_split_no_answers.jsonl) files. Prepare each split separately. For an in-house split, pass `--inhouse-train-ids FILE` to training with one training ID per line, instead of `--test`. The remaining labelled training questions serve as the held-out test set. Use the same ID list as the comparison study.

```sh
python preprocess.py --statements train_rand_split.jsonl --conceptnet data/raw/train100k.txt.gz --output data/csqa/train.jsonl
```

The reader accepts [ConceptNet assertions](https://github.com/commonsense/conceptnet5/wiki/Downloads) or tab-separated English relation, head, tail and optional weight fields, optionally gzipped. It maps the upstream 17 relation groups, matches phrases of up to three words and retains directed edges between matched terms. To add shared neighbours, set `--bridges 20` during conversion and `--max-nodes 64` during training. As in the public code, limits of 32 nodes or fewer keep only question and answer concepts plus the context node. This compact preparation differs from the original spaCy and language-model retrieval pipeline.

An alternative is the authors' [preprocessed graph folder](https://drive.google.com/drive/folders/1T6B4nou5P3u-6jr0z6e3IkitO8fNVM6f?usp=sharing). **Pickle files can execute code.** Use the following option only for a trusted, independently verified file. The graph list must match the statement order and choice order exactly. The converter checks graph counts and dimensions, but it cannot detect reordered graphs without IDs.

```sh
python preprocess.py --statements data/obqa/statement/train.statement.jsonl --trusted-adj data/obqa/graph/train.graph.adj.pk --output prepared/train.jsonl
```

For custom data, use one JSON object per line. Each answer has one graph in matching order. Every split must have a consistent choice count. The optional `fact1` and `para` fields are prepended to the question when present. Omit answer-specific annotations unless testing a protocol that explicitly provides them.

```json
{"id":"q1","question":{"stem":"Where can a bird fly?","choices":[{"label":"A","text":"air"},{"label":"B","text":"soil"}]},"answerKey":"A","graphs":[{"node_types":[0,1],"edges":[[0,1,1]]},{"node_types":[],"edges":[]}]}
```

`node_types` uses 0 for question, 1 for answer and 2 for other concepts. Each edge is a zero-based source, relation index in `utils/data.py` and target. The reader adds context links and inverse edges. Keep questions with no graph matches using empty node and edge lists. Only prediction inputs may omit `answerKey`.

## Verification and provenance

The CPU smoke test passed on macOS arm64 with CPython 3.14, PyTorch 2.15.0 and Transformers 5.27.1. Preparation processed all 4,957 training, 500 validation and 500 test questions in OpenBookQA Main. With shared synthetic inputs and identical decoder weights, the port and the upstream graph decoder produced matching logits and parameter gradients at 1, 2 and 4 propagation steps, using PyTorch Geometric 2.8.1 for the reference. These checks cover installation, preparation and model mechanics. Full-scale benchmark training, CUDA and the authors' legacy checkpoints remain unverified.

Adapted from [DEEP-PolyU/HamQA_TheWebConf23](https://github.com/DEEP-PolyU/HamQA_TheWebConf23/tree/c4c5f2578e0b44348fe493d832f23c93d065b9ef). Native PyTorch indexed sums replace the PyG extension stack. The port uses current tokenizer and model APIs, optional CUDA mixed precision, and local safetensors checkpoints. Evaluation accepts runs produced by this release. The upstream Python-object checkpoints require their original environment. The original MIT notice is preserved in `LICENSE`. Third-party models and datasets retain their respective terms. Please cite the paper and the source of each dataset you use.
