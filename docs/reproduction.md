<!-- Environment setup, demo replay and end-to-end research commands. -->
# Reproduce the financial reasoning experiments

Run from the repository root. The commands below use Bash. For Windows setup see the [README](../README.md#run-the-demo). Use fresh output directories for each run.

## Demo and tests

~~~bash
python3.12 -m venv .venv-demo
source .venv-demo/bin/activate
python -m pip install -r requirements.txt
python tools/prepare_demo.py
python -m streamlit run app.py --server.address 127.0.0.1
~~~

Setup downloads the pinned development data and official evaluator when missing. The app checks the compressed replay asset and dataset fingerprints. Replay requires no GPU. The live FinQANet option requires the two trained checkpoints. The live Qwen option requires a matching local Qwen2.5-1.5B-Instruct snapshot via FINQA_QWEN_DIR or the default Hugging Face cache.

Stop Streamlit and prepare all three splits for the full test suite.

~~~bash
python tools/prepare_demo.py --all
python -m unittest discover -s tests
~~~

The replay test checks the answers and error flags for 2,649 model-example pairs against fingerprints of the recorded development outcomes. For independent split verification clone the [authors? repository](https://github.com/czyssrs/FinQA) into upstream/finqa and run `python -m src.reproduction.provenance audit`. The recorded training run lacked a local upstream clone.

## Train both components

Use a new copy, starting with the official inputs from the setup above. For GPU training the original runs used Linux, a Tesla T4, Python 3.11.11 and PyTorch 2.6.0 with CUDA 12.4. Keep this environment separate from the Streamlit environment. The pretrained BERT download needs network access or a populated model cache.

~~~bash
python3.11 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
mkdir -p results experiments/runs
python -m src.reproduction.dataset_analysis analyze --output results/new-analysis.json
python -m src.reproduction.tfidf
python -m src.reproduction.bert_training prepare --output results/new-pairs.json
python -m src.reproduction.bert_training train --device cuda --output experiments/runs/new-retriever
python tools/checkpoint_handoff.py retriever experiments/runs/new-retriever results/new-generator.json
~~~

The helper derives a retriever manifest from the selected checkpoint and dev rankings, verifies an existing manifest if present, and writes a proposed configuration. In this new copy only, review the changed path and digest and activate the configuration. Never combine predictions from different runs.

~~~bash
cp results/new-generator.json configs/reproduction/generator.json
python -m src.reproduction.train_generator train --device cuda --out experiments/runs/new-generator
python tools/checkpoint_handoff.py generator experiments/runs/new-generator/best results/new-comparison.json
cp results/new-comparison.json configs/extensions/comparison.json
~~~

## Inference and scoring

Reactivate the Python 3.12 evaluation environment. Freeze checkpoint selection before running test inference. The evaluator checks prediction IDs before scoring. The public test run can take hours on CPU.

~~~bash
source .venv-demo/bin/activate
python -m src.reproduction.evaluation infer --checkpoint experiments/runs/new-generator/best --text-only --out experiments/runs/evaluation-dev
python -m src.reproduction.evaluation score --run experiments/runs/evaluation-dev --out results/evaluation-dev
python -m src.reproduction.evaluation infer --split test --checkpoint experiments/runs/new-generator/best --text-only --out experiments/runs/evaluation-test-full
python -m src.reproduction.evaluation score --split test --run experiments/runs/evaluation-test-full --out results/evaluation-test
python -m tools.recount_test results/evaluation-test experiments/runs/evaluation-test-full
cp results/evaluation-test/recount.json results/evaluation-test/audit.json
~~~

## Comparisons and error analysis

The [comparison settings](../configs/extensions/comparison.json) pin MiniLM in the default Hugging Face cache. Set MODEL to the local directory for Qwen2.5-1.5B-Instruct revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306. The generation command uses a CUDA-capable build of PyTorch. CPU inference is slower. The published run used one Tesla T4, greedy decoding and a 256-token output cap. The four development conditions require 3,532 generations.

~~~bash
python -m src.extensions.model_comparison prepare
python -m src.extensions.model_comparison semantic
python -m src.extensions.model_comparison generator
python -m src.extensions.retrieval_cost
python -m src.extensions.compare generate results/model_comparison/chat --model "$MODEL" --device cuda
python -m src.extensions.compare score results/model_comparison/chat
python -m src.extensions.retriever_ablation
python -m src.extensions.error_analysis
python -m src.extensions.export_tables
~~~

The last command produces complexity.csv, ablations.csv and labels.csv under results/error_analysis. These files, intermediate predictions and model checkpoints are local outputs excluded by .gitignore. See [the research findings](error_analysis.md) for the original scores, selection criteria and limitations.
