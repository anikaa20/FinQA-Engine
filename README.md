<!-- FinQA | Can a model find the right figures and calculate the right answer? -->
# FinQA | Can a model find the right figures and calculate the right answer?

This project reproduces a financial question-answering pipeline, compares it with a small instruction-tuned language model, and lets reviewers inspect the evidence and calculations behind individual answers.

**The strongest result was retrieval.** On the public FinQA test split, BERT recovered 93.03% of the annotated facts on average within its top five results. The complete system answered 27.20% of questions correctly. Comparing the selected evidence and generated programs helps explain that gap.

[Try the demo](#run-the-demo) · [Architecture diagrams](docs/architecture.md) · [Full research report](docs/error_analysis.md) · [Reproduction guide](docs/reproduction.md) · [File guide](docs/files.md)

## System overview

The repository combines a trained retrieval and reasoning pipeline, controlled model comparisons and an interactive report explorer.

| Work completed | Evidence |
|---|---|
| Inspected 8,281 financial questions and preserved the official train, development and public test splits | [Dataset analysis](docs/dataset_analysis.md) |
| Compared TF-IDF, MiniLM embeddings and a trained BERT retriever | [Retrieval results](docs/comparison_results.md#controlled-comparison-results) |
| Trained a BERT and LSTM program generator, implemented a calculation engine and scored predictions with the authors’ evaluator | [Generator](docs/generator.md) · [Evaluation](docs/evaluation.md) |
| Evaluated Qwen2.5-1.5B-Instruct across 3,532 generations using two prompts and two evidence conditions | [Controlled comparison](docs/comparison_results.md#completed-llm-comparison) |
| Analyzed 7,129 incorrect predictions across systems using overlapping error flags, then estimated paired uncertainty | [Error frequencies](results/error_analysis/labels.csv) · [Ablations](results/error_analysis/ablations.csv) |
| Built a Streamlit explorer for all 883 development questions, including report text, tables, evidence, predictions and execution traces | [Demo walkthrough](docs/demo.md) |

## What happens between retrieval and the final answer?

FinQA pairs questions with financial report pages, supporting facts, reasoning programs and expected answers. These annotations let us check retrieval, fact selection and calculation separately.

~~~mermaid
flowchart LR
    A[Question and report] --> B[BERT ranks sentences and rows]
    B --> C[Select up to three facts]
    C --> D[BERT and LSTM generate a program]
    D --> E[Execute and trace each step]
    E --> F[Score final answer]
~~~

| Public test metric | Result |
|---|---:|
| Mean fraction of supporting facts recovered at five | 93.03% |
| Questions with all annotated facts in the top five | 987 / 1,147 · 86.05% |
| Questions with all annotated facts selected for the generator | 907 / 1,147 · 79.08% |
| Symbolically equivalent programs | 293 / 1,147 · 25.54% |
| Correct final answers | 312 / 1,147 · 27.20% |

These metrics have different definitions. Numerical answers can agree even when the generated program differs from the reference. Among the 835 incorrect answers, **389** had complete annotated evidence, successful execution and the correct operation sequence, but different literal operands. Improving number selection is a priority for future experiments.

### Two examples from the demo

**Correct calculation · ETR/2017/page_26.pdf-4**  
Net revenue fell from 1,666 million to 1,542 million. FinQANet used the prior year as the denominator.

~~~text
subtract(1542, 1666)   →  #0 = −124
divide(#0, 1666)       →  −0.07443  ≈  −7.44%
~~~

**Incorrect operand · V/2008/page_17.pdf-1**  
American Express payment volume was 637 billion across 5 billion transactions. Both numbers were available. The decoder generated `divide(637, 637)` and returned 1. The reference calculation was `divide(637, 5)`, or 127.4 per transaction.

## Benchmark results

| System | Development answer accuracy | Public test answer accuracy |
|---|---:|---:|
| [FinQANet with BERT retrieval](results/evaluation-test/metrics.json) | 29.67% | **27.20%** |
| [Same generator with TF-IDF](results/error_analysis/tfidf-test-metrics.json) | 23.44% | 20.84% |
| [FinQANet with annotated evidence](results/model_comparison/finqanet-gold/metrics.json) | 35.11% | - |
| [Qwen direct answer with BERT evidence](results/model_comparison/chat/comparison.json) | 0.79% | - |
| [Qwen JSON program with BERT evidence](results/model_comparison/chat/comparison.json) | 0.00% | - |

Dashes indicate conditions evaluated on development only. The authors report 61.24% execution accuracy and 58.86% program accuracy for their [corrected RoBERTa-large reference](https://github.com/czyssrs/FinQA#updates). Our independent BERT-base reproduction falls short of those scores. Encoder size, preprocessing, optimization and decoding differ.

### Retrieval and reasoning findings

| Development retriever | Recall@3 | Recall@5 | Complete evidence at five |
|---|---:|---:|---:|
| [TF-IDF](results/tfidf-summary.json) | 70.93% | 81.76% | 70.67% |
| [MiniLM](results/model_comparison/semantic.json) | 72.71% | 82.42% | 70.67% |
| [BERT](results/evaluation-dev/metrics.json) | 89.54% | 93.65% | 87.20% |

- **Retriever choice mattered.** With the same generator, BERT answered 73 more test questions correctly than TF-IDF. The gain was 6.36 percentage points, with a paired 95% bootstrap interval of 4.10 to 8.63 points.
- **Long calculations remained difficult.** Both systems answered just 2 of 84 test questions requiring three or more operations correctly. [Complexity breakdown](results/error_analysis/complexity.csv)
- **The LLM comparison measured formatting as well as reasoning.** The strict parser rejected all 1,766 JSON responses across both evidence conditions. Removing only enclosing Markdown fences recovered 239 executable programs, of which 16 were correct. These findings apply to the model and prompts tested here.

## Run the demo

From the project root, use Python 3.12 and PowerShell. The [setup guide](docs/reproduction.md) also includes Linux and macOS commands.

~~~powershell
py -3.12 -m venv .venv-demo
$py = ".\.venv-demo\Scripts\python.exe"
& $py -m pip install -r environments/demo.txt
& $py tools/prepare_demo.py
& $py -m streamlit run app.py --server.address 127.0.0.1
~~~

Open [localhost:8501](http://127.0.0.1:8501). Setup fetches missing public development data and the evaluator. Replay uses the included predictions and requires no GPU. Live inference requires separate model checkpoints. Raw dataset splits, model weights, private Kaggle archives and virtual environments are excluded.

To check the published counts and prediction hashes offline, run `python tools/check_results.py`. This uses only the Python standard library.

## Experimental scope and limitations

- **Splits.** Training used the 6,251-question split, with 6,250 eligible retrieval examples and 6,248 generator examples. Development used 883 questions for selection and comparisons. The public test split contained 1,147 questions. Its baseline score was known before the follow-up retrieval comparison.
- **Training.** Both BERT-base models used seed 42. Retriever epoch 3 won by development Recall@5. Generator epoch 10 won by strict program token match. The generator accepts up to three facts, 512 tokens and seven operations. [Configurations](configs)
- **Reliability.** The 10,000 paired bootstrap draws capture question-level variation from a single training run. They do not measure training variance or account for questions sharing report pages. Error flags can overlap and do not prove causality.
- **Provenance.** The original environment could not verify dataset bytes against the pinned Git objects. The setup helper checks recorded split hashes. The [reproduction guide](docs/reproduction.md) includes an independent upstream audit.

## Original work and contributions

[Zhiyu Chen et al., *FinQA: A Dataset of Numerical Reasoning over Financial Data*, EMNLP 2021](https://aclanthology.org/2021.emnlp-main.300/) introduced FinQA, FinQANet and the evaluation approach. [Authors’ repository](https://github.com/czyssrs/FinQA) · [BibTeX](https://aclanthology.org/2021.emnlp-main.300.bib) · [Upstream license](https://github.com/czyssrs/FinQA/blob/main/LICENSE)

The [reproduction code](src/reproduction) implements the retriever and generator independently, adapts corrected rendering and conversion conventions, and uses the official evaluator alongside a local tracing engine. The [extensions](src/extensions) add the controlled LLM experiments, retrieval comparisons, error analysis, bootstrap estimates and demo. See the [attribution map](docs/architecture.md#attribution) for component-level sources.

