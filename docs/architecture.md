<!-- Architecture | From report page to scored answer -->
# Architecture | From report page to scored answer

[Project overview](../README.md) · [Experiment guide](reproduction.md) · [Findings](error_analysis.md)

## 1. Original FinQANet pipeline

The diagram follows [Chen et al., §5 and Figures 2–3](https://aclanthology.org/2021.emnlp-main.300.pdf). The paper separates evidence retrieval from program generation. The original family supports different pretrained encoders. Our run uses BERT-base in each stage.

~~~mermaid
flowchart LR
    T[Report sentences] --> C[Fact candidates]
    R[Table rows] --> L[Render rows with column headers]
    L --> C
    Q[Question] --> S[Score question and fact pairs]
    C --> S
    S --> K[Rank and select facts]
    K --> D[Restore report order]
    D --> E[Pretrained text encoder]
    Q --> E
    E --> A[Attention and LSTM decoder]
    V[Operations, constants and input values] --> A
    A --> M[Previous result embeddings]
    M --> A
    A --> P[Sequential program]
~~~

The [local ranker](../src/reproduction/bert_retriever.py) sorts by positive-class logit. The [candidate renderer](../src/reproduction/retrieval.py) uses the same header and row transformation regardless of the label. The [converter](../src/reproduction/generator_inputs.py) restores report order and maps visible numbers and row labels to WordPiece positions. During training it includes mapped supporting facts before filling remaining slots. During ordinary inference it uses the ranking alone.

The [decoder](../src/reproduction/generator.py) uses attention over the input and prior choices. Its grammar masks invalid next tokens, and each completed operation creates a learned memory slot. A reference such as `#0` points to that slot during generation. Actual arithmetic follows decoding.

## 2. Program execution

~~~mermaid
flowchart TD
    P[Generated calls] --> V{Valid syntax and operation?}
    V -->|No| F[Record failure and completed steps]
    V -->|Yes| A[Read operands]
    A --> N[Parse numbers, constants and percentages]
    A --> B[Resolve earlier result references]
    A --> T[Look up a named table row]
    N --> X{Operation succeeds?}
    B --> X
    T --> X
    X -->|No| F
    X -->|Yes| M[Save result and append trace]
    M --> D{More steps?}
    D -->|Yes| A
    D -->|No| Z[Round final number or return yes or no]
~~~

The [local executor](../src/reproduction/executor.py) retains intermediate precision. For example, `divide(1, 3), multiply(#0, 3)` returns 1. Named table operations read the original row and skip its label. The local executor supplies the demo trace. The [official evaluator](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py) supplies benchmark answers and symbolic comparisons. Two public test row labels with parentheses produced disagreements. Official scoring counted 312 correct, local scoring 313. See [the execution audit](error_analysis.md).

## 3. Modern LLM comparison

~~~mermaid
flowchart TD
    R[Development report] --> B[BERT-selected facts]
    R --> G[Annotated facts for oracle control]
    B --> I[Question and one evidence condition]
    G --> I
    I --> F[Frozen FinQANet]
    I --> D[Qwen direct prompt]
    I --> J[Qwen JSON prompt]
    J --> V{Schema and references valid?}
    V -->|No| U[Failure retained in denominator]
    V -->|Yes| E[Program executor]
    F --> E
    D --> P{Single answer parses?}
    P -->|No| U
    P -->|Yes| S[Compare answer with reference]
    E --> S
~~~

Each development question contributes four Qwen outputs across two prompts and two evidence conditions. The [prompt and validator](../src/extensions/compare.py) permit up to seven JSON steps. The direct prompt requests a scalar or yes/no. The LLM gets serialized facts plus instructions, while FinQANet sees tokenized text and copyable operands. The program executor has table lookup access that direct answering lacks. [Prompts and decoding settings](../src/extensions/compare.py)

## 4. Evaluation and error analysis

~~~mermaid
flowchart LR
    TR[Training split] --> W[Fit retriever and generator]
    W --> DEV[Development evaluation]
    DEV --> SEL[Freeze checkpoints and comparison arms]
    SEL --> INF[Infer from report and question]
    INF --> OUT[Save predictions by ID]
    OUT --> SC[Check IDs and score]
    REF[Separate labelled references] --> SC
    SC --> A[Answer and program metrics]
    SC --> M[Overlapping error flags]
    SC --> H[Complexity subgroups]
    SC --> P[Paired correctness by question]
    P --> CI[Bootstrap differences and intervals]
~~~

The public test reference is available only to scoring and subsequent analysis. The held-out comparison reuses the earlier BERT run. [error analysis](../src/extensions/error_analysis.py) joins predictions by question ID, compares reference and proposed operations and operands, and adds evidence, formatting and review flags. All disjoint group totals are checked by the [table exporter](../src/extensions/export_tables.py).

## Attribution

| Source | Relationship to this implementation |
|---|---|
| [FinQA paper and data](https://aclanthology.org/2021.emnlp-main.300/) | The authors introduced the benchmark, DSL, retriever–generator design and execution and program metrics. |
| [Official retriever](https://github.com/czyssrs/FinQA/tree/main/code/retriever) and [correction](https://github.com/czyssrs/FinQA#updates) | Pair scoring, row rendering and negative sampling informed the independent implementation. Local sampling, eligibility checks and checkpoint policy are documented in [BERT retriever](../src/reproduction/bert_training.py). |
| [Official generator](https://github.com/czyssrs/FinQA/tree/main/code/generator) | Conversion and feature conventions informed local preprocessing. Decoder equations were implemented from the paper. The local code adds explicit grammar masks, offset-based matching and bounded greedy decoding. |
| [Official evaluator](https://github.com/czyssrs/FinQA/tree/main/code/evaluate) | Fetched separately into `upstream/evaluate.py` and used directly. The local tracing engine is separate. Retain the [authors' license notice](https://github.com/czyssrs/FinQA/blob/main/LICENSE) when redistributing upstream code. |
| [Research extensions](../src/extensions) | Controlled evidence comparisons, MiniLM ranking, Qwen prompts and validation, ablation design, diagnostic labels, bootstrap analysis and the reviewer interface are project additions. |

Model sources are [BERT-base-uncased](https://huggingface.co/google-bert/bert-base-uncased), [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). The release excludes pretrained and fine-tuned weights.
