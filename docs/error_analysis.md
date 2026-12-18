<!-- Error analysis and retrieval ablations -->
# Error analysis and retrieval ablations

## Main finding

With the same frozen FinQANet generator, BERT retrieval yielded **73 more correct answers** than TF-IDF on the 1,147 public test questions. The gain was concentrated in table-only questions (67 of 73 net gains). Both systems answered just 2 of 84 questions with three or more reference steps correctly. More accurate retrieval did not close that gap.

The [paper, §§5–6.3](https://aclanthology.org/2021.emnlp-main.300.pdf) analyzes reasoning depth and manually examines a sample of errors. This extension uses automatic, overlapping discrepancy flags on every incorrect prediction and a small targeted manual review. We kept the [official corrected table renderer](https://github.com/czyssrs/FinQA#updates), the generator BERT-base and LSTM checkpoint, and official execution scoring. The local architecture and training differences are documented in [evaluation](architecture.md). These are public split results, not private leaderboard scores.

## Design and ablations

Development contained 883 questions. We fixed the error analysis [selection rule](../configs/extensions/analysis.json) before running the lexical generator. BERT won on development execution accuracy. We kept TF-IDF as the paired control. Both use the same generator, candidate renderer, document ordering, three-fact cap, strict 290-word budget, 512-token limit and greedy decoding. TF-IDF fits only training candidates and reproduced all 883 TF-IDF development top-five lists. The new generator runs had no token truncation.

For the previously evaluated public test split, we reused the saved live BERT predictions and ran fresh TF-IDF inference. The new inference path projects each record to ID, question and report, writes predictions, then separately scores against references. No test reference fields were used as generator inputs. evaluation test results were already known, so this is a follow-up comparison on a previously seen benchmark. Gold evidence is an oracle control confined to development. Qwen's two output formats were evaluated on development only because neither was selected for final use.

| Comparison, first minus second | Split | First correct | Second correct | Difference in percentage points | Paired 95% interval |
|---|---|---:|---:|---:|---:|
| FinQANet BERT vs TF-IDF | Dev | 262 | 207 | +6.23 | 3.74 to 8.72 |
| FinQANet gold vs BERT | Dev | 310 | 262 | +5.44 | 2.94 to 7.93 |
| Qwen direct vs JSON, BERT | Dev | 7 | 0 | +0.79 | 0.23 to 1.47 |
| Qwen direct vs JSON, gold | Dev | 9 | 0 | +1.02 | 0.45 to 1.70 |
| Qwen direct gold vs BERT | Dev | 9 | 7 | +0.23 | −0.45 to 0.91 |
| FinQANet BERT vs TF-IDF | Test | 312 | 239 | +6.36 | 4.10 to 8.63 |

On test, 127 questions were correct only with BERT and 54 only with TF-IDF. Top-five macro recall rose from 81.10% to 93.03%. On development, switching BERT evidence to gold fixed 87 answers and lost 39. This changes the presence of distractors and context length as well as coverage.

For Qwen2.5-1.5B-Instruct, all 1,766 JSON responses failed the frozen protocol. The direct parser rejected 649 retrieved and 537 gold responses. A formatting sensitivity check in [model comparison](../README.md#retrieval-and-reasoning-findings) recovered some executable programs. The measured difference combines reasoning, instruction following and parser acceptance. A zero-width bootstrap interval for two all-zero arms says nothing about their equivalence beyond these observed outputs.

## Complexity on test

| Reference group | Questions | BERT correct | TF-IDF correct |
|---|---:|---:|---:|
| Overall | 1,147 | 312 (27.20%) | 239 (20.84%) |
| One step | 654 | 192 (29.36%) | 131 (20.03%) |
| Two steps | 409 | 118 (28.85%) | 106 (25.92%) |
| Three or more steps | 84 | 2 (2.38%) | 2 (2.38%) |
| One supporting fact | 568 | 165 | 158 |
| Two supporting facts | 454 | 129 | 72 |
| Three or more facts | 125 | 18 | 9 |
| Table only | 706 | 244 | 177 |
| Text only | 283 | 52 | 48 |
| Mixed | 158 | 16 | 14 |
| Percentage wording | 508 | 186 | 129 |
| Change over time wording | 294 | 109 | 94 |

BERT's largest gain by fact count occurred on two-fact questions (+57 correct). Mixed evidence remained difficult at 10.13% accuracy. Among programs ending in division, BERT answered 239/741 correctly, compared with 4/97 ending in addition and 2/72 ending in multiplication. These groups also differ in wording and depth. Very small categories such as table minimum (4/4) should not be generalized.

The generated subgroup tables include exact step counts, annotated fact counts, final operations, and each operation present at least once. A question can contribute to several operation-presence rows. Percentage flags use percent, %, basis points or bps. Temporal change flags combine change vocabulary with years or temporal wording. These question-text heuristics can miss implicit concepts and capture unrelated phrases.

## Error inventory

Each of the 5,386 incorrect development predictions across seven arms and 1,743 incorrect test predictions across two arms has one record. Counts refer to predictions, not distinct questions. In the BERT test arm, 438 of 835 incorrect predictions have multiple labels.

| Selected flags on incorrect test predictions | BERT | TF-IDF |
|---|---:|---:|
| Missing annotated evidence in generator input | 209 | 459 |
| Different operand multiset | 811 | 885 |
| Different operation multiset | 312 | 335 |
| Different step count | 225 | 244 |
| Same operations in different sequence | 3 | 3 |
| Reversed noncommutative operands | 21 | 14 |
| Intermediate reference mismatch | 35 | 32 |
| Numerical formatting candidate | 10 | 10 |
| Unit or scale candidate | 1 | 1 |
| Invalid program | 8 | 11 |
| Manually flagged ambiguity | 1 | 1 |

These are overlapping signals, not exclusive causes. Missing evidence includes both ranking and fact selection. Each row lists missing IDs and the subset outside the top five. Different program length can change both operations and operands. A narrower check found **389 BERT test errors** with complete annotated evidence, successful execution, an identical ordered operation sequence and different literal operands. This is a useful set for investigating number selection. evaluation used a broader first-discrepancy bucket including changes to intermediate references.

- Value selection compares multisets of normalized literal numbers and row names, excluding intermediate references. Program comparisons use the annotated expression, so equivalent algebraic rearrangements may trigger flags. For AON/2007/page_188.pdf-1 the model used (53 − 53) / 53 while the reference used 70 / 53 − 1. The operations changed order, but the repeated 53 is a clearer problem.
- Numerical flags check a 100-fold gap or inconsistent percent markers. Scale flags check factors of 1,000, one million or one billion. In FIS/2016/page_31.pdf-4 the question states 100,000 invested while the reference uses one million. This merits annotation review in addition to the model's failure to scale the return.
- The manual review list records specific concerns, not an estimate of overall ambiguity. In JPM/2018/page_110.pdf-4 a decrease can be reported as a positive magnitude or a signed change. In JPM/2007/page_147.pdf-1 the question asks for a share but the reference adds two values. All official labels were retained.
- Rejected direct responses receive a format label. Failed program responses receive an invalid-program label. Where no reasoning is observable, unresolved answers remain unattributed. No hidden reasoning was inferred from a scalar answer.

## Reliability and reproduction

Each paired interval uses 10,000 question-level bootstrap samples with replacement, seed 8042, and the 2.5th and 97.5th percentiles. Drawing multinomial counts for paired differences of +1, −1 and 0 is equivalent to resampling question IDs for the accuracy difference. The intervals condition on one training run (seed 42). They ignore possible correlations within report pages, training variance and multiple comparisons. Development intervals are exploratory. Only frozen CPU inference was feasible locally. No encoder retraining, multi-seed training or fact-count sweep was performed. The new four-thread TF-IDF and generator runs took about 642 seconds on dev and 746 seconds on test, excluding fitting and scoring.

See the [reproduction guide](reproduction.md) for commands to regenerate the predictions, subgroup tables, paired intervals and individual error records. The repository includes the analysis code and findings. Detailed run outputs are generated locally.
