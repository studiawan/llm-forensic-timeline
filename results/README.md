# Results

Answers of `gpt-4o` for the event summarization task, and their scores. There are
14 timelines, each run with and without additional knowledge (the `dftpl` tool).

| Path | Content |
| --- | --- |
| `final/with/`, `final/without/` | Answers from the method of the paper. |
| `evaluation/final-with.csv`, `evaluation/final-without.csv` | Scores of the final answers. |
| `evaluation/paper/` | Scores of the answers published with the paper, computed with this version of `evaluate`. |

In `evaluation/paper/`, `summ-single` and `summ-multiple` stand for event
summarization with one and with several events per timeline.
