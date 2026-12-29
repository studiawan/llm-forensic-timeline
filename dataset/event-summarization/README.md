# Dataset

1. Open dataset repository on [Zenodo](https://zenodo.org/records/15493424)

2. Download `scenario-1.zip` and unzip it

3. Copy all files from `scenario-1/timeline/events` directory to `dataset/event-summarization` directory

The ground truth of each timeline is in `ground-truth/`. It comes from
`ground-truth-single` in the `event-summarization` tasks of the same Zenodo
record. `8-firefox-install.csv` is left out because it has no ground truth.

Score the answers from the root of the project:

```console
llm-forensic-timeline evaluate \
    --groundtruth-dir dataset/event-summarization/ground-truth \
    --llm-dir results/final/with \
    --output results/evaluation/final-with.csv
```
