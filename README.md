# JARVIS Reproducibility Code

This repository contains the implementation required to construct the outlet-specific HippoRAG indexes and run the JARVIS generation-evaluation-reflection pipeline described in the manuscript.

## Repository structure

```text
.
├── construct_graph.py
├── jarvis_main.py
├── jarvis_main.ipynb
├── requirements.txt
├── .env.example
├── .gitignore
└── data/
    └── README.md
```

## 1. Environment

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set the OpenAI API key in your local environment. Do not commit credentials.

```bash
export OPENAI_API_KEY="..."
```

JARVIS also expects an SDXL-compatible AUTOMATIC1111 `txt2img` endpoint at:

```text
http://127.0.0.1:7860/sdapi/v1/txt2img
```

Set `JARVIS_SD_API_URL` or pass `--sd-api-url` to use another endpoint.

## 2. Build outlet-specific HippoRAG indexes

The CNN and Fox News indexes are constructed separately from the `Content` column of the corresponding local article corpus.

```bash
python construct_graph.py --input /path/to/CNN_latest.xlsx --style cnn
python construct_graph.py --input /path/to/FoxNews_latest.xlsx --style fox
```

The default index locations are:

```text
outputs/cnn_profiles/
outputs/fox_profiles/
```

The raw publisher full-text corpora are not redistributed with this repository.

## 3. Obtain the processed dataset

The processed 300-article dataset is available through the anonymized Harvard Dataverse preview:

https://dataverse.harvard.edu/previewurl.xhtml?token=e53a85c3-54c1-426d-8cdc-7992e3499a08

After downloading it, rename or place the file at:

```text
data/article_sample_with_summary.csv
```

See `data/README.md` for details.

## 4. Run JARVIS

```bash
python jarvis_main.py \
  --summaries data/article_sample_with_summary.csv \
  --styles cnn fox \
  --mode all \
  --threshold 4.0 \
  --max-rounds 5 \
  --top-k-facts 5
```

For a one-article smoke test:

```bash
python jarvis_main.py \
  --summaries data/article_sample_with_summary.csv \
  --styles cnn \
  --mode head \
  --head 1
```

## Paper-aligned defaults

- Journalist styles: CNN and Fox News
- Reader agents: Liberal and Conservative
- Evaluation criteria: Helpful, Accurate, Emotional, Credible, Interesting
- Generation/reflection model: `gpt-4.1-nano`
- Reader-evaluation model: `gpt-4o-mini`
- Reflection threshold: `4.0`
- Maximum rounds: `5`
- Retrieved KG facts: top `5`
- SDXL sampler: DPM++ 2M SDE
- Scheduler: Karras
- Steps: 40
- CFG scale: 8.0
- Resolution: 896 × 1152
- Main-run SDXL seed: 1234

## Data and copyright

The raw CNN and Fox News source files used to construct the HippoRAG indexes contain publisher article text and are therefore not redistributed. The accompanying anonymized data repository provides the article URLs, available metadata, and generated summaries used by the experimental pipeline.

## Reproducibility note

The exact historical HippoRAG environment should be pinned before the final archival release if the original environment specification can be recovered. The included requirements file provides the current dependency baseline used for this cleaned release.