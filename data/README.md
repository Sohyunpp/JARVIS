# Data

The processed 300-article dataset used by JARVIS is distributed separately through the anonymized data repository associated with the manuscript.

The public processed dataset contains 149 CNN articles and 151 Fox News articles and includes outlet, correspondent, headline, publication date, original URL, and generated article summary. Full article text is not redistributed because it remains copyrighted by the original publishers.

After downloading the processed dataset, place it at:

```text
data/article_sample_with_summary.csv
```

The outlet-specific HippoRAG indexes are constructed locally from the full-text source corpora using `construct_graph.py`. The raw publisher full-text files are not included in this repository.
