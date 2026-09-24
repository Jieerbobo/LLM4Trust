# LLM4Trust
This repository provides the code and datasets used in LLM4Trust, a benchmark framework designed to explore the capabilities of LLMs for trust evaluation. 

**RQ1** evaluates LLMs' understanding of fundamental trust properties, while **RQ2** assesses their practical effectiveness in real-world trust evaluation.

## Prompt Templates

We use the ``Few-shot+Know+Role'' prompt as an example to illustrate the detailed template for each property understanding task.

<img src="Fig/prompt_dynamicity.png" width="600">
<img src="Fig/prompt_asymmetry.png" width="600">
<img src="Fig/prompt_conditional transitivity.png" width="600">
<img src="Fig/prompt_composability.png" width="600">
<img src="Fig/prompt_context-awareness.png" width="600">

## Usage Notes

Detailed instructions are provided in the `README.md` within each folder.

For **RQ1**, a typical workflow is:

1. Generate property-understanding tasks (i.e., question–answer pairs).
2. Evaluate LLMs on the generated tasks.

For **RQ2**, a typical workflow is:

1. Preprocess real-world datasets.
2. Run LLM-based trust evaluation on the processed data.
