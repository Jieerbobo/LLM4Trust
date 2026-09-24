## Overview

### Pre-processing

The `Pre-processing` folder contains a step-by-step pipeline for preparing datasets before LLM-based trust evaluation.

### Test

The `Test` folder implements the LLM-based trust evaluation pipeline.

- `api.py`
  Defines interfaces for interacting with LLM APIs.

- `prompt.py`
  Constructs prompts for trust evaluation, including task descriptions and few-shot examples.

- `runner.py` 
  The main entry point for running trust evaluation experiments with LLMs.

- `utlis.py` 
  Other functions supporting benchmark evaluation.

## Running Steps

### Step 1: Data Pre-processing

Navigate to the `Pre-processing` directory and execute the scripts in numerical order to process raw datasets and generate evaluation-ready data:

```bash
cd Pre-processing
python 1-deduplicate_edges.py
python 2-split_dataset.py
python 3-check_test_reachability.py
python 4-split_by_reachability.py
python 5-label_filter_and_sampling.py
python 6-sample_untrusted_reachability.py
python 7-train_tag4.py
```

### Step 2: Run LLM-based Trust Evaluation

After preprocessing, navigate to the `Test` directory and run:

```bash
cd Test
python runner.py
```

This script assesses the capability of LLMs for trust evaluation using the processed datasets and predefined prompts.

