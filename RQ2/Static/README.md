## Overview

This repository contains two main Python files:

- `get_subgraph.py`
  This file is used to extract the input subgraph for trust evaluation.

- `runner.py`
  This file is used to evaluate the trust evaluation capability of LLMs.

## Running Steps

### Step 1: Extract input subgraphs (train/test sets)

Run `get_subgraph.py` to generate the processed training set and test set (i.e., trustor–trustee pairs with their corresponding input subgraphs):

### Step 2: Evaluate LLMs on Trust Evaluation

Run `runner.py` to evaluate the trust evaluation capability of LLMs using the generated input subgraphs:
