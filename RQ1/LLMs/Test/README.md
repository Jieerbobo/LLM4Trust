## Quick Start

Run the experiment with default settings:
```bash
python runner.py
```

## Supported Models

The following LLMs are supported:

- `gpt-3.5-turbo`
- `gpt-4o`
- `claude-3-7-sonnet-20250219`
- `deepseek-chat`
- `qwen-max`
- `meta-llama/llama-4-maverick`
- `meta-llama/llama-4-scout`

Example:
```bash
python runner.py --model gpt-4o
```

## Supported Tasks

The following property understanding tasks are supported:

- `asymmetric`
- `propagative`
- `composable`
- `dynamic`
- `context`

Example:
```bash
python runner.py --task propagative
```

## Supported Prompts

The runner supports different prompt components. You can enable/disable them via the following arguments:

- `--example`: demonstration examples  
  - `0`: zero-shot  
  - `1`: one-shot  
  - `2`: few-shot  
- `--knowledge`: structured trust knowledge  
  - `0`: disabled  
  - `1`: enabled  
- `--cot`: chain-of-thought reasoning  
  - `0`: disabled  
  - `1`: enabled  
- `--role`: role-based instruction  
  - `0`: disabled  
  - `1`: enabled  

Example (few-shot + knowledge + role):
```bash
python runner.py --example 2 --knowledge 1 --role 1
```
