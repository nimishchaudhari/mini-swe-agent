# Commands to Run CodeMode Agent

This document provides the commands to run the CodeMode agent as described in the GitHub issue.

## Prerequisites

Make sure you have the required dependencies installed:

```bash
pip install -e .
```

## Running the CodeMode Agent Benchmark

To run the CodeMode agent on 20 SWE-bench Verified instances as specified in the GitHub issue:

```bash
python -m minisweagent.run.codemode_benchmark \
    --config codemode_mini \
    --instances-file /path/to/swebench/verified_instances.jsonl \
    --output-dir ./codemode_results \
    --count 20
```

### Sample Test Run (with fewer instances)

If you want to quickly test the implementation with a smaller number of instances:

```bash
python -m minisweagent.run.codemode_benchmark \
    --config codemode_mini \
    --instances-file /path/to/swebench/sample_instances.jsonl \
    --output-dir ./codemode_test_results \
    --count 5
```

### Using Different Configurations

You can also run with the default configuration (for more comprehensive testing):

```bash
python -m minisweagent.run.codemode_benchmark \
    --config codemode_default \
    --instances-file /path/to/swebench/verified_instances.jsonl \
    --output-dir ./codemode_full_results \
    --count 20
```

## Expected Output

After running the benchmark, you'll get:

1. Individual results for each instance in subdirectories of the output directory
2. A summary file (`summary.json`) with:
   - Total instances processed
   - Number of resolved instances
   - Resolve rate percentage
   - Average turn count
   - Average runtime
   - Total cost

## Comparing Against Baseline

To compare the CodeMode agent against the original mini-swe-agent baseline, you would run the same instances with the original agent and compare:

- Turn count: CodeMode should show significantly fewer turns
- Resolve rate: Should be similar or improved
- Runtime: May vary depending on complexity
- Cost: Should be reduced due to fewer LLM calls