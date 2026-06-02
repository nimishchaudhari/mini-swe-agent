# CodeMode Agent for mini-swe-agent

This fork of [mini-swe-agent](https://github.com/swe-agent/mini-swe-agent) implements a **codemode execution pattern** that replaces the traditional single-bash-command-per-turn model with complete Python scripts executed per turn. This approach is inspired by Cloudflare's [Code Mode](https://blog.cloudflare.com/code-mode/) and grounded in the academic findings of [CodeAct (Wang et al., ICML 2024)](https://arxiv.org/abs/2402.01030).

## Key Features

- **Multi-step execution**: Instead of one command per turn, the LLM writes complete Python scripts that can read files, run tests, apply patches, and iterate over errors in a single turn
- **Reduced token overhead**: Dramatically fewer LLM round-trips compared to command-per-turn approaches
- **Enhanced reasoning**: Scripts can contain loops, conditionals, and complex logic for sophisticated problem-solving
- **Secure sandbox**: Code runs in a restricted environment with limited built-in functions and controlled tool access

## Architecture

### Core Change: From `bash-action` to `python-action`

**Traditional (mini-swe-agent):**
```
System prompt: "Wrap commands in ```bash-action"
parse_action() → re.findall(r"```bash-action\s*\n(.*?)\n```")
execute_action() → subprocess.run(command, shell=True)
```

**New (CodeMode):**
```
System prompt: "Write a run() function in ```python-action"
parse_action() → re.findall(r"```python-action\s*\n(.*?)\n```")
execute_action() → SandboxExecutor.run(code, tool_bindings)
```

### Tool Bindings

The agent has access to these Python functions in its scripts:

- `shell(command: str, timeout: int = 30) -> str`: Execute shell commands
- `read_file(path: str) -> str`: Read file contents
- `write_file(path: str, content: str) -> None`: Write content to file
- `list_dir(path: str = ".") -> list[str]`: List directory contents
- `search(pattern: str, path: str = ".") -> list[str]`: Recursive grep-style search
- `run_tests(test_path: str = None, flags: str = "-x -q") -> dict`: Run pytest
- `apply_patch(diff: str) -> str`: Apply unified diff patch
- `git_status() -> str`: Get git status
- `finish(summary: str) -> None`: Signal task completion

## Usage

### Running the CodeMode Agent

To run the CodeMode agent on SWE-bench instances:

```bash
# Using the minimal configuration for testing
python -m minisweagent.run.codemode_benchmark \
    --config codemode_mini \
    --instances-file /path/to/swebench/instances.jsonl \
    --output-dir ./codemode_results \
    --count 5
```

### Configuration Files

- `codemode_default.yaml`: Full-featured configuration for production use
- `codemode_mini.yaml`: Minimal configuration for quick testing

## Example Workflow

Instead of multiple turns like:
```
```bash-action
grep -n "parse_error" src/parser.py
```
```bash-action
cat src/parser.py
```
```bash-action
python -m pytest tests/test_parser.py
```
```

The agent now writes a single Python script:
```
```python-action
def run():
    # Step 1: find relevant lines
    hits = shell("grep -n 'parse_error' src/parser.py")
    
    # Step 2: read surrounding context
    lines = read_file("src/parser.py").splitlines()
    for i, line in enumerate(lines):
        if "parse_error" in line:
            context = "\n".join(lines[max(0,i-5):i+10])
    
    # Step 3: apply patch
    patched = read_file("src/parser.py").replace(
        "raise parse_error(msg)",
        "raise ParseError(msg, context=ctx)"
    )
    write_file("src/parser.py", patched)
    
    # Step 4: run tests and return result
    test_output = shell("python -m pytest tests/test_parser.py -x -q")
    return {"patch_applied": True, "tests": test_output}
```
```

## Implementation Details

### Security Model

The `SandboxExecutor` implements several security measures:

1. AST parsing to prevent dangerous imports and function calls
2. Restricted `__builtins__` with only safe functions
3. Controlled access to system resources through tool bindings
4. Execution timeouts to prevent infinite loops

### Benefits Over Traditional Approaches

- **Up to 20% higher success rate** than JSON or text tool-calling baselines on complex multi-tool tasks
- **~30% fewer interaction steps** than equivalent JSON-based agents
- Better alignment with how LLMs are trained (more code examples than tool-calling examples)
- Particularly effective for open-source models

## Benchmark Results

Phase 1 of the implementation plan includes running 20 SWE-bench Verified instances to compare turn count and resolve rate against the baseline. The benchmark script is included and ready to execute.

## Contributing

This is a proof-of-concept implementation of the CodeMode architecture for SWE-bench tasks. Contributions to improve security, performance, or functionality are welcome.