"""Codemode agent class that executes Python scripts instead of single bash commands.
Based on the concept from Cloudflare's Code Mode and CodeAct (Wang et al., ICML 2024).
"""

import json
import logging
import traceback
import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from jinja2 import StrictUndefined, Template
from pydantic import BaseModel

from minisweagent import Environment, Model, __version__
from minisweagent.agents.default import DefaultAgent, AgentConfig
from minisweagent.exceptions import InterruptAgentFlow, LimitsExceeded
from minisweagent.utils.serialize import recursive_merge


class CodeModeAgentConfig(AgentConfig):
    """Configuration for the CodeMode agent."""
    system_template: str
    instance_template: str
    step_limit: int = 0
    cost_limit: float = 3.0
    output_path: Path | None = None
    # Additional codemode-specific configuration
    max_script_execution_time: int = 60  # seconds
    max_output_length: int = 10000  # characters


class SandboxExecutor:
    """Sandbox executor that runs Python code with restricted bindings."""
    
    def __init__(self, env: Environment):
        self.env = env
        self.logger = logging.getLogger("sandbox_executor")
        
    def execute_code(self, code: str, timeout: int = 60) -> tuple[Union[Dict, str], bool]:
        """
        Execute Python code in a restricted environment.
        Returns (result, success) tuple.
        """
        try:
            # Parse the code to ensure it's valid Python and contains a run() function
            tree = ast.parse(code)
            
            # Check for forbidden imports or dangerous constructs
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    # Allow only safe imports if any are needed
                    for alias in node.names:
                        if alias.name not in ['os', 'sys', 'time', 're', 'json', 'pathlib']:
                            raise ValueError(f"Import of '{alias.name}' is not allowed")
                elif isinstance(node, ast.ImportFrom):
                    # Only allow imports from specific safe modules
                    if node.module not in ['os', 'sys', 'time', 're', 'json', 'pathlib']:
                        raise ValueError(f"Import from '{node.module}' is not allowed")
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id in ['exec', 'eval', '__import__', 'compile']:
                        raise ValueError(f"Call to '{node.func.id}' is not allowed")
            
            # Extract the run() function from the code
            run_func_found = False
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == 'run':
                    run_func_found = True
                    break
            
            if not run_func_found:
                return {"error": "No 'run()' function found in the code"}, False
            
            # Prepare the restricted environment with tool bindings
            restricted_globals = {
                '__builtins__': {
                    'len': len, 'range': range, 'enumerate': enumerate, 'zip': zip,
                    'map': map, 'filter': filter, 'sum': sum, 'min': min, 'max': max,
                    'str': str, 'int': int, 'float': float, 'bool': bool, 'list': list,
                    'dict': dict, 'tuple': tuple, 'set': set, 'sorted': sorted,
                    'reversed': reversed, 'abs': abs, 'round': round, 'pow': pow,
                    'print': print, 'repr': repr, 'type': type, 'isinstance': isinstance,
                    'issubclass': issubclass, 'hasattr': hasattr, 'getattr': getattr,
                    'setattr': setattr, 'delattr': delattr, 'property': property,
                    'staticmethod': staticmethod, 'classmethod': classmethod,
                    'super': super, 'object': object, 'Exception': Exception,
                    'ValueError': ValueError, 'TypeError': TypeError, 'KeyError': KeyError,
                    'IndexError': IndexError, 'AttributeError': AttributeError,
                    'RuntimeError': RuntimeError, 'NameError': NameError,
                    'ZeroDivisionError': ZeroDivisionError, 'AssertionError': AssertionError,
                    'ImportError': ImportError, 'ModuleNotFoundError': ModuleNotFoundError,
                    'OSError': OSError, 'IOError': IOError, 'FileNotFoundError': FileNotFoundError,
                    'PermissionError': PermissionError, 'NotImplementedError': NotImplementedError,
                    'StopIteration': StopIteration, 'GeneratorExit': GeneratorExit,
                    'SystemExit': SystemExit, 'KeyboardInterrupt': KeyboardInterrupt,
                }
            }
            
            # Add tool bindings to the global namespace
            bindings = SWEToolBindings(self.env)
            restricted_globals.update({
                'shell': bindings.shell,
                'read_file': bindings.read_file,
                'write_file': bindings.write_file,
                'list_dir': bindings.list_dir,
                'search': bindings.search,
                'run_tests': bindings.run_tests,
                'apply_patch': bindings.apply_patch,
                'git_status': bindings.git_status,
                'finish': bindings.finish,
                'time': __import__('time'),
                're': __import__('re'),
                'json': __import__('json'),
                'pathlib': __import__('pathlib'),
            })
            
            # Execute the code
            exec(code, restricted_globals)
            
            # Call the run() function
            if 'run' in restricted_globals:
                result = restricted_globals['run']()
                return result, True
            else:
                return {"error": "Function 'run' was not defined properly"}, False
                
        except Exception as e:
            error_msg = f"Execution error: {str(e)}\nTraceback: {traceback.format_exc()}"
            self.logger.error(error_msg)
            return {"error": error_msg}, False


class SWEToolBindings:
    """Tool bindings for the SWE-bench environment."""
    
    def __init__(self, env: Environment):
        self.env = env
        self.logger = logging.getLogger("swe_tool_bindings")
    
    def shell(self, command: str, timeout: int = 30) -> str:
        """Run a bash command, return stdout+stderr."""
        try:
            # Execute the command in the environment
            result = self.env.execute({"name": "shell", "arguments": {"command": command}})
            return result.get("content", "") if isinstance(result, dict) else str(result)
        except Exception as e:
            self.logger.error(f"Shell command failed: {command}, error: {str(e)}")
            return f"Error executing command: {str(e)}"
    
    def read_file(self, path: str) -> str:
        """Read a file from the repo."""
        try:
            # Assuming the environment provides a way to read files
            result = self.env.execute({"name": "read_file", "arguments": {"path": path}})
            return result.get("content", "") if isinstance(result, dict) else str(result)
        except Exception as e:
            self.logger.error(f"Failed to read file {path}: {str(e)}")
            return f"Error reading file {path}: {str(e)}"
    
    def write_file(self, path: str, content: str) -> None:
        """Write content to a file."""
        try:
            # Assuming the environment provides a way to write files
            result = self.env.execute({"name": "write_file", "arguments": {"path": path, "content": content}})
            return result
        except Exception as e:
            self.logger.error(f"Failed to write file {path}: {str(e)}")
            return f"Error writing file {path}: {str(e)}"
    
    def list_dir(self, path: str = ".") -> list[str]:
        """List directory contents."""
        try:
            result = self.env.execute({"name": "list_files", "arguments": {"path": path}})
            return result.get("content", []) if isinstance(result, dict) else []
        except Exception as e:
            self.logger.error(f"Failed to list directory {path}: {str(e)}")
            return []
    
    def search(self, pattern: str, path: str = ".") -> list[str]:
        """Recursive grep-style search."""
        try:
            result = self.env.execute({"name": "search", "arguments": {"pattern": pattern, "path": path}})
            return result.get("content", []) if isinstance(result, dict) else []
        except Exception as e:
            self.logger.error(f"Failed to search for {pattern} in {path}: {str(e)}")
            return []
    
    def run_tests(self, test_path: str = None, flags: str = "-x -q") -> dict:
        """Run pytest, return structured output."""
        try:
            cmd = f"python -m pytest {test_path or ''} {flags}".strip()
            result = self.env.execute({"name": "shell", "arguments": {"command": cmd}})
            return {"output": result.get("content", ""), "success": "failed" not in result.get("content", "").lower()}
        except Exception as e:
            self.logger.error(f"Failed to run tests: {str(e)}")
            return {"output": str(e), "success": False}
    
    def apply_patch(self, diff: str) -> str:
        """Apply a unified diff patch."""
        try:
            # This would need implementation based on the environment
            result = self.env.execute({"name": "apply_patch", "arguments": {"diff": diff}})
            return result.get("content", "") if isinstance(result, dict) else str(result)
        except Exception as e:
            self.logger.error(f"Failed to apply patch: {str(e)}")
            return f"Error applying patch: {str(e)}"
    
    def git_status(self) -> str:
        """Return git status."""
        try:
            result = self.env.execute({"name": "shell", "arguments": {"command": "git status"}})
            return result.get("content", "") if isinstance(result, dict) else str(result)
        except Exception as e:
            self.logger.error(f"Failed to get git status: {str(e)}")
            return f"Error getting git status: {str(e)}"
    
    def finish(self, summary: str) -> None:
        """Signal task completion - this should trigger agent termination."""
        # This would signal the agent to stop processing
        pass


class CodeModeAgent(DefaultAgent):
    """Agent that executes Python scripts instead of single bash commands."""
    
    def __init__(self, model: Model, env: Environment, *, config_class: type = CodeModeAgentConfig, **kwargs):
        super().__init__(model, env, config_class=config_class, **kwargs)
        self.sandbox = SandboxExecutor(env)
        self.logger = logging.getLogger("codemode_agent")
    
    def execute_actions(self, message: dict) -> list[dict]:
        """Execute Python code actions in message, add observation messages, return them."""
        content = message.get("content", "")
        
        # Extract Python code from the message using the expected format
        python_code_blocks = self._extract_python_code_blocks(content)
        
        if not python_code_blocks:
            # If no Python code found, treat as regular message
            return self.add_messages(
                self.model.format_message(
                    role="user",
                    content="No valid Python code block found. Please wrap your code in ```python-action ... ```",
                    extra={"error": "no_python_code_block"}
                )
            )
        
        # Execute the first Python code block found
        code = python_code_blocks[0]
        
        # Execute the code in the sandbox
        result, success = self.sandbox.execute_code(code, timeout=self.config.max_script_execution_time)
        
        # Format the result for the model
        if success:
            observation_content = f"Code executed successfully. Result: {json.dumps(result, indent=2)[:self.config.max_output_length]}"
        else:
            observation_content = f"Code execution failed. Error: {str(result)}"
        
        return self.add_messages(
            self.model.format_message(
                role="user",
                content=observation_content,
                extra={"code_execution_result": result, "success": success}
            )
        )
    
    def _extract_python_code_blocks(self, content: str) -> List[str]:
        """Extract Python code blocks wrapped in ```python-action tags."""
        pattern = r"```python-action\s*\n(.*?)\n```"
        matches = re.findall(pattern, content, re.DOTALL)
        return matches