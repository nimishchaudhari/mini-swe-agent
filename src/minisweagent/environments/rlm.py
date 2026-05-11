"""
RLM-backed Environment for mini-swe-agent.

Replaces mini-swe-agent's stateless subprocess bash runner with RLM's
persistent LocalREPL. The model's bash commands are executed inside the
REPL namespace, giving it persistent state, llm_query(), rlm_query(),
FINAL_VAR(), and any custom_tools you pass in.

Usage:
    from minisweagent.environments.rlm import RLMEnvironment
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.models.litellm_model import LiteLLMModel

    env = RLMEnvironment(
        lm_handler_address=("localhost", 8080),   # optional: for llm_query() inside REPL
        cwd="/repo",
        custom_tools={"search_files": my_searcher},
    )
    model = LiteLLMModel(model_name="claude-3-5-sonnet-20241022")
    agent = DefaultAgent(model=model, env=env, system_template=..., instance_template=...)
    result = agent.run(task="Fix the bug in foo.py")
"""

from __future__ import annotations

import os
import platform
import subprocess as _sp
import types
from contextlib import contextmanager
from typing import Any

from pydantic import BaseModel

from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge
from rlm.environments.local_repl import LocalREPL


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class RLMEnvironmentConfig(BaseModel):
    cwd: str = ""
    env: dict[str, str] = {}
    timeout: int = 60
    execution_mode: str = "bash"
    # "bash"   = default: model writes normal bash; wrapped in subprocess inside REPL
    # "python" = model writes Python directly into the persistent REPL (power-user mode)


# ---------------------------------------------------------------------------
# Internal bash runner (defined at module level — never exec'd, always injected)
# ---------------------------------------------------------------------------

def _run_bash_fn(cmd: str, cwd_ref: list[str], timeout: int, env_ref: dict) -> dict:
    s = cmd.strip()

    # Pure `cd` with no chaining — handle directly so cwd persists
    if s.startswith("cd ") and not any(op in s for op in ["&&", "||", ";", "|", ">"]):
        t = s[3:].strip().strip("\"'")
        t = t if os.path.isabs(t) else os.path.normpath(os.path.join(cwd_ref[0], t))
        if os.path.isdir(t):
            cwd_ref[0] = t
            return {"output": "", "returncode": 0, "exception_info": ""}
        return {"output": f"cd: {t}: No such file or directory", "returncode": 1, "exception_info": ""}

    # `cd ~` shorthand
    if s == "cd":
        cwd_ref[0] = os.path.expanduser("~")
        return {"output": "", "returncode": 0, "exception_info": ""}

    # Everything else — run in bash, capture final $PWD via marker
    try:
        r = _sp.run(
            cmd + "; echo __RLM_PWD__:$PWD",
            shell=True, executable="/bin/bash", text=True,
            cwd=cwd_ref[0], env=env_ref, timeout=timeout,
            encoding="utf-8", errors="replace",
            stdout=_sp.PIPE, stderr=_sp.STDOUT,
        )
        new_cwd = cwd_ref[0]
        clean_lines = []
        for line in r.stdout.splitlines(keepends=True):
            if line.startswith("__RLM_PWD__:"):
                new_cwd = line[len("__RLM_PWD__:"):].strip()
            else:
                clean_lines.append(line)
        cwd_ref[0] = new_cwd
        return {"output": "".join(clean_lines), "returncode": r.returncode, "exception_info": ""}
    except _sp.TimeoutExpired:
        return {"output": "", "returncode": -1, "exception_info": f"TimeoutExpired after {timeout}s"}
    except Exception as e:
        return {"output": "", "returncode": -1, "exception_info": str(e)}


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class RLMEnvironment:
    """
    A mini-swe-agent Environment backed by RLM's LocalREPL.

    In "bash" mode (default):
        The model writes normal bash commands (as it would with LocalEnvironment).
        Each command is executed via subprocess inside the persistent REPL
        namespace, so cwd changes, env vars, and Python variables accumulate
        across all agent steps.

    In "python" mode:
        The model writes Python code directly; it runs in the REPL namespace
        and has access to llm_query(), rlm_query(), FINAL_VAR(), SHOW_VARS(),
        and any custom_tools you pass.

    The COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT sentinel is honoured in both modes
    (via echo in bash mode, or print() in python mode).
    """

    def __init__(
        self,
        *,
        lm_handler_address: tuple[str, int] | None = None,
        custom_tools: dict[str, Any] | None = None,
        custom_sub_tools: dict[str, Any] | None = None,
        config_class: type = RLMEnvironmentConfig,
        **kwargs,
    ):
        self.config = config_class(**{
            k: v for k, v in kwargs.items()
            if k in config_class.model_fields
        })

        # Set cwd BEFORE anything references it
        self._cwd = self.config.cwd or os.getcwd()
        self._cwd_ref = [self._cwd]
        self._env_ref = {**os.environ, **self.config.env}

        # Build the persistent REPL
        self._repl = LocalREPL(
            lm_handler_address=lm_handler_address,
            persistent=True,
            custom_tools=custom_tools or {},
            custom_sub_tools=custom_sub_tools,
        )

        # Sync the REPL's own process cwd to our configured starting directory
        self._repl.execute_code(f"import os as _os; _os.chdir({repr(self._cwd)})")

        # Patch LocalREPL._temp_cwd so exec runs in our tracked cwd,
        # not /tmp/repl_env_* (so relative file ops work).
        @contextmanager
        def _patched_temp_cwd():
            old_cwd = os.getcwd()
            try:
                os.chdir(self._cwd_ref[0])
                yield
            finally:
                os.chdir(old_cwd)

        self._repl._temp_cwd = _patched_temp_cwd

        # Inject _run_bash as a native closure — bypasses exec/locals/globals issues entirely
        # The closure captures self._cwd_ref and self._env_ref by reference, so mutations persist
        self._repl.globals["_run_bash"] = (
            lambda cmd, _cwd, timeout: _run_bash_fn(cmd, self._cwd_ref, timeout, self._env_ref)
        )

        # Inject a shim 'os' module into the REPL namespace that:
        #  - forwards everything to the real os
        #  - overrides getcwd() to return our tracked cwd (not /tmp/repl_env_*)
        #  - overrides chdir() so it persists (LocalREPL._temp_cwd restores cwd after exec)
        real_os = os

        def _getcwd_wrapper():
            return self._cwd_ref[0]

        def _chdir_wrapper(path):
            resolved = os.path.abspath(path)
            if not os.path.isdir(resolved):
                raise real_os.error(f"[Errno 2] No such file or directory: '{path}'")
            self._cwd_ref[0] = resolved

        os_shim = types.ModuleType("os")
        for _name in dir(real_os):
            if not _name.startswith("_") or _name in ("__name__", "__doc__"):
                setattr(os_shim, _name, getattr(real_os, _name))
        os_shim.getcwd = _getcwd_wrapper
        os_shim.chdir = _chdir_wrapper
        self._repl.globals["os"] = os_shim

        # Patch __import__ so that `import os` inside exec() returns our shim,
        # not the real os from sys.modules.
        real_import = __import__  # built-in __import__

        def _custom_import(name, *args, **kwargs):
            if name == "os":
                return os_shim
            return real_import(name, *args, **kwargs)

        self._repl.globals["__builtins__"]["__import__"] = _custom_import

        # Convenience helpers injected into REPL so model can use pwd/ls naturally
        self._repl.globals["pwd"] = lambda: print(self._cwd_ref[0])
        self._repl.globals["ls"] = lambda path=".": print(
            "\n".join(sorted(os.listdir(
                self._cwd_ref[0] if path == "." else os.path.join(self._cwd_ref[0], path)
            )))
        )

        # Sanity check
        probe = self.execute({"command": "print('RLM ready') if True else None"
                              if self.config.execution_mode == "python"
                              else "echo RLM ready"})
        if probe["returncode"] != 0:
            raise RuntimeError(f"RLMEnvironment self-test failed: {probe}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _execute_bash_mode(self, command: str) -> dict[str, Any]:
        cmd_repr = repr(command)
        code = f"rlm_last_result = _run_bash({cmd_repr}, None, {self.config.timeout})"
        repl_result = self._repl.execute_code(code)
        # rlm_last_result doesn't start with _ so LocalREPL saves it to locals
        output_dict = self._repl.locals.get("rlm_last_result") or {
            "output": repl_result.stderr or repl_result.stdout,
            "returncode": 1 if repl_result.stderr else 0,
            "exception_info": repl_result.stderr or "",
        }
        self._cwd = self._cwd_ref[0]
        return output_dict

    def _execute_python_mode(self, code: str) -> dict[str, Any]:
        repl_result = self._repl.execute_code(code)
        combined = repl_result.stdout
        if repl_result.stderr:
            combined += ("\n" if combined else "") + repl_result.stderr
        return {
            "output": combined,
            "returncode": 1 if repl_result.stderr else 0,
            "exception_info": repl_result.stderr or "",
            "rlm_calls": [c.to_dict() for c in repl_result.rlm_calls],
            "final_answer": repl_result.final_answer,
        }

    def _check_finished(self, output: dict) -> None:
        sentinel = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == sentinel and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted({
                "role": "exit",
                "content": submission,
                "extra": {"exit_status": "Submitted", "submission": submission},
            })

    # ------------------------------------------------------------------
    # mini-swe-agent Environment protocol
    # ------------------------------------------------------------------

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """
        Execute an action dict from mini-swe-agent.

        In "bash" mode:   action["command"] is a bash string.
        In "python" mode: action["command"] is Python source.

        Returns a dict with at least:
            output: str         combined stdout/stderr
            returncode: int     0 = success
            exception_info: str
        """
        command = action.get("command", "")
        if not command.strip():
            return {"output": "", "returncode": 0, "exception_info": ""}

        # Per-call cwd override
        if cwd:
            self._cwd = cwd
            self._cwd_ref[0] = cwd
            self._repl.execute_code(f"import os as _os; _os.chdir({repr(cwd)})")

        if self.config.execution_mode == "python":
            output = self._execute_python_mode(command)
        else:
            output = self._execute_bash_mode(command)

        self._check_finished(output)
        return output

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(
            self.config.model_dump(),
            platform.uname()._asdict(),
            os.environ,
            {"cwd": self._cwd},
            kwargs,
        )

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }

    def cleanup(self) -> None:
        self._repl.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cleanup()



