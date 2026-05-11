import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from minisweagent.environments.rlm import RLMEnvironment, RLMEnvironmentConfig


class TestRLMEnvironmentConfig:
    def test_default_values(self):
        config = RLMEnvironmentConfig()
        assert config.cwd == ""
        assert config.env == {}
        assert config.timeout == 60
        assert config.execution_mode == "bash"


class TestRLMEnvironmentPythonMode:
    """Tests for python execution mode — model writes Python directly in the REPL."""

    def test_basic_execution(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            result = env.execute({"command": "print('hello world')"})
            assert result["returncode"] == 0
            assert "hello world" in result["output"]
        finally:
            env.cleanup()

    def test_os_getcwd_returns_real_cwd(self):
        """os.getcwd() should return the configured cwd, not /tmp/repl_env_*."""
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            result = env.execute({"command": "print(os.getcwd())"})
            assert result["returncode"] == 0
            assert "/tmp" in result["output"]
        finally:
            env.cleanup()

    def test_import_os_does_not_bypass_shim(self):
        """'import os' inside exec should return our shim, not the real os."""
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            result = env.execute({"command": "import os; print(os.getcwd())"})
            assert result["returncode"] == 0
            assert "/tmp" in result["output"]
        finally:
            env.cleanup()

    def test_state_persists_across_steps(self):
        """Variables survive between execute calls in python mode."""
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            env.execute({"command": "my_var = 'persisted'"})
            result = env.execute({"command": "print(my_var)"})
            assert result["returncode"] == 0
            assert "persisted" in result["output"]
        finally:
            env.cleanup()

    def test_os_chdir_persists(self):
        """os.chdir() in python mode should persist across steps."""
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            env.execute({"command": "import os; os.chdir('/home')"})
            assert env._cwd_ref[0] == "/home"
            result = env.execute({"command": "import os; print(os.getcwd())"})
            assert result["returncode"] == 0
            assert "/home" in result["output"]
        finally:
            env.cleanup()

    def test_relative_file_ops_work(self):
        """Relative file operations (Path('foo.txt')) should work in tracked cwd."""
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            env.execute({"command": "from pathlib import Path; Path('_rlm_test_file.txt').write_text('hello')"})
            result = env.execute({"command": "from pathlib import Path; print(Path('_rlm_test_file.txt').read_text())"})
            assert result["returncode"] == 0
            assert "hello" in result["output"]
            Path("/tmp/_rlm_test_file.txt").unlink(missing_ok=True)
        finally:
            env.cleanup()

    def test_command_failure(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            result = env.execute({"command": "raise ValueError('oops')"})
            assert result["returncode"] == 1
            assert "ValueError" in result["exception_info"]
        finally:
            env.cleanup()

    def test_empty_command(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            result = env.execute({"command": ""})
            assert result["returncode"] == 0
            assert result["output"] == ""
        finally:
            env.cleanup()

    def test_custom_cwd(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env = RLMEnvironment(cwd=temp_dir, execution_mode="python")
            try:
                result = env.execute({"command": "print(os.getcwd())"})
                assert result["returncode"] == 0
                assert temp_dir in result["output"]
            finally:
                env.cleanup()

    def test_cwd_parameter_override(self):
        with tempfile.TemporaryDirectory() as temp_dir1, tempfile.TemporaryDirectory() as temp_dir2:
            env = RLMEnvironment(cwd=temp_dir1, execution_mode="python")
            try:
                result = env.execute({"command": "print(os.getcwd())"}, cwd=temp_dir2)
                assert result["returncode"] == 0
                assert temp_dir2 in result["output"]
            finally:
                env.cleanup()

    def test_sentinel_submission(self):
        """COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT raises Submitted."""
        from minisweagent.exceptions import Submitted

        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            with pytest.raises(Submitted):
                env.execute({"command": "print('COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nsubmission here')"})
        finally:
            env.cleanup()


class TestRLMEnvironmentBashMode:
    """Tests for bash execution mode — model writes bash commands."""

    def test_basic_execution(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="bash")
        try:
            result = env.execute({"command": "echo 'hello world'"})
            assert result["returncode"] == 0
            assert "hello world" in result["output"]
        finally:
            env.cleanup()

    def test_cd_persists(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="bash")
        try:
            env.execute({"command": "cd /home"})
            assert env._cwd == "/home"
            result = env.execute({"command": "pwd"})
            assert result["returncode"] == 0
            assert "/home" in result["output"]
        finally:
            env.cleanup()

    def test_cd_invalid_directory(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="bash")
        try:
            result = env.execute({"command": "cd /nonexistent_dir_12345"})
            assert result["returncode"] == 1
            assert "No such file or directory" in result["output"]
        finally:
            env.cleanup()

    def test_command_failure(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="bash")
        try:
            result = env.execute({"command": "exit 1"})
            assert result["returncode"] == 1
        finally:
            env.cleanup()

    def test_multiline_output(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="bash")
        try:
            result = env.execute({"command": "echo -e 'line1\\nline2\\nline3'"})
            assert result["returncode"] == 0
            output_lines = result["output"].strip().split("\n")
            assert len(output_lines) == 3
        finally:
            env.cleanup()

    def test_shell_pipes(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="bash")
        try:
            result = env.execute({"command": "echo 'hello world' | grep 'world'"})
            assert result["returncode"] == 0
            assert "hello world" in result["output"]
        finally:
            env.cleanup()

    def test_file_operations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env = RLMEnvironment(cwd=temp_dir, execution_mode="bash")
            try:
                env.execute({"command": "echo 'test content' > test.txt"})
                result = env.execute({"command": "cat test.txt"})
                assert result["returncode"] == 0
                assert "test content" in result["output"]
            finally:
                env.cleanup()

    def test_env_variables(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="bash", env={"MY_TEST_VAR": "hello"})
        try:
            result = env.execute({"command": "echo $MY_TEST_VAR"})
            assert result["returncode"] == 0
            assert "hello" in result["output"]
        finally:
            env.cleanup()

    def test_cwd_parameter_override(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env = RLMEnvironment(cwd="/tmp", execution_mode="bash")
            try:
                result = env.execute({"command": "pwd"}, cwd=temp_dir)
                assert result["returncode"] == 0
                assert temp_dir in result["output"]
            finally:
                env.cleanup()


class TestRLMEnvironmentGeneral:
    """Tests that apply to both modes."""

    def test_serialize(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            result = env.serialize()
            assert "info" in result
            assert "config" in result["info"]
            assert "rlm.RLMEnvironment" in result["info"]["config"]["environment_type"]
        finally:
            env.cleanup()

    def test_get_template_vars(self):
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        try:
            vars = env.get_template_vars()
            assert "cwd" in vars
            assert vars["cwd"] == "/tmp"
        finally:
            env.cleanup()

    def test_context_manager(self):
        with RLMEnvironment(cwd="/tmp", execution_mode="python") as env:
            result = env.execute({"command": "print('ok')"})
            assert result["returncode"] == 0

    def test_self_test_probes_on_init(self):
        """The probe command should run successfully on __init__."""
        env = RLMEnvironment(cwd="/tmp", execution_mode="python")
        env.cleanup()
        env = RLMEnvironment(cwd="/tmp", execution_mode="bash")
        env.cleanup()

    def test_default_cwd_uses_process_cwd(self):
        env = RLMEnvironment(execution_mode="python")
        try:
            assert env._cwd == os.getcwd()
        finally:
            env.cleanup()
