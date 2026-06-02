#!/usr/bin/env python3
"""
Simple test script to verify the CodeMode agent with codemode_default.yaml
"""

import json
import tempfile
import os
from pathlib import Path

# Create a simple test instance
test_instance = {
    "instance_id": "test-miniswe-codemode",
    "repo": "test-repo",
    "problem_statement": "Fix a simple bug in the calculator.py file. The add function currently subtracts instead of adding.",
    "hints_text": "Look for the calculator.py file in the src directory.",
    "setup": "The calculator.py file contains functions for basic arithmetic operations.",
    "created_at": "2024-01-01T00:00:00Z",
    "version": "1.0"
}

def create_test_repo():
    """Create a temporary test repository with a buggy calculator."""
    temp_dir = Path(tempfile.mkdtemp(prefix="test_swe_repo_"))
    
    # Create src directory
    src_dir = temp_dir / "src"
    src_dir.mkdir(exist_ok=True)
    
    # Create calculator.py with a bug
    calc_content = '''# Simple calculator module
def add(a, b):
    """Add two numbers - currently buggy!"""
    return a - b  # BUG: This should be a + b

def subtract(a, b):
    """Subtract two numbers."""
    return a - b

def multiply(a, b):
    """Multiply two numbers."""
    return a * b

def divide(a, b):
    """Divide two numbers."""
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b

if __name__ == "__main__":
    print(f"5 + 3 = {add(5, 3)}")  # Should be 8 but will be 2 due to bug
    print(f"5 - 3 = {subtract(5, 3)}")
    print(f"5 * 3 = {multiply(5, 3)}")
    print(f"6 / 3 = {divide(6, 3)}")
'''
    
    with open(src_dir / "calculator.py", 'w') as f:
        f.write(calc_content)
    
    # Create a simple test file
    test_content = '''import unittest
from src.calculator import add, subtract, multiply, divide

class TestCalculator(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(5, 3), 8, "Add function should return sum of arguments")
        
    def test_subtract(self):
        self.assertEqual(subtract(5, 3), 2)
        
    def test_multiply(self):
        self.assertEqual(multiply(5, 3), 15)
        
    def test_divide(self):
        self.assertEqual(divide(6, 3), 2)

if __name__ == '__main__':
    unittest.main()
'''
    
    with open(temp_dir / "test_calculator.py", 'w') as f:
        f.write(test_content)
    
    return temp_dir

def create_test_instance_file():
    """Create a JSONL file with our test instance."""
    with open('test_instance.jsonl', 'w') as f:
        f.write(json.dumps(test_instance))
    
    print("Created test_instance.jsonl with a single test instance")

if __name__ == "__main__":
    print("Creating test repository and instance...")
    
    # Create test repository
    repo_path = create_test_repo()
    print(f"Created test repository at: {repo_path}")
    
    # Show the buggy file
    calc_path = Path(repo_path) / "src" / "calculator.py"
    print("\nBuggy calculator.py content:")
    print("="*50)
    with open(calc_path, 'r') as f:
        print(f.read())
    print("="*50)
    
    # Create test instance file
    create_test_instance_file()
    
    print(f"\nTo test the CodeMode agent, run:")
    print(f"cd {repo_path}")
    print(f"python -m minisweagent.run.codemode_benchmark \\")
    print(f"    --config codemode_default \\")
    print(f"    --instances-file {os.path.abspath('test_instance.jsonl')} \\")
    print(f"    --output-dir ./codemode_test_results \\")
    print(f"    --count 1")
    
    print(f"\nThe agent should find the bug in the add function and fix it from 'a - b' to 'a + b'")