#!/usr/bin/env python3
"""
Script to run the CodeMode agent on SWE-bench instances for benchmarking.
This implements Phase 1 of the implementation plan by running 20 SWE-bench 
Verified instances and comparing turn count and resolve rate against baseline.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from minisweagent import load_agent, load_config, load_env, load_model
from minisweagent.config.benchmarks.swebench import SWEbenchInstance


def run_codemode_on_instances(
    instances: List[SWEbenchInstance],
    config_path: str,
    output_dir: str,
    max_workers: int = 1,
) -> List[Dict]:
    """
    Run the CodeMode agent on a list of SWE-bench instances.
    """
    results = []
    
    for i, instance in enumerate(instances):
        print(f"Running instance {i+1}/{len(instances)}: {instance['instance_id']}")
        
        # Set up output path for this instance
        instance_output_dir = Path(output_dir) / instance['instance_id']
        instance_output_dir.mkdir(parents=True, exist_ok=True)
        output_path = instance_output_dir / "trajectory.json"
        
        # Load components
        config = load_config(config_path)
        model = load_model(config.model)
        env = load_env(instance, config.environment)
        agent = load_agent(model, env, config.agent)
        
        # Run the agent
        start_time = time.time()
        try:
            result = agent.run(
                task=instance["problem_statement"],
                repo=instance["repo"],
                instance_id=instance["instance_id"],
                problem_statement=instance["problem_statement"],
                hints=instance.get("hints_text", ""),
                setup=instance.get("setup", "")
            )
            runtime = time.time() - start_time
            
            # Record results
            result_entry = {
                "instance_id": instance["instance_id"],
                "status": result.get("exit_status", "unknown"),
                "resolved": "submitted" in result,
                "runtime": runtime,
                "n_calls": agent.n_calls,
                "cost": agent.cost,
                "output_path": str(output_path),
                "turn_count": len(agent.messages) // 2 if hasattr(agent, 'messages') else 0  # Approximation
            }
            
        except Exception as e:
            runtime = time.time() - start_time
            result_entry = {
                "instance_id": instance["instance_id"],
                "status": "ERROR",
                "resolved": False,
                "runtime": runtime,
                "error": str(e),
                "n_calls": getattr(agent, 'n_calls', 0) if 'agent' in locals() else 0,
                "cost": getattr(agent, 'cost', 0) if 'agent' in locals() else 0,
                "output_path": str(output_path),
                "turn_count": len(agent.messages) // 2 if 'agent' in locals() and hasattr(agent, 'messages') else 0
            }
        
        results.append(result_entry)
        print(f"  Result: {result_entry['status']} (Resolved: {result_entry['resolved']})")
        
        # Save individual result
        with open(instance_output_dir / "result.json", "w") as f:
            json.dump(result_entry, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run CodeMode agent on SWE-bench instances")
    parser.add_argument("--config", type=str, default="codemode_mini", 
                       help="Path to config file or config name")
    parser.add_argument("--instances-file", type=str, required=True,
                       help="Path to JSONL file with SWE-bench instances")
    parser.add_argument("--output-dir", type=str, default="./codemode_results",
                       help="Directory to store results")
    parser.add_argument("--max-workers", type=int, default=1,
                       help="Number of parallel workers")
    parser.add_argument("--count", type=int, default=20,
                       help="Number of instances to run (default: 20)")
    
    args = parser.parse_args()
    
    # Load instances
    instances = []
    with open(args.instances_file, 'r') as f:
        for line in f:
            instance = json.loads(line.strip())
            instances.append(instance)
    
    # Limit to specified count
    instances = instances[:args.count]
    
    print(f"Loaded {len(instances)} instances")
    print(f"Using config: {args.config}")
    print(f"Output directory: {args.output_dir}")
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Run benchmark
    results = run_codemode_on_instances(
        instances=instances,
        config_path=args.config,
        output_dir=args.output_dir,
        max_workers=args.max_workers
    )
    
    # Calculate summary statistics
    total_instances = len(results)
    resolved_instances = sum(1 for r in results if r['resolved'])
    avg_turn_count = sum(r['turn_count'] for r in results) / total_instances if total_instances > 0 else 0
    avg_runtime = sum(r['runtime'] for r in results) / total_instances if total_instances > 0 else 0
    total_cost = sum(r['cost'] for r in results)
    
    summary = {
        "total_instances": total_instances,
        "resolved_instances": resolved_instances,
        "resolve_rate": resolved_instances / total_instances if total_instances > 0 else 0,
        "avg_turn_count": avg_turn_count,
        "avg_runtime": avg_runtime,
        "total_cost": total_cost,
        "results": results
    }
    
    # Save summary
    summary_path = Path(args.output_dir) / "summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\nBenchmark Summary:")
    print(f"  Total instances: {summary['total_instances']}")
    print(f"  Resolved: {summary['resolved_instances']}")
    print(f"  Resolve rate: {summary['resolve_rate']:.2%}")
    print(f"  Avg. turn count: {summary['avg_turn_count']:.2f}")
    print(f"  Avg. runtime: {summary['avg_runtime']:.2f}s")
    print(f"  Total cost: ${summary['total_cost']:.4f}")
    
    print(f"\nResults saved to: {summary_path}")


if __name__ == "__main__":
    main()