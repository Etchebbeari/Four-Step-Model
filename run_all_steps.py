#!/usr/bin/env python3
"""
Run all four steps of the highway planning model in sequence.
"""

import subprocess
import sys
import os
from pathlib import Path

def run_step(step_num, script_name):
    """
    Run a single step of the model.
    """
    print("\n" + "="*100)
    print(f"RUNNING STEP {step_num}: {script_name}")
    print("="*100 + "\n")
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False
        )
        print(f"\n✓ Step {step_num} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Step {step_num} failed with error code {e.returncode}")
        return False
    except Exception as e:
        print(f"\n✗ Error running Step {step_num}: {str(e)}")
        return False

def main():
    """
    Run all four steps of the model.
    """
    print("\n" + "#"*100)
    print("# FOUR-STEP HIGHWAY PLANNING MODEL")
    print("# Complete workflow execution")
    print("#"*100)
    
    # Check if HTS.xlsx exists
    if not Path('HTS.xlsx').exists():
        print("\n✗ Error: HTS.xlsx not found in current directory!")
        print("  Please ensure HTS.xlsx is in the same directory as the scripts.")
        sys.exit(1)
    
    steps = [
        (1, "step1_trip_generation.py"),
        (2, "step2_trip_distribution.py"),
        (3, "step3_mode_choice.py"),
        (4, "step4_network_assignment.py")
    ]
    
    results = []
    
    for step_num, script_name in steps:
        success = run_step(step_num, script_name)
        results.append((step_num, script_name, success))
        
        if not success:
            print(f"\n⚠ Warning: Step {step_num} did not complete successfully.")
            print("  Continue to next step? (y/n): ", end="")
            response = input().strip().lower()
            if response != 'y':
                break
    
    # Summary
    print("\n" + "#"*100)
    print("# EXECUTION SUMMARY")
    print("#"*100)
    
    for step_num, script_name, success in results:
        status = "✓ COMPLETED" if success else "✗ FAILED"
        print(f"Step {step_num}: {status}")
    
    # Check output files
    print("\n" + "#"*100)
    print("# OUTPUT FILES")
    print("#"*100)
    
    output_files = [
        "step1_trip_generation_results.csv",
        "step2_trip_distribution_results.csv",
        "step3_mode_choice_results.csv",
        "step4_network_assignment_results.csv"
    ]
    
    for output_file in output_files:
        if Path(output_file).exists():
            file_size = Path(output_file).stat().st_size
            print(f"✓ {output_file} ({file_size} bytes)")
        else:
            print(f"✗ {output_file} (NOT FOUND)")
    
    print("\n" + "#"*100)
    print("# WORKFLOW COMPLETE")
    print("#"*100 + "\n")

if __name__ == "__main__":
    main()
