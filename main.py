"""
==============================================================================
Main Entrypoint for TP4 Deep Learning Exercises
==============================================================================
This script provides a command-line interface (CLI) to run the different
exercises defined in the project.

Usage:
    - To run the U-Net segmentation exercise (Exercise 1):
        python3 main.py --exercise 1

    - To run the Conv3D classification exercise (Exercise 2):
        python3 main.py --exercise 2
"""

import argparse
import sys

def main():
    """
    Parses command-line arguments and executes the selected exercise.
    """
    parser = argparse.ArgumentParser(
        description="Main entrypoint for TP4 Deep Learning exercises.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        '--exercise',
        type=int,
        choices=[1, 2],
        required=True,
        help=(
            "The exercise to run:\n"
            "  1: Run the 2D U-Net segmentation task.\n"
            "  2: Run the 3D ConvNet classification task."
        )
    )
    
    args = parser.parse_args()
    
    if args.exercise == 1:
        print("="*70)
        print("Executing Exercise 1: U-Net for 2D Medical Segmentation")
        print("="*70 + "\n")
        from exercises.exercise_1_unet import run_unet_exercise
        run_unet_exercise()
        
    elif args.exercise == 2:
        print("="*70)
        print("Executing Exercise 2: Conv3D for 3D Volumetric Classification")
        print("="*70 + "\n")
        from exercises.exercise_2_conv3d import run_conv3d_exercise
        run_conv3d_exercise()
        
    else:
        # This case is technically unreachable due to `choices` in argparse,
        # but it's good practice to have a fallback.
        print(f"Error: Unknown exercise '{args.exercise}'", file=sys.stderr)
        parser.print_help()
        sys.exit(1)

    print("\n" + "="*70)
    print(f"✓ Exercise {args.exercise} completed successfully!")
    print("="*70)

if __name__ == '__main__':
    main()