#!/bin/bash

# Quick Training Script for CS461 Final Project
# This runs a faster version for testing (10 epochs, 500 episodes)

echo "=================================================="
echo "CS461 Final Project - Quick Training Mode"
echo "=================================================="
echo ""
echo "This will run:"
echo "  Part 1: Fashion-MNIST (10 epochs)"
echo "  Part 2: Lunar Lander (500 episodes each)"
echo ""
echo "Estimated time: 45-60 minutes"
echo ""
read -p "Press Enter to continue or Ctrl+C to cancel..."

# Create output directories
mkdir -p models/part1 models/part2 results/part1 results/part2

echo ""
echo "=================================================="
echo "PART 1: Fashion-MNIST Classification"
echo "=================================================="
echo ""

cd part1_fashion_mnist

echo "Training CNN model (10 epochs)..."
python train.py --model cnn --epochs 10 --batch_size 64 --lr 0.001

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Training complete! Generating visualizations..."
    python visualize.py --model cnn

    if [ $? -eq 0 ]; then
        echo "✓ Part 1 complete!"
    else
        echo "✗ Visualization failed"
        exit 1
    fi
else
    echo "✗ Training failed"
    exit 1
fi

cd ..

echo ""
echo "=================================================="
echo "PART 2: Lunar Lander Reinforcement Learning"
echo "=================================================="
echo ""

cd part2_lunar_lander

echo "Training baseline DQN (500 episodes)..."
python train_baseline.py --episodes 500 --print_every 50

if [ $? -eq 0 ]; then
    echo "✓ Baseline training complete!"
else
    echo "✗ Baseline training failed"
    exit 1
fi

echo ""
echo "Training with sensor noise modification (500 episodes)..."
python train_modified.py --type sensor --episodes 500 --print_every 50

if [ $? -eq 0 ]; then
    echo "✓ Sensor modification complete!"
else
    echo "✗ Sensor modification failed"
    exit 1
fi

echo ""
echo "Training with reward shaping modification (500 episodes)..."
python train_modified.py --type reward --episodes 500 --print_every 50

if [ $? -eq 0 ]; then
    echo "✓ Reward modification complete!"
else
    echo "✗ Reward modification failed"
    exit 1
fi

echo ""
echo "Generating comparison plots..."
python evaluate.py --compare

if [ $? -eq 0 ]; then
    echo "✓ Part 2 complete!"
else
    echo "✗ Comparison generation failed"
    exit 1
fi

cd ..

echo ""
echo "=================================================="
echo "ALL TRAINING COMPLETE!"
echo "=================================================="
echo ""
echo "Results saved to:"
echo "  - models/part1/"
echo "  - models/part2/"
echo "  - results/part1/"
echo "  - results/part2/"
echo ""
echo "Next steps:"
echo "  1. Review results in results/ directory"
echo "  2. Fill out REPORT_TEMPLATE.md"
echo "  3. Record demo video"
echo ""
echo "=================================================="
