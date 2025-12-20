#!/bin/bash

# Full Training Script for CS461 Final Project
# This runs the complete training for submission (20 epochs, 2000 episodes)

echo "=================================================="
echo "CS461 Final Project - Full Training Mode"
echo "=================================================="
echo ""
echo "This will run:"
echo "  Part 1: Fashion-MNIST CNN (20 epochs)"
echo "  Part 2: Baseline DQN (2000 episodes)"
echo "  Part 2: Sensor Noise DQN (2000 episodes)"
echo "  Part 2: Reward Shaping DQN (2000 episodes)"
echo ""
echo "⚠️  WARNING: This will take 4-6 hours total!"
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

echo "[1/2] Training CNN model (20 epochs)..."
python train.py --model cnn --epochs 20 --batch_size 64 --lr 0.001

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ CNN training complete!"

    echo ""
    echo "[2/2] Training CNN with data augmentation (20 epochs)..."
    python train.py --model cnn --epochs 20 --batch_size 64 --lr 0.001 --augment

    if [ $? -eq 0 ]; then
        echo "✓ Augmented CNN training complete!"
    else
        echo "⚠️  Augmented training failed, continuing..."
    fi

    echo ""
    echo "Generating visualizations..."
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

echo "[1/3] Training baseline DQN (2000 episodes)..."
echo "Estimated time: 1-2 hours"
python train_baseline.py --episodes 2000 --print_every 100

if [ $? -eq 0 ]; then
    echo "✓ Baseline training complete!"
else
    echo "✗ Baseline training failed"
    exit 1
fi

echo ""
echo "[2/3] Training with sensor noise modification (2000 episodes)..."
echo "Estimated time: 1-2 hours"
python train_modified.py --type sensor --episodes 2000 --print_every 100

if [ $? -eq 0 ]; then
    echo "✓ Sensor modification complete!"
else
    echo "✗ Sensor modification failed"
    exit 1
fi

echo ""
echo "[3/3] Training with reward shaping modification (2000 episodes)..."
echo "Estimated time: 1-2 hours"
python train_modified.py --type reward --episodes 2000 --print_every 100

if [ $? -eq 0 ]; then
    echo "✓ Reward modification complete!"
else
    echo "✗ Reward modification failed"
    exit 1
fi

echo ""
echo "Evaluating baseline model..."
python evaluate.py --model ../models/part2/baseline_best.pth --type baseline --episodes 100

echo ""
echo "Evaluating sensor noise model..."
python evaluate.py --model ../models/part2/sensor_best.pth --type sensor --episodes 100

echo ""
echo "Evaluating reward shaping model..."
python evaluate.py --model ../models/part2/reward_best.pth --type reward --episodes 100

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
echo "ALL TRAINING COMPLETE! 🎉"
echo "=================================================="
echo ""
echo "Results saved to:"
echo "  📁 models/part1/ - Trained Fashion-MNIST models"
echo "  📁 models/part2/ - Trained DQN agents"
echo "  📊 results/part1/ - Fashion-MNIST plots and metrics"
echo "  📊 results/part2/ - Lunar Lander plots and comparisons"
echo ""
echo "Next steps:"
echo "  1. ✏️  Fill out REPORT_TEMPLATE.md with your results"
echo "  2. 🎥 Record 5-7 minute demo video"
echo "  3. 📦 Submit report, code, and video"
echo ""
echo "Good luck! 🚀"
echo "=================================================="
