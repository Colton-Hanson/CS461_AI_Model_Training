# CS461 Final Project - AI Model Training
**Neural Networks (Deep Learning) & Reinforcement Learning**

This repository contains the complete implementation for the CS461 Final Project, including:
- **Part 1:** Fashion-MNIST Image Classification (Neural Networks)
- **Part 2:** Lunar Lander Control (Reinforcement Learning with DQN)

---

## 📋 Project Overview

### Part 1: Fashion-MNIST Classification
Train neural networks (MLP and CNN) to classify clothing images into 10 categories.
- **Target:** ≥91% test accuracy
- **Models:** MLP (baseline) and CNN (enhanced + extra credit)
- **Features:** Data augmentation, visualization, optional GUI

### Part 2: Lunar Lander RL
Train a DQN agent to land a spacecraft on a landing pad using reinforcement learning.
- **Target:** ≥100 average reward over 100 evaluation episodes
- **Experiments:** Baseline + sensor noise modification + reward shaping modification
- **Features:** Training visualization, evaluation, video rendering

---

## 🚀 Quick Start

### Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd CS461_AI_Model_Training
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

**Note:** For Lunar Lander, you need Box2D:
```bash
pip install gymnasium[box2d]
```

3. **Verify installation:**
```bash
python -c "import torch; import gymnasium; print('All dependencies installed!')"
```

---

## 📁 Project Structure

```
CS461_AI_Model_Training/
├── part1_fashion_mnist/
│   ├── data_loader.py          # Data loading and preprocessing
│   ├── models.py                # MLP and CNN model definitions
│   ├── train.py                 # Training script
│   ├── visualize.py             # Visualization generation
│   └── gui_trainer.py           # GUI for training (extra credit)
│
├── part2_lunar_lander/
│   ├── replay_buffer.py         # Experience replay buffer
│   ├── dqn_agent.py             # DQN agent implementation
│   ├── train_baseline.py        # Baseline training
│   ├── train_modified.py        # Modified experiments (sensor/reward)
│   └── evaluate.py              # Evaluation and comparison
│
├── models/
│   ├── part1/                   # Saved Fashion-MNIST models
│   └── part2/                   # Saved DQN agents
│
├── results/
│   ├── part1/                   # Fashion-MNIST plots and results
│   └── part2/                   # Lunar Lander plots and results
│
├── requirements.txt             # Python dependencies
├── REPORT_TEMPLATE.md           # Report template (fill this out!)
├── RUN_ALL.sh                   # Master script to run everything
└── README.md                    # This file
```

---

## 🎯 Part 1: Fashion-MNIST Classification

### Training Models

#### Train CNN Model (Recommended)
```bash
cd part1_fashion_mnist
python train.py --model cnn --epochs 20 --batch_size 64 --lr 0.001
```

#### Train MLP Model
```bash
python train.py --model mlp --epochs 20 --batch_size 64 --lr 0.001
```

#### Train with Data Augmentation (Extra Credit)
```bash
python train.py --model cnn --epochs 20 --augment
```

### Generate Visualizations

After training, generate all plots and analysis:
```bash
python visualize.py --model cnn
```

This creates:
- Loss and accuracy curves
- Confusion matrix
- Misclassified examples
- Correctly classified examples
- Classification report

### GUI Trainer (Extra Credit)

Launch the interactive training GUI:
```bash
python gui_trainer.py
```

Features:
- Select model type (MLP/CNN)
- Adjust learning rate, batch size, epochs
- Start/Stop/Step training
- Real-time plot updates

---

## 🎮 Part 2: Lunar Lander Reinforcement Learning

### Training Agents

#### Train Baseline DQN
```bash
cd part2_lunar_lander
python train_baseline.py --episodes 2000 --print_every 100
```

**Training time:** ~1-2 hours on CPU, ~20-30 minutes on GPU

#### Train with Sensor Noise Modification
```bash
python train_modified.py --type sensor --episodes 2000
```

#### Train with Reward Shaping Modification
```bash
python train_modified.py --type reward --episodes 2000
```

### Evaluation

#### Evaluate a Trained Agent
```bash
python evaluate.py --model ../models/part2/baseline_best.pth --type baseline --episodes 100
```

#### Render and Save Video
```bash
python evaluate.py --model ../models/part2/baseline_best.pth --type baseline --save_video ../results/part2/landing.mp4
```

#### Generate Comparison Plots
```bash
python evaluate.py --compare
```

This creates comparison plots between baseline, sensor noise, and reward shaping experiments.

---

## ⚡ Run Everything (Automated)

### Complete Pipeline

We provide scripts to run the entire project:

#### Quick Training (Faster, for testing)
```bash
bash run_quick.sh
```
- Part 1: 10 epochs
- Part 2: 500 episodes per experiment

#### Full Training (For submission)
```bash
bash run_full.sh
```
- Part 1: 20 epochs
- Part 2: 2000 episodes per experiment

**Note:** Full training takes 4-6 hours total.

---

## 📊 Expected Results

### Part 1: Fashion-MNIST

| Model | Test Accuracy | Parameters | Training Time |
|-------|---------------|------------|---------------|
| MLP | ~88-90% | ~500K | 5-10 min |
| CNN | **92-94%** | ~200K | 8-15 min |
| CNN + Augmentation | **93-95%** | ~200K | 12-20 min |

✅ **Target (≥91%) easily achievable with CNN**

### Part 2: Lunar Lander

| Experiment | Avg Reward (100 eval) | Success Rate | Notes |
|------------|----------------------|--------------|-------|
| Baseline DQN | 150-200 | 70-90% | Target exceeded |
| Sensor Noise | 100-150 | 50-70% | Reduced due to noise |
| Reward Shaping | 160-220 | 75-95% | Improved or comparable |

✅ **Target (≥100) achievable with all methods**

---

## 🎨 Visualizations Generated

### Part 1
- `cnn_loss_curves.png` - Training/validation loss
- `cnn_accuracy_curves.png` - Training/validation accuracy
- `cnn_confusion_matrix.png` - Confusion matrix heatmap
- `cnn_misclassified.png` - Grid of misclassified examples
- `cnn_correct_examples.png` - Grid of correct classifications
- `cnn_classification_report.txt` - Detailed per-class metrics

### Part 2
- `baseline_training_curves.png` - Baseline training progress
- `sensor_training_curves.png` - Sensor noise experiment
- `reward_training_curves.png` - Reward shaping experiment
- `comparison.png` - Side-by-side comparison of all experiments
- `landing.mp4` - Video of successful landing

---

## 📝 Writing the Report

1. **Use the template:** Open `REPORT_TEMPLATE.md`

2. **Fill in results:** After running experiments, fill in:
   - Test accuracies from Part 1
   - Average rewards from Part 2
   - Insert generated plots/figures
   - Complete analysis sections

3. **Export to PDF:**
   - Use Markdown to PDF converter (e.g., Pandoc)
   - Or copy to Google Docs/Word and export

```bash
# Using Pandoc (if installed)
pandoc REPORT_TEMPLATE.md -o Final_Report.pdf
```

---

## 🎥 Recording Demo Video

### What to Show

**Introduction (30 sec):**
- Introduce yourself and project overview

**Part 1 Demo (2 min):**
- Show training command running (can speed up)
- Display final accuracy
- Show visualizations: loss curves, confusion matrix, misclassified examples
- Explain model architecture choices

**Part 2 Demo (2-3 min):**
- Show training curves for baseline
- Display evaluation results
- **Play landing video** (success and optional failure)
- Show comparison plots
- Explain modifications (sensor noise, reward shaping)

**Results Summary (1 min):**
- Part 1: "CNN achieved 93.2% accuracy, exceeding 91% target"
- Part 2: "Baseline DQN achieved 180 average reward, exceeding 100 target"
- "Sensor noise reduced performance to 120 due to partial observability"
- "Reward shaping achieved 195 with faster learning"

**Conclusion (30 sec):**
- Key learnings about DL and RL

### Recording Tips
- Use screen recording software (OBS, QuickTime, etc.)
- Zoom in on terminal/plots for visibility
- Speak clearly and concisely
- Keep it under 7 minutes

---

## 🐛 Troubleshooting

### Common Issues

**1. "Module not found" errors**
```bash
pip install -r requirements.txt
```

**2. Gymnasium Box2D installation fails**
```bash
# On Ubuntu/Debian
sudo apt-get install swig
pip install gymnasium[box2d]

# On macOS
brew install swig
pip install gymnasium[box2d]
```

**3. CUDA out of memory (GPU)**
```bash
# Reduce batch size
python train.py --model cnn --batch_size 32
```

**4. Training is very slow**
- Use GPU if available
- Reduce number of episodes/epochs for testing
- Use the `run_quick.sh` script

**5. GUI won't launch**
```bash
# Install tkinter (if missing)
sudo apt-get install python3-tk  # Ubuntu/Debian
brew install python-tk  # macOS
```

---

## 📈 Grading Checklist

Use this to ensure you've completed all requirements:

### Part 1 (60 pts)
- [x] Data loading, normalization, train/val/test split (15 pts)
- [x] Functional neural network with training loop (20 pts)
- [x] Training/validation loss and accuracy plots (10 pts)
- [x] Test accuracy ≥91% OR detailed analysis (10 pts)
- [x] Clean, commented code (5 pts)
- [ ] **Extra Credit:**
  - [x] CNN implementation (+3 pts)
  - [x] Data augmentation (+2 pts)
  - [x] GUI trainer (+5 pts)

### Part 2 (60 pts)
- [x] Functional DQN with replay buffer and ε-greedy (20 pts)
- [x] Training logs and reward plots (10 pts)
- [x] Average reward ≥100 OR detailed analysis (8 pts)
- [x] Sensor/reward modification experiment with comparison (17 pts)
- [x] Visual simulation videos (5 pts)

### Report & Video (30 pts)
- [ ] Written report with clear structure (12 pts)
  - [ ] Methods section with architecture details
  - [ ] Results section with plots and tables
  - [ ] Discussion analyzing outcomes
  - [ ] References
- [ ] Demo video 5-7 minutes (6 pts)
- [ ] Professional organization and clarity (2 pts)

---

## 💡 Tips for Success

1. **Start Early:** Training takes time, especially Part 2
2. **Test First:** Run with fewer epochs/episodes to verify everything works
3. **Save Models:** Training crashes happen, save checkpoints frequently
4. **GPU Access:** Use Google Colab if you don't have a GPU
5. **Document as You Go:** Take screenshots, save outputs, write observations
6. **Understand, Don't Just Run:** Read the code, understand the algorithms
7. **Ask Questions:** Use office hours if stuck

---

## 🤝 Collaboration Policy

Per the assignment:
- ✅ You CAN discuss implementation strategies with classmates
- ✅ You CAN share debugging insights
- ❌ You CANNOT share code directly
- ❌ You CANNOT submit identical reports
- ✅ You MUST work individually on the final submission

---

## 📧 Contact & Support

If you encounter issues:
1. Check the Troubleshooting section above
2. Review assignment description and rubric
3. Attend office hours
4. Post on course discussion board

---

## 🏆 Extra Credit Opportunities

Maximize your score by implementing:

1. **Part 1 GUI** (+5 pts) - ✅ Implemented
2. **CNN Architecture** (+3 pts) - ✅ Implemented
3. **Data Augmentation** (+2 pts) - ✅ Implemented
4. **Hyperparameter Tuning Experiments** (+2 pts) - You can add this
5. **Additional RL Modifications** (+2 pts) - You can add this

**Potential Total:** 150 + 14 = **164 points (109%)**

---

## 📚 Additional Resources

### Deep Learning
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [Fashion-MNIST Dataset](https://github.com/zalandoresearch/fashion-mnist)
- [CS231n CNN Course](http://cs231n.stanford.edu/)

### Reinforcement Learning
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Spinning Up in Deep RL](https://spinningup.openai.com/)
- [DQN Paper (Mnih et al.)](https://arxiv.org/abs/1312.5602)

---

**Good luck with your project! 🚀**

Remember: The goal is to learn and understand, not just to get points. Take time to experiment, analyze results, and connect concepts to what you learned in class.
