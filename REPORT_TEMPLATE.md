# CS461 Final Project Report
## Neural Networks & Reinforcement Learning

**Student Name:** [Your Name]
**Date:** December 2025
**Course:** CS461 - Machine Learning

---

## Abstract

[2-3 sentence summary of the project. Include: (1) what you implemented, (2) key results from both parts, (3) main findings/insights]

Example:
> This project implements deep learning and reinforcement learning algorithms for two distinct tasks: Fashion-MNIST image classification and Lunar Lander control. For Part 1, a CNN model achieved 93.2% test accuracy on Fashion-MNIST. For Part 2, a DQN agent achieved an average reward of 180 over 100 evaluation episodes on Lunar Lander, demonstrating successful learning of spacecraft landing control.

---

## 1. Introduction & Background

### 1.1 Project Overview

This project explores two fundamental paradigms in modern AI:

1. **Supervised Deep Learning (Part 1):** Image classification using neural networks
2. **Reinforcement Learning (Part 2):** Agent-based control learning through environmental interaction

### 1.2 Background Theory

#### Supervised Deep Learning

[Explain in your own words: What is supervised learning? How do neural networks learn through gradient descent and backpropagation? What is the role of loss functions?]

Key concepts:
- Neural networks approximate functions mapping inputs to outputs
- Training via gradient-based optimization (e.g., Adam optimizer)
- Loss functions (cross-entropy for classification) measure prediction error
- Backpropagation computes gradients for weight updates

#### Reinforcement Learning

[Explain in your own words: What is RL? How does an agent learn through trial and error? What is the role of rewards?]

Key concepts:
- Agent interacts with environment: observes state, takes action, receives reward
- Goal: maximize cumulative reward over time
- Q-learning: learn action-value function Q(s, a)
- DQN: use neural network to approximate Q-function
- Experience replay: store and sample past experiences for stable learning

### 1.3 Problem Descriptions

#### Part 1: Fashion-MNIST Classification

- **Dataset:** 60,000 training + 10,000 test grayscale images (28×28 pixels)
- **Classes:** 10 clothing categories (T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot)
- **Goal:** Train neural network to classify images with ≥91% test accuracy

#### Part 2: Lunar Lander Control

- **Environment:** Gymnasium LunarLander-v3
- **State Space:** 8-dimensional (position, velocity, angle, leg contacts)
- **Action Space:** 4 discrete actions (do nothing, fire left engine, fire main engine, fire right engine)
- **Goal:** Learn policy to land spacecraft safely on pad
- **Target:** ≥100 average reward over 100 evaluation episodes

---

## 2. Methods

### 2.1 Part 1: Fashion-MNIST Neural Network

#### 2.1.1 Data Preprocessing

- **Normalization:** Pixel values normalized from [0, 255] to [-1, 1]
- **Data Split:** 90% training, 10% validation, separate test set
- **Data Augmentation (Extra Credit):**
  - Random rotations (±15°)
  - Random translations (±10%)

#### 2.1.2 Model Architectures

**Baseline Model: Multi-Layer Perceptron (MLP)**
```
Architecture:
- Input: 784 (28×28 flattened)
- Hidden Layer 1: 512 units + ReLU + Dropout(0.3)
- Hidden Layer 2: 256 units + ReLU + Dropout(0.3)
- Hidden Layer 3: 128 units + ReLU + Dropout(0.3)
- Output: 10 units (softmax)

Parameters: [INSERT NUMBER]
```

**Enhanced Model: Convolutional Neural Network (CNN)**
```
Architecture:
- Conv Block 1: Conv2D(32, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
- Conv Block 2: Conv2D(64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
- Conv Block 3: Conv2D(128, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
- Flatten
- FC Layer: 256 units → ReLU → Dropout(0.5)
- Output: 10 units (softmax)

Parameters: [INSERT NUMBER]
```

**Rationale for CNN choice:**
[Explain why CNNs are better for image tasks: spatial feature extraction, translation invariance, parameter sharing]

#### 2.1.3 Training Configuration

| Hyperparameter | Value | Justification |
|----------------|-------|---------------|
| Optimizer | Adam | Adaptive learning rates, good default choice |
| Learning Rate | 0.001 | Standard starting point for Adam |
| Batch Size | 64 | Balance between speed and stability |
| Epochs | 20 | Sufficient for convergence |
| Loss Function | Cross-Entropy | Standard for multi-class classification |
| LR Scheduler | ReduceLROnPlateau | Reduce LR when validation plateaus |

[Add any additional techniques you used: weight decay, gradient clipping, early stopping, etc.]

---

### 2.2 Part 2: Reinforcement Learning (Lunar Lander)

#### 2.2.1 DQN Algorithm

**Core Components:**

1. **Q-Network Architecture:**
   ```
   - Input: 8 (state dimensions)
   - Hidden Layer 1: 256 units + ReLU
   - Hidden Layer 2: 256 units + ReLU
   - Output: 4 units (Q-values for each action)

   Parameters: [INSERT NUMBER]
   ```

2. **Target Network:**
   - Copy of Q-network updated every 10 episodes
   - Provides stable Q-value targets during training
   - Prevents oscillations and divergence

3. **Experience Replay:**
   - Buffer capacity: 100,000 transitions
   - Batch size: 64
   - Breaks temporal correlations in data

4. **Exploration Strategy (ε-greedy):**
   - Initial ε: 1.0 (100% random actions)
   - Final ε: 0.01 (1% random actions)
   - Decay rate: 0.995 per episode
   - Balances exploration vs exploitation

**Training Algorithm:**
```
For each episode:
    1. Reset environment, get initial state
    2. For each step:
        a. Select action using ε-greedy policy
        b. Execute action, observe reward and next state
        c. Store transition in replay buffer
        d. Sample mini-batch from buffer
        e. Compute target: Q_target = r + γ * max Q_target(s', a')
        f. Update Q-network to minimize: (Q(s,a) - Q_target)²
        g. Move to next state
    3. Decay ε
    4. Update target network (every 10 episodes)
```

#### 2.2.2 Training Configuration

| Hyperparameter | Value | Justification |
|----------------|-------|---------------|
| Learning Rate | 0.0005 | Lower than supervised learning for stability |
| Discount Factor (γ) | 0.99 | Value long-term rewards |
| Replay Buffer | 100,000 | Large buffer for diverse experiences |
| Batch Size | 64 | Standard mini-batch size |
| Episodes | 2,000 | Allow sufficient learning time |
| Target Update | Every 10 episodes | Balance stability vs responsiveness |

---

### 2.3 Required Modification Experiments

#### 2.3.1 Sensor Modification: Observation Noise

**Modification:**
- Added Gaussian noise to all state observations
- Noise standard deviation: 0.1
- Applied at every timestep

**Hypothesis:**
[State your hypothesis: How will noise affect learning? Will the agent be more robust or perform worse?]

Example:
> Adding noise to observations creates partial observability and sensor uncertainty. This is expected to slow learning and reduce final performance, as the agent must learn policies robust to noisy inputs. However, the agent may develop more conservative, stable policies.

**Implementation:**
```python
def add_noise(observation):
    noise = np.random.normal(0, 0.1, size=observation.shape)
    return observation + noise
```

#### 2.3.2 Reward Shaping Modification

**Modifications:**

1. **Horizontal Drift Penalty:**
   - Penalty = 0.1 × |horizontal_position|
   - Encourages landing near center of pad

2. **Soft Landing Bonus:**
   - Bonus = +50 if landing with velocity < 0.5 and angle < 0.1
   - Rewards gentle landings

3. **Fuel Efficiency Penalty:**
   - Penalty = -0.05 for each engine fire
   - Discourages excessive thruster use

**Hypothesis:**
[State your hypothesis: How will reward shaping affect learning? Will it improve or hurt performance?]

Example:
> Reward shaping should accelerate learning by providing denser feedback signals. The drift penalty guides the agent toward centered landings, while the fuel penalty encourages efficiency. However, excessive shaping might bias the policy away from the original task objective.

**Total Shaped Reward:**
```
R_shaped = R_original - 0.1*|x_pos| - 0.05*engine_use + 50*soft_landing_bonus
```

---

## 3. Results

### 3.1 Part 1: Fashion-MNIST Results

#### 3.1.1 Training Performance

**MLP Model:**
- Final Training Accuracy: [XX.X]%
- Final Validation Accuracy: [XX.X]%
- Test Accuracy: **[XX.X]%**
- Training Time: [X] minutes

**CNN Model:**
- Final Training Accuracy: [XX.X]%
- Final Validation Accuracy: [XX.X]%
- Test Accuracy: **[XX.X]%**
- Training Time: [X] minutes

[INSERT: Training/validation loss and accuracy curves]

**Figure 1:** Training and validation loss curves for CNN model. The model converges smoothly without overfitting, as evidenced by similar train/val loss trajectories.

**Figure 2:** Training and validation accuracy curves. Validation accuracy reaches [XX]% by epoch [X].

#### 3.1.2 Classification Performance

[INSERT: Confusion matrix]

**Figure 3:** Confusion matrix on test set. The model performs well on most classes, with some confusion between similar items (e.g., Shirt vs T-shirt, Pullover vs Coat).

**Per-Class Performance:**

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| T-shirt/top | [X.XX] | [X.XX] | [X.XX] | 1000 |
| Trouser | [X.XX] | [X.XX] | [X.XX] | 1000 |
| Pullover | [X.XX] | [X.XX] | [X.XX] | 1000 |
| [... fill in all 10 classes] |

[INSERT: Grid of misclassified examples]

**Figure 4:** Examples of misclassified images. Common errors include confusing Shirt with T-shirt (similar appearance) and Sneaker with Ankle boot (both are footwear).

---

### 3.2 Part 2: Lunar Lander Results

#### 3.2.1 Baseline DQN Performance

**Training Progress:**

[INSERT: Training curves showing episode rewards and moving average]

**Figure 5:** Episode rewards during training (blue, transparent) and 100-episode moving average (blue, solid). The agent learns successfully, reaching average reward of [XXX] by episode 2000.

**Final Performance:**
- Best Moving Average (Training): [XXX.X]
- Evaluation (100 episodes, ε=0):
  - Average Reward: **[XXX.X] ± [XX.X]**
  - Success Rate: [XX.X]%
  - Min/Max Reward: [[XXX.X], [XXX.X]]

✓ **Target achieved (≥100):** [YES/NO]
✓ **Solved threshold (≥200):** [YES/NO]

#### 3.2.2 Modification Experiment Results

**Experiment 1: Sensor Noise**

[INSERT: Training curves comparing baseline vs sensor noise]

**Figure 6:** Comparison of learning curves between baseline (blue) and sensor noise (red) conditions.

| Metric | Baseline | Sensor Noise | Change |
|--------|----------|--------------|--------|
| Final Moving Avg | [XXX.X] | [XXX.X] | [+/-XX.X] |
| Evaluation Avg | [XXX.X] | [XXX.X] | [+/-XX.X] |
| Success Rate | [XX]% | [XX]% | [+/-X]% |
| Learning Speed | Converged at ep. [XXX] | Converged at ep. [XXX] | [+/-XXX] eps |

**Analysis:**
[Interpret the results: Did noise hurt performance as expected? By how much? Did it affect learning speed? Provide evidence-based conclusions.]

---

**Experiment 2: Reward Shaping**

[INSERT: Training curves comparing baseline vs reward shaping]

**Figure 7:** Comparison of learning curves between baseline (blue) and reward shaping (green) conditions.

| Metric | Baseline | Reward Shaping | Change |
|--------|----------|----------------|--------|
| Final Moving Avg | [XXX.X] | [XXX.X] | [+/-XX.X] |
| Evaluation Avg | [XXX.X] | [XXX.X] | [+/-XX.X] |
| Success Rate | [XX]% | [XX]% | [+/-X]% |
| Learning Speed | Converged at ep. [XXX] | Converged at ep. [XXX] | [+/-XXX] eps |

**Analysis:**
[Did reward shaping help or hurt? Did it speed up learning? Did the final policy differ in behavior (e.g., more centered landings)?]

---

#### 3.2.3 Visual Demonstrations

[INSERT: Screenshots or GIF frames of successful/failed landings]

**Figure 8:** Example of successful landing. The agent maintains controlled descent and lands centered on the pad.

**Figure 9:** Example of failed landing (crash or out of bounds). [Describe what went wrong]

---

## 4. Discussion

### 4.1 Part 1: Fashion-MNIST Analysis

#### What Worked Well

[Discuss successful aspects:]
- CNN architecture achieved [XX]% accuracy, exceeding the 91% target
- Batch normalization and dropout prevented overfitting
- Data augmentation (if used) improved generalization by [X]%
- Learning rate scheduling helped fine-tune in later epochs

#### Challenges and Limitations

[Discuss any challenges:]
- Confusion between visually similar classes (Shirt vs T-shirt)
- [Any other observations]

#### Relationship to Course Principles

[Connect to concepts learned in class:]
- **Convolutional layers** extract spatial features hierarchically (edges → textures → patterns)
- **Batch normalization** accelerates training by normalizing layer inputs
- **Dropout** prevents overfitting by randomly deactivating neurons
- **Cross-entropy loss** is optimal for classification as it measures KL divergence from true distribution

---

### 4.2 Part 2: Lunar Lander Analysis

#### What Worked Well

[Discuss successful aspects:]
- Target network stabilized training, preventing Q-value oscillations
- Experience replay broke temporal correlations, improving sample efficiency
- ε-decay balanced exploration (early) and exploitation (late)
- [Your specific observations]

#### Impact of Modifications

**Sensor Noise:**

[Provide detailed analysis:]
- Performance decreased by [X]% due to partial observability
- Agent took longer to learn because noisy observations made credit assignment harder
- This demonstrates the importance of reliable sensors in RL
- Real-world applications (robotics) face similar challenges

**Reward Shaping:**

[Provide detailed analysis:]
- Performance [increased/decreased] by [X]%
- Learning speed [increased/decreased] because [reason]
- Agent behavior changed: [describe specific behavioral differences]
- Trade-offs: [discuss any unintended consequences]

#### Relationship to Course Principles

[Connect to RL theory:]
- **Temporal Difference Learning:** DQN uses TD(0) to update Q-values
- **Exploration-Exploitation Tradeoff:** ε-greedy balances trying new actions vs. using known good actions
- **Function Approximation:** Neural network generalizes Q-values to unseen states
- **Bellman Equation:** Q-learning iteratively solves Bellman optimality equation
- **Reward Hypothesis:** All goals can be described by maximizing expected cumulative reward

---

### 4.3 Possible Improvements

If given additional time/resources:

**Part 1:**
- Try deeper architectures (ResNet, DenseNet)
- Experiment with different data augmentation techniques
- Ensemble multiple models for higher accuracy
- Add attention mechanisms

**Part 2:**
- Implement Double DQN to reduce Q-value overestimation
- Try Dueling DQN for better value estimation
- Implement Prioritized Experience Replay for better sample efficiency
- Use Soft Actor-Critic (SAC) for continuous control
- Hyperparameter tuning (learning rate, network size, buffer size)
- Train for more episodes (5000+) to fully converge

---

## 5. Conclusion

### Key Takeaways

**Part 1 (Supervised Deep Learning):**
- [Summarize main learnings about CNNs, training techniques, etc.]
- CNNs are highly effective for image classification tasks
- Proper regularization (dropout, batch norm) is crucial
- Data augmentation improves generalization

**Part 2 (Reinforcement Learning):**
- [Summarize main learnings about RL, DQN, exploration, etc.]
- DQN successfully learns complex control tasks through trial-and-error
- Stability techniques (target network, replay buffer) are essential
- Reward shaping can accelerate learning but requires careful design
- Sensor noise significantly impacts performance, highlighting robustness challenges

### Broader Insights

- **Deep Learning vs RL:** Different paradigms for different problems (labeled data vs. environmental interaction)
- **Sample Efficiency:** RL requires many more samples than supervised learning
- **Debugging Difficulty:** RL is harder to debug due to non-stationary distributions and delayed rewards
- **Real-World Applications:** Both techniques power modern AI (computer vision, robotics, game playing)

---

## 6. References

### Libraries and Frameworks
1. PyTorch: Paszke, A., et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library." NeurIPS 2019.
2. Gymnasium: Towers, M., et al. "Gymnasium: A Standard Interface for Reinforcement Learning Environments." 2023.
3. Matplotlib, NumPy, Scikit-learn

### Key Papers
1. LeCun, Y., et al. "Gradient-based learning applied to document recognition." Proceedings of the IEEE, 1998.
2. Mnih, V., et al. "Playing Atari with Deep Reinforcement Learning." arXiv:1312.5602, 2013. (Original DQN paper)
3. Mnih, V., et al. "Human-level control through deep reinforcement learning." Nature, 2015.

### Tutorials and Resources
[List any tutorials, blog posts, or other resources you used]
- PyTorch official documentation
- Gymnasium documentation
- [Any other resources]

### Generative AI Usage
[If you used ChatGPT/Claude/Copilot, disclose here with example prompts]

Example:
> I used ChatGPT to help debug a tensor dimension mismatch error. Prompt: "I'm getting a RuntimeError: Expected tensor size [64, 8] but got [64, 1, 8]. How do I fix this in PyTorch?"

---

## Appendix

### A. Code Snippets

**CNN Forward Pass:**
```python
def forward(self, x):
    # Conv Block 1
    x = F.relu(self.bn1(self.conv1(x)))
    x = self.pool1(x)

    # Conv Block 2
    x = F.relu(self.bn2(self.conv2(x)))
    x = self.pool2(x)

    # ... (rest of implementation)
    return x
```

**DQN Training Step:**
```python
def train_step(self):
    states, actions, rewards, next_states, dones = self.buffer.sample(64)

    # Current Q-values
    current_q = self.q_net(states).gather(1, actions)

    # Target Q-values
    with torch.no_grad():
        next_q = self.target_net(next_states).max(1)[0]
        target_q = rewards + (1 - dones) * gamma * next_q

    # Loss and backprop
    loss = F.mse_loss(current_q, target_q)
    loss.backward()
    self.optimizer.step()
```

### B. Additional Figures

[Include any extra plots, confusion matrices, etc.]

### C. Hyperparameter Tuning Experiments

[If you did hyperparameter tuning, show results here]

---

**End of Report**
