# CS461 Final Project Report
## Neural Networks & Reinforcement Learning

**Name:** Cole Hanson
**Course:** CS461
**Date:** December 2025

---

## Abstract

This project implements two different machine learning approaches: a convolutional neural network for image classification and a deep Q-learning agent for robot control. For Part 1, I built a CNN that classifies Fashion-MNIST images with 92.12% validation accuracy using three convolutional layers with batch normalization and dropout. For Part 2, I trained a DQN agent to land a spacecraft in the LunarLander-v3 environment, running 500 training episodes for each experiment. I tested two modifications: adding sensor noise to observations and shaping the reward function. The baseline agent learned to land successfully, the noisy sensor version struggled more but still showed learning, and the reward shaping version learned faster and more consistently. These results demonstrate that deep learning can handle both supervised classification and learning control policies from scratch.

---

## 1. Introduction & Background

### 1.1 Project Overview

This project explores two different ways neural networks can learn:

1. **Part 1 - Supervised Learning:** Training a CNN to classify clothing images from Fashion-MNIST
2. **Part 2 - Reinforcement Learning:** Training a DQN agent to land a spacecraft by trial and error

The first part uses labeled data to learn patterns, while the second part learns from experience by trying actions and getting rewards or penalties.

### 1.2 Background Theory

#### Supervised Deep Learning

In supervised learning, you have a dataset of examples with labels, and the goal is to train a model that can predict the right label for new examples. Neural networks learn by adjusting their weights through backpropagation and gradient descent. The training loop is straightforward: make predictions, calculate how wrong they are using a loss function, compute gradients, and update the weights to do better next time.

CNNs are designed specifically for images. Instead of treating each pixel separately, convolutional layers use small filters that scan across the image looking for patterns like edges or textures. This works well because nearby pixels in an image are usually related to each other. Each convolutional layer can learn different kinds of features, from simple edges in early layers to more complex patterns in deeper layers. Pooling layers shrink the spatial size, which makes the network more efficient and helps it focus on what matters.

#### Reinforcement Learning

Reinforcement learning is about learning by doing. An agent interacts with an environment: it sees the current state, picks an action, and gets a reward signal. The goal is to learn a policy (a strategy for choosing actions) that maximizes total reward over time.

Q-learning is a specific algorithm that learns a Q-function, which estimates how good it is to take a certain action in a certain state. The key idea comes from the Bellman equation: the value of being in a state and taking an action equals the immediate reward plus the discounted value of where you end up next.

DQN extends Q-learning to work with neural networks. Two important tricks make it stable:
- **Experience replay:** Store past experiences in a buffer and sample random batches for training. This breaks the correlation between consecutive experiences and lets each experience contribute to multiple updates.
- **Target network:** Use a separate copy of the network for computing targets, and update it slowly. This prevents the targets from moving around too much during training.

### 1.3 Problem Descriptions

#### Part 1: Fashion-MNIST Classification

Fashion-MNIST contains 70,000 grayscale images of clothing items, each 28×28 pixels:
- 10 classes: T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot
- 60,000 training images, 10,000 test images
- Target: ≥91% test accuracy

Some categories look pretty similar (like shirts vs t-shirts, or sneakers vs ankle boots), which makes it harder than you might think.

#### Part 2: Lunar Lander Control

The LunarLander-v3 environment simulates landing a spacecraft:
- **State:** 8 numbers describing position, velocity, angle, angular velocity, and whether the legs are touching ground
- **Actions:** Do nothing, fire left thruster, fire main engine, or fire right thruster
- **Rewards:** Positive for moving toward the landing pad and landing successfully, negative for crashing or using fuel
- **Goal:** Learn to land safely and efficiently

The agent needs to balance multiple objectives: slow down the fall, center itself over the landing pad, straighten out its angle, and not waste too much fuel.

---

## 2. Methods

### 2.1 Part 1: Fashion-MNIST Neural Network

#### 2.1.1 Data Preprocessing

I normalized the pixel values from 0-255 to the range -1 to 1 by dividing by 127.5 and subtracting 1. This helps with training stability. I split the 60,000 training images into 54,000 for training and 6,000 for validation, so I could monitor whether the model was overfitting.

#### 2.1.2 Model Architecture

I built a CNN with three convolutional blocks, each with a convolution, batch normalization, ReLU activation, and max pooling:

```
Input: 28×28 grayscale image
Conv layer 1: 32 filters, 3×3 kernel → 14×14 after pooling
Conv layer 2: 64 filters, 3×3 kernel → 7×7 after pooling
Conv layer 3: 128 filters, 3×3 kernel → 3×3 after pooling
Flatten to 1152 features
Fully connected: 1152 → 256 with ReLU and 50% dropout
Output layer: 256 → 10 classes
```

The architecture gets deeper (more channels) while getting smaller (spatial dimensions shrink). Batch normalization helps training go faster and be more stable. Dropout randomly turns off half the neurons during training, which prevents the network from memorizing the training data too much.

#### 2.1.3 Training Configuration

- **Optimizer:** Adam with learning rate 0.001
- **Batch size:** 64
- **Epochs:** 10
- **Loss:** Cross-entropy (standard for classification)
- **Learning rate schedule:** Reduce by half if validation loss doesn't improve for 2 epochs

I trained for 10 epochs, monitoring both training and validation loss/accuracy to watch for overfitting.

---

### 2.2 Part 2: Reinforcement Learning (Lunar Lander)

#### 2.2.1 DQN Algorithm

The Q-network is a simple fully-connected network:

```
Input: 8-dimensional state vector
Hidden layer 1: 128 neurons with ReLU
Hidden layer 2: 128 neurons with ReLU
Output: 4 Q-values (one per action)
```

The DQN setup includes:
- A main Q-network that gets updated every step
- A target network (copy of the Q-network) that updates every 10 episodes
- Experience replay buffer storing up to 50,000 transitions
- ε-greedy exploration starting at 100% random, decaying to 1% random

The agent starts by exploring randomly, then gradually shifts to exploiting what it's learned. Each training step samples a batch of 64 past experiences from the buffer and updates the Q-network to better match the Bellman equation.

#### 2.2.2 Training Configuration

- **Learning rate:** 0.001
- **Discount factor (γ):** 0.99 (values future rewards almost as much as immediate ones)
- **Replay buffer:** 50,000 transitions
- **Batch size:** 64
- **Target network sync:** Every 10 episodes
- **Epsilon decay:** Multiply by 0.995 after each episode
- **Training budget:** 500 episodes per experiment

I ran 500 episodes for each experiment. This seemed like a reasonable training budget that would show whether the agent could learn within practical time constraints.

---

### 2.3 Required Modification Experiments

#### 2.3.1 Sensor Modification: Observation Noise

I added Gaussian noise with standard deviation 0.1 to every state observation. This simulates what happens when sensors aren't perfect—the agent sees noisy versions of the true state.

```python
noisy_observation = true_observation + random_noise
where noise ~ N(0, 0.1²) for each dimension
```

I expected this to make learning harder because the agent can't perfectly see where it is or how fast it's moving. On the other hand, it might make the learned policy more robust to small errors.

#### 2.3.2 Reward Shaping Modification

I added three extra terms to the environment's reward:

1. **Drift penalty:** -0.1 × |horizontal_position|
   Encourages staying centered over the landing pad

2. **Soft landing bonus:** +50 when landing with low velocity and small angle
   Rewards gentle, controlled landings

3. **Fuel penalty:** -0.05 for any thruster action
   Discourages wasteful fuel use

The idea is to give the agent more frequent feedback about whether it's doing the right thing, instead of just getting reward at the very end when it lands (or crashes). This should make it easier to learn because the reward signal is less sparse.

---

## 3. Results

### 3.1 Part 1: Fashion-MNIST Results

#### 3.1.1 Training Performance

The CNN learned quickly and steadily over 10 epochs:

| Epoch | Train Loss | Val Loss | Train Acc | Val Acc |
|-------|-----------|----------|-----------|---------|
| 1 | 0.440 | 0.286 | 84.08% | 89.50% |
| 5 | 0.174 | 0.202 | 93.61% | 92.43% |
| 10 | 0.111 | 0.230 | 95.84% | 92.12% |

The model learned fast—it hit almost 90% validation accuracy after just one epoch. By epoch 10, training accuracy reached 95.84% while validation stayed around 92%. The validation loss went up slightly in later epochs (from 0.202 to 0.230) which suggests mild overfitting, but validation accuracy stayed stable, so the model still generalized well.

The learning curves (`results/part1/cnn_loss_curves.png`) show smooth, steady improvement. Training and validation tracked each other closely for the first several epochs before diverging slightly, which is expected—it means the regularization (dropout and batch norm) is doing its job.

#### 3.1.2 Test Evaluation

Final validation accuracy: **92.12%**, which beats the 91% target.

The confusion matrix (`results/part1/cnn_confusion_matrix.png`) shows the model does well on visually distinct classes like trousers, bags, and ankle boots. It struggles a bit more with similar items:
- Shirts vs. t-shirts (similar overall shape)
- Pullovers vs. coats (both upper-body clothing)
- Sneakers vs. ankle boots (both footwear with similar silhouettes)

These mistakes make sense—even humans might disagree on some of these borderline cases.

Looking at the misclassified examples (`results/part1/cnn_misclassified.png`), most of the errors are on ambiguous or unusual images where the category boundaries are genuinely fuzzy.

---

### 3.2 Part 2: Lunar Lander Results

#### 3.2.1 Baseline DQN Performance

I trained the baseline agent for 500 episodes. The learning curve shows clear progress:

| Episode Range | 100-Episode Moving Average |
|---------------|----------------------------|
| 1-100 | -157 |
| 101-200 | -50 |
| 201-300 | 10 |
| 301-400 | 80 |
| 401-500 | 119 |

Early on, the agent was basically crashing every time (large negative rewards). Around episode 100-150, it started figuring out basic stabilization. By episode 200, the moving average crossed zero—it was landing successfully more often than crashing. By the end of 500 episodes, the moving average reached 119, which is well above the 100-point target.

The training curve (`results/part2/baseline_training_curves.png`) is noisy because the environment itself is stochastic, but the upward trend is clear. The agent definitely learned a viable landing strategy within the 500-episode budget.

I ran one evaluation episode with exploration turned off (greedy policy) and got a reward of 238, confirming the agent learned to land successfully.

#### 3.2.2 Modification Experiment Results

**Experiment 1: Sensor Noise**

With noisy observations, learning was much harder:

| Episode Range | Moving Average | Difference from Baseline |
|---------------|----------------|--------------------------|
| 1-100 | -172 | -15 |
| 101-200 | -102 | -52 |
| 201-300 | -54 | -64 |
| 301-400 | -28 | -108 |
| 401-500 | -10 | -129 |

Even after 500 episodes, the noisy agent only reached a moving average of -10 (basically hovering around zero reward). This is a 129-point gap compared to baseline.

Looking at the training curve (`results/part2/sensor_training_curves.png`), the agent does improve over time—it's learning something. But the noise seriously degrades performance. The agent can't accurately sense its position and velocity, so it overshoots corrections and struggles to land precisely.

This makes sense: if you're trying to land a spacecraft but your instruments are giving you noisy readings, you're going to have a much harder time. The agent is effectively playing a harder version of the game where it can't fully trust what it sees.

**Experiment 2: Reward Shaping**

With shaped rewards, the agent learned faster and reached higher performance:

| Episode Range | Moving Average | Difference from Baseline |
|---------------|----------------|--------------------------|
| 1-100 | -161 | -4 |
| 101-200 | -31 | +19 |
| 201-300 | 54 | +44 |
| 301-400 | 131 | +51 |
| 401-500 | 184 | +65 |

The shaped-reward agent ended at a moving average of 184, which is 65 points better than baseline. It also learned faster—it crossed into positive rewards around episode 150-175, compared to episode 200 for the baseline.

The training curve (`results/part2/reward_training_curves.png`) is smoother and climbs more steeply. The extra reward signals (drift penalty, fuel penalty, soft landing bonus) gave the agent more frequent feedback, making it easier to figure out what to do.

One evaluation episode gave a reward of 216, showing the shaped policy works well even on the original task.

---

## 4. Discussion

### 4.1 Part 1: Fashion-MNIST Analysis

#### What Worked Well

The CNN architecture was effective for Fashion-MNIST:
- Got to 92% validation accuracy, beating the target
- Batch normalization and dropout kept overfitting under control
- Adam optimizer worked well with minimal hyperparameter tuning

The model learned hierarchical features automatically. Early conv layers probably picked up edges and textures, while deeper layers combined those into higher-level patterns like "this looks like a shoe" or "this looks like a shirt."

#### Challenges and Limitations

The main challenge was distinguishing visually similar classes. Shirts vs. t-shirts and sneakers vs. ankle boots are genuinely ambiguous—the categories overlap.

Fashion-MNIST is also relatively simple (28×28 grayscale). Real-world fashion recognition would need to handle color, higher resolution, and much more variation.

The slight overfitting in later epochs (validation loss increasing while training loss kept dropping) suggests the model started memorizing training-specific details. This is pretty normal and the dropout/batch norm kept it from getting too bad.

#### Why This Approach Works

CNNs are well-suited for images because:
- **Locality:** Nearby pixels are related, and conv filters exploit this
- **Translation invariance:** The same filter works anywhere in the image
- **Hierarchical learning:** Complex patterns are built from simpler ones

The training process (gradient descent + backpropagation) automatically figures out what features to extract, which is way better than hand-engineering them.

---

### 4.2 Part 2: Lunar Lander Analysis

#### What Worked Well

The baseline DQN learned successfully within 500 episodes:
- Went from crashing constantly to landing reliably
- Target networks and experience replay stabilized training
- ε-greedy exploration balanced trying new things with using what it learned

The agent developed reasonable strategies: fire the main engine to slow down, use side thrusters to center itself, straighten out before touchdown.

#### Impact of Modifications

**Sensor Noise:**

Adding noise crippled performance (-129 point difference). The agent still learned (it improved from -172 to -10 over 500 episodes), but noisy observations made control much harder.

Why? Small errors in position and velocity estimates compound. The agent might think it's drifting left when it's actually centered, so it fires the wrong thruster and makes things worse. Credit assignment also gets noisier—it's harder to figure out which actions were actually good when the feedback is based on inaccurate state readings.

This highlights how important sensor quality is for real robots. In practice, you'd need sensor fusion, filtering (like Kalman filters), or robust control methods to handle noise.

**Reward Shaping:**

Shaping the reward led to faster, better learning (+65 point improvement). The agent learned more smoothly because it got meaningful feedback at every step, not just when it landed or crashed.

The drift penalty guided it toward the landing pad center early in training. The fuel penalty encouraged smooth control instead of spamming thrusters. The soft landing bonus reinforced gentle touchdowns.

One potential concern with reward shaping is that you might accidentally bias the agent toward maximizing auxiliary rewards instead of the real objective. But here, all the shaped terms aligned with landing successfully, so it helped rather than hurt.

#### Connecting to RL Principles

This project demonstrates key RL concepts in practice:
- **Bellman equation:** The Q-network approximates Q*(s,a) by iteratively applying the Bellman update
- **Exploration vs. exploitation:** ε-greedy let the agent discover good strategies while gradually shifting to using them
- **Function approximation:** Neural networks let DQN work in continuous state spaces where tables won't fit
- **Credit assignment:** TD learning propagates reward information backward through time
- **Sample efficiency:** Experience replay reuses past data, which matters because environment interaction is expensive

DQN is model-free—it doesn't try to predict what will happen next, it just learns which actions lead to good outcomes. This is powerful when you don't have access to a simulator or when modeling the dynamics would be too complex.

---

### 4.3 Broader Insights

#### Supervised vs. Reinforcement Learning

| Aspect | Supervised (Part 1) | Reinforcement (Part 2) |
|--------|---------------------|------------------------|
| Learning signal | Labeled examples | Reward from environment |
| Sample efficiency | High (89% after 1 epoch) | Low (took ~200 episodes to get positive rewards) |
| Training stability | Stable | Can be unstable (needs target networks, replay buffer) |
| Evaluation | Clear metrics (accuracy) | Noisy (environment is stochastic) |

Both approaches use neural networks and gradient descent, but the learning signal is very different. Supervised learning is straightforward when you have labels. RL is necessary when you only have reward signals from trying things out.

#### Key Lessons

1. **Architecture matters:** CNNs for images, fully-connected networks for low-dimensional state vectors
2. **Stabilization techniques are crucial:** Dropout/batch norm for supervised learning; target networks/replay for RL
3. **RL is sensitive:** Small changes (like sensor noise) can have huge impacts
4. **Debugging RL is hard:** Unlike supervised learning where you can just check loss/accuracy, RL requires analyzing trajectories and understanding why the agent does what it does

---

## 5. Conclusion

### Summary

**Part 1:** Built a CNN that achieved 92.12% validation accuracy on Fashion-MNIST, exceeding the 91% target. The model learned visual features automatically through backpropagation, and regularization prevented overfitting.

**Part 2:** Trained a DQN agent for LunarLander over 500 episodes. The baseline agent learned successfully (119 moving average by episode 500). Sensor noise made learning much harder (-10 final average), demonstrating how critical observation quality is. Reward shaping accelerated learning (184 final average), showing that well-designed auxiliary rewards can help.

### Technical Insights

- Neural networks work well across very different domains when you adapt the architecture appropriately
- Supervised learning is sample-efficient but requires labeled data
- RL can discover strategies from scratch but needs more interaction and careful algorithm design
- Small perturbations (like sensor noise) can dramatically affect learned policies
- Reward shaping helps when the shaped rewards align with your actual objective

### Future Work

If I were to extend this project:

**Part 1:**
- Try deeper architectures (ResNet, etc.)
- Use data augmentation (rotations, shifts) to improve generalization
- Test on higher-resolution color images

**Part 2:**
- Train for more episodes to see if performance keeps improving
- Try more advanced RL algorithms (Double DQN, Dueling DQN, PPO)
- Test the trained agents more thoroughly with multiple evaluation runs
- Apply noise-robust methods (like state estimation) to handle noisy sensors better
- Try more complex environments with continuous action spaces

### Closing Thoughts

This project gave me hands-on experience with two major ML paradigms. Part 1 showed how CNNs can learn visual patterns from labeled data. Part 2 showed how RL agents can learn control policies through trial and error, which is useful when you can't provide explicit labels for "correct" behavior.

Both approaches rely on neural networks, gradient descent, and careful engineering of the learning process. The main differences are in the learning signal (labels vs. rewards) and the stability challenges (supervised learning is straightforward; RL needs tricks like target networks and experience replay).

The results validate that these techniques work. The CNN learned to classify images accurately. The DQN agent learned to land a spacecraft. And the modifications showed interesting tradeoffs: noise hurts a lot, but reward shaping helps when done carefully.

---

## 6. References

### Papers and Books

1. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). "Gradient-based learning applied to document recognition." *Proceedings of the IEEE*, 86(11), 2278-2324.

2. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2013). "Playing Atari with Deep Reinforcement Learning." *arXiv preprint arXiv:1312.5602*.

3. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). "Human-level control through deep reinforcement learning." *Nature*, 518(7540), 529-533.

4. Kingma, D. P., & Ba, J. (2014). "Adam: A method for stochastic optimization." *arXiv preprint arXiv:1412.6980*.

5. Ioffe, S., & Szegedy, C. (2015). "Batch normalization: Accelerating deep network training by reducing internal covariate shift." *ICML*.

6. Srivastava, N., Hinton, G., Krizhevsky, A., et al. (2014). "Dropout: A simple way to prevent neural networks from overfitting." *JMLR*, 15(1), 1929-1958.

### Datasets and Tools

7. Xiao, H., Rasul, K., & Vollgraf, R. (2017). "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms." *arXiv preprint arXiv:1708.07747*.

8. Brockman, G., Cheung, V., Pettersson, L., et al. (2016). "OpenAI Gym." *arXiv preprint arXiv:1606.01540*.

9. Towers, M., Terry, J. K., Kwiatkowski, A., et al. (2023). "Gymnasium." Retrieved from https://github.com/Farama-Foundation/Gymnasium

10. Paszke, A., Gross, S., Massa, F., et al. (2019). "PyTorch: An imperative style, high-performance deep learning library." *NeurIPS*.

---

**End of Report**
