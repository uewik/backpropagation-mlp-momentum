# Backpropagation Algorithm with Momentum Term for Multi-Layer Perceptron (MLP)

## 📋 Project Overview

This project implements the backpropagation algorithm with momentum term for training a general Multi-Layer Perceptron (MLP). The implementation includes comprehensive visualization of training progress and network performance across multiple target functions.

## 🎯 Features

- **Complete MLP Implementation**: Forward and backward propagation with customizable architecture
- **Momentum Term**: Enhanced training with momentum for improved convergence
- **Multiple Target Functions**: Support for various mathematical functions including:
  - f(p) = sin(p) for p∈[-2π, 2π] (Two-layer MLP [7,1])
  - f(p) = p² for p∈[-2,2] (Two-layer MLP [3,1])
  - f(p) = eᵖ for p∈[0,2] (Two-layer MLP [3,1])
  - f(p) = sin²(p) + cos³(p) for p∈[-2π, 2π] (Three-layer MLP [10,5,1])
- **Comprehensive Visualization**: 
  - Network response vs target function plots
  - Sum of squared errors (SSE) vs iterations in log scale
- **Training Parameters Display**: Shows weights and biases after training
- **Flexible Training Configuration**: Customizable learning rate, momentum, and stopping criteria

## 🚀 Getting Started

### Prerequisites

```bash
pip install numpy matplotlib
```

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/backpropagation-mlp.git
cd backpropagation-mlp
```

2. Run the program:
```bash
python Question5.py
```

## 📊 Configuration Parameters

The implementation uses the following default parameters as specified in the requirements:

- **Learning Rate**: 0.02
- **Number of Samples**: 100
- **SSE Cut-off**: 1e-2 (0.01)
- **Maximum Iterations**: 200,000
- **Momentum Term**: 0.5
- **Exit Conditions**:
  - Maximum iterations reached (200,000)
  - SSE falls below 0.01

## 🏗️ Architecture

### Core Components

1. **MLP Class**: Main neural network implementation
   - `__init__()`: Initializes weights and biases with random values
   - `forward()`: Forward propagation through the network
   - `backward()`: Backpropagation algorithm with sensitivity calculation
   - `update_params()`: Weight and bias updates with momentum term

2. **Activation Functions**:
   - **Sigmoid**: Used in hidden layers with derivative support
   - **Linear**: Used in output layer with derivative support

3. **Training Function**:
   - `train_mlp()`: Complete training loop with momentum implementation

## 📈 Target Functions

The project supports four different target functions with their respective network architectures:

### 1. Sine Function
- **Function**: f(p) = sin(p) for p∈[-2π, 2π]
- **Architecture**: [7, 1] (Two-layer)
- **Status**: Active (uncommented in code)

### 2. Quadratic Function
- **Function**: f(p) = p² for p∈[-2, 2]
- **Architecture**: [3, 1] (Two-layer)
- **Status**: Available (commented out)

### 3. Exponential Function
- **Function**: f(p) = eᵖ for p∈[0, 2]
- **Architecture**: [3, 1] (Two-layer)
- **Status**: Available (commented out)

### 4. Complex Trigonometric Function
- **Function**: f(p) = sin²(p) + cos³(p) for p∈[-2π, 2π]
- **Architecture**: [10, 5, 1] (Three-layer)
- **Status**: Available (commented out)

## 📊 Output and Visualization

The program generates two main visualizations:

1. **Network Response Plot**:
   - Compares target function (blue dots) with trained network output (red line)
   - Displays training parameters in the title
   - Shows final network performance

2. **Training Progress Plot**:
   - Log-scale plot of SSE vs iterations
   - Demonstrates convergence behavior
   - Shows training efficiency

## 🔧 Usage Instructions

### Running Different Target Functions

To test different target functions, follow these steps:

1. **Comment out the active target function** (currently sine function)
2. **Uncomment the desired target function** from the bottom of the file
3. **Run the program**

Example for switching to quadratic function:
```python
# Comment out sine function block
# Uncomment quadratic function block (target function 2)
```

### Customizing Parameters

Modify training parameters in the `train_mlp()` function call:

```python
train_mlp(mlp, inputs, targets, 
          momentum_term=0.5,      # Momentum coefficient
          learning_rate=0.02,     # Learning rate
          max_iterations=200000,  # Maximum iterations
          sse_cutoff=0.01)       # SSE threshold
```

## 📋 Results Display

After training completion, the program displays:

- **Training Statistics**: Number of iterations, final SSE value
- **Network Weights**: Formatted weight matrices for each layer
- **Network Biases**: Formatted bias vectors for each layer
- **Visual Plots**: Network performance and training progress

## 🎛️ Technical Implementation Details

### Momentum Implementation
The momentum term is implemented using the update rule:
- First iteration: Standard gradient descent
- Subsequent iterations: Momentum-based updates with previous weight changes

### Random Seed
The implementation uses `np.random.seed(5806)` for reproducible results.

### Network Architecture
- **Input Layer**: Single input (p value)
- **Hidden Layers**: Sigmoid activation
- **Output Layer**: Linear activation
- **Error Function**: Sum of squared errors (SSE)

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements or additional features.

## 📜 License

This project is available for educational and research purposes.

## 📞 Contact

For questions or suggestions, please open an issue in this repository.

---

*This implementation was developed as part of a neural networks course assignment, focusing on understanding backpropagation algorithms and momentum-based optimization techniques.*
