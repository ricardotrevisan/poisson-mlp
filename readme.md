# Physics-Informed Neural Network (PINN: First Approach)

This project demonstrates solving a Partial Differential Equation (PDE), exemplified by the Poisson heat equation (thermodynamics-related), using PyTorch (TensorFlow can also be used) to build a simple Multilayer Perceptron (MLP).

As a first approach, it aims to illustrate the **physics concept** (heat dissipation) while highlighting the use of widely available open-source technologies.


![PINN vs Analytical Solution](sample/Figure_1.png)


---

## Prerequisites

- Python 3.10 or higher  
- Python packages: `torch`, `numpy`, `matplotlib`  

---

## Setting Up a Local Environment

1. **Create a virtual environment** (recommended):

```bash
python -m venv pinn_env
```

2. **Activate the environment:**

Windows:
```bash
pinn_env\Scripts\activate
```

macOS / Linux:
```bash
source pinn_env/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

_Optional: TensorFlow can be used instead of PyTorch_

### Tags
`#MachineLearning` `#PINN` `#NeuralNetworks` `#HeatEquation` `#FluidDynamics` `#Poisson`

