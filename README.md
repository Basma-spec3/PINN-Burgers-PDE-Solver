
# Physics-Informed Neural Networks (PINN) - 1D Burgers' Equation

An implementation of Physics-Informed Neural Networks (PINNs) leveraging **PyTorch** and **CUDA autograd** to solve the viscous Burgers' partial differential equation (PDE) without mesh discretization.

## Abstract
Traditional numerical methods (e.g., Finite Element Methods) require dense spatial discretization. This repository demonstrates how a deep neural network can be constrained by physical laws directly within its loss function, enforcing the conservation principles of the 1D viscous Burgers' equation:

$$\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2}$$

## Simulation Result
![Burgers Simulation](burgers_pinn_success.png)

## Tech Stack
* **Framework:** PyTorch (Autograd engine)
* **Language:** Python
* **Hardware Acceleration:** NVIDIA T4 GPU (CUDA)
* **Visualization:** Matplotlib
