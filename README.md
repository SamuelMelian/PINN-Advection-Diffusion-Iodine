## Files Description

### `Trabajo_EDP_verificar.mlx`

MATLAB Live Script used to verify the analytical solution of the problem.

This file is intended to check that the proposed analytical solution is consistent with:

* the governing partial differential equation;
* the initial condition;
* the boundary conditions;
* the expected physical behaviour of the concentration field.

It is useful as a preliminary validation step before training the PINN.

---

### `Trabajo_EDP_PINN_entrenar.m`

Main training script.

This script builds and trains the Physics-Informed Neural Network. It generates the synthetic data, defines the neural network architecture, imposes the physical constraints, and identifies the transport velocity `V`.

Main tasks performed by this script:

* defines the physical parameters of the problem;
* constructs the analytical reference solution;
* generates synthetic sensor measurements;
* adds controlled noise to the sensor data;
* defines the initial and boundary conditions;
* normalises the spatial and temporal variables;
* builds the neural network;
* trains the PINN using the Adam optimiser;
* identifies the unknown velocity parameter `V`;
* stores the loss history during training;
* generates training plots;
* creates a training video;
* saves the trained model and relevant parameters.

The trained model is saved as:

```text
Parametros_PINN_Nuclear.mat
```

The results are stored in:

```text
Resultados_PINN_Nuclear/
```

---

### `Trabajo_EDP_PINN_evaluar.m`

Evaluation script.

This script loads the trained model and compares the PINN prediction with the analytical solution.

Main tasks performed by this script:

* loads the trained PINN model;
* evaluates the neural network on a space-time mesh;
* reconstructs the physical concentration values;
* compares the PINN solution with the analytical solution;
* computes the relative error;
* evaluates the error over the full domain;
* evaluates the error at the mountain/barrier location `x = 10 km`;
* generates comparison figures;
* creates a temporal evaluation video.

This script requires the file:

```text
Parametros_PINN_Nuclear.mat
```

Therefore, `Trabajo_EDP_PINN_entrenar.m` must be executed before running the evaluation script.

---

## Physical Problem

The studied equation is a one-dimensional advection-diffusion-decay PDE:

```math
\frac{\partial C}{\partial t}
=
D \frac{\partial^2 C}{\partial x^2}
-
V \frac{\partial C}{\partial x}
-
\lambda C
```

where:

* `C(x,t)` is the concentration;
* `D` is the diffusion coefficient;
* `V` is the transport velocity;
* `lambda` is the radioactive decay constant;
* `x` is the spatial coordinate;
* `t` is time.

The PINN is trained to approximate `C(x,t)` while simultaneously identifying the value of `V`.

---

## Main Physical Parameters

| Parameter |                Value | Description                                  |
| --------- | -------------------: | -------------------------------------------- |
| `D_real`  |           `700 m²/s` | Diffusion coefficient                        |
| `V_real`  |            `0.1 m/s` | Reference transport velocity                 |
| `L`       |            `10000 m` | Length of the spatial domain                 |
| `Tmax`    |        `24 * 3600 s` | Total simulation time                        |
| `beta0`   |             `500000` | Initial value of the left boundary condition |
| `lambda`  | `log(2)/(8*24*3600)` | Radioactive decay constant of Iodine-131     |

The half-life used for Iodine-131 is 8 days.

---

## Domain

The spatial domain is:

```text
0 ≤ x ≤ 10000 m
```

The temporal domain is:

```text
0 ≤ t ≤ 24 h
```

For neural network training, both variables are normalised:

```text
X = x / L
T = t / Tmax
```

The network therefore receives normalised inputs in the interval `[0,1]`.

---

## PINN Methodology

The Physics-Informed Neural Network is trained using several sources of information:

### 1. PDE Residual

The neural network must satisfy the advection-diffusion-decay equation inside the domain.

### 2. Sensor Observations

Synthetic sensor data are generated from the analytical solution. Noise is added to simulate realistic measurements.

### 3. Initial Condition

The PINN must reproduce the concentration profile at `t = 0`.

### 4. Boundary Conditions

The PINN must satisfy the left boundary condition and a Robin-type condition at the right boundary.

The total loss is a weighted combination of these terms.

---

## Neural Network Architecture

The neural network takes two inputs:

```text
x_normalised, t_normalised
```

and returns one output:

```text
C_normalised
```

The concentration is normalised as:

```text
C_normalised = C / C_scale
```

The architecture used in the training script is:

```text
Input layer: 2 variables
Hidden layers: 6 fully connected blocks
Neurons per hidden layer: 30
Activation function: tanh
Output layer: 1 variable
```

In MATLAB, the network is implemented using:

```matlab
featureInputLayer(2)
fullyConnectedLayer(30)
tanhLayer
fullyConnectedLayer(1)
```

The model is stored as a `dlnetwork`.

---

## Parameter Identification

The unknown parameter identified during training is the transport velocity `V`.

Instead of training `V` directly, the code trains:

```text
log_V
```

and then recovers:

```text
V = exp(log_V)
```

This guarantees that the identified velocity remains positive during the optimisation process.

The initial value used for the trainable velocity is:

```text
V_initial = 0.3 m/s
```

The reference value used to generate the analytical solution is:

```text
V_real = 0.1 m/s
```

---

## Sensor Data

Synthetic sensor data are generated from the analytical solution.

Sensor locations:

```text
x = [500, 1000, 1500, 2000, 2500, 3000, 3500, 5000, 7500, 10000] m
```

Sensor measurements are taken every two hours:

```text
t = 2 h, 4 h, 6 h, ..., 24 h
```

A general noise level is applied to the measurements:

```text
3 %
```

Additionally, one sensor is deliberately made noisier:

```text
x = 5000 m
```

with a noise level of:

```text
15 %
```

This introduces a more realistic and challenging training scenario.

---

## Loss Function

The total loss used during training is:

```math
Loss =
w_{PDE} Loss_{PDE}
+
w_{obs} Loss_{obs}
+
w_{IC} Loss_{IC}
+
w_{BC} Loss_{BC}
```

The weights used in the script are:

| Loss term           | Weight |
| ------------------- | -----: |
| PDE residual        |  `7.0` |
| Sensor observations |  `3.0` |
| Initial condition   | `15.0` |
| Boundary conditions |  `6.0` |

The individual loss terms are:

* `loss_edp`: residual of the governing PDE;
* `loss_obs`: error against sensor data;
* `loss_start`: error in the initial condition;
* `loss_bd`: error in the boundary conditions.

---

## Training Strategy

The network is trained using the Adam optimiser.

The training process uses several learning-rate stages. Larger learning rates are used at the beginning, and smaller learning rates are used during the final refinement phase.

Total number of iterations:

```text
12000
```

Learning-rate schedule for the neural network:

| Iteration range | Learning rate |
| --------------- | ------------: |
| `1 - 4000`      |        `3e-3` |
| `4001 - 7500`   |        `8e-4` |
| `7501 - 10000`  |      `4.5e-4` |
| `10001 - 12000` |        `2e-4` |

Learning-rate schedule for the trainable velocity parameter:

| Iteration range | Learning rate |
| --------------- | ------------: |
| `1 - 4000`      |        `5e-3` |
| `4001 - 7500`   |        `2e-3` |
| `7501 - 10000`  |      `7.5e-4` |
| `10001 - 12000` |        `2e-4` |

---

## Requirements

The code requires MATLAB and the Deep Learning Toolbox.

Recommended requirements:

* MATLAB R2021b or later;
* Deep Learning Toolbox;
* support for `dlnetwork`;
* support for `dlarray`;
* support for automatic differentiation with `dlgradient`.

The scripts also use standard MATLAB functions such as:

```matlab
fzero
meshgrid
surf
plot
VideoWriter
exportgraphics
savefig
```

---

## How to Run

### 1. Verify the Analytical Solution

Run:

```matlab
Trabajo_EDP_verificar
```

This step is recommended before training the PINN.

---

### 2. Train the PINN

Run:

```matlab
Trabajo_EDP_PINN_entrenar
```

This will:

* train the neural network;
* identify the velocity `V`;
* save the trained model;
* generate training figures;
* generate a training video.

The trained model is saved as:

```text
Parametros_PINN_Nuclear.mat
```

---

### 3. Evaluate the Trained Model

After training, run:

```matlab
Trabajo_EDP_PINN_evaluar
```

This will:

* load the trained model;
* evaluate the PINN over a space-time mesh;
* compare it with the analytical solution;
* compute relative errors;
* generate evaluation figures;
* generate an evaluation video.

---

## Generated Outputs

The training and evaluation scripts generate a folder called:

```text
Resultados_PINN_Nuclear/
```

Possible generated files include:

```text
Resultados_PINN_Nuclear/
├── figura_entrenamiento_PINN_V.png
├── figura_entrenamiento_PINN_V.fig
├── entrenamiento_PINN.mp4
├── comparativa_PINN_vs_analitica.png
├── comparativa_PINN_vs_analitica.fig
├── evaluacion_PINN.png
├── evaluacion_PINN.fig
├── condicion_inicial_PINN.png
├── condicion_inicial_PINN.fig
├── evolucion_montana_PINN.png
├── evolucion_montana_PINN.fig
└── video_evaluacion_PINN.mp4
```

The trained model is saved in the main directory:

```text
Parametros_PINN_Nuclear.mat
```

---

## Recommended `.gitignore`

The generated figures, videos and trained model files can be large. If the repository is uploaded to GitHub, it is recommended to exclude generated results from version control.

A suggested `.gitignore` is:

```gitignore
# MATLAB generated files
*.asv
*.fig

# Trained models and generated results
*.mat
*.mp4

# Output folders
Resultados_PINN_Nuclear/
resultados_verificacion/
```

If you want to include example results in the repository, remove the corresponding lines from the `.gitignore`.

---

## Main Results

After training, the script reports:

* the real velocity `V_real`;
* the identified velocity `V_identificado`;
* the relative error in `V`;
* the final total loss;
* the final PDE loss;
* the final sensor-data loss;
* the final initial-condition loss;
* the final boundary-condition loss.

The evaluation script also reports:

* the maximum relative error over the full space-time mesh;
* the position and time where the maximum error occurs;
* the maximum relative error at `x = 10 km`;
* the time at which this maximum error occurs.

---

## Interpretation

This project demonstrates how a PINN can combine data and physics to solve an inverse problem.

The network does not only fit sensor data. It is also constrained by the governing physical equation, the initial condition and the boundary conditions. This makes the model more physically consistent than a purely data-driven neural network.

The identification of `V` shows how PINNs can be used to estimate unknown physical parameters from partial and noisy observations.
