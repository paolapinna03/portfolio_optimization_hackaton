import pennylane as qml
import numpy as np

# --- Circuit & Optimizer Settings ---
N_QUBITS = 2
DEVICE_NAME = "lightning.qubit"
P_LAYERS = 1
INIT_GAMMAS = [0.5]
INIT_BETAS = [0.5]
MAX_ITER = 100

# --- Mixer Hamiltonian (Standard Transverse Field) ---
H_MIXER = qml.Hamiltonian(
    [1.0, 1.0],
    [qml.PauliX(0), qml.PauliX(1)]
)

# --- Cost Hamiltonian Option 1 (e.g., simple 2-asset toy model) ---
H1 = qml.Hamiltonian(
    [0.5, -0.5, 0.25],
    [qml.PauliZ(0), qml.PauliZ(1), qml.PauliZ(0) @ qml.PauliZ(1)]
)

# --- Cost Hamiltonian Option 2 (e.g., stronger risk/budget penalty) ---
H2 = qml.Hamiltonian(
    [1.2, -0.8, 1.5],
    [qml.PauliZ(0), qml.PauliZ(1), qml.PauliZ(0) @ qml.PauliZ(1)]
)