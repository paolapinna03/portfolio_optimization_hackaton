import pennylane as qp
import numpy as np
from scipy.optimize import minimize


def qaoa_layer(gamma, beta, H_cost, H_mixer):
    """1. Applies a single Cost and Mixer rotation."""
    qp.ApproxTimeEvolution(H_cost, gamma, 1)
    qp.ApproxTimeEvolution(H_mixer, beta, 1)


def apply_ansatz(gammas, betas, n_qubits, H_cost, H_mixer):
    """2. Builds the full QAOA gate sequence (Hadamards + p layers)."""
    for w in range(n_qubits):
        qp.Hadamard(wires=w)

    for gamma, beta in zip(gammas, betas):
        qaoa_layer(gamma, beta, H_cost, H_mixer)


def cost_circuit(gammas, betas, n_qubits, H_cost, H_mixer):
    """3. Circuit blueprint that returns the expected energy <H_cost>."""
    apply_ansatz(gammas, betas, n_qubits, H_cost, H_mixer)
    return qp.expval(H_cost)


def probs_circuit(gammas, betas, n_qubits, H_cost, H_mixer):
    """4. Circuit blueprint that returns final bitstring probabilities."""
    apply_ansatz(gammas, betas, n_qubits, H_cost, H_mixer)
    return qp.probs(wires=range(n_qubits))


def objective_function(params, cost_qnode, n_qubits, p_layers, H_cost, H_mixer):
    """5. Unpacks SciPy's 1D parameter vector and evaluates expected energy."""
    gammas = params[:p_layers]
    betas = params[p_layers:]
    # Runs the q-circuit and calculates expected H_cost
    return float(cost_qnode(gammas, betas, n_qubits, H_cost, H_mixer))


def run_qaoa(H_cost, H_mixer, n_qubits, p_layers, init_gammas, init_betas, device_name, max_iter):
    """6. Connects the simulator, runs the optimizer, and returns final results."""
    dev = qp.device(device_name, wires=n_qubits)

    # Bind top-level circuit functions to the device (no @qp.qnode nesting needed)
    cost_qnode = qp.QNode(cost_circuit, dev)
    probs_qnode = qp.QNode(probs_circuit, dev)

    init_params = np.concatenate([init_gammas, init_betas])

    result = minimize(
        objective_function,
        init_params,
        args=(cost_qnode, n_qubits, p_layers, H_cost, H_mixer),
        method="COBYLA",
        options={"maxiter": max_iter},
    )

    opt_gammas = result.x[:p_layers]
    opt_betas = result.x[p_layers:]
    final_probs = probs_qnode(opt_gammas, opt_betas, n_qubits, H_cost, H_mixer)

    return opt_gammas, opt_betas, result.fun, final_probs


if __name__ == "__main__":
    # 1. Inputs
    gamma = 0.5
    beta = 0.3
    H_cost = qp.Hamiltonian([0.5, -0.5], [qp.PauliZ(0), qp.PauliZ(1)])
    H_mixer = qp.Hamiltonian([1.0, 1.0], [qp.PauliX(0), qp.PauliX(1)])
    print(H_cost)
    print(H_mixer)
    

    # 2. Output of Line 1: Cost rotation e^(-i * gamma * H_cost)
    op1 = qp.ApproxTimeEvolution(H_cost, gamma, 1)
    print("Output 1 (Cost rotation matrix):")
    print(np.round(qp.matrix(op1), 3))

    # 3. Output of Line 2: Mixer rotation e^(-i * beta * H_mixer)
    op2 = qp.ApproxTimeEvolution(H_mixer, beta, 1)
    print("\nOutput 2 (Mixer rotation matrix):")
    print(np.round(qp.matrix(op2), 3))