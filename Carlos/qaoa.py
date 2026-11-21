import pennylane as qp
import numpy as np
from scipy.optimize import minimize


def qaoa_layer(gamma, beta, H_cost, H_mixer):
    """Applies one Cost rotation and one Mixer rotation."""
    qp.ApproxTimeEvolution(H_cost, gamma, 1)
    qp.ApproxTimeEvolution(H_mixer, beta, 1)


def build_circuits(n_qubits, p_layers, H_cost, H_mixer, device_name):
    """Creates the expectation-value circuit (training) and probability circuit (readout)."""
    dev = qp.device(device_name, wires=n_qubits)

    def ansatz(gammas, betas):
        # 1. Initial equal superposition
        for w in range(n_qubits):
            qp.Hadamard(wires=w)
        # 2. Stack p QAOA layers using qp.layer
        qp.layer(
            qaoa_layer,
            p_layers,
            gammas,
            betas,
            H_cost=H_cost,
            H_mixer=H_mixer,
        )

    @qp.qnode(dev)
    def cost_circuit(gammas, betas):
        ansatz(gammas, betas)
        return qp.expval(H_cost)

    @qp.qnode(dev)
    def probs_circuit(gammas, betas):
        ansatz(gammas, betas)
        return qp.probs(wires=range(n_qubits))

    return cost_circuit, probs_circuit


def run_qaoa(H_cost, H_mixer, n_qubits, p_layers, init_gammas, init_betas, device_name, max_iter):
    """Runs the classical-quantum optimization loop."""
    cost_circuit, probs_circuit = build_circuits(
        n_qubits, p_layers, H_cost, H_mixer, device_name
    )

    # Pack gammas and betas into one 1D vector for SciPy
    init_params = np.concatenate([init_gammas, init_betas])

    def objective(params):
        gammas = params[:p_layers]
        betas = params[p_layers:]
        return float(cost_circuit(gammas, betas))

    result = minimize(
        objective,
        init_params,
        method="COBYLA",
        options={"maxiter": max_iter},
    )

    opt_gammas = result.x[:p_layers]
    opt_betas = result.x[p_layers:]
    final_probs = probs_circuit(opt_gammas, opt_betas)

    return opt_gammas, opt_betas, result.fun, final_probs