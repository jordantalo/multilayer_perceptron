import numpy as np

class Layer():

    def __init__(self, nodes_num: int, activation: str):
        self.node_num: int = nodes_num
        self.W: np.ndarray | None = None
        self.B: np.ndarray | None = None
        self.dW: np.ndarray | None = None
        self.dB: np.ndarray | None = None

        self.activations: dict[str, any] = {
            "logistic": { "f": self.sigmoid, "df": self.sigmoid_derivative },
            "ReLU": { "f": self.ReLU, "df": self.ReLU_derivative },
            "softmax": {"f": self.softmax, "df": self.softmax_derivative },
            "tanh": { "f": self.tanh, "df": self.tanh_derivative },
        }

        self.activation_function: any = self.activations[activation]["f"]
        self.activation_derivative: any = self.activations[activation]["df"]
        self.x: np.ndarray | None = None
        self.a: np.ndarray | None = None
        self.N: int = 0

    def init_weights(self, weights_per_node: int, init_rng: np.random.Generator):
        self.W = init_rng.uniform(low=-0.5, high=0.5, size=(weights_per_node, self.node_num))
        self.B = init_rng.uniform(low=-0.5, high=0.5, size=(1, self.node_num))

    def tanh(self, z):
        exp_z = np.exp(z)
        exp_mz = np.exp(-z)
        return (exp_z - exp_mz) /(exp_z + exp_mz)
    
    def tanh_derivative(self, a):
        return (1 - (a * a))

    def sigmoid(self, z) -> np.ndarray:
        return (1 / (1 + np.exp(-z)))

    def sigmoid_derivative(self, a):
        da_dz = a * (1 - a)
        J = np.diag(da_dz)
        return J
        
    def softmax(self, z) -> np.ndarray:
        z_shift = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shift)
        total_sum = np.sum(exp_z, axis=1, keepdims=True)
        softmax_z = exp_z / total_sum
        return (softmax_z)

    def softmax_derivative(self, a):
        diag_coeff = a * (1 - a)
        J = np.diag(diag_coeff)

        for i in range(len(a)):
            for j in range(len(a)):

                if i != j:
                    J[i][j] = - a[i] * a[j]

        return J

    def ReLU(self, z: np.ndarray) -> np.ndarray:
        return (np.maximum(0, z))

    def ReLU_derivative(self, a: np.ndarray) -> np.ndarray:
        mask = (a > 0).astype(a.dtype)
        return np.diag(mask)

    def forward(self, X:np.ndarray) -> np.ndarray:

        self.x = X
        z = self.x @ self.W + self.B
        f = self.activation_function
        self.a = f(z)
        
        return (self.a)

    def backward(self, grad_input: np.ndarray):
        
        delta = self.evaluate_delta(grad_input)
        self.dW = self.x.T @ delta
        dX = delta @ self.W.T
        self.dB = delta
        
        return (dX)

    def evaluate_delta(self, grad_input):
        
        delta = np.zeros(shape=(self.a.shape[0], self.a.shape[1]))
        for i in range(len(self.a)):
            da_dz = self.activation_derivative(self.a[i])
            delta[i] = grad_input[i] @ da_dz

        return delta

    def update(self, lr: float, batch: float):
        self.W = self.W - lr * (self.dW / batch)
        db_mean = np.sum(self.dB, axis=0, keepdims=True) / batch
        self.B = self.B - lr * db_mean