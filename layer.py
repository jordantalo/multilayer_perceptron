import pandas as pd
import numpy as np

class Layer():

    def __init__(self, nodes_num: int, activation: str):
        self.node_num: int = nodes_num
        self.W: np.ndarray | None = None
        self.B: np.ndarray | None = None
        self.dW: np.ndarray | None = None
        self.dB: np.ndarray | None = None

        self.activations: dict[str, any] = {
            "sigmoid": { "f": self.sigmoid, "df": self.sigmoid_derivative },
            "ReLU": { "f": self.ReLU, "df": self.ReLU_derivative },
        }

        self.activation_function: any = self.activations[activation]["f"]
        self.activation_derivative: any = self.activations[activation]["df"]
        self.z: np.ndarray | None = None
        self.x: np.ndarray | None = None

    def init_weights(self, weights_per_node: int):
        self.W = np.random.rand(weights_per_node, self.node_num) / 2
        self.B = np.random.rand(self.node_num) / 2
        weights_signs = np.random.choice([-1, 1], (weights_per_node, self.node_num))
        bias_signs = np.random.choice([-1, 1], self.node_num)
        self.W = self.W * weights_signs
        self.B = self.B * bias_signs

    def sigmoid(self, z) -> np.ndarray:
        return (1 / (1 + np.exp(-z)))

    def sigmoid_derivative(self, z) -> np.ndarray:
        return (self.sigmoid(z) * (1 - self.sigmoid(z)))

    def ReLU(self, z: np.ndarray) -> np.ndarray:
        return (np.maximum(0, z))

    def ReLU_derivative(self, z: np.ndarray) -> np.ndarray:
        
        dz = z.copy()
        
        for i in range(len(dz[0])):
            dz[0, i] = 0.0
            if z[0, i] > 0.0:
                dz[0, i] = 1

        return dz

    def forward(self, X:np.ndarray) -> np.ndarray:

        self.x = X
        self.z = self.x @ self.W + self.B
        f = self.activation_function
        a = f(self.z)
        
        return (a)

    def backward(self, grad_input: np.ndarray, skip_activation: bool = False):
        self.dB = 1
        if (not skip_activation):
            self.dB = self.activation_derivative(self.z)
        
        self.dB = grad_input * self.dB
        self.dW = self.x.T @ self.dB
        dX = self.dB @ self.W.T

        return (dX)

    def update(self, lr: float, batch: float):
        self.W = self.W - lr * (self.dW / batch)

        db_mean = np.sum(self.dB, axis=0, keepdims=True) / batch
        self.B = self.B - lr * db_mean

class Network():

    def __init__(self, layers: list[Layer], learning_rate: float, loss_function: str, epoch: int, batch: int):
        self.layers: list[Layer] = layers
        self.learning_rate: float = learning_rate
        self.epoch: int = epoch
        self.batch: int = batch
        self.loss_functions = {
            "bce": { "f": self.bce, "df": self.bce_derivative }
        }
        self.loss_function = self.loss_functions[loss_function].get("f")
        self.loss_derivative = self.loss_functions[loss_function].get("df")

    def bce(self, y_real: np.ndarray, y_predict: np.ndarray) -> float:
        eps = 1e-12
        y_p = np.clip(y_predict, eps, 1.0 - eps)
        raw_loss = -y_real * np.log(y_p) - (1.0 - y_real) * np.log(1.0 - y_p)
        return float(np.mean(raw_loss))

    def bce_derivative(self, y_real: float, y_predict: float):
        return (y_predict - y_real)

    def fit(self, X: np.ndarray, Y_reel: np.ndarray):
        self.init_layers(len(X[0]))

        X = np.atleast_2d(np.asarray(X, dtype=float))
        Y_reel = np.asarray(Y_reel, dtype=float).reshape(-1, 1)

        for i in range(self.epoch):
            Y_predict = self.process_feedforward(X)
            self.process_backprop(Y_predict, Y_reel)
            if i % 1000 == 0:
                print(self.loss_function(Y_reel, Y_predict))

    def process_feedforward(self, X: np.ndarray) -> np.ndarray:

        for layer in self.layers:
            Y = layer.forward(X)
            X = Y

        return Y

    def process_backprop(self, Y_predict: np.ndarray, Y_reel: np.ndarray):
        dX = self.loss_derivative(Y_reel, Y_predict)

        skip_activation = True
        for layer in reversed(self.layers):
            dX = layer.backward(dX, skip_activation=skip_activation)
            layer.update(self.learning_rate, self.batch)
            skip_activation = False

    def init_layers(self, num_of_features: int):
        weights_per_node = num_of_features

        for layer in self.layers:
            layer.init_weights(weights_per_node)
            weights_per_node = layer.node_num

def main():

    df = pd.read_csv('xor.csv').set_index('Index')
    X = df.iloc[:, 0:-1].values
    Y = df.iloc[:, -1].values
    
    layers: list[Layer] = [
        Layer(2, "sigmoid"),
        Layer(2, "sigmoid"),
        Layer(1, "sigmoid"),
    ]

    model = Network(layers, 0.7, "bce", 10000, 4)
    model.fit(X, Y)

if __name__ == "__main__":
    main()