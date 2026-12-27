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
            "logistic": { "f": self.sigmoid, "df": self.sigmoid_derivative },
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

MIN_SAMPLES = 500
VAL_RATIO = 0.2

class MLPClassifier():

    def __init__(
            self,
            activation: str,
            batch_size: int,
            learning_rate: float,
            max_iter: int,
            shuffle: bool = True,
            hidden_layer_sizes: tuple[int, ...] = (2, 2)):
        
        self.layers: list[Layer] = []
        self.learning_rate: float = learning_rate
        self.epoch: int = max_iter
        self.batch: int = batch_size
        self.shuffle: bool = shuffle
        
        self.loss_functions = {
            "binary_cross_entropy": { "f": self.bce, "df": self.bce_derivative },
            "cross_entropy": { "f": self.ce, "df": self.ce_derivative }
        }

        self.add_layers(hidden_layer_sizes, activation)
        self.loss = None
        self.loss_derivative = None

    def add_layers(self, sizes: tuple[int, ...], activation: str):
        for size in sizes:
            layer = Layer(nodes_num=size, activation=activation)
            self.layers.append(layer)

    def bce(self, y_real: np.ndarray, y_predict: np.ndarray) -> float:
        eps = 1e-12
        y_p = np.clip(y_predict, eps, 1.0 - eps)
        raw_loss = -y_real * np.log(y_p) - (1.0 - y_real) * np.log(1.0 - y_p)
        return float(np.mean(raw_loss))

    def bce_derivative(self, y_real: float, y_predict: float) -> np.ndarray:
        return (y_predict - y_real)

    def ce(self, y_real: np.ndarray, y_predict: np.ndarray) -> float:
        pass

    def ce_derivative(self, y_real: np.ndarray, y_predict: np.ndarray) -> np.ndarray:
        pass

    def fit(self, train_data, valid_data = None):

        train_data = self._validate_pair(train_data)
        train_data, valid_data = self.get_validation_data(
            train_data=train_data, 
            validation_data=valid_data
        )

        X_train, Y_train = train_data
        self.fit_layers(X_train.shape[1], Y_train.shape[1])

        for i in range(self.epoch):
            Y_predict = self.process_feedforward(X_train)
            self.process_backprop(Y_predict, Y_train)
            if i % 1000 == 0:
                print(self.loss(Y_train, Y_predict))

    def get_validation_data(self, train_data, validation_data):
        
        if (validation_data):
            valid_data = self._validate_pair(data=validation_data)
            return train_data, valid_data

        X_train, Y_train = train_data
        n = len(X_train)
        if n < MIN_SAMPLES:
            return train_data, None

        split_idx = int(n * (1.0 - VAL_RATIO))
        return (X_train[:split_idx], Y_train[:split_idx]), (X_train[split_idx:], Y_train[split_idx:])

    def _validate_pair(self, data, n_features: int | None = None):
        
        if not isinstance(data, (tuple, list)) or len(data) != 2:
            raise ValueError(
                f"Data must be a tuple : {type(data).__name__}"
            )

        X, y = data
        if X is None or y is None:
            raise ValueError(f"X or Y provided is None")

        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        y_arr = np.asarray(y, dtype=float).reshape(-1, 1)

        if len(X_arr) == 0 or len(X_arr) != len(y_arr):
            raise ValueError(
                f"Issue : len(X)={len(X_arr)} vs len(y)={len(y_arr)}."
            )

        if n_features is not None and X_arr.shape[1] != n_features:
            raise ValueError(
                f"X has {X_arr.shape[1]} features, expected: {n_features}."
            )

        pair = (X_arr, y_arr)
        return pair

    def fit_layers(self, input_shape: int, output_shape: int):

        activation = "softmax"
        loss = "cross_entropy"
        if output_shape == 1:
            activation = "logistic"
            loss = "binary_cross_entropy"

        output_layer = Layer(nodes_num=output_shape, activation=activation)
        self.layers.append(output_layer)
        self.init_layers_weights(input_shape)
        self.init_loss(loss)

    def init_loss(self, loss: str):
        self.loss = self.loss_functions[loss]["f"]
        self.loss_derivative = self.loss_functions[loss]["df"]

    def init_layers_weights(self, input_shape: int):
        weights_per_node = input_shape
    
        for layer in self.layers:
            layer.init_weights(weights_per_node)
            weights_per_node = layer.node_num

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

def main():

    df = pd.read_csv('xor.csv').set_index('Index')
    X = df.iloc[:, 0:-1].values
    Y = df.iloc[:, -1].values
    
    model = MLPClassifier(
        activation="logistic",
        batch_size=4,
        learning_rate=0.7,
        max_iter=10000,
        hidden_layer_sizes=(2, 2)
    )

    model.fit(train_data=(X, Y))

if __name__ == "__main__":
    main()