from layer import Layer
from data_validation import validate_pair, get_validation_data

import numpy as np
import sys

class MLPClassifier():

    def __init__(
            self,
            activation: str,
            batch_size: int,
            learning_rate: float,
            max_iter: int,
            shuffle: bool = True,
            hidden_layer_sizes: tuple[int, ...] = (2, 2),
            seed: int | None = None):
        
        self.layers: list[Layer] = []
        self.learning_rate: float = learning_rate
        self.epoch: int = max_iter
        self.batch: int = batch_size
        self.shuffle: bool = shuffle
        
        self.loss_functions = {
            "binary_cross_entropy": { "f": self.bce, "df": self.bce_derivative },
            "cross_entropy": { "f": self.ce, "df": self.ce_derivative }
        }

        self.output_activation: str | None = None
        self.seed: int | None = seed
        self.add_layers(hidden_layer_sizes, activation)
        self.loss = None
        self.loss_derivative = None

        self.class_index: dict[float, int] = {}
        self.classes_: list[any] = []

        seq = np.random.SeedSequence(self.seed)
        init_seed, shuffle_seed = seq.spawn(2)

        self.init_rng: np.random.Generator = np.random.default_rng(init_seed)
        self.shuffle_rng: np.random.Generator = np.random.default_rng(shuffle_seed)

    def add_layers(self, sizes: tuple[int, ...], activation: str):
        for size in sizes:
            layer = Layer(nodes_num=size, activation=activation)
            self.layers.append(layer)

    def bce(self, y_real: np.ndarray, y_predict: np.ndarray) -> float:
        eps = 1e-12
        y_p = np.clip(y_predict, eps, 1.0 - eps)
        raw_loss = -y_real * np.log(y_p) - (1.0 - y_real) * np.log(1.0 - y_p)
        total_loss = float(np.sum(raw_loss))
        return total_loss

    def bce_derivative(self, y_real: np.ndarray, y_predict: np.ndarray) -> np.ndarray:
        eps = 1e-12
        y_p = np.clip(y_predict, eps, 1.0 - eps)
        dL_da = (y_p - y_real) / (y_p * (1 - y_p))

        return dL_da

    def ce(self, y_real: np.ndarray, y_predict: np.ndarray) -> float:
        eps = 1e-12
        y_p = np.clip(y_predict, eps, 1.0 - eps)
        raw_loss = y_real * np.log(y_p)
        total_loss = float(-np.sum(raw_loss))
        return total_loss

    def ce_derivative(self, y_real: np.ndarray, y_predict: np.ndarray) -> np.ndarray:
        eps = 1e-12
        y_p = np.clip(y_predict, eps, 1.0 - eps)
        dL_da = -y_real / y_p
        return dL_da

    def fit(self, train_data, valid_data = None):

        train_data = validate_pair(train_data)
        train_data, valid_data = get_validation_data(
            train_data=train_data, 
            validation_data=valid_data
        )

        self.fit_layers(train_data)
        train_data = self.transform_y(train_data)
        valid_data = self.transform_y(valid_data)

        batch_size: int = min(self.N, self.batch)
        self.process_training(train_data, valid_data, batch_size)

    def transform_y(self, data):

        class_num = len(self.classes_)
        if data is None or class_num == 2:
            return data
        
        x, y = data
        y_flat = np.asarray(y).reshape(-1)
        out = np.zeros(shape=(len(y_flat), class_num), dtype=np.float64)

        for i, val in enumerate(y_flat):
            out[i, self.class_index[val]] = 1.0

        transform_data = (x, out)
        return transform_data

    def process_training(self, train_data, valid_data, batch_size: int):

        loss_history = []
        val_loss_history = []
        accurancy_history = []
        val_acc_history = []

        for i in range(self.epoch):
            loss, accurancy = self.train_epoch(train_data=train_data, batch_size=batch_size)
            loss_history.append(loss)
            accurancy_history.append(accurancy)

            if valid_data is not None:
                val_loss, val_acc = self.process_valid_data_feedforward(valid_data)
                val_loss_history.append(val_loss)
                val_acc_history.append(val_acc)

            self.log_perf(i + 1, loss, val_loss)

    def log_perf(self, curr_epoch: int, loss: float, val_loss: float):

        message = f"epoch {curr_epoch}/{self.epoch} - loss: {loss:.4f}"
        if val_loss:
            message += f" - val_loss: {val_loss:.4f}"
        print(message)

    def process_valid_data_feedforward(self, valid_data) -> str:
        
        x_valid, y_valid = valid_data
        y_p = self.process_feedforward(x_valid)
        loss = self.loss(y_valid, y_p)
        acc = self.evaluate_predictions(y_valid, y_p)
        loss = loss / len(x_valid)
        acc = acc / len(x_valid)
        
        return loss, acc

    def train_epoch(self, train_data, batch_size: int):
        X_train, Y_train = train_data

        loss = 0
        start_idx = 0
        p = None

        if self.shuffle:
            p = self.shuffle_rng.permutation(self.N)
        
        while start_idx < self.N:
            X_batch, Y_batch, start_idx = self.get_next_batch(start_idx, X_train, Y_train, batch_size, p)
            Y_predict = self.process_feedforward(X_batch)
            self.process_backprop(Y_predict, Y_batch)
            loss += self.loss(Y_batch, Y_predict)
            perfect_predictions += self.evaluate_predictions(Y_batch, Y_predict)

        loss = loss / self.N
        accurancy = perfect_predictions / self.N
        return loss, accurancy

    def evaluate_predictions(self, y_true, y_p):

        if (self.output_activation == "logistic"):
            res = (y_p > 0.5) == (y_true > 0.5)
            return np.sum(res)
        
        res = np.argmax(y_p, axis=1) == np.argmax(y_true, axis=1)
        return np.sum(res)

    def get_next_batch(self, start_idx: int, X: np.ndarray, Y: np.ndarray, batch_size: int, p: np.ndarray | None):
        end_idx = min(start_idx + batch_size, len(X))

        if p is not None:
            batch_idx = p[start_idx:end_idx]
            return (X[batch_idx], Y[batch_idx], end_idx)
        
        return (X[start_idx:end_idx], Y[start_idx:end_idx], end_idx)

    def fit_layers(self, train_data):

        X_train, Y_train = train_data
        self.N = len(X_train)
        loss, activation, output_size = self.fit_output_layer(Y_train)
        output_layer = Layer(nodes_num=output_size, activation=activation)
        self.layers.append(output_layer)
        self.init_layers_weights(X_train.shape[1])
        self.init_loss(loss)

    def fit_output_layer(self, Y_train):
        
        self.fit_classes(Y_train)

        self.output_activation = "logistic"
        loss = "binary_cross_entropy"
        output_size = 1

        if (len(self.classes_) > 2):
            self.output_activation = "softmax"
            loss = "cross_entropy"
            output_size = len(self.classes_)

        return loss, self.output_activation, output_size

    def fit_classes(self, y: np.ndarray) -> None:
        y_flat = np.asarray(y).reshape(-1)
        unique = np.unique(y_flat)
        self.classes_ = unique
        self.class_index = {val: i for i, val in enumerate(unique)}

    def init_loss(self, loss: str):
        self.loss = self.loss_functions[loss]["f"]
        self.loss_derivative = self.loss_functions[loss]["df"]

    def init_layers_weights(self, input_shape: int):
        weights_per_node = input_shape
    
        for layer in self.layers:
            layer.init_weights(weights_per_node, self.init_rng)
            weights_per_node = layer.node_num

    def process_feedforward(self, X: np.ndarray) -> np.ndarray:

        for layer in self.layers:
            Y = layer.forward(X)
            X = Y

        return Y

    def process_backprop(self, Y_predict: np.ndarray, Y_reel: np.ndarray):
        dX = self.loss_derivative(Y_reel, Y_predict)

        for layer in reversed(self.layers):
            dX = layer.backward(dX)
            layer.update(self.learning_rate, len(Y_reel))