# linear_regression.py

from dataclasses import dataclass

import numpy as np

from nnio.scheduler import Scheduler


type Parameter = np.ndarray
type ParamGrads = list[np.ndarray]
type DeltaParam = np.ndarray


class LinearRegression:

    def __init__(self, in_size: int, out_size: int):
        # noinspection PyUnresolvedReferences
        self.w = np.random.randn(out_size, in_size).astype(np.float64)
        # bias as 1D vector so broadcasting matches (batch, out_size)
        self.b = np.zeros((out_size,)).astype(np.float64)

        self.x = None
        self.w_grad: ParamGrads = []
        self.b_grad: ParamGrads = []

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            x = x[np.newaxis, :]

        self.x = x
        return x @ self.w.T + self.b.T  # (batch, out_size)

    def parameters(self) -> list[tuple[Parameter, ParamGrads]]:
        return [
            (self.w, self.w_grad),
            (self.b, self.b_grad)
        ]

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """
        grad: dL/dY shaped (batch, out_size)
        accumulate gradients in self.w_grad and self.b_grad
        """
        if grad.ndim == 1:
            grad = grad[np.newaxis, :]

        dw = grad.T @ self.x  # dw = grad^T @ x  -> (out_size, in_size)
        db = np.sum(grad, axis=0)  # db = sum over batch -> (out_size,)

        self.w_grad.append(dw)
        self.b_grad.append(db)

        return grad @ self.w  # (batch, in_size)


@dataclass
class SGD:

    learning_rate: float = 1e-3

    def optimize(self, grads: ParamGrads) -> DeltaParam:
        return self.learning_rate * np.mean(np.array(grads), axis=0)

    def update(self, parameters: list[tuple[Parameter, ParamGrads]]):
        for param, param_grads in parameters:
            if len(param_grads) == 0:
                continue

            param[:] -= self.optimize(param_grads)
            param_grads.clear()


class MSE:

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.floating:
        return self.forward(y_true, y_pred)

    @staticmethod
    def forward(y_true: np.ndarray, y_pred: np.ndarray) -> np.floating:
        if y_true.ndim == 1:
            y_true = y_true[np.newaxis, :]
            y_pred = y_pred[np.newaxis, :]

        return np.mean(0.5 * (y_pred - y_true) ** 2)

    @staticmethod
    def backward(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        if y_true.ndim == 1:
            y_true = y_true[np.newaxis, :]
            y_pred = y_pred[np.newaxis, :]

        batch_size = y_true.shape[0]
        return (1 / batch_size) * (y_pred - y_true)


def test(
    model: LinearRegression,
    loss: MSE,
    data: list[tuple[np.ndarray, np.ndarray]]
):
    total_loss = 0.0
    predictions = []

    for x, y_true in data:
        y_pred = model(x)
        predictions.append(y_pred)
        total_loss += loss(y_true, y_pred)

    return np.vstack(predictions), total_loss / len(data)


type X = np.ndarray
type Y = np.ndarray


def train(
    model: LinearRegression,
    optimizer: SGD,
    loss: MSE,
    scheduler: Scheduler,
    data: list[tuple[X, Y]]
) -> float:
    scheduler.set(size=len(data))

    x_train = [x for x, _ in data]
    y_train = [y for _, y in data]

    total_loss = 0.0
    total_samples = 0

    for x_batch, y_batch in scheduler.batches(x_train, y_train):
        x = np.array(x_batch)
        y_true = np.array(y_batch)
        y_pred = model(x)
        batch_loss = loss(y_true, y_pred)

        total_loss += batch_loss * len(x)
        total_samples += len(x)

        loss_grad = loss.backward(y_true, y_pred)
        model.backward(loss_grad)
        optimizer.update(model.parameters())

    return total_loss / total_samples


def main():
    from sklearn.datasets import fetch_california_housing

    cal = fetch_california_housing()
    x = cal.data.astype(np.float64)
    y = cal.target.astype(np.float64).reshape(-1, 1)

    # Standardize features (important!)
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    x_std[x_std == 0] = 1.0
    x = (x - x_mean) / x_std

    # Optionally center y (helps numeric stability)
    y_mean = y.mean(axis=0)
    y = y - y_mean

    train_size = 0.8
    split = int(train_size * len(x))
    train_data = list(zip(x[:split], y[:split]))
    test_data = list(zip(x[split:], y[split:]))

    epochs = 100
    model = LinearRegression(in_size=x.shape[1], out_size=y.shape[1])
    loss = MSE()

    for epoch in range(1, epochs + 1):
        train_loss = train(
            data=train_data, model=model, loss=loss, optimizer=SGD(),
            scheduler=Scheduler(batch_size=64, shuffle=True)
        )
        preds, test_loss = test(model=model, loss=loss, data=test_data)

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Training Loss: {train_loss:.3f} "
            f"Testing Loss: {test_loss:.3f}"
        )


if __name__ == "__main__":
    main()