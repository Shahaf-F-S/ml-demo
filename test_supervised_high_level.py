# test.py

import numpy as np

from nnio import (
    Trainer, mse, Adam, Sigmoid, Linear,
    Sequential, Conductor, Scheduler
)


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

    model = Sequential()
    model.track(
        Linear(x.shape[1], 32),
        Sigmoid(),
        Linear(32, 32),
        Sigmoid(),
        Linear(32, y.shape[1]),
        Sigmoid()
    )
    trainer = Trainer(
        parameters=model.parameters(),
        optimizer=Adam(learning_rate=0.05)
    )
    scheduler = Scheduler(batch_size=4, shuffle=True).set(size=len(x))
    conductor = Conductor(
        trainer=trainer, scheduler=scheduler,
        environment=lambda x_, y_: mse(y_, model(x_))
    )

    model.to_train()

    for epoch in range(1000):
        error = 0
        total = 0

        for batch_errors in conductor.batches(x, y):
            error += sum(batch_errors)
            total += scheduler.batch_size

        if epoch % 1 == 0:
            print(error / total)

    model.to_test()

    for x_v, y_v in zip(x, y):
        print(model(x_v).data)


if __name__ == '__main__':
    main()