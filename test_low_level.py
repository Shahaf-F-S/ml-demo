# test.py

import numpy as np

from nnio import (
    Trainer, MSE, Adam, Sigmoid, Linear, Sequential, Scheduler
)


def main():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]).reshape(-1, 2, 1)
    y = np.array([[0], [1], [1], [0]]).reshape(-1, 1, 1)

    model = Sequential()
    model.track(
        Linear(2, 10),
        Sigmoid(),
        Linear(10, 20),
        Sigmoid(),
        Linear(20, 20),
        Sigmoid(),
        Linear(20, 5),
        Sigmoid(),
        Linear(5, 1),
        Sigmoid()
    )
    loss = MSE()
    trainer = Trainer(
        parameters=model.parameters(),
        optimizer=Adam(learning_rate=0.05)
    )
    scheduler = Scheduler(size=len(x), batch_size=4, shuffle=True)

    model.to_train()

    for _ in range(10000):
        total = 0
        count = 0

        for x_batch, y_batch in scheduler.batches(x, y):
            for x_v, y_v in zip(x_batch, y_batch):
                error = loss(y_v, model(x_v))
                error.backward()
                trainer.backward()

                count += 1
                total += error.data

            trainer.update()

        print(total / count)

    model.to_test()

    for x_v, y_v in zip(x, y):
        print(model(x_v).data)


if __name__ == '__main__':
    main()