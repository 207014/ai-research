"""原语判定实验：不给合取/乘法原语时，纯 tanh + 线性混合 + 深度能走多远。

- 任务：k 位奇偶（k=4/6/8）。
- 模型：随机一层 tanh 特征（16 维），或随机两层 tanh 特征（16→128 维），
  线性最小二乘读出。训练/测试各 4096 个独立样本。
- 正对照：同样特征 + 一个显式的 k 阶乘积特征 ∏b_i（等价于给"合取原语"）。

结论：没有合取原语时，深度/宽度/读出都停在随机；
给一个 k 阶乘积特征就 100%。所以"从零发明原语"不是再加一层能解决的。

运行：`python tools/primitive_limit.py`
"""

import numpy as np


def make_data(bits, count, rng):
    X = rng.choice(np.array([-1.0, 1.0]), size=(count, bits))
    y = np.prod(X, axis=1)
    return X, y


def accuracy(X, y, features):
    A = np.concatenate([features, np.ones((features.shape[0], 1))], axis=1)
    w = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(np.mean(np.sign(A @ w) == y))


def run(bits, seed=0):
    rng = np.random.default_rng(seed)
    X_train, y_train = make_data(bits, 4096, rng)
    X_test, y_test = make_data(bits, 4096, rng)
    W1 = rng.normal(size=(bits, 16))
    W2 = rng.normal(size=(16, 128))

    H1_train = np.tanh(X_train @ W1)
    H1_test = np.tanh(X_test @ W1)
    H2_train = np.tanh(H1_train @ W2)
    H2_test = np.tanh(H1_test @ W2)

    product_train = np.prod(X_train, axis=1)[:, None]
    product_test = np.prod(X_test, axis=1)[:, None]

    rows = {
        "1 层 tanh（16 特征）": (H1_train, H1_test),
        "2 层 tanh（16→128 特征）": (np.concatenate([H1_train, H2_train], axis=1), np.concatenate([H1_test, H2_test], axis=1)),
        "2 层 tanh + 显式 k 阶乘积特征": (
            np.concatenate([H1_train, H2_train, product_train], axis=1),
            np.concatenate([H1_test, H2_test, product_test], axis=1),
        ),
    }
    return {name: (accuracy(X_train, y_train, f_train), accuracy(X_test, y_test, f_test)) for name, (f_train, f_test) in rows.items()}


def main():
    print(f"{'k':>3}  {'模型':<32}{'训练':>8}{'测试':>8}")
    for bits in (4, 6, 8):
        for name, (train, test) in run(bits).items():
            print(f"{bits:>3}  {name:<32}{train:>8.3f}{test:>8.3f}")


if __name__ == "__main__":
    main()
