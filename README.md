# micrograd from scratch

Building a tiny automatic-differentiation engine one step at a time, to understand how backpropagation works under the hood, without relying on PyTorch or TensorFlow.

The notebook follows Andrej Karpathy's lecture [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0), based on his [micrograd](https://github.com/karpathy/micrograd) project.

## What's built so far

1. **Derivatives by hand.** The slope of `f(x) = 3x² - 4x + 5` is estimated numerically by nudging `x` by a tiny `h` and measuring how much `f` changes.
2. **Several inputs.** For `d = a*b + c`, each of `a`, `b` and `c` is nudged in turn to see how strongly it moves the output.
3. **A `Value` class.** It wraps a number and remembers which operation (`+` or `*`) and which inputs produced it, so every expression builds a computation graph.
4. **Graph visualisation.** Graphviz draws that graph, with each value and each operation as its own node.

The graph for `L = (a*b + c) * f`:

![Computation graph for L = (a*b + c) * f](docs/computation-graph.svg)

## Next steps

- Store a gradient on each `Value` and run a backward pass using the chain rule
- Add more operations: `tanh`, `exp`, power and division
- Build `Neuron`, `Layer` and `MLP` classes on top of `Value`
- Train a small network with gradient descent

## Run it

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook micrograd_from_scratch.ipynb
```

The graph cells also need the Graphviz program installed on your system: `brew install graphviz` on macOS, `sudo apt install graphviz` on Ubuntu, or the installer from [graphviz.org](https://graphviz.org/download/) on Windows.
