# WebNet

Design a neural network by dragging layers onto a canvas, train it on your GPU in the browser, and take the trained weights to PyTorch.

**Try it live: https://webnet-92yc.onrender.com**

Training runs on WebGPU, which on a Mac means Metal. Nothing is uploaded: the data, the model and the training loop all stay in the tab.

## Run it

```bash
npm install
```

```bash
npm run dev
```

Then open http://localhost:5273 in Chrome, Edge or Safari. The chip in the top bar shows which backend is in use (WebGPU, with WebGL and CPU as fallbacks).

## What you can do

- **Build**: drag layers from the left onto the canvas, or click one to add it after the selected layer. Connect handles to wire them up. Shapes and parameter counts update as you edit, and problems are explained on the node that has them.
- **Pick data**: 2-D toy problems (spiral, moons, circles, XOR, blobs), a sine curve for regression, MNIST digits, or your own CSV.
- **Train**: set epochs, batch size, optimizer (Adam, SGD, RMSprop), learning rate, schedule, weight decay and seed. Pause, resume, stop and keep training. Loss and accuracy are charted live, with decision regions or the fitted curve for the toy problems.
- **Test**: held-out accuracy, a pad to draw your own digit, and per-row predictions.
- **Save**: File menu → Export weights, Export PyTorch code, Save project, Import weights.

Layers: Linear, Conv2d, MaxPool2d, AvgPool2d, GlobalAvgPool, Flatten, BatchNorm, LayerNorm, Dropout, ReLU, LeakyReLU, GELU, SiLU, Sigmoid, Tanh, Add and Concat (for skip connections and branches).

## How it relates to PyTorch

PyTorch itself cannot use the GPU inside a browser, so WebNet does not run PyTorch. The training engine is TensorFlow.js on its WebGPU backend. Everything the user sees and everything that leaves the app is PyTorch-shaped:

- Layers are named and parameterised like `torch.nn`, with PyTorch's default initialisation.
- Shapes are shown as channels × height × width.
- **Export weights** writes a `state_dict` as `.safetensors`. It loads with `load_state_dict(..., strict=True)`.
- **Export PyTorch code** writes the matching `nn.Module`, with a small script that loads the weights and picks `mps` when it is available.
- **Import weights** accepts a `.safetensors` file saved by WebNet or by PyTorch (`safetensors.torch.save_file(model.state_dict(), ...)`). A file exported by WebNet also carries the network, so opening it restores the graph and the weights together.

```python
from safetensors.torch import load_file
from mnist_convnet import Net  # the exported code

model = Net()
model.load_state_dict(load_file("mnist_convnet.safetensors"))
model.to("mps").eval()
```

Internally tensors are stored channels-last. The export converts kernels to PyTorch's layout, and Flatten reorders to channels-first, so a flattened vector matches PyTorch element for element.

## Tests

```bash
npm test
```

Covers shape inference, error messages, cycle detection, the safetensors reader and writer, code generation, and weight import and export. These run on the CPU backend in Node.

```bash
npm run test:interop
```

Checks the round trip against real PyTorch: it trains a model that uses every layer type, loads the export in PyTorch (CPU and MPS) and compares outputs, then loads a PyTorch-saved file back into WebNet and compares again. It needs a Python with `torch` and `safetensors`. Point at one with `PYTHON=/path/to/python npm run test:interop`.

## Layout

| Path | What is in it |
| --- | --- |
| `src/core` | Layer registry, shape inference, graph checks, auto layout |
| `src/engine` | Backend selection, graph → model, training loop, the live session |
| `src/io` | safetensors, `state_dict` mapping, PyTorch code generation |
| `src/data` | Toy datasets, MNIST loader, CSV parsing |
| `src/ui` | Canvas, palette, and the Layer, Data, Train and Test tabs |
| `tests` | Unit tests and the PyTorch interop check |

## Limits

- TensorFlow.js has had no release since early 2025. It is stable and complete for these layers, but it is not getting new ones.
- No recurrent, attention or embedding layers yet.
- Training shares the page's main thread with the interface rather than running in a worker.
- MNIST is downloaded once per session from a Google-hosted file (about 10 MB), so that dataset needs a connection.
- This is for small and medium models. Expect a few thousand images per second on a small convnet, well below native PyTorch on MPS.
