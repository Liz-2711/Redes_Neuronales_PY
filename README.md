# MNIST inference: NumPy from scratch, then C++

I wrote the forward pass of a neural network in NumPy, then ran the same network in C++17 with ONNX Runtime and compared the two. It started as a course assignment. The trained weights were given by the course, so this project covers inference only.

The network has 784 inputs, a dense layer of 128 with ReLU and a dense layer of 10 with softmax.

## Results

Measured on the 10,000 MNIST test images, one image at a time, on my laptop's CPU with 1 thread (median of 5 runs after a warm-up):

| Version | Accuracy | Loss | Time per image |
|---|---|---|---|
| NumPy | 96.66% | 0.1202 | 115.9 µs |
| C++17 + ONNX Runtime 1.24.4 | 96.66% | 0.1202 | **34.4 µs** |

The C++ version is about 3.4 times faster, with the same accuracy and loss.

## What's in the repo

- `main.cpp`: loads the ONNX model, runs the test set and prints accuracy, loss and time.
- `export_bin.py`: converts the MNIST test set to the binary files that `main.cpp` reads.
- `old_project/`: the NumPy version. The layers are in `Redes_Neuronales.py` and the forward pass is in `inference.py`.

## How to run the C++ version

You need CMake, a C++17 compiler, Python with NumPy, and [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases). Two files are not included:

- `data/mnist_test.npz`, with the arrays `images` and `labels`.
- `Redes/Trying_ONNNX/models/mnist.onnx`, the model provided for the course.

```bash
cmake -S . -B build -DONNXRUNTIME_DIR=/path/to/onnxruntime
cmake --build build
python export_bin.py --npz data/mnist_test.npz --out build
cd build
./inference
```

On Windows I built it with MinGW from PowerShell.
