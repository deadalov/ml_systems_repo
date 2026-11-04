# Lab 5: Computation Graphs, Automatic Differentiation & Execution Modes

## 1. Scalar Autograd Engine Validation
* Built a custom reverse-mode automatic differentiation engine (`Value`) supporting topological graph traversal and gradient accumulation.
* Validated analytical gradients against **PyTorch `autograd`** (max absolute difference $< 10^{-16}$) and central finite-difference **numerical gradients** (max absolute difference $< 10^{-10}$).
* Trained a 2-layer neural network on `make_moons`, smoothly reducing MSE loss and reaching high classification accuracy.

## 2. Eager vs. Traced / Compiled Execution & When Compilation Helps
* **When Compilation / Tracing Helps:** Graph capture (`torch.jit.trace` / `torch.compile`) significantly reduces latency when a model executes many small, memory-bound elementwise operations (`sin`, `cos`, `relu`, residual additions) by **fusing kernels** and eliminating Python interpreter dispatch overhead.
* **When Compilation Helps Less:** When execution is dominated by a single large compute-bound GEMM/convolution already saturating hardware, or when dynamic control flow causes frequent graph breaks and recompilations.

## 3. Performance Cost of Non-Contiguous Tensors
* Transposed views (`tensor.t()`) modify strides without copying data (`is_contiguous() == False`).
* Elementwise and reduction operations over non-contiguous memory incur higher latency due to poor spatial locality, strided memory access, and reduced CPU cache-line / SIMD utilization compared to contiguous tensors.
