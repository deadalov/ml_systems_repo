# Lab 3: Deep Neural Network Architectures Comparison (MLP, CNN, Attention)

## 1. Comparison of Hand-Calculated vs. Measured FLOPs
1 MAC = 2 FLOPs.

| Architecture | Parameter Count | Hand-Calculated FLOPs | Measured FLOPs (`thop`) |
| :--- | :---: | :---: | :---: |
| **MLP** | 235,146 | 469,504 | 469,504 |
| **CNN** | 206,922 | 2,436,096 | 2,436,096 |
| **Attention** | 37,706 | 853,248 | 689,408 |

## 2. Architectural Trade-Offs
* **MLP:** High parameter density in the first dense layer (`784x256`) with zero weight sharing; memory-bandwidth bound with low latency, but lacks 2D spatial inductive bias.
* **CNN:** Spatial weight sharing via $3\times3$ kernels reduces parameters while increasing FLOPs; achieves highest accuracy on Fashion-MNIST due to translation equivariance.
* **Attention:** Lowest parameter count by sharing projection weights across 16 patches, but higher latency relative to FLOPs due to $O(N^2)$ attention matrices, tensor reshapes, and LayerNorm operations.
