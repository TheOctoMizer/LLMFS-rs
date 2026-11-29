# LLMFS: Rust Implementation of a Transformer Language Model

A personal journey through building a modern Transformer Language Model from scratch in Rust. This project follows a structured, CodeCrafters-style roadmap, moving from foundational linear algebra (Tensors) to advanced concepts like Autograd and GPU acceleration. This repository documents that journey.

## Project Overview

This repository is a hands-on implementation of a Transformer Language Model in Rust, inspired by the CodeCrafters approach to learning through building. It aims to provide a deep understanding of both Rust programming and the internals of language models.

## Roadmap

The project follows a detailed roadmap that guides development through distinct phases:

1.  **Phase 1: Tensors & Core Math (CPU)**
    *   Stage 1: The `Tensor` Struct
    *   Stage 2: Elementwise Ops & Broadcasting
    *   Stage 3: Matrix Multiplication (`matmul`)
    *   Stage 4: Activations & Reductions

2.  **Phase 2: Automatic Differentiation (Autograd)**
    *   Stage 5: The Computation Graph
    *   Stage 6: Backward Passes for Core Ops

3.  **Phase 3: The Transformer Architecture**
    *   Stage 7: Embeddings & Linear Layers
    *   Stage 8: Causal Self-Attention
    *   Stage 9: Transformer Block & Full Model

4.  **Phase 4: Training Loop & Text Generation**
    *   Stage 10: Cross-Entropy Loss & AdamW
    *   Stage 11: Overfit a Tiny Dataset (First End-to-End Win!)

5.  **Phase 5: Metal / MPS Acceleration & Scaling**
    *   Stage 12: Metal / MPS Proof of Concept
    *   Stage 13: Port Hot Ops to Metal & Benchmark
    *   Stage 14: Scale Up (10M -> 50M -> 200M)

## Learning Goals

*   Gain deep understanding of Rust's memory management and performance characteristics.
*   Learn the mathematical foundations and implementation details of Transformer models.
*   Practice building complex systems from scratch using a structured, iterative approach.

## Getting Started

1.  Clone the repository.
2.  Follow the roadmap in `Roadmap.md` to build each component step-by-step.

## Contributing

This project is a personal learning exercise. Contributions are not expected or solicited at this time.

## License

This project is for educational purposes only.