# LLMFS: Build a Transformer Language Model from Scratch in Rust

A CodeCrafters-style, bite-sized roadmap to take you from an empty Rust crate to a working, GPU-accelerated Transformer language model. Every stage is a small, verifiable win.

> **Ground rules:**
> - **CPU-first for correctness, Metal/MPS for speed.** Never debug GPU kernels and autograd math at the same time.
> - **Verify every stage** with a unit test (`cargo test`) before moving on.

---

## Phase 1: Tensors & Core Math (CPU)

### Stage 1: The `Tensor` Struct
- **Goal:** Represent an N-dimensional array in Rust with shape and stride metadata.
- **What to build:**
  - A `Tensor` struct holding `data: Vec<f32>`, `shape: Vec<usize>`, and `strides: Vec<usize>`.
  - Constructors: `Tensor::zeros(shape)`, `Tensor::ones(shape)`, `Tensor::from_vec(data, shape)`.
  - An `index(&self, indices: &[usize]) -> f32` helper using strides.
- **Hints:**
  - For row-major layout, `strides[i]` is the product of `shape[i+1..]`.
  - Assert that `data.len() == shape.iter().product()` in `from_vec`.
- **Pass condition:** `cargo test` passes for creating 1D, 2D, and 3D tensors and indexing arbitrary elements.

### Stage 2: Elementwise Ops & Broadcasting
- **Goal:** Add, subtract, and multiply tensors elementwise.
- **What to build:**
  - `add`, `sub`, `mul` (elementwise) for matching shapes first, then simple broadcasting (e.g., adding a `[1, D]` bias to `[B, D]`).
- **Hints:**
  - Start with exact-shape matching; add broadcasting only for trailing dimensions so you don't get stuck on general NumPy broadcasting yet.
- **Pass condition:** Unit tests pass for `[2, 3] + [2, 3]` and `[2, 3] + [1, 3]`.

### Stage 3: Matrix Multiplication (`matmul`)
- **Goal:** Implement 2D and batched 3D matrix multiplication.
- **What to build:**
  - `matmul(&self, other: &Tensor) -> Tensor` supporting `[M, K] x [K, N] -> [M, N]` and `[B, M, K] x [B, K, N] -> [B, M, N]`.
- **Hints:**
  - Write the naive triple loop (`i, k, j` order for better cache locality) first.
  - Double-check your inner dimensions match (`K == K`) and panic with a clear message if they don't.
- **Pass condition:** `matmul` matches hand-computed `[2, 3] x [3, 2]` and `[2, 2, 3] x [2, 3, 2]` results.

### Stage 4: Activations & Reductions
- **Goal:** Implement the non-linearities and reductions needed for Transformers.
- **What to build:**
  - `sum_last_dim`, `max_last_dim`
  - `softmax` (numerically stable: subtract `max` before `exp`)
  - `gelu` (or `silu` if you prefer SwiGLU)
  - `rms_norm` (simpler and faster than `layer_norm`, used in Llama-style Transformers)
- **Hints:**
  - Always subtract `max(x)` before `exp(x)` in `softmax` to avoid `NaN` / `inf`.
- **Pass condition:** `softmax` outputs sum to `1.0` (within `1e-5`) and `rms_norm` outputs have unit RMS.

---

## Phase 2: Automatic Differentiation (Autograd)

### Stage 5: The Computation Graph
- **Goal:** Track operations so gradients can flow backward.
- **What to build:**
  - Wrap `Tensor` data in `Rc<RefCell<TensorData>>` (or an arena/tape `Vec<Node>`).
  - Each node stores `data`, `grad`, `parents`, and a `backward` closure/op-type.
  - Implement `backward()` using topological sort (or reverse-order tape traversal).
- **Hints:**
  - A **tape-based** autograd (storing ops in a `Vec` in forward order and iterating in reverse) is much simpler in Rust than `Rc<RefCell<...>>` graphs and avoids borrow-checker headaches.
- **Pass condition:** Calling `backward()` on `z = (x * y) + x` computes `dz/dx = y + 1` and `dz/dy = x`.

### Stage 6: Backward Passes for Core Ops
- **Goal:** Implement gradients for `matmul`, `softmax`, `rms_norm`, and `gelu`.
- **What to build:**
  - Backward rules for each op in Phase 1.
  - A **finite-difference gradient checker** test helper: `(f(x + eps) - f(x - eps)) / (2 * eps)` with `eps = 1e-4`.
- **Hints:**
  - For `C = A @ B`: `dA = dC @ B^T` and `dB = A^T @ dC`.
  - Test every op's backward pass against finite differences on small `[2, 3]` tensors before moving on.
- **Pass condition:** All backward passes match finite-difference gradients within `1e-3`.

---

## Phase 3: The Transformer Architecture

### Stage 7: Embeddings & Linear Layers
- **Goal:** Build reusable `Linear` and `Embedding` modules.
- **What to build:**
  - `Embedding::new(vocab_size, d_model)` with `forward(token_ids: &[usize]) -> Tensor`.
  - `Linear::new(in_features, out_features)` with Xavier/Kaiming initialization.
- **Hints:**
  - Keep a `parameters(&self) -> Vec<TensorId>` method on every module so the optimizer can find all weights easily.
- **Pass condition:** Forward and backward pass on `Linear(4, 8)` runs without shape errors.

### Stage 8: Causal Self-Attention
- **Goal:** Implement scaled dot-product attention with a causal mask.
- **What to build:**
  - Project `x` to `Q`, `K`, `V` using `Linear` layers.
  - Reshape into `[B, n_heads, T, head_dim]`.
  - Compute `scores = (Q @ K^T) / sqrt(head_dim)`.
  - Apply causal mask (set upper triangle `j > i` to `-1e9` before `softmax`).
  - Multiply by `V` and project output.
- **Hints:**
  - Add **RoPE (Rotary Positional Embeddings)** or simple learned positional embeddings here. Learned positional embeddings are fastest to get working first.
- **Pass condition:** Changing token `T` does **not** affect the attention output for tokens `0..T-1` (causality test).

### Stage 9: Transformer Block & Full Model
- **Goal:** Assemble a decoder-only Transformer.
- **What to build:**
  - `TransformerBlock`: `x = x + attn(rms_norm(x))`, then `x = x + mlp(rms_norm(x))`.
  - `TransformerLM`: `Embedding -> N x TransformerBlock -> rms_norm -> lm_head (Linear)`.
- **Hints:**
  - Start with a tiny config: `vocab_size = 256` (byte-level), `d_model = 64`, `n_heads = 4`, `n_layers = 2`.
- **Pass condition:** A forward pass on a batch `[2, 16]` of token IDs produces logits of shape `[2, 16, vocab_size]`.

---

## Phase 4: Training Loop & Text Generation

### Stage 10: Cross-Entropy Loss & AdamW
- **Goal:** Compute next-token prediction loss and update weights.
- **What to build:**
  - `cross_entropy(logits, targets)` (log-softmax + negative log-likelihood).
  - `AdamW` optimizer with `lr`, `beta1`, `beta2`, `eps`, `weight_decay`, and bias correction.
- **Hints:**
  - Implement gradient clipping (`clip_grad_norm`) early—it prevents sudden `NaN`s.
- **Pass condition:** Loss decreases steadily when training on a single repeated sentence.

### Stage 11: Overfit a Tiny Dataset (First End-to-End Win!)
- **Goal:** Prove the entire pipeline works end-to-end.
- **What to build:**
  - Byte-level tokenizer (or simple BPE) + data loader that yields `(x, y)` batches.
  - Autoregressive generation loop (`generate(prompt, max_tokens)`).
- **Hints:**
  - Train on a tiny text file (e.g., 10 KB of Shakespeare or TinyStories). If loss drops toward `0.1` and it memorizes the text, your autograd and Transformer are bug-free.
- **Pass condition:** Model overfits the tiny dataset and generates recognizable text from a prompt.

---

## Phase 5: Metal / MPS Acceleration & Scaling

### Stage 12: Metal / MPS Proof of Concept
- **Goal:** Run a single `matmul` on your Mac's GPU from Rust.
- **What to build:**
  - Add `metal` (or `objc2-metal`) to `Cargo.toml`.
  - Write a minimal Metal compute shader for `matmul` (or use `MPSMatrixMultiplication`), dispatch it, and read the result back.
- **Hints:**
  - Apple Silicon has **unified memory** (`MTLResourceStorageModeShared`), so CPU and GPU can share buffers without explicit copies.
- **Pass condition:** GPU `matmul` output matches CPU `matmul` within `1e-4` on a `[128, 128]` matrix.

### Stage 13: Port Hot Ops to Metal & Benchmark
- **Goal:** Move `matmul`, `softmax`, and `rms_norm` to Metal, keeping the rest on CPU until needed.
- **What to build:**
  - A `Device` enum (`Cpu` / `Metal`) on `Tensor`.
  - Measure tokens/sec before and after porting.
- **Hints:**
  - `matmul` is 80%+ of Transformer compute. Porting just `matmul` gives you most of the speedup.
- **Pass condition:** GPU training matches CPU loss curve on the tiny dataset and is measurably faster.

### Stage 14: Scale Up (10M -> 50M -> 200M)
- **Goal:** Scale your model config and train on a real dataset (e.g., TinyStories).
- **What to build:**
  - Checkpointing (save/load weights to disk, e.g., SafeTensors or custom binary).
  - Cosine learning-rate schedule with warmup.
- **Hints:**
  - At 200M parameters in FP32, weights + gradients + AdamW states take ~3.2 GB before activations. Watch your unified memory usage as you scale `d_model` and `n_layers`.
- **Pass condition:** Sustained training at your target scale with saved checkpoints and coherent text generation.
