# Contributing to Sparrow

Contributions are welcome! To keep Sparrow fast, reliable, and portable across all operating systems and hardware targets, please follow these guidelines:

1. **Zero Unprotected Optional or Platform-Specific Imports**:
   - Never add top-level `import triton`, `import tensorrt`, or `import pycocotools` without a graceful fallback. Every core workflow (`import sparrow`, `predict`, `train`, `val`, `data split`) must run cleanly on Windows, Linux, and macOS (`x86_64` and `arm64`).
2. **Preserve Exact Algebraic Deployment Equivalence**:
   - Training scaffolds (`RepDWConv` extra branches, `BatchNorm2d`, residual layer scales) must fold in IEEE-754 `float64` on CPU during `deploy()` before moving to the target device (ensuring Apple Silicon `mps` compatibility).
3. **Run the Test Suite Before Submitting**:
   ```bash
   pip install -e ".[dev,export]"
   sparrow doctor
   pytest tests/ -v
   ```
4. **License**:
   - By contributing, you agree that your contributions will be licensed under the [Apache-2.0 License](LICENSE). Do not vendor AGPL or non-commercial code/weights.
