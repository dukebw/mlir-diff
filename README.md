# mlir-diff

Visualize diffs between MLIR compiler passes with syntax highlighting.

## Setup

```bash
git clone https://github.com/dukebw/mlir-diff
cd mlir-diff
```

Requires Python 3.10+. No external dependencies.

## Usage

1. Generate IR dumps from your compiler:
   ```bash
   your-compiler --mlir-print-ir-before-all input.mlir > passes.mlir
   ```

2. Generate diffs:
   ```bash
   ./mlir_diff.py passes.mlir --html --list
   ```

3. Open `passes_diffs/summary.html` in a browser, or use vimdiff:
   ```bash
   nvim -d passes_diffs/before/05_cse.mlir passes_diffs/after/05_cse.mlir
   ```

## Options

| Flag | Description |
|------|-------------|
| `--html` | Generate HTML visualization with syntax highlighting |
| `--list`, `-l` | Print pass summary to terminal |
| `--view N`, `-v N` | View diff for pass N (colorized) |
| `--fzf` | Interactive picker (requires fzf) |
| `--semantic`, `-s` | Filter out formatting-only changes |
| `--changed-only`, `-c` | Only show passes with changes |
| `--output-dir`, `-o` | Custom output directory |

## Output

```
passes_diffs/
├── before/          # IR state before each pass
├── after/           # IR state after each pass
├── diffs/           # Unified diffs
├── summary.html     # HTML visualization
└── summary.json     # Machine-readable summary
```

## License

MIT
