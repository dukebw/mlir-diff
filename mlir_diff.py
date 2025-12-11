#!/usr/bin/env python3
"""
MLIR Pass Diff Generator

Parses MLIR output from --mlir-print-ir-before-all and generates diffs
between consecutive passes.

Usage:
  mlir_pass_diff.py <input.mlir> [options]

Options:
  --output-dir DIR    Output directory (default: <input>_diffs/)
  --html              Generate HTML visualization
  --list              Print pass summary to terminal
  --view N            View diff for pass N in terminal (colorized)
  --fzf               Interactive pass picker using fzf
  --changed-only      Only show passes that made changes
  --semantic          Filter out non-semantic changes (module wrapper, indentation)
"""

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# MLIR syntax highlighting patterns (based on ~/.config/nvim/syntax/mlir.vim)
# Each tuple is (regex_pattern, css_class)
# Order matters - earlier patterns are applied first to avoid double-wrapping
MLIR_PATTERNS = [
    # 1. Comments (// ...) - must come first
    (r'(//.*?)$', 'mlir-comment'),

    # 2. String literals ("...")
    (r'(&quot;(?:[^&]|&(?!quot;))*?&quot;)', 'mlir-string'),

    # 3. Labels (name:) - but not inside types like <"gpu", 0>
    (r'^(\s*[-a-zA-Z$._][-a-zA-Z$._0-9]*:)', 'mlir-label'),

    # 4. Block identifiers (^bb0, ^entry)
    (r'(\^[a-zA-Z$._-][a-zA-Z0-9$._-]*|\^\d+)', 'mlir-block'),

    # 5. Attribute identifiers (#alias, #dialect.attr)
    (r'(#[a-zA-Z$._-][a-zA-Z0-9$._-]*)', 'mlir-attr'),

    # 6. Type identifiers (!type, !dialect.type)
    (r'(![a-zA-Z$._-][a-zA-Z0-9$._-]*)', 'mlir-type'),

    # 7. SSA values and symbols (%val, @func)
    (r'([%@][a-zA-Z$._-][a-zA-Z0-9$._-]*|[%@]\d+)', 'mlir-ident'),

    # 8. Primitive types (index, f16, f32, f64, bf16, i32, si64, ui8, etc.)
    # Negative lookbehind to avoid matching inside already-highlighted spans
    (r'(?<!>)\b(index|f16|f32|f64|bf16|i\d+|ui\d+|si\d+)\b', 'mlir-type'),

    # 9. Shaped types (memref, tensor, vector)
    # Negative lookbehind to avoid matching inside type identifiers like !mo.tensor
    # and inside already-highlighted spans
    (r'(?<![.>])\b(memref|tensor|vector)\b', 'mlir-type'),

    # 10. Keywords
    (r'\b(affine_map|affine_set|dense|else|func|module|return|step|to|init|execute|devices|mof)\b', 'mlir-keyword'),

    # 11. Boolean
    (r'\b(true|false)\b', 'mlir-bool'),

    # 12. Float numbers (-1.0, 1.5e-10, 0x...)
    # Negative lookbehind to avoid matching inside identifiers/types
    (r'(?<![a-zA-Z0-9_])(-?\d+\.\d*(?:e[+-]?\d+)?|0x[0-9a-fA-F]+)', 'mlir-float'),

    # 13. Integer numbers (-123, 456)
    # Negative lookbehind to avoid matching digits inside identifiers like %arg0 or types like bf16
    (r'(?<![a-zA-Z0-9_])(-?\d+)\b', 'mlir-number'),

    # 14. Dialect-prefixed operations (affine.for, scf.if, etc.)
    # Negative lookbehind to avoid matching inside type identifiers like !mo.buffer
    (r'(?<![!>])\b([a-zA-Z_][a-zA-Z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_.]*)\b', 'mlir-op'),
]


def apply_mlir_syntax_highlighting(text: str) -> str:
    """Apply MLIR syntax highlighting to HTML-escaped text.

    Args:
        text: HTML-escaped text (& → &amp;, < → &lt;, > → &gt;, " → &quot;)

    Returns:
        Text with <span class="mlir-X"> wrappers for syntax elements
    """
    for pattern, css_class in MLIR_PATTERNS:
        text = re.sub(pattern, rf'<span class="{css_class}">\1</span>', text)
    return text


@dataclass
class PassInfo:
    """Information about a single pass."""
    index: int
    name: str
    pass_id: str
    ir_before: str
    ir_after: Optional[str] = None
    diff_lines: Optional[list[str]] = None
    additions: int = 0
    deletions: int = 0

    @property
    def has_changes(self) -> bool:
        return self.additions > 0 or self.deletions > 0

    @property
    def filename_base(self) -> str:
        return f"{self.index:02d}_{self.pass_id}"


def normalize_ir(ir_content: str) -> str:
    """Normalize IR to remove non-semantic formatting variations.

    This removes the `module { }` wrapper and normalizes indentation,
    which are purely printing variations that don't affect IR semantics.
    """
    lines = ir_content.strip().split('\n')

    if not lines:
        return ir_content

    # Check if wrapped in module { }
    if lines[0].strip() == 'module {':
        # Remove module wrapper
        lines = lines[1:]  # Remove "module {"
        if lines and lines[-1].strip() == '}':
            lines = lines[:-1]  # Remove closing "}"
        # Dedent by 2 spaces
        lines = [line[2:] if line.startswith('  ') else line for line in lines]

    return '\n'.join(lines)


def parse_ir_dumps(file_path: str) -> list[PassInfo]:
    """Parse the IR dump file and extract pass information."""
    with open(file_path, "r") as f:
        content = f.read()

    # Pattern to match pass headers
    pattern = r"// -----// IR Dump Before (.+?) \((.+?)\) //----- //"

    # Find all matches with their positions
    matches = list(re.finditer(pattern, content))

    if not matches:
        print("No IR dumps found in file", file=sys.stderr)
        sys.exit(1)

    passes = []
    for i, match in enumerate(matches):
        name = match.group(1)
        pass_id = match.group(2)

        # Extract IR content between this header and the next
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        ir_content = content[start:end].strip()

        passes.append(PassInfo(
            index=i,
            name=name,
            pass_id=pass_id,
            ir_before=ir_content,
        ))

    return passes


def compute_diffs(passes: list[PassInfo], semantic: bool = False) -> None:
    """Compute diffs between consecutive passes.

    Args:
        passes: List of PassInfo objects to compute diffs for
        semantic: If True, normalize IR before diffing to filter out
                  non-semantic changes (module wrapper, indentation)
    """
    for i in range(len(passes) - 1):
        # Get IR content, optionally normalized
        if semantic:
            before_ir = normalize_ir(passes[i].ir_before)
            after_ir = normalize_ir(passes[i + 1].ir_before)
        else:
            before_ir = passes[i].ir_before
            after_ir = passes[i + 1].ir_before

        before = before_ir.splitlines(keepends=True)
        after = after_ir.splitlines(keepends=True)

        diff = list(difflib.unified_diff(
            before, after,
            fromfile=f"before/{passes[i].filename_base}.mlir",
            tofile=f"after/{passes[i].filename_base}.mlir",
        ))

        passes[i].ir_after = passes[i + 1].ir_before
        passes[i].diff_lines = diff

        # Count additions and deletions
        for line in diff:
            if line.startswith("+") and not line.startswith("+++"):
                passes[i].additions += 1
            elif line.startswith("-") and not line.startswith("---"):
                passes[i].deletions += 1

    # Last pass has no "after" state
    passes[-1].ir_after = passes[-1].ir_before
    passes[-1].diff_lines = []


def write_outputs(passes: list[PassInfo], output_dir: Path) -> None:
    """Write all output files."""
    # Create directories
    (output_dir / "before").mkdir(parents=True, exist_ok=True)
    (output_dir / "after").mkdir(parents=True, exist_ok=True)
    (output_dir / "diffs").mkdir(parents=True, exist_ok=True)

    for p in passes:
        # Write before state
        (output_dir / "before" / f"{p.filename_base}.mlir").write_text(p.ir_before)

        # Write after state (if available)
        if p.ir_after is not None:
            (output_dir / "after" / f"{p.filename_base}.mlir").write_text(p.ir_after)

        # Write diff
        if p.diff_lines:
            (output_dir / "diffs" / f"{p.filename_base}.diff").write_text(
                "".join(p.diff_lines)
            )

    # Write summary JSON
    summary = {
        "total_passes": len(passes),
        "passes_with_changes": sum(1 for p in passes if p.has_changes),
        "passes": [
            {
                "index": p.index,
                "name": p.name,
                "pass_id": p.pass_id,
                "additions": p.additions,
                "deletions": p.deletions,
                "has_changes": p.has_changes,
            }
            for p in passes
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def generate_html(passes: list[PassInfo], output_dir: Path) -> None:
    """Generate HTML visualization."""
    pass_list_items = []
    diff_sections = []

    for p in passes[:-1]:  # Skip last pass (no diff available)
        change_class = "" if p.has_changes else "no-change"
        badge = ""
        if p.has_changes:
            badge = f'<span class="badge changed"><span class="added">+{p.additions}</span> <span class="removed">-{p.deletions}</span></span>'

        pass_list_items.append(
            f'        <li class="pass-item {change_class}" data-index="{p.index}">'
            f'<span class="pass-name">{p.index:02d}: {p.name}</span>{badge}</li>'
        )

        # Generate diff HTML
        if p.has_changes and p.diff_lines:
            diff_html = []
            for line in p.diff_lines:
                escaped = (
                    line.rstrip("\n")
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                    .replace('"', "&quot;")
                )
                # Apply MLIR syntax highlighting
                escaped = apply_mlir_syntax_highlighting(escaped)
                if line.startswith("+") and not line.startswith("+++"):
                    diff_html.append(f'<div class="diff-line add">{escaped}</div>')
                elif line.startswith("-") and not line.startswith("---"):
                    diff_html.append(f'<div class="diff-line del">{escaped}</div>')
                elif line.startswith("@@"):
                    diff_html.append(f'<div class="diff-line hunk">{escaped}</div>')
                else:
                    diff_html.append(f'<div class="diff-line">{escaped}</div>')
            diff_body = "\n".join(diff_html)
        else:
            diff_body = '<div class="no-changes">No changes in this pass</div>'

        diff_sections.append(
            f'<div class="diff-content" id="diff-{p.index}">\n'
            f'    <div class="diff-header">{p.name} ({p.pass_id})</div>\n'
            f'    <div class="stats">+{p.additions} additions, -{p.deletions} deletions</div>\n'
            f'    <div class="diff-body">\n{diff_body}\n    </div>\n'
            f'</div>'
        )

    total_passes = len(passes)
    changed_passes = sum(1 for p in passes if p.has_changes)
    pass_list = "\n".join(pass_list_items)
    diff_sections_html = "\n".join(diff_sections)

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MLIR Pass Diffs</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace;
    display: flex;
    height: 100vh;
    background: #1e1e1e;
    color: #d4d4d4;
}}
#sidebar {{
    width: 320px;
    background: #252526;
    overflow-y: auto;
    border-right: 1px solid #3c3c3c;
    flex-shrink: 0;
}}
#sidebar h1 {{
    padding: 16px;
    font-size: 14px;
    background: #333;
    border-bottom: 1px solid #3c3c3c;
}}
#controls {{
    padding: 8px 16px;
    border-bottom: 1px solid #3c3c3c;
}}
#controls label {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    cursor: pointer;
}}
.pass-list {{
    list-style: none;
}}
.pass-item {{
    padding: 8px 16px;
    cursor: pointer;
    border-bottom: 1px solid #2d2d2d;
    font-size: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}}
.pass-item:hover {{
    background: #2a2d2e;
}}
.pass-item.active {{
    background: #094771;
}}
.pass-item.no-change {{
    opacity: 0.5;
}}
.pass-name {{
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    flex: 1;
}}
.badge {{
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 3px;
    margin-left: 8px;
    white-space: nowrap;
}}
.badge.changed {{
    background: #264f78;
}}
.badge.added {{
    color: #4ec9b0;
}}
.badge.removed {{
    color: #f14c4c;
}}
#main {{
    flex: 1;
    overflow: auto;
    padding: 16px;
}}
.diff-content {{
    display: none;
    background: #1e1e1e;
    border-radius: 4px;
    overflow: auto;
}}
.diff-content.active {{
    display: block;
}}
.diff-header {{
    padding: 12px 16px;
    background: #252526;
    border-bottom: 1px solid #3c3c3c;
    font-weight: bold;
}}
.diff-body {{
    padding: 0;
    font-family: 'Fira Code', 'Consolas', monospace;
    font-size: 12px;
    line-height: 1.5;
    white-space: pre;
    overflow-x: auto;
}}
.diff-line {{
    padding: 0 16px;
    min-height: 18px;
}}
.diff-line.add {{
    background: rgba(35, 134, 54, 0.2);
    color: #4ec9b0;
}}
.diff-line.del {{
    background: rgba(248, 81, 73, 0.15);
    color: #f14c4c;
}}
.diff-line.hunk {{
    background: rgba(56, 139, 253, 0.15);
    color: #6cb6ff;
}}
.no-changes {{
    padding: 32px;
    text-align: center;
    color: #666;
    font-style: italic;
}}
.stats {{
    padding: 8px 16px;
    font-size: 11px;
    color: #888;
    background: #252526;
}}
/* MLIR Syntax Highlighting - matching Neovim groups */
.mlir-type {{ color: #4ec9b0; }}           /* Type (teal) */
.mlir-op {{ color: #569cd6; }}             /* Statement (blue) */
.mlir-number {{ color: #b5cea8; }}         /* Number (light green) */
.mlir-float {{ color: #b5cea8; }}          /* Float (light green) */
.mlir-comment {{ color: #6a9955; font-style: italic; }} /* Comment (green italic) */
.mlir-string {{ color: #ce9178; }}         /* String (orange) */
.mlir-label {{ color: #dcdcaa; }}          /* Label (yellow) */
.mlir-keyword {{ color: #c586c0; }}        /* Keyword (purple) */
.mlir-bool {{ color: #569cd6; }}           /* Boolean (blue) */
.mlir-ident {{ color: #9cdcfe; }}          /* Identifier (cyan) - %val, @func */
.mlir-block {{ color: #dcdcaa; }}          /* Label (yellow) - ^bb0 */
.mlir-attr {{ color: #c586c0; }}           /* PreProc (magenta) - #attr */
</style>
</head>
<body>
<nav id="sidebar">
    <h1>MLIR Pass Diffs ({total_passes} passes, {changed_passes} with changes)</h1>
    <div id="controls">
        <label>
            <input type="checkbox" id="hideUnchanged"> Hide unchanged passes
        </label>
    </div>
    <ul class="pass-list">
{pass_list}
    </ul>
</nav>
<main id="main">
{diff_sections_html}
</main>
<script>
document.querySelectorAll('.pass-item').forEach(item => {{
    item.addEventListener('click', () => {{
        document.querySelectorAll('.pass-item').forEach(i => i.classList.remove('active'));
        document.querySelectorAll('.diff-content').forEach(d => d.classList.remove('active'));
        item.classList.add('active');
        document.getElementById('diff-' + item.dataset.index).classList.add('active');
    }});
}});

document.getElementById('hideUnchanged').addEventListener('change', (e) => {{
    document.querySelectorAll('.pass-item.no-change').forEach(item => {{
        item.style.display = e.target.checked ? 'none' : 'flex';
    }});
}});

// Activate first pass with changes
const firstChanged = document.querySelector('.pass-item:not(.no-change)');
if (firstChanged) firstChanged.click();
</script>
</body>
</html>'''

    (output_dir / "summary.html").write_text(html)


def print_pass_list(passes: list[PassInfo], changed_only: bool = False) -> None:
    """Print pass list to terminal."""
    print(f"{'#':>3}  {'Pass Name':<50} {'Changes':>12}")
    print("-" * 70)

    for p in passes[:-1]:
        if changed_only and not p.has_changes:
            continue

        if p.has_changes:
            changes = f"+{p.additions}/-{p.deletions}"
        else:
            changes = "-"

        print(f"{p.index:>3}  {p.name:<50} {changes:>12}")

    total_changed = sum(1 for p in passes if p.has_changes)
    print("-" * 70)
    print(f"Total: {len(passes)} passes, {total_changed} with changes")


def print_colored_diff(p: PassInfo) -> None:
    """Print colorized diff to terminal."""
    RED = "\033[91m"
    GREEN = "\033[92m"
    CYAN = "\033[96m"
    RESET = "\033[0m"

    print(f"{CYAN}=== {p.name} ({p.pass_id}) ==={RESET}")
    print(f"Changes: +{p.additions}/-{p.deletions}\n")

    if not p.diff_lines:
        print("No changes")
        return

    for line in p.diff_lines:
        if line.startswith("+") and not line.startswith("+++"):
            print(f"{GREEN}{line.rstrip()}{RESET}")
        elif line.startswith("-") and not line.startswith("---"):
            print(f"{RED}{line.rstrip()}{RESET}")
        elif line.startswith("@@"):
            print(f"{CYAN}{line.rstrip()}{RESET}")
        else:
            print(line.rstrip())


def run_fzf(passes: list[PassInfo], output_dir: Path) -> None:
    """Run fzf to interactively select a pass."""
    # Build fzf input
    lines = []
    for p in passes[:-1]:
        marker = "*" if p.has_changes else " "
        changes = f"+{p.additions}/-{p.deletions}" if p.has_changes else ""
        lines.append(f"{marker} {p.index:02d}: {p.name} {changes}")

    try:
        result = subprocess.run(
            ["fzf", "--ansi", "--preview-window=right:60%",
             "--preview", f"cat {output_dir}/diffs/{{2}}_*.diff 2>/dev/null || echo 'No diff'"],
            input="\n".join(lines),
            capture_output=True,
            text=True,
        )

        if result.returncode == 0 and result.stdout.strip():
            # Extract index from selection
            match = re.search(r"(\d+):", result.stdout)
            if match:
                index = int(match.group(1))
                print_colored_diff(passes[index])
    except FileNotFoundError:
        print("fzf not found. Install fzf or use --view N instead.", file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Generate diffs between MLIR passes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s input.mlir                    # Generate output files
  %(prog)s input.mlir --html --list      # Generate HTML and print summary
  %(prog)s input.mlir --view 5           # View diff for pass 5
  %(prog)s input.mlir --fzf              # Interactive picker

After running, use vimdiff on before/after files:
  nvim -d output_diffs/before/05_cse.mlir output_diffs/after/05_cse.mlir
""",
    )
    parser.add_argument("input", help="Input MLIR file with IR dumps")
    parser.add_argument("--output-dir", "-o", help="Output directory")
    parser.add_argument("--html", action="store_true", help="Generate HTML visualization")
    parser.add_argument("--list", "-l", action="store_true", help="Print pass summary")
    parser.add_argument("--view", "-v", type=int, metavar="N", help="View diff for pass N")
    parser.add_argument("--fzf", action="store_true", help="Interactive pass picker")
    parser.add_argument("--changed-only", "-c", action="store_true",
                        help="Only show passes with changes")
    parser.add_argument("--semantic", "-s", action="store_true",
                        help="Filter out non-semantic changes (module wrapper, indentation)")

    args = parser.parse_args()

    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(args.input).with_suffix("") / "_diffs"
        output_dir = Path(str(args.input).replace(".mlir", "_diffs"))

    # Parse and process
    print(f"Parsing {args.input}...", file=sys.stderr)
    passes = parse_ir_dumps(args.input)
    print(f"Found {len(passes)} passes", file=sys.stderr)

    if args.semantic:
        print("Using semantic diff mode (filtering out module wrapper changes)", file=sys.stderr)
    compute_diffs(passes, semantic=args.semantic)

    # Write output files
    print(f"Writing output to {output_dir}/", file=sys.stderr)
    write_outputs(passes, output_dir)

    # Generate HTML if requested
    if args.html:
        generate_html(passes, output_dir)
        print(f"Generated {output_dir}/summary.html", file=sys.stderr)

    # Print list if requested
    if args.list:
        print()
        print_pass_list(passes, args.changed_only)

    # View specific pass
    if args.view is not None:
        if 0 <= args.view < len(passes) - 1:
            print()
            print_colored_diff(passes[args.view])
        else:
            print(f"Invalid pass index: {args.view} (valid: 0-{len(passes)-2})",
                  file=sys.stderr)
            sys.exit(1)

    # Run fzf
    if args.fzf:
        run_fzf(passes, output_dir)


if __name__ == "__main__":
    main()
