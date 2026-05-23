"""Analyze the existing 3D preview HTML to understand the trace structure."""
import sys, os, re, json

html_path = r'C:\Users\Administrator\Desktop\building-opt\output\span8.5_len12.0_3d_adv.html'
with open(html_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Find the last script block (after plotly.js is loaded)
# Search for patterns like "var data =" or "Plotly.newPlot" or "type:"
# Actually the data is usually embedded as JSON after plotly.js

# Try to find the data/layout config - look for various patterns
patterns = [
    'var data',
    'var layout',
    'var config',
    'Plotly.newPlot',
    '"data"',
    '"layout"',
    'gd, ',
    'Scatter3d',
    '"type":',
    '"mesh3d"',
    '"mesh"',
]

for p in patterns:
    for m in re.finditer(re.escape(p), content):
        start = max(0, m.start() - 100)
        end = min(len(content), m.end() + 300)
        context = content[start:end]
        # Clean up for display
        print(f"--- Found '{p}' at {m.start()}")
        # Print surrounding context
        print(context[:500])
        print()
        break  # Just first match per pattern

# Also look for any JSON-like arrays near the end of the file
# The data is typically in the last <script> tag
script_blocks = re.findall(r'<script>(.*?)</script>', content, re.DOTALL)
print(f"\nFound {len(script_blocks)} script blocks")
for i, block in enumerate(script_blocks):
    if 'plotly' in block.lower() or 'Plotly' in block:
        continue  # Skip plotly library blocks
    print(f"\n--- Script block {i} (len={len(block)}) ---")
    # Check if it's the data block
    if any(kw in block for kw in ['data', 'layout', 'gd,', 'traces']):
        print(block[:2000])
