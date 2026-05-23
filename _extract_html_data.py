"""Extract the Plotly data/layout config from the existing 3D preview HTML."""
import re, json

html_path = r'C:\Users\Administrator\Desktop\building-opt\output\span8.5_len12.0_3d_adv.html'
with open(html_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Find the Plotly.newPlot call
idx = content.rfind('Plotly.newPlot')
if idx > 0:
    # Get everything from 3000 chars before to 5000 chars after
    start = max(0, idx - 3000)
    end = min(len(content), idx + 5000)
    section = content[start:end]
    
    # Write to file for analysis
    out_path = r'C:\Users\Administrator\Desktop\building-opt\output\_newplot_section.txt'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(section)
    print(f"Written to {out_path} ({len(section)} chars)")
    
    # Also look for "type: mesh3d" or "type: scatter3d" 
    for kw in ['"type":', '"mesh3d"', '"scatter3d"', '"x":', '"y":', '"z":', '"i":', '"j":', '"k"']:
        positions = [m.start() for m in re.finditer(re.escape(kw), content)]
        if positions:
            print(f"'{kw}': {len(positions)} occurrences, last at pos {positions[-1]}")
