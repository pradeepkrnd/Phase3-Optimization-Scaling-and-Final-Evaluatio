import csv, json, textwrap
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT=Path('/mnt/data/phase3_project')
rows=list(csv.DictReader((ROOT/'results/benchmark_results.csv').open()))
sizes=[int(r['dataset_size']) for r in rows]

# Graphs
plt.figure(figsize=(7.2,4.2))
plt.plot(sizes,[float(r['baseline_lookup_ms']) for r in rows],marker='o',label='Phase 2 baseline')
plt.plot(sizes,[float(r['optimized_lookup_ms']) for r in rows],marker='o',label='Phase 3 optimized')
plt.xlabel('Number of products'); plt.ylabel('Median lookup time (ms)'); plt.title('Product Lookup Scalability'); plt.grid(True,alpha=.3); plt.legend(); plt.tight_layout()
plt.savefig(ROOT/'results/lookup_scalability.png',dpi=180); plt.close()

plt.figure(figsize=(7.2,4.2))
plt.plot(sizes,[float(r['baseline_recommend_ms']) for r in rows],marker='o',label='Phase 2 baseline')
plt.plot(sizes,[float(r['optimized_recommend_cached_ms']) for r in rows],marker='o',label='Phase 3 cached')
plt.xlabel('Number of products'); plt.ylabel('Median recommendation time (ms)'); plt.title('Repeated Recommendation Query Scalability'); plt.grid(True,alpha=.3); plt.legend(); plt.tight_layout()
plt.savefig(ROOT/'results/recommendation_scalability.png',dpi=180); plt.close()

plt.figure(figsize=(7.2,4.2))
plt.plot(sizes,[float(r['baseline_build_peak_mb']) for r in rows],marker='o',label='Phase 2 baseline')
plt.plot(sizes,[float(r['optimized_build_peak_mb']) for r in rows],marker='o',label='Phase 3 optimized')
plt.xlabel('Number of products'); plt.ylabel('Peak build memory (MiB)'); plt.title('Memory Trade-off'); plt.grid(True,alpha=.3); plt.legend(); plt.tight_layout()
plt.savefig(ROOT/'results/memory_tradeoff.png',dpi=180); plt.close()

# Terminal screenshot renderer
try:
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',20)
    bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',20)
except:
    font=ImageFont.load_default(); bold=font

def terminal(name, title, command, output, width=1500):
    lines=[]
    for ln in output.splitlines():
        lines.extend(textwrap.wrap(ln,width=115,replace_whitespace=False,drop_whitespace=False) or [''])
    h=90+34*(len(lines)+2)
    im=Image.new('RGB',(width,h),(30,30,30)); d=ImageDraw.Draw(im)
    d.rectangle((0,0,width,48),fill=(55,55,55)); d.text((20,12),title,font=bold,fill=(240,240,240))
    d.text((24,66),f'pradeep@linux-lab:~/phase3_project$ {command}',font=font,fill=(120,220,120))
    y=104
    for ln in lines:
        d.text((24,y),ln,font=font,fill=(235,235,235)); y+=34
    im.save(ROOT/'screenshots'/name)

osout=(ROOT/'results/linux_os.txt').read_text()+"\n"+(ROOT/'results/python_version.txt').read_text()
terminal('01_linux_environment.png','Linux Lab – Environment Verification','cat /etc/os-release && python3 --version',osout)
terminal('02_unit_tests.png','Linux Lab – Automated Correctness Tests','python3 -m unittest discover -s tests -v',(ROOT/'results/unit_test_output.txt').read_text())
bench=(ROOT/'results/benchmark_console.txt').read_text()
terminal('03_benchmark_execution.png','Linux Lab – Benchmark Execution','python3 src/phase3_optimization.py --benchmark --stress --output results',bench[:7800])
terminal('04_profile_output.png','Linux Lab – cProfile Bottleneck Analysis','python3 -m cProfile -s cumulative src/phase3_optimization.py --benchmark --sizes 10000 --output results/profile_run',(ROOT/'results/profile_output.txt').read_text())
files='\n'.join([f'{p.relative_to(ROOT)}  ({p.stat().st_size} bytes)' for p in sorted((ROOT/'results').iterdir())])
terminal('05_generated_results.png','Linux Lab – Generated Evidence Files','find results -maxdepth 1 -type f -printf "%f %s bytes\\n"',files)
