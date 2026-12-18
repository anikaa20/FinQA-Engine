"""Build a private, self-contained Kaggle notebook with separate generation and scoring files."""
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

cells=[]
def code(s):
    cells.append(dict(cell_type="code",metadata={},execution_count=None,outputs=[],source=s.splitlines(True)))

def embed(blob):
    digest=hashlib.sha256(blob).hexdigest()
    value=base64.b64encode(blob).decode()
    code("unpack(\n"+ "\n".join(repr(value[i:i+4000]) for i in range(0,len(value),4000))
         +",\n"+repr(digest)+")")

cells.append(dict(cell_type="markdown",metadata={},source=[
    "# FinQA Phase 7 | Development comparison\n",
    "Keep this notebook private. Enable GPU and Internet, then Run All. No separate input is needed. "
    "The notebook downloads Qwen2.5-1.5B-Instruct. Development references are extracted only after generation. "
    "Download phase7-results.zip after the final cell."]))
code("""import base64, hashlib, io, os, subprocess, sys, zipfile
from pathlib import Path
os.chdir('/kaggle/working')
os.environ.update(USE_TF='0', USE_FLAX='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                  TOKENIZERS_PARALLELISM='false', PYTHONUTF8='1')
def unpack(encoded, expected):
    blob = base64.b64decode(encoded)
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError('Notebook payload changed')
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall()
    print('Verified embedded archive')
def run(*args):
    subprocess.run([sys.executable,'-u',*args],check=True)
run('-c','import torch; assert torch.cuda.is_available(), "Enable a GPU accelerator"; print(torch.cuda.get_device_name())')
run('-m','pip','install','-q','--target','/kaggle/temp/finqa7-deps','--upgrade','--no-deps',
    'transformers==4.55.2','tokenizers==0.21.4','huggingface-hub==0.34.4','safetensors==0.6.2')
os.environ['PYTHONPATH'] = '/kaggle/temp/finqa7-deps'+os.pathsep+os.environ.get('PYTHONPATH','')""")
embed(Path("transfer/phase7-generation.zip").read_bytes())
code("""run('-c', '''from huggingface_hub import snapshot_download
from pathlib import Path
model=snapshot_download('Qwen/Qwen2.5-1.5B-Instruct',allow_patterns=['*.safetensors','*.json','*.txt','*.jinja'])
Path('model-path.txt').write_text(model)
print(model)''')
model = Path('model-path.txt').read_text()
run('-m','src.extensions.compare','generate','results/phase7/chat','--model',model,'--device','cuda')""")
payload=io.BytesIO()
with ZipFile(payload,'w',ZIP_DEFLATED,compresslevel=9) as z:
    for p in ['data/official/dev.json','src/extensions/finish_phase7.py']:
        z.write(p)
    for n in ['bert','gold']:
        for f in ['run.json','official.json']:
            z.write(f'results/phase7/finqanet-{n}/{f}')
embed(payload.getvalue())
code("""run('-m','src.extensions.finish_phase7')
from IPython.display import FileLink, display, Markdown
display(Markdown(Path('results/phase7/chat/report.md').read_text()))
display(FileLink('phase7-results.zip'))""")
for i,c in enumerate(cells):
    c["id"]=f"phase7-{i}"
    if c["cell_type"]=="code":
        compile("".join(c["source"]),str(i),"exec")
out=Path("transfer/FinQA-Phase7-Kaggle.ipynb")
out.write_text(json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(
    kernelspec=dict(name="python3",display_name="Python 3",language="python"),
    kaggle=dict(isInternetEnabled=True,isGpuEnabled=True,language="python",sourceType="notebook")))),encoding="utf8")
print(out,out.stat().st_size)
