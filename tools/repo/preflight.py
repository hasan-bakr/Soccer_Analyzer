"""Read-only repository publication preflight; never prints secret values."""
from pathlib import Path
import subprocess,re,json,sys
ROOT=Path(__file__).resolve().parents[2]
proc=subprocess.run(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT,capture_output=True,check=True)
files=sorted(set(x.decode() for x in proc.stdout.split(b'\0') if x));findings=[]
patterns=[('private_key',re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----')),('github_token',re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b')),('huggingface_token',re.compile(r'\bhf_[A-Za-z0-9]{25,}\b')),('openai_token',re.compile(r'\bsk-(?:proj-)?[A-Za-z0-9_-]{40,}\b')),('aws_access_key',re.compile(r'\bAKIA[A-Z0-9]{16}\b'))]
for rel in files:
 p=ROOT/rel
 if p.is_symlink():
  try:p.resolve().relative_to(ROOT)
  except ValueError:findings.append({'path':rel,'kind':'external_symlink'})
  continue
 if not p.is_file():continue
 size=p.stat().st_size
 if size>20*1024**2:findings.append({'path':rel,'kind':'large_file','bytes':size})
 if size>8*1024**2:continue
 raw=p.read_bytes()
 if b'\0' in raw:continue
 text=raw.decode('utf-8',errors='replace')
 for n,line in enumerate(text.splitlines(),1):
  for name,pattern in patterns:
   if pattern.search(line):findings.append({'path':rel,'line':n,'kind':name})
print(json.dumps({'candidate_files':len(files),'findings':findings},ensure_ascii=False,indent=2))
sys.exit(1 if findings else 0)
