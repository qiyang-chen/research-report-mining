"""Check the exact committed publication: bounded files, exclusions and doc links."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
from urllib.parse import unquote, urlsplit

MAX_FILE = 2 * 1024**2
MAX_TOTAL = 8 * 1024**2
MAX_FILES = 1024
FORBIDDEN_SUFFIXES = {'.zip','.whl','.parquet','.feather','.pkl','.pickle','.pem','.key'}
SECRET_PATTERNS = (rb'gh[pousr]_[A-Za-z0-9]{30,}', rb'github_pat_[A-Za-z0-9_]{40,}',
                   rb'sk-[A-Za-z0-9_-]{32,}', rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')


def validate_publication(entries):
    if not 1 <= len(entries) <= MAX_FILES: raise ValueError('Publication file count exceeds bounds.')
    if len({name.casefold() for name in entries}) != len(entries): raise ValueError('Case-colliding publication paths.')
    total = 0
    for name, payload in entries.items():
        path = PurePosixPath(name)
        if (path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name or not path.parts
                or any(part.startswith('.digalpha') or part in {'.git','output','data','datasets','__pycache__','.venv','build','dist'} for part in path.parts)
                or (path.name.startswith('.env') and path.name != '.env.example')
                or path.suffix.lower() in FORBIDDEN_SUFFIXES):
            raise ValueError('Excluded or unsafe publication path: '+name)
        if len(payload)>MAX_FILE: raise ValueError('Publication file exceeds 2 MiB: '+name)
        total += len(payload)
        if total>MAX_TOTAL: raise ValueError('Publication exceeds 8 MiB.')
        if any(re.search(pattern,payload) for pattern in SECRET_PATTERNS):
            # Never include matched credential bytes in an error or log.
            raise ValueError('Potential credential in publication file: '+name)
    checked = 0; local_only = 0
    for name, payload in entries.items():
        if not name.endswith('.md'): continue
        text = payload.decode('utf-8')
        for target in re.findall(r'(?<!!)\[[^\]]*\]\(([^)]+)\)',text):
            target=target.strip('<>'); parsed=urlsplit(target)
            if parsed.scheme in {'https','http','mailto'} or target.startswith('#'): continue
            target=unquote(parsed.path)
            if not target: continue
            resolved=posixpath.normpath(str(PurePosixPath(name).parent/target))
            if resolved.startswith('.digalpha/') and name.startswith('docs/'):
                local_only += 1
                continue
            if resolved not in entries: raise ValueError('Missing committed documentation target: '+name+' -> '+target)
            checked += 1
    inventory={name:{'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()} for name,payload in sorted(entries.items())}
    return {'status':'passed','files':len(entries),'bytes':total,'maximum_bytes':MAX_TOTAL,
            'inventory_sha256':hashlib.sha256(json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'committed_document_links_checked':checked,'local_only_report_links':local_only,
            'secret_scan':'Common credential formats only; not a comprehensive secret-detection guarantee.',
            'research_store_included':False,'mutations':0}


def committed_entries(root):
    listing=subprocess.check_output(['git','ls-tree','-rz','-l','--full-tree','HEAD'],cwd=root)
    records=[]; total=0
    for item in listing.split(b'\0'):
        if not item: continue
        metadata,name=item.split(b'\t',1); mode,kind,oid,size=metadata.split()
        if mode not in {b'100644',b'100755'} or kind!=b'blob': raise ValueError('Only ordinary committed files are publishable.')
        size=int(size); total+=size
        if size>MAX_FILE or total>MAX_TOTAL or len(records)>=MAX_FILES: raise ValueError('Committed publication exceeds bounds.')
        records.append((name.decode('utf-8'),oid,size))
    result=subprocess.run(['git','cat-file','--batch'],input=b''.join(oid+b'\n' for _,oid,_ in records),
                          cwd=root,capture_output=True,check=True)
    offset=0; entries={}
    for name,oid,size in records:
        end=result.stdout.index(b'\n',offset); header=result.stdout[offset:end].split()
        if header!=[oid,b'blob',str(size).encode()]: raise ValueError('Unexpected Git object response.')
        offset=end+1; entries[name]=result.stdout[offset:offset+size]; offset+=size
        if result.stdout[offset:offset+1]!=b'\n': raise ValueError('Truncated Git object.')
        offset+=1
    if offset!=len(result.stdout): raise ValueError('Extra Git object output.')
    return entries


if __name__=='__main__':
    print(json.dumps(validate_publication(committed_entries(Path(__file__).resolve().parents[1])),indent=2))
