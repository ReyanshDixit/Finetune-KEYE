"""Isolated Python execution with no host mounts, credentials or network."""
import ast
import subprocess
import uuid
FENCE=chr(96)*3
SAFE_IMPORTS={"math","re","itertools","collections","functools","heapq","string","statistics","operator","bisect","decimal","fractions","random"}
FORBIDDEN={"eval","exec","compile","open","input","__import__","globals","locals","vars","getattr","setattr","delattr","breakpoint","help","exit","quit"}

def static_safe(code):
    try:
        tree=ast.parse(code)
    except (SyntaxError,ValueError,RecursionError):
        return False
    for node in ast.walk(tree):
        if isinstance(node,ast.Import) and any(x.name.split(".")[0] not in SAFE_IMPORTS for x in node.names):
            return False
        if isinstance(node,ast.ImportFrom) and (node.level or node.module.split(".")[0] not in SAFE_IMPORTS):
            return False
        if isinstance(node,ast.Name) and (node.id in FORBIDDEN or node.id.startswith("__") or node.id=="SystemExit"):
            return False
        if isinstance(node,ast.Attribute) and node.attr.startswith("__"):
            return False
    return True

def python_code(text):
    if not isinstance(text,str) or len(text)>8000:
        return None
    stripped=text.strip()
    if stripped.startswith(FENCE):
        lines=stripped.splitlines()
        if lines[0] not in (FENCE+"python",FENCE) or lines[-1]!=FENCE:
            return None
        return "\n".join(lines[1:-1])
    return stripped

def execute(code,tests,timeout=12):
    plain=python_code(code)
    if plain is None or not static_safe(plain) or len(tests)>20:
        return {"status":"rejected","reason":"unsupported_or_unsafe_code"}
    if not tests or any(not static_safe(t) for t in tests):
        return {"status":"rejected","reason":"invalid_test_fixture"}
    name="assistant-finetune-code-test-"+uuid.uuid4().hex[:12]
    # Keep the trusted test runner separate; an early SystemExit must not pass.
    program=("scope = {}\ntry:\n"
             f"    exec(compile({plain!r}, '<candidate>', 'exec'), scope)\n"
             f"    exec(compile({chr(10).join(tests)!r}, '<tests>', 'exec'), scope)\n"
             "except BaseException:\n    raise RuntimeError('Candidate or test did not complete')\n")
    args=["docker","run","--rm","--name",name,"--network","none","--read-only","--cap-drop","ALL",
          "--security-opt","no-new-privileges","--pids-limit","32","--memory","128m","--cpus","0.5",
          "--user","65534:65534","--tmpfs","/tmp:rw,noexec,nosuid,size=8m","-i","assistant-finetune:local",
          "python","-I","-B","-S","-"]
    try:
        result=subprocess.run(args,input=program,text=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=timeout)
        if result.returncode==0:
            return {"status":"pass","test_count":len(tests)}
        if result.returncode in (125,126,127):
            return {"status":"infrastructure_error","exit_code":result.returncode}
        return {"status":"fail","exit_code":result.returncode}
    except subprocess.TimeoutExpired:
        subprocess.run(["docker","rm","-f",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10)
        return {"status":"timeout"}
