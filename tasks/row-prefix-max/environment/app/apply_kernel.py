from pathlib import Path
import sys
path = Path("submission.cu")
text = path.read_text()
before, rest = text.split("// BEGIN REPAIR\n")
_, after = rest.split("// END REPAIR")
path.write_text(before + "// BEGIN REPAIR\n" + sys.stdin.read().rstrip() + "\n// END REPAIR" + after)
print("Updated the kernel body in submission.cu")
