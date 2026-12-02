import sys, inspect, re
sys.path.insert(0, '.')
from src.lexical_vocab import LEXICAL_MAP
from src.fingerspell import SIGN_SPECS
import src.fingerspell as f
src = inspect.getsource(f.lexical_sign)
cat = re.findall(r'"([A-Z][A-Z0-9\-]*)\": \(\(', src)
uniq = sorted(set(LEXICAL_MAP.values()))
print('lexical_map entries', len(LEXICAL_MAP), 'unique glosses', len(uniq))
print('SIGN_SPECS', len(SIGN_SPECS), sorted(SIGN_SPECS))
print('catalog', len(cat), cat)
missing = [g for g in uniq if g not in SIGN_SPECS and g not in cat]
print('fallback count', len(missing))
print('fallback sample', missing[:80])
from src.asl_dictionary_refs import ASL_REFS
print('ASL_REFS', len(ASL_REFS), sorted(ASL_REFS))
print('spec/catalog words missing dictionary note:', [g for g in sorted(set(SIGN_SPECS)|set(cat)) if g not in ASL_REFS])
import src.text_rules as tr
for n in [x for x in dir(tr) if x.isupper() and isinstance(getattr(tr, x), (list, tuple, set))]:
    v = getattr(tr, n)
    print(n, len(v), list(v)[:25])
