# Manual labels for each wrong condition in the 42 V6 disagreement rows (key = which conditions were right).
rows = {
 "21335ef4":("AB-",{"C":"scale"}), "ce3b3757":("A-C",{"B":"scale"}), "5eb73af1":("AB-",{"C":"image"}),
 "e8b35351":("AB-",{"C":"image"}), "b8031277":("A-C",{"B":"scale"}), "fe2b4c5a":("A--",{"B":"ocr","C":"scale"}),
 "d80402f1":("AB-",{"C":"image"}), "7de1b002":("-B-",{"A":"calc","C":"calc"}), "aa60b2bf":("-B-",{"A":"format","C":"format"}),
 "7f88c0b9":("AB-",{"C":"scale"}), "5c7261da":("-B-",{"A":"scale","C":"calc"}), "23ca8c31":("AB-",{"C":"image"}),
 "87441a8f":("A-C",{"B":"sign"}), "7b271ec1":("A-C",{"B":"scale"}), "ace45cc1":("A--",{"B":"ocr","C":"scale"}),
 "d4186f57":("--C",{"A":"scale","B":"scale"}), "4c302bc9":("-B-",{"A":"calc","C":"image"}), "b60b4b4f":("A--",{"B":"ocr","C":"scale"}),
 "e26cd3d7":("A--",{"B":"format","C":"format"}), "99303582":("--C",{"A":"scale","B":"ocr"}), "344552f8":("AB-",{"C":"format"}),
 "2aadaa46":("A-C",{"B":"scale"}), "da3c4990":("AB-",{"C":"image"}), "43af8192":("AB-",{"C":"format"}),
 "fe8034e7":("AB-",{"C":"scale"}), "974ea468":("--C",{"A":"scale","B":"scale"}), "e15c6ac6":("A-C",{"B":"scale"}),
 "6bdaad98":("--C",{"A":"scale","B":"ocr"}), "63bb69d5":("--C",{"A":"table","B":"table"}), "64eb28ae":("A--",{"B":"ocr","C":"image"}),
 "ab557b0b":("AB-",{"C":"scale"}), "9f003bb4":("A--",{"B":"scale","C":"scale"}), "8c527156":("--C",{"A":"sign","B":"sign"}),
 "465f0488":("-BC",{"A":"scale"}), "734e0a6f":("A--",{"B":"calc","C":"unparsed"}), "4abdfd02":("AB-",{"C":"image"}),
 "f093e04e":("A--",{"B":"calc","C":"calc"}), "aba19e90":("A-C",{"B":"format"}), "81b9eacb":("--C",{"A":"scale","B":"scale"}),
 "7f28aa92":("A-C",{"B":"ocr"}), "2dc068df":("A--",{"B":"ocr","C":"calc"}), "1ee44103":("A--",{"B":"scale","C":"scale"}),
}
from collections import Counter
assert len(rows)==42
for q,(k,lab) in rows.items():
    wrong={c for c in "ABC" if c not in k}
    assert wrong==set(lab), (q,k,lab)
tot=Counter(); by=Counter()
for q,(k,lab) in rows.items():
    for c,l in lab.items(): tot[l]+=1; by[(l,c)]+=1
print(sum(tot.values()), tot.most_common())
for l in tot: print(l, {c:by[(l,c)] for c in "ABC"})
