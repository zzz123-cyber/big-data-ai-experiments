import csv,math,os
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out=os.path.join(root,'submission_v3.csv')
with open(os.path.join(root,'model_work','sample_submission.csv'),encoding='utf-8-sig',newline='') as f: header=next(csv.reader(f))
with open(out,encoding='utf8',newline='') as f:
    r=csv.reader(f); assert next(r)==header; n=0
    for i,row in enumerate(r):
        assert len(row)==97 and row[0]==str(i) and all(math.isfinite(float(a)) for a in row[1:]); n+=1
assert n==3389
print('OK: %d rows, 96 predictions each'%n)
