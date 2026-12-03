import core as c,time
from collections import Counter
tick=time.perf_counter();OLD=c.ROOT/'_glim_relative_role_b139_20261008';oldbook=c.load(OLD/'ADDRESS_BOOK.json')
book={k:[{'word':x['word'],'key':c.key(x['word'])} for x in oldbook[k]] for k in ('sources','contexts','outputs')}
book.update({'parents_provided':False,'roles_provided':False,'source_parent_values_removed':True})
inv={x['key']:x['word'] for k in ('sources','contexts') for x in oldbook[k]}
docs=[]
for r in c.load(OLD/'TRAIN.json'):
    for y,count in [(0,r['output0']),(1,r['n']-r['output0'])]:
        docs.extend([inv[r['context']]+' '+inv[r['source']]+' '+book['outputs'][y]['word']]*count)
chars=Counter(x for t in docs for x in t if not x.isspace());white=[z for z in range(c.EOS) if not 0xd800<=z<=0xdfff and chr(z).isspace()]
m={'literal_words':[x['word'] for x in book['outputs']],'chars':{c.key(x):n for x,n in chars.items()},'char_total':sum(chars.values()),
   'chunks':3*len(docs),'stop':3*len(docs)/(3*len(docs)+sum(chars.values())),
   'boundary_counts':{'32':2*len(docs),str(c.EOS):len(docs)},'boundary_size':len(white)+1,'U':c.EOS-2048-len(white)}
c.save('ADDRESS_BOOK.json',book);c.save('TRAIN_TEXT.json',docs);c.save('LEGAL_PARENT.json',m)
c.save('PREP_COST.json',{'seconds':time.perf_counter()-tick,'synthetic_documents':len(docs),'natural_reads':0,'hidden_loaded':False})
print(c.json.dumps({'FIT_documents':len(docs),'provided_parents':False,'fits':0,'seconds':time.perf_counter()-tick}))
