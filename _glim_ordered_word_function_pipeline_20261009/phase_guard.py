"""Prepared PROP -> CONF -> A -> B lifecycle. No corpus I/O on import."""

class Guard:
    def __init__(self,io):
        self.io=io;self.phase='NEW';self.frozen={};self.events=[]

    def require(self,phase):
        assert self.phase==phase,'PHASE_ORDER: '+self.phase+' expected '+phase

    def check_freezes(self):
        for name in self.frozen:self.io.verify_freeze(name)

    def event(self,name,payload=None):
        record={'index':len(self.events),'event':name,'phase':self.phase,'payload':payload or {}}
        self.io.save('PHASE_'+str(len(self.events)).zfill(2)+'.json',record)
        self.events.append(record)

    def open(self,phase):
        previous={'PROP':'NEW','CONF':'PROPOSAL_FROZEN','A':'CONFIRMATION_FROZEN','B':'MODEL_FROZEN'}[phase]
        self.require(previous);self.check_freezes()
        self.phase=phase+'_OPEN';self.event('OPEN_'+phase)

    def permit_documents(self,phase):
        # Caller must request this before forming text/features of the phase.
        self.require(phase+'_OPEN');self.check_freezes()

    def freeze(self,label,names):
        current={'PROPOSAL':'PROP_OPEN','CONFIRMATION':'CONF_OPEN','MODEL':'A_OPEN'}[label]
        self.require(current);self.check_freezes()
        assert names and len(names)==len(set(names))
        filename=label+'_FREEZE.json';self.io.freeze(filename,names)
        self.io.verify_freeze(filename);self.frozen[filename]=list(names)
        self.phase=label+'_FROZEN';self.event('FREEZE_'+label,{'artifacts':list(names)})

    def finish(self):
        self.require('B_OPEN');self.check_freezes()
        self.phase='FINISHED';self.event('FINISHED')
