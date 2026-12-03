from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import subprocess

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output' / 'pdf'
OUT.mkdir(parents=True, exist_ok=True)
pdfmetrics.registerFont(TTFont('KR', 'C:/Windows/Fonts/malgun.ttf'))
pdfmetrics.registerFont(TTFont('KRB', 'C:/Windows/Fonts/malgunbd.ttf'))
W,H = 841.8898,595.2756
# Roll fold: outer flap is 97 mm; back and front are 100 mm.
MM = 72/25.4
INK='#101312'; PAPER='#F4F2EB'; MUTE='#666E68'; GREEN='#BFEA79'
c=canvas.Canvas(str(OUT/'stick-and-circle-brochure.pdf'), pagesize=(W,H))
c.setTitle('GLIM | STICK & CIRCLE'); c.setAuthor('GLIM')
def rect(x,y,w,h,color):
    c.setFillColor(HexColor(color)); c.rect(x,y,w,h,fill=1,stroke=0)
def text(x,y,s,size=12,color=INK,bold=False):
    c.setFillColor(HexColor(color)); c.setFont('KRB' if bold else 'KR',size); c.drawString(x,y,s)
def lines(x,y,ss,size=11,color=MUTE,leading=19):
    for i,s in enumerate(ss): text(x,y-leading*i,s,size,color)
def rule(x,y,w,color=MUTE):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(.5); c.line(x,y,x+w,y)
def stick(x,y,length,vertical=True,color=INK,width=10):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(width); c.setLineCap(1)
    c.line(x,y,x if vertical else x+length,y+length if vertical else y)
def ring(x,y,r,color=INK,width=10):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(width); c.circle(x,y,r,fill=0,stroke=1)
def tag(x,label,color=MUTE): text(x,36,label,8,color)
def folds(xs):
    for x in xs:
        c.setStrokeColor(HexColor('#969C92')); c.setLineWidth(.4)
        c.line(x,0,x,7); c.line(x,H-7,x,H)

# OUTSIDE, left to right: flap / back / cover.
a=97*MM; b=197*MM
rect(0,0,W,H,PAPER); rect(a,0,100*MM,H,INK); rect(b,0,100*MM,H,'#000000')
x=25
text(x,548,'A NEW WAY TO MEET HANGUL',8,MUTE,True)
text(x,487,'What can you',23,INK,True); text(x,453,'make with two',23,INK,True); text(x,419,'simple shapes?',23,INK,True)
ring(70,307,25,width=9); stick(151,278,58,width=9)
text(111,299,'+',20,MUTE)
text(x,220,'두 가지 도형으로',16,INK,True); text(x,193,'한글을 만나 보세요.',16,INK,True)
lines(x,147,['Start with a circle and a stick.','Explore shapes, letters and sounds.'],10)
tag(x,'OPEN • EXPLORE • BUILD')
x=a+25
text(x,548,'GLIM / 글림',12,PAPER,True)
text(x,464,'Small shapes.',23,PAPER,True); text(x,430,'A new beginning.',23,PAPER,True)
rule(x,394,232,'#4C554E')
lines(x,353,['An introduction to Hangul','for first-time learners.'],12,PAPER,21)
lines(x,280,['도형을 놓고, 글자를 만들고,','소리와 연결하는 한글의 첫걸음.'],11,'#CDD2C9',21)
text(x,162,'BUILD. LISTEN. READ.',11,GREEN,True)
lines(x,123,['Begin with ㅇ, ㅣ and ㅏ.','Put them together to make 이 and 아.'],9,'#CDD2C9',17)
tag(x,'STICK & CIRCLE / HANGUL EDUCATION','#A9B1A7')
x=b+25
text(x,548,'GLIM HANGUL',9,'#D7DBD3',True)
stick(x+44,345,109,color=PAPER,width=15); ring(x+177,399,49,PAPER,15)
text(x+98,387,'&',26,PAPER)
text(x,253,'STICK &',30,PAPER,True); text(x,211,'CIRCLE',38,PAPER,True)
text(x,157,'Two Shapes. Endless Letters.',13,PAPER)
text(x,124,'두 가지 도형,',12,'#C5CBC2'); text(x,103,'무한한 글자의 가능성',12,'#C5CBC2')
tag(x,'BUILD A LETTER. BEGIN A JOURNEY.','#A9B1A7')
folds([a,b]); c.showPage()

# INSIDE mirrors the outside panel widths: 100 / 100 / 97 mm.
a=100*MM; b=200*MM
rect(0,0,W,H,PAPER); rect(a,0,100*MM,H,'#E5EBDD'); rect(b,0,97*MM,H,GREEN)
for x,num,title,sub in [(25,'01','Make a letter.','도형으로 자모를 만들어요.'),(a+25,'02','Build a syllable.','자모를 모아 한 글자를 만들어요.'),(b+25,'03','Say it aloud.','글자와 소리를 연결해요.')]:
    text(x,545,num,12,INK,True); rule(x,526,225,'#A1AB98')
    text(x,482,title,23,INK,True); text(x,450,sub,10,INK)
x=25
ring(x+40,349,25,width=8); stick(x+116,323,52,width=8)
stick(x+191,323,52,width=8); stick(x+191,349,23,False,width=8)
for px,label in [(x+20,'ㅇ'),(x+102,'ㅣ'),(x+178,'ㅏ')]: text(px,269,label,31,INK,True)
lines(x,207,['Place a circle. Stand a stick.','Add a short stroke to make ㅏ.'],10,INK,19)
lines(x,135,['원을 놓고, 막대를 세워 보세요.','짧은 획을 더하면 ㅏ가 돼요.'],10,MUTE,19)
tag(x,'SHAPES → LETTERS')
x=a+25
text(x,340,'ㅇ + ㅣ',28,INK,True); text(x+153,340,'이',49,INK,True)
text(x,251,'ㅇ + ㅏ',28,INK,True); text(x+153,251,'아',49,INK,True)
lines(x,181,['Put the consonant on the left.','Put the vowel on the right.'],10,INK,19)
lines(x,119,['이 예제에서는 자음은 왼쪽,','모음은 오른쪽에 놓아요.'],10,MUTE,19)
tag(x,'LETTERS → SYLLABLES')
x=b+25
text(x,342,'이',61,INK,True); text(x+100,344,'/i/',25,INK)
text(x,250,'아',61,INK,True); text(x+100,252,'/a/',25,INK)
lines(x,184,['Read 이 as /i/ and 아 as /a/.','Here, the initial ㅇ is silent.'],10,INK,19)
lines(x,120,['이와 아를 소리 내어 읽어 보세요.','여기서 첫소리 ㅇ은 소리가 없어요.'],9,INK,19)
tag(x,'SYLLABLES → SOUNDS')
folds([a,b]); c.save()
subprocess.run(['pdftoppm','-scale-to','1500','-png',str(OUT/'stick-and-circle-brochure.pdf'),str(OUT/'preview')],check=True)
print(OUT/'stick-and-circle-brochure.pdf')
