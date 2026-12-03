from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.units import mm

OUT = Path(__file__).parent
pdfmetrics.registerFont(TTFont('KR','C:/Windows/Fonts/malgun.ttf'))
pdfmetrics.registerFont(TTFont('KRB','C:/Windows/Fonts/malgunbd.ttf'))
W,H=297*mm,210*mm
c=canvas.Canvas(str(OUT/'GLIM_Hangul_Trifold_Concept_v1.pdf'),pagesize=(W,H))
c.setTitle('GLIM | Your first steps in Hangul | Trifold concept v1')
INK='#143B39'; TEAL='#137C72'; PAPER='#F7F3E9'; PALE='#E1E9DE'; ORANGE='#EEAE67'; GRAY='#607572'
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col)); c.rect(x*mm,H-(y+h)*mm,w*mm,h*mm,fill=1,stroke=0)
def text(x,y,s,size=11,col=INK,font='Helvetica'):
    c.setFillColor(HexColor(col)); c.setFont(font,size); c.drawString(x*mm,H-y*mm,s)
def lines(x,y,ss,size=11,col=INK,font='Helvetica',leading=5.7):
    for i,s in enumerate(ss): text(x,y+i*leading,s,size,col,font)
def line(x1,y1,x2,y2,col=TEAL,width=1):
    c.setStrokeColor(HexColor(col));c.setLineWidth(width);c.line(x1*mm,H-y1*mm,x2*mm,H-y2*mm)
def circle(x,y,r,col):
    c.setFillColor(HexColor(col));c.circle(x*mm,H-y*mm,r*mm,stroke=0,fill=1)
def label(x,y,s,col=TEAL): text(x,y,s,8,col,'Helvetica-Bold')
def footer(x,s,col=GRAY):
    line(x,193,x+76,193,col,.4);text(x,199,s,7,col)
def pill(x,y,w,s):
    c.setFillColor(HexColor(PALE));c.roundRect(x*mm,H-(y+9)*mm,w*mm,9*mm,4*mm,fill=1,stroke=0)
    text(x+4,y+6,s,8,INK,'Helvetica-Bold')
def folds(xs):
    for x in xs:
        line(x,0,x,3,GRAY,.4);line(x,207,x,210,GRAY,.4)

# Outside: narrow tuck flap / back / front. 97 + 100 + 100 mm.
rect(0,0,297,210,PAPER);rect(97,0,100,210,PALE);rect(197,0,100,210,INK)
label(10,15,'A SMALL GUIDE. A NEW WAY TO LOOK.')
lines(10,34,['Korea looks','different when','you can read it.'],24,font='Helvetica-Bold',leading=10)
lines(10,76,['Start with the shapes.','Connect them to sounds.','Then spot Hangul on your journey.'],10.5,leading=6)
rect(10,105,77,58,'#FFFFFF')
text(17,127,'한글',45,TEAL,'KRB');text(17,145,'HANGUL',10,INK,'Helvetica-Bold')
text(17,155,'The Korean writing system',9,GRAY)
lines(10,177,['Open this guide.','Try your first letter combination.'],11,font='Helvetica-Bold')
footer(10,'GLIM / WELCOME TO HANGUL')

label(108,15,'CONTINUE YOUR JOURNEY')
lines(108,36,['From paper','to practice.'],26,font='Helvetica-Bold',leading=11)
lines(108,68,['A companion learning experience:','build letters, hear sounds','and revisit what you have learned.'],10.5,leading=6)
rect(122,99,50,50,PAPER)
for xx,yy in [(125,102),(159,102),(125,136),(159,136)]:
    line(xx,yy,xx+10,yy,TEAL,1.5);line(xx,yy,xx,yy+10,TEAL,1.5)
text(132,122,'APP LINK',11,TEAL,'Helvetica-Bold');text(128,131,'QR PLACEHOLDER',7,GRAY)
text(113,162,'Companion app in development',10,INK,'Helvetica-Bold')
lines(108,175,['Design prototype / Not for distribution','Learning content and link pending review.'],8.5,GRAY,leading=5)
footer(108,'GLIM / CONCEPT EDITION 01')

label(208,16,'GLIM   /   HANGUL FOR TRAVELERS',ORANGE)
lines(208,39,['Your first','steps in','Hangul.'],35,PAPER,'Helvetica-Bold',leading=14)
text(208,88,'See it. Build it. Read it.',12,ORANGE,'Helvetica-Bold')
# Typographic hero: decorative, not a claim about GLIM decomposition.
text(208,136,'한',96,PAPER,'KRB');text(251,174,'글',84,ORANGE,'KRB')
circle(282,105,4,TEAL);line(273,117,285,117,ORANGE,4)
text(208,185,'A pocket introduction to Korean letters',9,PAPER)
footer(208,'OPEN TO BEGIN  >',PAPER)
folds([97,197]);c.showPage()

# Inside, reverse panel widths: 100 + 100 + 97 mm.
rect(0,0,297,210,PAPER);rect(100,0,100,210,'#FFFFFF');rect(200,0,97,210,PAPER)
label(11,16,'01 / LOOK AT THE SHAPES')
lines(11,36,['Notice the','building blocks.'],24,font='Helvetica-Bold',leading=10)
lines(11,64,['Look closely at each letter.','Trace its shape before you combine it.'],10,leading=6)
rect(11,84,78,74,PALE)
label(18,96,'GLIM METHOD / ARTWORK AREA')
text(18,121,'기하학적 분해',18,TEAL,'KRB');text(18,133,'조합 그림 삽입',18,TEAL,'KRB')
lines(18,146,['Approved GLIM construction diagram','to be inserted here.'],8,GRAY,leading=4)
lines(11,176,['The GLIM visual method is a learning','representation, not a historical account','of how Hangul was created.'],9,GRAY,leading=5)
footer(11,'LOOK / TRACE / NOTICE')

label(111,16,'02 / MAKE A SYLLABLE')
lines(111,36,['Two letters.','One block.'],24,font='Helvetica-Bold',leading=10)
lines(111,64,['Hangul letters fit into syllable blocks.','Try this simple combination.'],10,leading=6)
text(113,104,'ㄱ',38,TEAL,'KRB');text(135,102,'+',20,GRAY);text(149,104,'ㅏ',38,TEAL,'KRB')
line(115,116,182,116,PALE,1)
rect(128,122,42,42,INK);text(133,154,'가',64,PAPER,'KRB')
text(130,173,'ga',15,TEAL,'Helvetica-Bold')
text(111,183,'Romanization is a guide; listen for the sound.',8,GRAY)
footer(111,'STANDARD HANGUL COMBINATION EXAMPLE')

label(211,16,'03 / TAKE A WORD WITH YOU')
lines(211,36,['A little Hangul.','A real journey.'],23,font='Helvetica-Bold',leading=10)
lines(211,64,['Three short words to start with.','Come back to them as you explore.'],10,leading=6)
for y,k,r,e in [(91,'문','mun','DOOR'),(122,'물','mul','WATER'),(153,'역','yeok','STATION')]:
    text(211,y+16,k,39,TEAL,'KRB');text(238,y+3,e,9,INK,'Helvetica-Bold');text(238,y+13,r,12,GRAY)
    line(211,y+23,286,y+23,PALE,.7)
text(211,185,'Which word will you notice first?',10,INK,'Helvetica-Bold')
footer(211,'TAKE YOUR NEXT STEP WITH GLIM')
folds([100,200]);c.save()
print(OUT/'GLIM_Hangul_Trifold_Concept_v1.pdf')
