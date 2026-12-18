'use strict';
// Run the production follow logic with a clamped scroll position and explicit layout events.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const app=fs.readFileSync(path.join(__dirname,'../ui/web/app.js'),'utf8');
const start=app.indexOf('let stickToBottom'),end=app.indexOf('$("chat").addEventListener("click"',start);
assert(start>=0 && end>start && app.slice(start,end).includes('function watchReader('));
const reader=new vm.Script(app.slice(start,end));
const inside=selector=>({closest:list=>list.split(',').includes(selector)});

function fixture(){
 const events={},observed=new Map();
 let top=0;
 const s={scrollHeight:1800,clientHeight:500,clientWidth:900,
  get scrollTop(){return top;},
  set scrollTop(y){top=Math.max(0,Math.min(y,this.scrollHeight-this.clientHeight));},
  addEventListener(type,fn){events[type]=fn;}};
 const chat={get offsetHeight(){return s.scrollHeight;}};
 class ResizeObserver{
  constructor(fn){this.fn=fn;}
  observe(node){observed.set(node,this.fn);}
 }
 const ctx=vm.createContext({$:id=>({'chat-scroll':s,chat})[id],ResizeObserver,Date:{now:()=>10000}});
 reader.runInContext(ctx);
 ctx.scrollDown(true);
 const resize=target=>{
  assert(observed.has(target),'observe both the transcript and the scrolling viewport');
  observed.get(target)([{target}]);
 };
 resize(s); // Initial observation before zooming.
 return {s,chat,events,resize,paint:()=>ctx.scrollDown(),
  bottom:label=>assert.equal(s.scrollTop,s.scrollHeight-s.clientHeight,label)};
}

for(const target of [{},inside('.think'),inside('.tool-call')]){
 const {s,chat,events,resize,bottom}=fixture();
 events.wheel({target,ctrlKey:true,deltaY:-100});
 s.clientWidth=650;s.scrollHeight+=900;
 events.scroll(); // Scroll anchoring may fire before the observer.
 resize(chat);
 bottom('Ctrl+wheel and large text reflow keep the last reply visible');
 s.clientHeight-=120;resize(s);
 bottom('a taller composer keeps the footer visible');
}
for(const target of [inside('.think'),inside('.tool-call'),inside('.st-code')]){
 const {s,chat,events,resize,bottom}=fixture();
 for(const key of ['Control','+','=','-','0']){
  events.keydown({target,ctrlKey:true,key});
  if(key==='Control')events.wheel({target,ctrlKey:true,deltaY:-100});
  s.scrollHeight+=650;events.scroll();resize(chat);
  bottom('zoom shortcuts over a focused disclosure must not release the tail');
 }
}
for(const reading of [false,true]){
 const {s,chat,events,resize,bottom}=fixture();
 // The WebView reported the end of the previous layout even though the
 // transcript and its final controls extended 386 CSS pixels below it.
 if(reading){events.wheel({target:s,deltaY:-100});s.scrollTop-=100;events.scroll();}
 const top=s.scrollTop,actual=s.scrollHeight+386;
 Object.defineProperty(chat,'offsetHeight',{get:()=>actual});
 let layouts=0;
 s.style={overflowY:''};
 Object.defineProperty(s,'offsetHeight',{get(){
  if(s.style.overflowY==='hidden'){layouts++;s.scrollHeight=actual;}
  return s.clientHeight;
 }});
 resize(chat);
 assert.equal(s.scrollHeight,actual,'the full answer must be reachable with the wheel');
 assert.equal(s.style.overflowY,'','restore scrolling after remeasuring');
 if(reading)assert.equal(s.scrollTop,top,'repairing the range preserves the reading position');
 else bottom('the stats and actions must be visible when following');
 resize(s);resize(chat);
 assert.equal(layouts,1,'do not force layout again for normal updates');
}
{
 const {s,chat,events,resize,bottom}=fixture();
 s.scrollHeight+=720;events.scroll();resize(chat);
 bottom('late layout after history restoration follows without a wheel event');
 s.clientHeight=0;resize(s);s.scrollHeight+=600;events.scroll();resize(chat);
 s.clientHeight=500;resize(s);
 bottom('returning to a hidden tab reveals the finished reply');
}
for(const target of [null,inside('.think'),inside('.tool-call')]){
 const {s,chat,events,resize,paint,bottom}=fixture();
 if(target)events.pointerdown({target});
 else {events.wheel({target:s,deltaY:-100});s.scrollTop-=100;events.scroll();}
 const reading=s.scrollTop;
 s.scrollHeight+=650;resize(chat);
 s.clientHeight-=80;resize(s);paint();
 assert.equal(s.scrollTop,reading,'resizing and streaming respect manual and nested reading');
 events.wheel({target:s,deltaY:100});s.scrollTop=s.scrollHeight;events.scroll();
 s.scrollHeight+=80;resize(chat);
 bottom('scrolling back to the end resumes following');
}
console.log('PASS chat zoom, layout changes and manual reading');
