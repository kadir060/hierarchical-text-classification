const icons={
 system:'M2 12h5l3-8 4 16 3-8h5',
 overview:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
 replay:'M3 12a9 9 0 1 0 3-6l-3 3m0-6v6h6m1 0 5 3-5 3z',
 classify:'M5 3h10l4 4v14H5z M14 3v5h5M9 12h6m-6 4h4',
 compare:'M3 20h18M6 16V9m6 7V3m6 13v-5',
 taxonomy:'M9 3h6v5H9zM3 16h6v5H3zM15 16h6v5h-6zM12 8v4M6 16v-4h12v4',
 news:'M6 4h15v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8h3v10M10 8h7m-7 4h7m-7 4h4',
 analytics:'M2 12h5l3-8 4 16 3-8h5',
 hgclr:'M12 2 2 7l10 5 10-5zM2 12l10 5 10-5M2 17l10 5 10-5',
 theme:'M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11z',
 export:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
 clock:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2',
 target:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 11v2',
 bolt:'M14 2 4 14h7l-1 8 10-12h-7z'
}
function icon(k){
 const s=document.createElementNS('http://www.w3.org/2000/svg','svg')
 for(const [a,v] of Object.entries({viewBox:'0 0 24 24',width:18,height:18,stroke:'currentColor','stroke-width':1.75,fill:'none','stroke-linecap':'round','stroke-linejoin':'round'}))s.setAttribute(a,v)
 const path=document.createElementNS(s.namespaceURI,'path');path.setAttribute('d',icons[k]);s.append(path);return s
}
const pages={

 overview:['Overview','Experiment overview','HiEPS V4 · Independent holdout results'],
 replay:['Prediction replay','Prediction replay','Explore recorded model outputs and the decisions of all six policies.'],
 classify:['Classify','Live classification','Run HGCLR locally or select a HiEPS policy via OpenRouter.'],
 taxonomy:['Taxonomy','Taxonomy explorer','Browse label paths or search by category.'],
 compare:['Experiments','Method comparison','Paired differences on the same holdout documents.'],
 hgclr:['HGCLR','HGCLR benchmarks','Supervised models · BERT and BERTurk'],
 news:['Live news','Live news','TRT Haber, Anadolu Ajansı and arXiv · HGCLR predictions'],
 system:['System status','System status','Local resources and OpenRouter activity · No paid health checks.'],
 analytics:['Analytics','Usage analytics','Live predictions of both methods and user feedback.']
}
const datasets={mean:'All datasets',wos:'WOS',dbpedia:'DBpedia',amazon:'Amazon',interpress:'Interpress',dergipark_tr:'DergiPark TR',dergipark_en:'DergiPark EN'}
const sequence=['Full','SS','AP','AP tuned','212','214']
const methods={Full:'Full HiEPS',SS:'HiEPS-SS',AP:'AP Original','AP tuned':'AP Optimized','212':'Static 212','214':'Static 214'}
const div=(cls,...children)=>el('div',{className:cls},...children)
const note=t=>div('muted',t), card=(...kids)=>div('card',...kids)
const h=t=>el('h2',{textContent:t})
const button=(t,onclick,cls='')=>el('button',{textContent:t,onclick,className:cls})
const fixed=(v,d=2)=>Number(v).toFixed(d)
const percent=v=>fixed(v)+'%'
const signed=v=>(v>0?'+':'')+fixed(v)
const count=v=>Number(v).toLocaleString('en-US')
const dot=c=>el('i',{className:'dot',style:'background:'+c})
function select(options,v,onchange,title){
 const s=el('select',{ariaLabel:title},...Object.entries(options).map(([value,textContent])=>el('option',{value,textContent})))
 s.value=v;s.onchange=()=>onchange(s.value);return s
}
function table(head,rows){
 return el('table',{},el('thead',{},el('tr',{},...head.map(t=>el('th',{textContent:t})))),
 el('tbody',{},...rows.map(row=>el('tr',{},...row.map(t=>el('td',{},t))))))
}
let data,ds='mean',corpus='wos',idx=5,method='AP tuned',request=0
const datasetMenus=Object.fromEntries(Object.entries(datasets).map(([k,v])=>[k,LABEL[k]||v]))
function corpusPick(onchange){
 const opts={...datasetMenus};delete opts.mean
 return select(opts,corpus,v=>{corpus=v;idx=1;onchange()},'Dataset')
}
function download(rows){
 const csv=[Object.keys(rows[0]),...rows.map(Object.values)].map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\n')
 const a=el('a',{download:'strata-'+ds+'.csv',href:URL.createObjectURL(new Blob([csv],{type:'text/csv'}))})
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
function tools(rows){
 const b=button('Export CSV',()=>download(rows),'primary');b.prepend(icon('export'))
 $('tools').replaceChildren(select(datasetMenus,ds,v=>{ds=v;show(tab)},'Dataset filter'),b)
}
function kpi(key,title,n,desc){
 return card(div('row',div('icon',icon(key)),title),el('strong',{textContent:n}),note(desc))
}
function performance(rows){
 const colors=['var(--pale)','var(--accent)'], bars=div('bars')
 const max=Math.ceil(Math.max(...rows.flatMap(r=>[+r.pilot_pct,+r.micro_pct]))/20)*20
 for(let t=0;t<=4;t++)bars.append(el('div',{className:'rule',style:'bottom:'+25*t+'%'},el('small',{textContent:t*max/4+'%'})))
 const labels={Full:'Full',SS:'SS',AP:'AP Orig.','AP tuned':'AP Opt.','212':'212','214':'214'}
 for(const r of rows){
   const pair=div('pair')
   for(const [i,v] of [r.pilot_pct,r.micro_pct].entries()){
     const title=methods[r.method]+' · '+(i?'Holdout':'Pilot')+' '+percent(v)
     pair.append(el('i',{title,style:'background:'+colors[i]+';height:'+v/max*100+'%'}))
   }
   pair.append(el('span',{textContent:labels[r.method]}));bars.append(pair)
 }
 return card(div('row between',h('Method performance'),div('legend',dot(colors[0]),'Pilot',dot(colors[1]),'Holdout')),note('Micro-F1 by evaluation split'),bars)
}
function ring(){
 const options={'AP tuned':'AP Optimized',AP:'AP Original'}
 const choice=select(options,method==='AP'?'AP':'AP tuned',v=>{method=v;overview()},'Early exit policy')
 const rows=data.exits.filter(r=>(ds==='mean'||r.dataset===ds)&&r.method===choice.value)
 const colors=['#6749e9','#23b7aa','#f1af50','var(--track)']
 const key=div('key'),arcs=[]
 let start=0
 for(const [i,n] of [2,3,5,8].entries()){
   const value=rows.reduce((s,r)=>s+Number(r['stage_'+n]),0)
   const end=start+value/rows.length
   arcs.push(colors[i]+' '+start+'% '+end+'%');start=end
   key.append(div('',dot(colors[i]),n===8?'Full run':n+' strategies',el('b',{textContent:value})))
 }
 const rate=100-rows.reduce((s,r)=>s+Number(r.stage_8),0)/rows.length
 const chart=div('ring',div('hole',el('strong',{textContent:fixed(rate,rate%1?1:0)+'%'}),'Early exit'))
 chart.style.background='conic-gradient('+arcs.join(',')+')'
 return card(div('row between',h('Early exits'),choice),chart,key)
}
function overview(){
 const rows=data.scores.filter(r=>r.dataset===ds),full=rows[0]
 const best=rows.reduce((a,b)=>+a.micro_pct>=+b.micro_pct?a:b)
 const cheap=rows.reduce((a,b)=>+a.minutes<=+b.minutes?a:b)
 tools(rows)
 $('overview').replaceChildren(div('kpis',
 kpi('classify','Documents',ds==='mean'?'600':'100',ds==='mean'?'6 datasets × 100':datasets[ds]),
 kpi('target','Best Micro-F1',percent(best.micro_pct),methods[best.method]),
 kpi('clock','Full runtime',fixed(full.minutes,1)+' min',count(full.calls)+' model calls'),
 kpi('bolt','Max time saved',fixed(cheap.saved_pct,1)+'%',methods[cheap.method]+' vs Full')),
 div('charts',performance(rows),ring()),
 card(div('row between',h('Holdout results'),button('Compare methods →',()=>go('compare'),'link')),
 table(['Method','Micro-F1','Macro-F1','Exact','Calls','Time (min)','Time saved'],rows.map(r=>[
 methods[r.method],r===best?el('span',{className:'pill',textContent:percent(r.micro_pct)}):percent(r.micro_pct),percent(r.macro_pct),r.exact,count(r.calls),fixed(r.minutes,1),el('span',{className:'ok',textContent:r===full?'—':fixed(r.saved_pct,1)+'%'})]))),
 note('Scores average datasets equally. Time sums recorded generation calls for each policy and excludes setup.'))
}
function compare(){
 const rows=data.contrasts.filter(r=>r.dataset===ds)
 tools(rows)
 const scores=data.scores.filter(r=>r.dataset===ds)
 const box=card()
 function render(ref){
 const selected=rows.filter(r=>r.method===ref||r.reference===ref)
 box.replaceChildren(div('row between',h('Paired Micro-F1 differences'),div('row','Reference',select(methods,ref,render,'Reference method'))),
 table(['Method','Difference (pp)','95% interval','Exact gains','Exact losses','Minutes saved'],selected.map(r=>{
 const sign=r.method===ref?-1:1
 return [methods[sign===1?r.method:r.reference],signed(sign*r.delta_pp),sign===1?signed(r.lo)+' to '+signed(r.hi):signed(-r.hi)+' to '+signed(-r.lo),sign===1?r.gains:r.losses,sign===1?r.losses:r.gains,signed(sign*r.minutes_saved)]
 })),note('10,000 paired bootstrap draws. DergiPark translations share draws. Intervals are unadjusted for multiple comparisons.'))
 }
 render('Full')
 $('compare').replaceChildren(box,card(h('Pilot to holdout'),table(['Method','Pilot F1','Holdout F1','Shift (pp)','Abstained','Input tokens','Output tokens'],scores.map(r=>[methods[r.method],percent(r.pilot_pct),percent(r.micro_pct),signed(r.shift_pp),r.abstain,count(r.input_tokens),count(r.output_tokens)]))),
 card(h('Evaluation protocol'),note('Qwen2.5-14B-Instruct · BF16 · V4 · A100 40 and 80 GB. Interpress item 24 used a 32,768-token limit. All other documents used 8,192. Savings estimate generation time from cached calls, excluding setup and I/O.')))
}
function decisions(r){
 const box=div('')
 const available=sequence.filter(k=>Object.hasOwn(r.methods,k))
 const options=Object.fromEntries(available.map(k=>[k,methods[k]]))
 const path=p=>p.length?p.join(' › '):'Abstained'
 function draw(m){
   method=m
   const result=r.methods[m]
   const list=result.used.map((k,i)=>{
     const values=r.proposals[k]
     const title=(i+1)+'. '+k.replaceAll('_',' ')
     const line=div('step',el('b',{textContent:title}),values.length?path(values[0]):'No proposal')
     if(values.length>1)line.append(el('details',{},el('summary',{textContent:'Show '+(values.length-1)+' more paths'}),...values.slice(1).map(p=>el('p',{textContent:path(p)}))))
     return line
   })
   box.replaceChildren(card(h(available.length===1?'Prediction':'All six predictions'),table(['Policy','Predicted path','Strategies',...(r.gold?['Exact']:[])],
   available.map(key=>{
     const t=methods[key]
     const v=r.methods[key]
     return [button(t,()=>draw(key),key===m?'pill':'link'),path(v.path),v.used.length+' / 8',...(r.gold?[v.exact?'Yes':'No']:[])]
   }))),card(div('row between',h('Decision trace'),select(options,m,draw,'Trace method')),
   note(result.used.length+' of 8 strategies used'+(m.startsWith('AP')&&result.used.length<8?' · Early exit':'')),...list))
 }
 draw(available.includes(method)?method:available[0]);return box
}
async function replay(){
 const id=++request, block=$('replay')
 const number=select(Object.fromEntries(Array.from({length:100},(_,i)=>[i+1,'Document '+(i+1)])),String(idx),v=>{idx=+v;replay()},'Document')
 $('tools').replaceChildren(corpusPick(replay),number,button('Previous',()=>{idx=(idx+98)%100+1;replay()}),button('Next →',()=>{idx=idx%100+1;replay()},'primary'))
 if(!data.replay){block.replaceChildren(card('Install the private V4 holdout notebook and recovered ZIP locally to replay documents.'));return}
 block.replaceChildren(note('Reading the local archive…'))
 try{
 const r=await api('/api/research/example/'+corpus+'/'+idx)
 if(id!==request)return
 block.replaceChildren(card(div('row between',h(r.uid),div('pill','Recorded · V4')),div('copy',r.text),el('hr',{style:'border:0;border-top:1px solid var(--line);margin:18px 0'}),note('Reference path'),names(r.gold),div('step','AP Optimized · '+r.methods['AP tuned'].used.length+' of 8 strategies · '+r.methods['AP tuned'].used.join(' → '))),decisions(r))
 }catch(e){if(id===request)block.replaceChildren(card(e.message))}
}
async function taxonomy(){
 const id=++request
 $('tools').replaceChildren(corpusPick(taxonomy))
 const box=$('taxonomy');box.replaceChildren(note('Loading categories…'))
 const nodes=await api('/api/research/tree/'+corpus)
 if(id!==request)return
 const children=new Map(),lookup=new Map(nodes.map(n=>[n.id,n]))
 for(const n of nodes)for(const p of n.parents.length?n.parents:[null]){
   if(!children.has(p))children.set(p,[])
   children.get(p).push(n)
 }
 const tree=div(''),input=el('input',{placeholder:'Search labels',type:'search',ariaLabel:'Search labels'})
 function branch(n){
   const kids=children.get(n.id)
   if(!kids)return el('p',{textContent:n.name})
   const d=el('details',{},el('summary',{textContent:n.name+'  ·  '+kids.length}))
   d.ontoggle=()=>{if(d.open&&d.children.length===1)d.append(...kids.map(branch))}
   return d
 }
 function paths(n){return n.parents.length?n.parents.flatMap(p=>paths(lookup.get(p)).map(x=>x+' › '+n.name)):[n.name]}
 function draw(){
 const norm=s=>s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'')
 const q=norm(input.value.trim())
 if(!q){tree.replaceChildren(...children.get(null).map(branch));return}
 const hits=nodes.filter(n=>norm(n.name).includes(q))
 tree.replaceChildren(note(hits.length+' matching labels'),...hits.flatMap(paths).map(x=>div('step',x)))
 }
 input.oninput=draw;draw()
 box.replaceChildren(card(div('row between',h(count(nodes.length)+' labels · '+children.get(null).length+' roots'),input),tree))
}
function hgclr(){
 const rows=data.hgclr.filter(r=>r.split==='test')
 $('hgclr').replaceChildren(card(h('Supervised test sets'),note('These full test splits differ from the HiEPS holdout. Scores are reported from training runs.'),
 table(['Dataset','Version','Train docs','Test docs','Micro-F1','Macro-F1','Exact match'],rows.map(r=>[datasets[r.dataset]||'WOS supervised',r.version,count(r.train_documents),count(r.documents),percent(100*r.micro_f1),percent(100*r.macro_f1),percent(100*r.exact_rate)]))),
 card(h('Original and Turkish encoders'),note('Original uses bert-base-uncased and a randomly initialized graph layer. Turkish uses BERTurk and initializes the graph layer from its first encoder layer.')))
}
$('policy').replaceChildren(...[...sequence,'all'].map(value=>el('option',{value,textContent:methods[value]||'Compare all six'})))
$('policy').value='AP tuned'
const price=r=>r.priced?'$'+fixed(r.cost,6):'Price unavailable'
function hiepsCard(r){
 const all=r.policy==='all'
 const reason=r.early?'Strict majority after '+r.steps.length+' strategies':
   all?'Eight shared outputs · AP exits simulated':r.policy.startsWith('AP')?'No early majority · full path vote':'Fixed selection · path vote'
 const out=[h('HiEPS · '+(all?'Full (comparison reference)':methods[r.policy])),note(r.llm),
   r.path.length?names(r.names):div('path','No valid path'),
   note(r.support+' of '+r.steps.length+' proposed this path · '+r.calls+' calls · '+r.tokens+' tokens · '+fixed(r.milliseconds/1000,2)+' s · '+price(r))]
 if(all)out.push(note('Calls per method are estimates from shared outputs. Feedback below rates Full.'),
   ...sequence.map(k=>{
     const m=r.comparison[k]
     return el('details',{className:'step'},el('summary',{textContent:methods[k]+' · '+m.calls+' calls · '+(m.valid?m.path.join(' › '):'No valid path')}),note(m.used.join(' → ')))
   }))
 out.push(h('Decision trace'),note(reason),note('Listed in policy order. Parallel durations overlap.'),
   ...r.steps.map((s,i)=>el('details',{className:'step'},el('summary',{textContent:(i+1)+'. '+step(s.strategy)+(s.agrees?' ✓':'')+' · '+s.calls+' calls'}),
   note(s.milliseconds+' ms · '+s.tokens+' tokens · '+price(s)),...s.paths.map(names),s.paths.length?null:note('No proposal'))))
 if(r.skipped.length)out.push(note('Skipped · '+r.skipped.join(', ')))
 if(r.id)out.push(feedback(r))
 return out
}
function compareLive(a,b){
 const title=!b.path.length?'HiEPS abstained':JSON.stringify(a.path)===JSON.stringify(b.path)?'Same path':'Different paths'
 return card(h(title+' · HGCLR vs '+(methods[b.policy]||'Full HiEPS')),
   note('HGCLR · '+pct(a.confidence)+' leaf confidence · '+a.milliseconds+' ms · local'),
   note('HiEPS · '+pct(b.confidence)+' strategy support · '+b.milliseconds+' ms · '+price(b)),
   note('Agreement does not establish correctness. Confidence and strategy support measure different things.'))
}
async function system(){
 const d=await api('/api/status')
 const out=$('system')
 out.replaceChildren(card(div('row between',h('OpenRouter'),button('Refresh',()=>show('system'))),
   div('path',d.configured?d.model:'API key missing'),note('Last model request · '+d.last_request),
   note((d.used??'Unknown')+' / '+d.limit+' calls today (UTC)'+(d.used>=d.limit?' · Limit reached':''))),
   card(h('Local resources'),table(['Resource','Availability'],[
     ['SQLite',d.sqlite?'Readable':'Unavailable'],['HGCLR checkpoints',d.hgclr.join(', ')||'None found'],
     ['Prediction replay',d.public?'Private only':d.archive?'Files present':'Files missing'],
     ...Object.entries(d.taxonomies).map(([k,v])=>[datasets[k]||k,v?v+' labels':'Invalid taxonomy'])])))
 if(!d.public){
   const msg=note('')
   out.append(card(h('Manual history'),note('Remove all manual predictions, saved texts and their feedback. News and daily call counts are kept.'),
     button('Clear manual history',async()=>{
       if(!confirm('Permanently delete all manual predictions, texts and feedback?'))return
       try{const r=await api('/api/history/clear',{confirm:'clear-manual'})
         msg.textContent=r.deleted+' predictions deleted.';$('result').replaceChildren();$('stats').replaceChildren()
       }catch(e){msg.textContent=e.message}
     }),msg))
 }
}
Object.assign(load,{overview,replay,compare,taxonomy,hgclr,system,classify:async()=>{
 $('save-wrap').hidden=data.public
 await loadModels()
}})
function go(k){location.hash=k}
async function show(k){
 if(!Object.hasOwn(pages,k))k='overview'
 tab=k;request++
 document.querySelector('aside').classList.remove('visible')
 document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-selected',b.dataset.tab===k))
 document.querySelectorAll('main section').forEach(s=>s.hidden=s.id!==k)
 $('crumb').textContent=pages[k][0];$('title').textContent=pages[k][1];$('subtitle').textContent=pages[k][2]
 $('tools').replaceChildren();window.scrollTo(0,0)
 try{await load[k]()}catch(e){$('subtitle').textContent=e.message}
}
const nav=document.querySelector('nav')
for(const [k,[t]] of Object.entries(pages)){
 const group={overview:'Workspace',compare:'Research',news:'Monitoring'}[k]
 if(group)nav.append(el('small',{textContent:group}))
 const b=button(t,()=>{if(tab===k)show(k);else go(k)})
 b.dataset.tab=k;b.prepend(icon(k));nav.append(b)
}
$('menu').onclick=()=>document.querySelector('aside').classList.toggle('visible')
$('theme').append(icon('theme'))
document.documentElement.classList.toggle('dark',localStorage.mode==='dark')
$('theme').onclick=()=>{localStorage.mode=document.documentElement.classList.toggle('dark')?'dark':'light'}
api('/api/research').then(d=>{
 data=d;if(d.public){delete pages.replay;document.querySelector('[data-tab=replay]').remove()}window.onhashchange=()=>show(location.hash.slice(1));window.onhashchange()
}).catch(e=>$('title').textContent=e.message)
