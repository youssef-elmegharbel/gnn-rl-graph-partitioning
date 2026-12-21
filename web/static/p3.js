'use strict';
const P3M={random:'Random balanced',greedy:'Greedy (LDG)',bfs_fill:'BFS fill',spectral:'Spectral (raw)',spectral_repair:'Spectral + repair',kl_bisect:'KL bisection',
  gnn_ppo:'GNN + PPO (ours)',mlp_ppo:'MLP + PPO',gnn_ppo_noctx:'GNN + PPO, no part context',gnn_sup_repair:'GNN, no RL + repair'};
const PART=['var(--s1)','var(--s2)','var(--s3)','var(--s4)'];

function graphSvg(G, assign, {r=6,placed=null,labels=false,cut=true}={}){
  const xs=G.pos.map(p=>p[0]), ys=G.pos.map(p=>p[1]), x0=Math.min(...xs), y0=Math.min(...ys), span=Math.max(Math.max(...xs)-x0, Math.max(...ys)-y0)||1;
  const sx=(600-30)/((Math.max(...xs)-x0)||1), sy=(520-30)/((Math.max(...ys)-y0)||1);
  const P=G.pos.map(([x,y])=>[15+(x-x0)*sx, 15+(y-y0)*sy]);
  const shown=new Set(placed==null?G.order:G.order.slice(0,placed));
  const svg=s('svg',{viewBox:'0 0 600 520',role:'img','aria-label':'Graph coloured by assigned part'});
  let inner='', crossing='';
  for(const [u,v] of G.edges){ if(!shown.has(u)||!shown.has(v))continue; const d=`M${P[u]}L${P[v]}`; if(cut&&assign[u]!==assign[v])crossing+=d; else inner+=d; }
  svg.append(s('path',{d:inner||'M0,0',stroke:'var(--muted)','stroke-width':1,opacity:.45,fill:'none'}), s('path',{d:crossing||'M0,0',stroke:'var(--bad)','stroke-width':1.3,opacity:.75,fill:'none'}));
  P.forEach(([x,y],i)=>{
    const on=shown.has(i), c=s('circle',{cx:x,cy:y,r,fill:on?PART[assign[i]]:'var(--line)',stroke:'var(--card)','stroke-width':1});
    if(on) hover(c,`Node ${i}, part ${assign[i]+1}`);
    svg.append(c);
    if(labels&&on) svg.append(s('text',{x,y:y+3.5,'text-anchor':'middle',style:`fill:#fff;font-size:${r*1.25}px;font-weight:700;pointer-events:none`,text:assign[i]+1}));
  });
  return svg;
}

async function initP3(){
  const root=$('#p3'), R=await api('results');
  const st={family:'sbm',n:80,seed:3,method:R.learned?'gnn_ppo':'greedy',run:0};
  const methods=Object.keys(P3M).filter(m=>R.learned||!['gnn_ppo','mlp_ppo','gnn_ppo_noctx','gnn_sup_repair'].includes(m));
  let G=null, res=null, placed=null, timer=null, loadId=0;
  const view=h('div'), facts=h('div',{class:'stats'}), note=h('p'), compare=h('div',{class:'minis'});
  const rep=h('input',{type:'range',min:0,max:80,value:80,style:'width:min(340px,50vw)','aria-label':'Nodes placed',oninput:e=>{stop();placed=+e.target.value;draw()}});
  const repOut=h('output');
  const bPlay=h('button',{type:'button',class:'primary',text:'Replay assignment',onclick:()=>{
    if(timer)return stop(); if(!res)return; if(placed>=G.n)placed=0; bPlay.textContent='Pause';
    timer=setInterval(()=>{placed++; draw(); if(placed>=G.n)stop();},90);
  }});
  function stop(){clearInterval(timer);timer=null;bPlay.textContent='Replay assignment';}
  const query=m=>({family:st.family,n:st.n,seed:st.seed,method:m,run:st.run});

  function draw(){
    if(!res)return;
    view.replaceChildren(graphSvg(G,res.assign,{r:Math.max(3,Math.min(9,75/Math.sqrt(G.n))),placed,labels:G.n<=100}), legend([...PART.map((c,i)=>[c,'Part '+(i+1)]),['var(--bad)','Cut edge']]));
    rep.value=placed; repOut.textContent=`${placed} of ${G.n} nodes`;
    const shown=new Set(G.order.slice(0,placed)); const loads=[0,0,0,0]; shown.forEach(i=>loads[res.assign[i]]++);
    const es=G.edges.filter(([u,v])=>shown.has(u)&&shown.has(v)); const cut=es.filter(([u,v])=>res.assign[u]!==res.assign[v]).length;
    facts.replaceChildren(stat(es.length?(cut/es.length*100).toFixed(1)+'%':'0%','edges cut (lower is better)'), stat(loads.join(' / '),'part sizes'), stat(res.violation?'Over':'Within','the 5% size limit'), stat(res.ms<10?res.ms.toFixed(1)+' ms':Math.round(res.ms)+' ms','to partition'));
  }
  async function load(){
    stop(); const id=++loadId; view.classList.add('busy'); compare.replaceChildren();
    try{
      const key=[st.family,st.n,st.seed].join();   // never pair a partition with another graph
      const g=G&&G.key===key?G:{...await api('graph',query(st.method)),key};
      const r=await api('partition',query(st.method)); if(id!==loadId)return;
      G=g; res=r; placed=G.n; rep.max=G.n;
      note.textContent=`A freshly generated graph with ${G.n} nodes and ${G.edges.length} edges, not one of the saved test graphs. It is partitioned now, on this laptop.`;
      draw();
    }catch(e){fail(view,e)} finally{view.classList.remove('busy')}
  }
  async function compareAll(){
    if(!G)return; const id=loadId; compare.replaceChildren(h('p',{text:'Partitioning with every method…'}));
    try{
      const out=[]; for(const m of methods) out.push([m,await api('partition',query(m))]);
      if(id!==loadId)return;
      const best=Math.min(...out.filter(x=>!x[1].violation).map(x=>x[1].cut_ratio));
      out.sort((a,b)=>a[1].violation-b[1].violation||a[1].cut_ratio-b[1].cut_ratio);
      compare.replaceChildren(...out.map(([m,r])=>h('figure',{},graphSvg(G,r.assign,{r:Math.max(4,70/Math.sqrt(G.n))}),
        h('figcaption',{},h('b',{text:P3M[m]+(r.cut_ratio===best&&!r.violation?', lowest cut':'')}),`${(r.cut_ratio*100).toFixed(1)}% cut, ${r.violation?'breaks the size limit':'within limit'}`))));
    }catch(e){fail(compare,e)}
  }

  /* saved results */
  let setting='id', fam='all', chartBox=h('div'), tableBox=h('div');
  const parse=v=>{const m=String(v).match(/[\d.]+/g); return {v:+m[0],sd:m[1]?+m[1]:0};};
  const FK={sbm:'SBM',ba:'BA',rgg:'RGG'};
  function results(){
    const main=R.main[setting];
    const rows=main.map(m=>{const val=fam==='all'?m['Cut ratio (mean ± std over seeds)']:R.family[setting].find(f=>f.Method===m.Method)[FK[fam]];
      const p=parse(val), ours=/proposed/.test(m.Method), bad=m['Violation rate']>0.01;
      return {name:m.Method.replace(' (METIS stand-in)','').replace('GNN + PPO, no part context (ablation)','GNN + PPO, no context').replace('MLP + PPO (RL, no GNN)','MLP + PPO'),
        value:p.v, err:p.sd, strong:ours, color:bad?'var(--muted)':ours?'var(--s4)':'var(--s1)',
        note:`size limit broken on ${(m['Violation rate']*100).toFixed(0)}% of graphs\n${m['Time/graph (s)']} s per graph`};}).sort((a,b)=>a.value-b.value);
    chartBox.replaceChildren(barChart(rows,{w:900}), legend([['var(--s4)','Proposed method'],['var(--s1)','Other methods within the size limit'],['var(--muted)','Breaks the size limit']]));
    tableBox.replaceChildren(table(Object.keys(main[0]),main.map(Object.values),{hl:r=>/proposed/.test(r[0])}));
  }
  const curveSeries=[['gnn_ppo','GNN + PPO','var(--s4)'],['mlp_ppo','MLP + PPO','var(--s2)'],['gnn_ppo_noctx','No part context','var(--s3)']].filter(([k])=>R.curves[k]).map(([k,n,c])=>{
    const seeds=Object.values(R.curves[k]), len=Math.min(...seeds.map(x=>x.length));
    return {name:n,color:c,pts:Array.from({length:len},(_,i)=>{const ys=seeds.map(x=>x[i][1]), mean=ys.reduce((a,b)=>a+b,0)/ys.length;
      return [seeds[0][i][0], mean, Math.sqrt(ys.reduce((a,b)=>a+(b-mean)**2,0)/ys.length)];})};
  });
  const betaPts=R.beta.map(r=>({beta:r.beta, cut:parse(r['Cut ratio']).v, imb:parse(r['Imbalance']).v}));

  /* methods across graph sizes, and quality against speed */
  const PICK=[['Greedy (LDG)','Greedy','var(--muted)'],['KL bisection (METIS stand-in)','KL bisection','var(--s1)'],['Spectral + repair','Spectral + repair','#c64d86'],
    ['GNN, no RL + repair','GNN, no RL','var(--s3)'],['MLP + PPO (RL, no GNN)','MLP + PPO','var(--s2)'],['GNN + PPO (proposed)','GNN + PPO (ours)','var(--s4)']];
  const cell=(set,method)=>R.main[set].find(r=>r.Method===method);
  const sizeSeries=PICK.map(([m,name,color])=>({name,color,pts:['id','n200','n500'].map((set,i)=>[i,parse(cell(set,m)['Cut ratio (mean ± std over seeds)']).v])}));
  const speed=PICK.map(([m,name,color])=>({name,color,strong:/ours/.test(name),x:Math.max(+cell('id',m)['Time/graph (s)'],1e-4),y:parse(cell('id',m)['Cut ratio (mean ± std over seeds)']).v}));
  const pickFig=n=>R.figures.filter(f=>f===n).map(f=>[f,niceName(f)]);

  root.replaceChildren(
    h('h1',{text:'RL beats greedy, but not spectral, KL or the supervised GNN.'}),
    h('p',{class:'lede',text:'Split a graph into 4 balanced parts while cutting as few edges as possible. A GraphSAGE encoder and masked PPO place one node at a time, in breadth-first order.'}),
    h('div',{class:'stats'}, stat('0.354','GNN + PPO cut ratio on test graphs, 5 seeds'), stat('0.470','greedy'), stat('0.315','KL bisection and spectral'), stat('p = 0.88','GNN against MLP encoder: no measurable gain')),
    jumps([['p3-demo','Partition a graph'],['p3-compare','Compare methods'],['p3-graphs','Key graphs']]),
    h('div',{class:'work',id:'p3-demo'},
      h('div',{class:'card'},
        h('div',{class:'bar'},
          seg([['sbm','Communities (SBM)'],['ba','Hubs (BA)'],['rgg','Geometric (RGG)']],st.family,v=>{st.family=v;load()},'Graph family'),
          slider('Nodes',30,300,10,st.n,v=>{st.n=v;load()}), slider('Graph seed',0,99,1,st.seed,v=>{st.seed=v;load()})),
        view, h('div',{class:'bar',style:'margin:12px 0 0'},bPlay,rep,repOut)),
      h('div',{},
        h('div',{class:'card'},h('h2',{text:'Method'}),
          h('div',{class:'bar'},select('',methods.map(m=>[m,P3M[m]]),st.method,v=>{st.method=v;load()}),
            R.learned?select('Training seed',[0,1,2,3,4].map(i=>[i,i]),0,v=>{st.run=+v;load()}):null),
          facts, note, R.learned?null:h('p',{class:'err',text:'Trained models are off. They need torch, torch_geometric and the checkpoints/ folder. Classical methods still run live.'})),
        h('div',{class:'card'},h('h2',{text:'Reading it'}),h('p',{text:'Red edges cross between parts and are the cost. The replay shows the order in which the policy sees nodes. Spectral without repair can cut less, but only by breaking the size limit.'}),
          h('button',{type:'button',class:'primary',text:'Compare every method on this graph',onclick:compareAll})))),
    h('div',{class:'card'},h('h2',{text:'Side by side'}),h('p',{text:'Uses the graph above. Press the compare button.'}),compare),
    h('div',{class:'card',id:'p3-compare'},h('h2',{text:'Saved test results'}),h('p',{text:'Cut ratio, lower is better. 50 graphs per family and setting.'}),
      h('div',{class:'bar'},seg([['id','50 to 100 nodes (training range)'],['n200','Unseen size 200'],['n500','Unseen size 500']],setting,v=>{setting=v;results()},'Graph size'),
        seg([['all','All families'],['sbm','SBM'],['ba','BA'],['rgg','RGG']],fam,v=>{fam=v;results()},'Family')),
      chartBox, h('details',{},h('summary',{text:'Show the full table'}),tableBox)),
    h('div',{class:'grid'},
      h('div',{class:'card'},h('h2',{text:'Does it hold on larger graphs?'}),h('p',{text:'Cut ratio on the training range and on unseen sizes. The order of the methods stays about the same.'}),
        lineChart(sizeSeries,{hgt:340,xlab:'graph size',ylab:'cut ratio',ymin:.2,ymax:.5,xticks:[0,1,2],xfmt:i=>['50 to 100','200','500'][i]}),legend(sizeSeries.map(x=>[x.color,x.name]))),
      h('div',{class:'card'},h('h2',{text:'Quality against speed'}),h('p',{text:'50 to 100 nodes. Lower and further left is better. The RL policies are slower than the classical methods.'}),
        scatterChart(speed,{w:640,hgt:370,xlab:'time per graph (log scale)',ylab:'cut ratio'}))),
    h('div',{class:'card',id:'p3-graphs'},h('h2',{text:'Key graphs'}),h('p',{text:'From the saved run. Click to enlarge.'}),
      keyFigures(['fig_main_cut.png','fig_learning_curves.png','fig_pareto.png','fig_size_generalisation.png'].flatMap(pickFig))),
    h('div',{class:'grid'},
      h('div',{class:'card'},h('h2',{text:'Training'}),h('p',{text:'Validation cut ratio, mean of 5 seeds with one standard deviation.'}),
        lineChart(curveSeries,{xlab:'environment steps',ylab:'validation cut ratio',xfmt:v=>Math.round(v/1000)+'k'}), legend(curveSeries.map(x=>[x.color,x.name]))),
      h('div',{class:'card'},h('h2',{text:'Cut against balance'}),h('p',{text:'Raising the imbalance weight beta trades a higher cut for more even parts (3 seeds).'}),
        lineChart([{name:'cut ratio',color:'var(--s1)',pts:betaPts.map((r,i)=>[i,r.cut])},{name:'imbalance',color:'var(--s2)',pts:betaPts.map((r,i)=>[i,r.imb])}],
          {xlab:'beta',ylab:'ratio',ymin:0,xticks:betaPts.map((_,i)=>i),xfmt:i=>String(betaPts[i].beta)}), legend([['var(--s1)','Cut ratio'],['var(--s2)','Imbalance']]))),
    h('div',{class:'card'},h('h2',{text:'Saved figures'}),figures(R.figures.map(f=>[f,niceName(f)])))
  );
  results(); await load();
}
