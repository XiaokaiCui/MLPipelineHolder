"""Self-contained HTML/SVG renderer for a source-only pipeline graph."""

from __future__ import annotations

import html
import json
from typing import Any


_STYLE = """
:root{color-scheme:light;--page:#FBFAF8;--paper:#FFFFFF;--ink:#1F2733;--muted:#65717D;--border:#D7D9DD;--line:#65717D;
--out:#EAF3DE;--out-line:#3B6D11;--cfg:#FAEEDA;--cfg-line:#854F0B;--const:#E6EAF3;--const-line:#4B5B80;
--def:#FADED3;--def-line:#B45532;--arg:#FBEAF0;--arg-line:#993556;--fn:#B5D4F4;--fn-line:#185FA5;
--expr:#9FE1CB;--expr-line:#0F6E56;--atom:#CECBF6;--atom-line:#534AB7;--child:#F1EFE9;--child-line:#87847C;
--ok:#EAF3DE;--bad:#FCEBEB;--unknown:#FFF1CC}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#171A20;--paper:#202630;--ink:#E8EDF4;--muted:#A6B0BB;--border:#434B57;--line:#8E9BAA;
--out:#24451C;--out-line:#97C459;--cfg:#593F18;--cfg-line:#EFC46D;--const:#303C55;--const-line:#9AA8CC;
--def:#5B2B20;--def-line:#EAA083;--arg:#5B253E;--arg-line:#ED93B1;--fn:#213F66;--fn-line:#85B7EB;
--expr:#164E41;--expr-line:#5DCAA5;--atom:#383267;--atom-line:#AFA9EC;--child:#282C34;--child-line:#959CA5;
--ok:#1C3A23;--bad:#50292C;--unknown:#55421F}}
.mlp-graph{position:relative;font:14px/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--ink);background:var(--page);padding:22px;max-width:1320px;margin:auto}
.mlp-graph *{box-sizing:border-box}.mlp-graph h2{font-size:24px;margin:0 0 6px}.mlp-graph p{margin:0 0 14px;color:var(--muted)}
.mlp-graph .panel{background:var(--paper);border:1px solid var(--border);border-radius:14px;overflow:hidden}
.mlp-graph .toolbar{display:flex;gap:9px;align-items:center;flex-wrap:wrap;padding:12px 16px;border-bottom:1px solid var(--border)}
.mlp-graph button{font:inherit;color:var(--ink);background:var(--paper);border:1px solid var(--border);border-radius:7px;padding:6px 11px;cursor:pointer}
.mlp-graph button:disabled{opacity:.45;cursor:default}.mlp-graph button:focus-visible,.mlp-graph [tabindex]:focus-visible{outline:3px solid var(--fn-line);outline-offset:2px}
.mlp-graph .indicator{font-weight:650}.mlp-graph .note{padding:10px 16px;border-bottom:1px solid var(--border);color:var(--muted);font-size:12px}.mlp-graph .note.warn{background:var(--unknown);color:var(--ink)}
.mlp-graph .legend{display:flex;flex-wrap:wrap;gap:9px 14px;padding:10px 16px;border-bottom:1px solid var(--border);font-size:11px;color:var(--muted)}
.mlp-graph .legend span{display:inline-flex;align-items:center;gap:5px}.mlp-graph .legend i{width:12px;height:12px;border:1px solid;border-radius:3px}
.mlp-graph .location{padding:9px 16px;font-weight:650}.mlp-graph .description{margin:0;padding:0 16px 12px;white-space:pre-wrap;overflow-wrap:anywhere;color:var(--ink)}.mlp-graph .description[hidden]{display:none}.mlp-graph .viewport{overflow:hidden;padding:4px 8px 10px}
.mlp-graph svg{display:block;width:100%;height:220px;touch-action:none;user-select:none;cursor:grab}.mlp-graph svg.dragging{cursor:grabbing}.mlp-graph .edge{fill:none;stroke:var(--line);stroke-width:1.2;opacity:.7;pointer-events:none}
.mlp-graph .axis{font-size:11px;font-weight:700;fill:var(--muted);letter-spacing:.05em;text-anchor:middle;pointer-events:none}
.mlp-graph .object-label{font-size:12px;font-weight:600;fill:var(--ink);text-anchor:middle;dominant-baseline:middle;pointer-events:none}
.mlp-graph .caption{font-size:12px;font-weight:700;fill:var(--ink);text-anchor:middle}.mlp-graph .overflow{font-size:12px;fill:var(--muted);text-anchor:middle}
.mlp-graph .clickable{cursor:pointer}.mlp-graph .clickable:hover circle{stroke-width:3}.mlp-graph .footer{padding:12px 16px;border-top:1px solid var(--border);font-size:12px;color:var(--muted)}
.mlp-graph .static-fallback{padding:15px;border-top:1px solid var(--border)}.mlp-graph .static-fallback h3{font-size:14px;margin:0 0 7px}
.mlp-graph .static-fallback li{margin:3px 0;overflow-wrap:anywhere}.mlp-graph .static-description{white-space:pre-wrap;overflow-wrap:anywhere;color:var(--ink)}
.mlp-graph .tip{position:absolute;z-index:9999;display:none;max-width:360px;min-width:230px;padding:12px 14px;border:1px solid var(--border);border-radius:9px;background:var(--paper);box-shadow:0 8px 25px #0003;pointer-events:none;font-size:12px}
.mlp-graph .tip.match{background:var(--ok)}.mlp-graph .tip.mismatch,.mlp-graph .tip.unavailable{background:var(--bad)}.mlp-graph .tip.unknown{background:var(--unknown)}
.mlp-graph .tip strong{display:block;font-size:13px;margin-bottom:6px;overflow-wrap:anywhere}.mlp-graph .tip div{border-top:1px solid var(--border);padding:3px 0;overflow-wrap:anywhere}
@media(max-width:680px){.mlp-graph{padding:14px}.mlp-graph h2{font-size:21px}}
"""

_SCRIPT = r"""
(() => {
'use strict';
const host=document.currentScript.closest('.mlp-graph'), model=JSON.parse(host.querySelector('script[type="application/json"]').textContent);
const svg=host.querySelector('svg'), tip=host.querySelector('.tip'), back=host.querySelector('.back'), prev=host.querySelector('.prev'), next=host.querySelector('.next');
const previousNode=host.querySelector('.prev-node'), nextNode=host.querySelector('.next-node');
const indicator=host.querySelector('.indicator'), nodePosition=host.querySelector('.node-position'), location=host.querySelector('.location'), description=host.querySelector('.description'), limits=model.limits;
const traversal=model.navigation||model.nodes.map(node=>node.id);
const timestamp=host.querySelector('.timestamp');timestamp.textContent='Snapshot: '+new Date(model.generated_at).toLocaleString();
if(!model.runtime_strict_mode){const banner=host.querySelector('.note');banner.classList.add('warn');banner.textContent='Designed connections use strict-mode registration rules. Actual sources preview the current non-strict pipeline state; gates are not evaluated.'}
const nodes=new Map(model.nodes.map(node=>[node.id,node]));
const producers=new Map(model.nodes.map(node=>[node.pipeline.split('/').at(-1)+'/'+node.name,node.id]));
let selected={...model.focus},history=[];
const NS='http://www.w3.org/2000/svg', W=1480, XP=110, XI=325, XC=625, XO=925, XS=1250;
const SPACING=50, CIRCLE_SPACING=82, CIRCLE_R=30, FUNCTION_RX=78, FUNCTION_RY=32;
let view={x:0,y:0,width:W,height:720}, dragging=null, focusY=360;
function setView(){svg.setAttribute('viewBox',`${view.x} ${view.y} ${view.width} ${view.height}`)}
function resetView(){view={x:0,y:0,width:W,height:W*svg.clientHeight/svg.clientWidth};view.y=Math.max(0,focusY-view.height/2);setView()}
const palette={output:['--out','--out-line'],config:['--cfg','--cfg-line'],constant:['--const','--const-line'],default:['--def','--def-line'],helper:['--arg','--arg-line'],
 literal:['--arg','--arg-line'],empty:['--arg','--arg-line'],logger:['--arg','--arg-line'],block:['--fn','--fn-line'],function:['--fn','--fn-line'],expression:['--expr','--expr-line'],atom:['--atom','--atom-line'],child:['--child','--child-line']};
function make(tag,attrs={},parent=svg){const el=document.createElementNS(NS,tag);for(const [key,value] of Object.entries(attrs))el.setAttribute(key,String(value));parent.appendChild(el);return el}
function label(text,x,y,cls,parent=svg){const el=make('text',{x,y,class:cls},parent);el.textContent=String(text);return el}
function short(text,n=21){text=String(text);return text.length<=n?text:text.slice(0,n-1)+'…'}
function tooltip(element,title,rows,status=''){const show=(x,y)=>{tip.replaceChildren();const header=document.createElement('strong');header.textContent=title;tip.append(header);for(const [key,value] of rows){const row=document.createElement('div');row.textContent=key+': '+String(value);tip.append(row)}tip.className='tip '+status;tip.style.display='block';
 const rect=host.getBoundingClientRect(),scaleX=rect.width/host.offsetWidth,scaleY=rect.height/host.offsetHeight;
 const left=Math.max(0,Math.min(x,innerWidth-tip.offsetWidth*scaleX));
 const top=Math.max(0,Math.min(y,innerHeight-tip.offsetHeight*scaleY));
 tip.style.left=(left-rect.left)/scaleX+'px';tip.style.top=(top-rect.top)/scaleY+'px'};
 element.addEventListener('pointerenter',e=>show(e.clientX,e.clientY));element.addEventListener('pointermove',e=>show(e.clientX,e.clientY));element.addEventListener('pointerleave',()=>tip.style.display='none');
 element.addEventListener('focus',()=>{if(element.matches(':hover'))return;const rect=element.getBoundingClientRect();show(rect.x+rect.width/2,rect.y+rect.height/2)});element.addEventListener('blur',()=>tip.style.display='none')}
function go(nodeId,index=0,descend=false){let node=nodes.get(nodeId);if(!node)return;
 while(descend&&node.kind==='child'&&node.children.length){nodeId=node.children[0];node=nodes.get(nodeId);index=0}
 if(nodeId===selected.node_id&&index===selected.registration_index)return;history.push({...selected});selected={node_id:nodeId,registration_index:index};tip.style.display='none';render()}
function bubble(nodeId,x,y,index=0){const node=nodes.get(nodeId);if(!node)return;const color=palette[node.kind]||palette.block;
 const target=node.registrations[index];
 const group=make('g',{tabindex:0,role:'button','aria-label':`Focus on ${target?.name||node.name} in ${node.pipeline}/${node.name}`,'class':'clickable'});
 make('circle',{cx:x,cy:y,r:CIRCLE_R,fill:`var(${color[0]})`,stroke:`var(${color[1]})`,'stroke-width':1.5,'stroke-dasharray':node.kind==='child'?'5 4':''},group);
 label(short(target?.name||node.name,20),x,y+47,'caption',group);
 tooltip(group,target?.name||node.name,[['Function',target?.name||'—'],['Node',node.name],['Pipeline',node.pipeline],['Priority',node.priority],['Priority group',node.priority_group],['Kind',node.kind],['Internal block',node.internal_block||'—'],['Ignored self-outputs',(node.excluded_self_outputs||[]).join(', ')||'none'],['Description',node.description||'—'],['Gate',node.gate?node.gate.name+' (not evaluated)':'none']]);
 group.addEventListener('click',()=>go(nodeId,index,true));group.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go(nodeId,index,true)}})}
function producerId(address){return address?producers.get(address.pipeline+'/'+address.node)||null:null}
function producerIndex(id,name){return nodes.get(id)?.registrations.findIndex(r=>r.outputs.some(o=>o.name===name))??-1}
function edge(x1,y1,x2,y2){make('path',{d:`M${x1} ${y1} L${x2} ${y2}`,class:'edge'})}
function rect(text,x,y,color,rows,status='',isInput=false,produced=true){const [fill,stroke]=produced?(palette[color]||palette.helper):['--child','--child-line'];
 const group=make('g',{tabindex:0,role:'img','aria-label':`${text}; ${rows.map(r=>r.join(': ')).join('; ')}`});
 make('rect',{x:x-78,y:y-14,width:156,height:28,rx:6,fill:`var(${fill})`,stroke:`var(${stroke})`,'stroke-dasharray':produced?'':'5 4','stroke-width':1.4},group);
 label(short(text),x,y,'object-label',group);
 if(isInput&&status!=='match'){make('circle',{cx:x+78,cy:y-14,r:5,fill:status==='unknown'?'#DBA331':'#E24B4A'},group)}
 tooltip(group,text,rows,status);group.addEventListener('pointerdown',()=>group.focus())}
function render(){host.querySelector('.static-fallback').hidden=true;svg.replaceChildren();const node=nodes.get(selected.node_id);
 if(!node){location.textContent='No registered nodes';description.hidden=true;indicator.textContent=nodePosition.textContent='';back.disabled=true;previousNode.disabled=nextNode.disabled=true;prev.hidden=next.hidden=true;svg.style.height='220px';resetView();return}
 description.textContent=node.description||'';description.hidden=!node.description;
 const registration=node.registrations[selected.registration_index], inputs=(registration?.inputs||[]).slice(0,limits.inputs), outputs=(registration?.outputs||[]).slice(0,limits.outputs);
 const y0=90,inputRows=[],outputRows=[],inputProducers=inputs.map(item=>producerId(item.designed.address));
 inputs.forEach((item,i)=>inputRows.push(i?inputRows[i-1]+(inputProducers[i-1]&&inputProducers[i]?CIRCLE_SPACING:SPACING):y0));
 let lastConsumerY=y0;
 outputs.forEach((item,i)=>{const previous=outputs[i-1],count=Math.min(item.consumers.length,limits.consumers);
  const y=i?lastConsumerY+(previous.consumers.length&&item.consumers.length?CIRCLE_SPACING:SPACING):y0;
  outputRows.push(y);lastConsumerY=y+Math.max(0,count-1)*CIRCLE_SPACING;
  if(item.consumers.length>limits.consumers)lastConsumerY=y+count*CIRCLE_SPACING});
 const center=(y0+Math.max(inputRows.at(-1)??y0,outputRows.at(-1)??y0))/2;
 for(const [title,x] of [['PRODUCER',XP],['INPUT',XI],['FUNCTION',XC],['OUTPUT',XO],['CONSUMERS',XS]])label(title,x,28,'axis');
 inputs.forEach((item,i)=>{const y=inputRows[i],src=item.designed,actual=item.actual;
 if(src.address){const id=inputProducers[i];if(id){edge(XP+CIRCLE_R,y,XI-78,y);const index=producerIndex(id,src.address.output);bubble(id,XP,y,index<0?0:index)}}
 edge(XI+78,y,XC-FUNCTION_RX,center);
 const defaultInput=item.default_value!==null&&item.default_value!==undefined;
 const rows=defaultInput?[['Default value',item.default_value],['Strict mode',item.default_comparison['Strict mode'].label],['Non-strict mode',item.default_comparison['Non-strict mode'].label],['Indicator',item.comparison==='mismatch'?'Strict and non-strict sources differ':'Strict and non-strict sources agree']]:
      [['Designed source',src.label],['Actual source',actual.label],['Indicator',item.comparison==='mismatch'?'Designed and Actual sources differ':item.comparison==='unavailable'?'Actual source unavailable':item.comparison]];
 rect(defaultInput?item.argument+' = '+item.default_value:item.argument+' ← '+(item.name??'None'),XI,y,
      item.kind==='helper'||item.kind==='variadic'?'helper':src.kind,rows,item.comparison,true)});
 outputs.forEach((item,i)=>{const y=outputRows[i];edge(XC+FUNCTION_RX,center,XO-78,y);
 rect(item.name,XO,y,'output',[['Address',Object.values(item.address).join('.')],['Produced',item.produced?'Yes':'Not yet'],['Registered consumers',item.consumers.length]],'',false,item.produced);
 item.consumers.slice(0,limits.consumers).forEach((consumer,j)=>{const cy=y+j*CIRCLE_SPACING;edge(XO+78,y,XS-CIRCLE_R,cy);bubble(consumer.node_id,XS,cy,consumer.registration_index)});
 if(item.consumers.length>limits.consumers)label('+'+(item.consumers.length-limits.consumers)+' not shown',XS,y+limits.consumers*CIRCLE_SPACING,'overflow')});
 const currentColor=palette[node.kind]||palette.block;
 const focusGroup=make('g',{tabindex:0,role:'img','aria-label':`Current function ${registration?.name||node.name} in ${node.pipeline}/${node.name}`});
 make('ellipse',{cx:XC,cy:center,rx:FUNCTION_RX,ry:FUNCTION_RY,fill:`var(${currentColor[0]})`,stroke:`var(${currentColor[1]})`,'stroke-width':2},focusGroup);
 label(short(registration?.name||node.name,19),XC,center,'object-label',focusGroup);
 tooltip(focusGroup,registration?.name||node.name,[['Function',registration?.name||'—'],['Node',node.name],['Pipeline',node.pipeline],['Priority',node.priority],['Internal block',node.internal_block||'—'],['Ignored self-outputs',(node.excluded_self_outputs||[]).join(', ')||'none'],['Description',node.description||'—']]);
 if((registration?.inputs.length||0)>limits.inputs)label('+'+(registration.inputs.length-limits.inputs)+' not shown',XI,(inputRows.at(-1)??y0)+40,'overflow');
 if((registration?.outputs.length||0)>limits.outputs)label('+'+(registration.outputs.length-limits.outputs)+' not shown',XO,(outputRows.at(-1)??y0)+40,'overflow');
 const contentBottom=Math.max((inputRows.at(-1)??y0)+((registration?.inputs.length||0)>limits.inputs?45:14),
  lastConsumerY+(outputs.some(item=>item.consumers.length)?55:14),
  (inputRows.at(-1)??y0)+(inputProducers.at(-1)?55:14),
  (outputRows.at(-1)??y0)+((registration?.outputs.length||0)>limits.outputs?45:14),center+FUNCTION_RY)+35;
 svg.style.height=Math.min(720,Math.max(220,contentBottom*svg.clientWidth/W))+'px';
 focusY=center;resetView();
 const multi=node.kind==='block'&&node.registrations.length>1;prev.hidden=next.hidden=!multi;prev.disabled=!multi||selected.registration_index===0;
 next.disabled=!multi||selected.registration_index===node.registrations.length-1;back.disabled=!history.length;
 const position=traversal.indexOf(node.id);previousNode.disabled=position<=0;nextNode.disabled=position<0||position>=traversal.length-1;
 nodePosition.textContent=`Node ${position+1}/${traversal.length}`;
 indicator.textContent=(registration?.name||node.name)+(multi?` (${selected.registration_index+1}/${node.registrations.length})`:'');
 location.textContent=node.pipeline+' / '+node.name+(node.gate?' · gate configured (not evaluated)':'');}
back.addEventListener('click',()=>{if(history.length){selected=history.pop();tip.style.display='none';render()}});
prev.addEventListener('click',()=>{if(selected.registration_index>0){selected={...selected,registration_index:selected.registration_index-1};render()}});
next.addEventListener('click',()=>{const node=nodes.get(selected.node_id);if(node&&selected.registration_index<node.registrations.length-1){selected={...selected,registration_index:selected.registration_index+1};render()}});
previousNode.addEventListener('click',()=>{const index=traversal.indexOf(selected.node_id);if(index>0)go(traversal[index-1])});
nextNode.addEventListener('click',()=>{const index=traversal.indexOf(selected.node_id);if(index>=0&&index<traversal.length-1)go(traversal[index+1])});
host.querySelector('.reset-view').addEventListener('click',()=>resetView());
svg.addEventListener('pointerdown',e=>{if(e.target!==svg||e.button!==0)return;dragging={id:e.pointerId,x:e.clientX,y:e.clientY};svg.classList.add('dragging');tip.style.display='none';e.preventDefault()});
window.addEventListener('pointermove',e=>{if(!dragging||e.pointerId!==dragging.id)return;const rect=svg.getBoundingClientRect();view.x-=(e.clientX-dragging.x)*view.width/rect.width;view.y-=(e.clientY-dragging.y)*view.height/rect.height;dragging.x=e.clientX;dragging.y=e.clientY;setView()});
function stopDrag(e){if(dragging&&e.pointerId===dragging.id){dragging=null;svg.classList.remove('dragging')}}
window.addEventListener('pointerup',stopDrag);window.addEventListener('pointercancel',stopDrag);
svg.addEventListener('wheel',e=>{e.preventDefault();const rect=svg.getBoundingClientRect(),factor=Math.exp(e.deltaY*0.0015);
 const width=Math.max(W*0.35,Math.min(W*4,view.width*factor)),scale=width/view.width;
 const px=(e.clientX-rect.left)/rect.width,py=(e.clientY-rect.top)/rect.height;
 view.x+=(view.width-width)*px;view.y+=(view.height-view.height*scale)*py;view.width=width;view.height*=scale;setView()
},{passive:false});
render();
})();
"""


def _static_fallback(model: dict[str, Any]) -> str:
    """Provide source information when a notebook viewer disables scripts."""
    node = next((item for item in model["nodes"] if item["id"] == model["focus"]["node_id"]), None)
    if node is None:
        return '<section class="static-fallback"><h3>No registered nodes</h3></section>'
    registration = node["registrations"][model["focus"]["registration_index"]] if node["registrations"] else None
    description = (
        '<p class="static-description">' + html.escape(node["description"]) + '</p>'
        if node.get("description") else ''
    )
    if registration is None:
        return '<section class="static-fallback"><h3>No function in this node</h3>' + description + '</section>'
    inputs = "".join(
        "<li>" + html.escape(item["argument"])
        + (" = " + html.escape(item["default_value"]) if item.get("default_value") is not None else "")
        + ": " + html.escape(item["designed"]["label"])
        + " → " + html.escape(item["actual"]["label"]) + "</li>"
        for item in registration["inputs"][: model["limits"]["inputs"]]
    )
    outputs = ", ".join(html.escape(item["name"]) for item in registration["outputs"][: model["limits"]["outputs"]])
    input_overflow = max(0, len(registration["inputs"]) - model["limits"]["inputs"])
    output_overflow = max(0, len(registration["outputs"]) - model["limits"]["outputs"])
    return (
        '<section class="static-fallback"><h3>' + html.escape(registration["name"])
        + ' — static source preview</h3><p>Interactive navigation requires scripts in the viewer.</p>'
        + description + '<ol>' + inputs + '</ol>'
        + (f'<p>+{input_overflow} inputs not shown</p>' if input_overflow else '')
        + '<p>Outputs: ' + outputs + '</p>'
        + (f'<p>+{output_overflow} outputs not shown</p>' if output_overflow else '')
        + '</section>'
    )


def render_graph(model: dict[str, Any]) -> str:
    """Render a standalone document with no CDN, Python calls, or external assets."""
    payload = json.dumps(model, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    title = html.escape(str(model["root"]))
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{title} — pipeline graph</title><style>{_STYLE}</style></head><body>'
        '<main class="mlp-graph"><h2>Interactive pipeline graph</h2>'
        '<p>Registration-led connections with a source-only preview of currently visible inputs.</p>'
        '<div class="panel"><div class="toolbar">'
        '<button class="back" type="button">← Back</button>'
        '<button class="prev-node" type="button">‹ Previous node</button>'
        '<span class="node-position"></span>'
        '<button class="next-node" type="button">Next node ›</button>'
        '<button class="prev" type="button">‹ Previous function</button>'
        '<button class="reset-view" type="button">Reset view</button>'
        '<span class="indicator"></span><span class="timestamp"></span>'
        '<button class="next" type="button">Next function ›</button></div>'
        '<div class="note">Designed source follows registration; Actual source previews node inspection '
        'from current state, conditional on execution. Gates and user code are not run. '
        'Unavailable means the input cannot currently be resolved.</div>'
        '<div class="legend"><span><i style="background:var(--out);color:var(--out-line)"></i>Output</span>'
        '<span><i style="background:var(--cfg);color:var(--cfg-line)"></i>Config</span>'
        '<span><i style="background:var(--const);color:var(--const-line)"></i>Constant</span>'
        '<span><i style="background:var(--def);color:var(--def-line)"></i>Default</span>'
        '<span><i style="background:var(--arg);color:var(--arg-line)"></i>Args / kwargs</span>'
        '<span><i style="background:var(--fn);color:var(--fn-line)"></i>Function</span>'
        '<span><i style="background:var(--expr);color:var(--expr-line)"></i>Expression</span>'
        '<span><i style="background:var(--atom);color:var(--atom-line)"></i>Atom</span>'
        '<span><i style="background:#E24B4A;color:#E24B4A;border-radius:50%"></i>Red dot: sources differ or unavailable</span>'
        '<span><i style="background:#DBA331;color:#DBA331;border-radius:50%"></i>Amber dot: uncertain source</span></div>'
        '<div class="location"></div><div class="description" hidden></div><div class="viewport"><svg role="group" '
        'aria-label="Interactive pipeline graph. Use Tab and Enter to navigate nodes."></svg></div>'
        '<div class="footer">Previous/Next node follows root run_all registration order (including potential gate alternatives) · Drag blank graph space to pan · Scroll over graph to zoom · Reset view to recenter · '
        'Read-only · 32 inputs/outputs and 16 consumers per output shown</div>'
        f'{_static_fallback(model)}</div><div class="tip" role="tooltip"></div>'
        f'<script type="application/json">{payload}</script><script>{_SCRIPT}</script>'
        '</main></body></html>'
    )


class PipelineGraphView:
    """A standalone, precomputed graph with Jupyter's HTML display hook."""

    def __init__(self, model: dict[str, Any]) -> None:
        self._html = render_graph(model)

    def _repr_html_(self) -> str:
        return self._html

    def __str__(self) -> str:
        return self._html
