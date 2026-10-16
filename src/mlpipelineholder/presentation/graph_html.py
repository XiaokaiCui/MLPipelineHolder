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
.mlp-graph{font:14px/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--ink);background:var(--page);padding:22px;max-width:1320px;margin:auto}
.mlp-graph *{box-sizing:border-box}.mlp-graph h2{font-size:24px;margin:0 0 6px}.mlp-graph p{margin:0 0 14px;color:var(--muted)}
.mlp-graph .panel{background:var(--paper);border:1px solid var(--border);border-radius:14px;overflow:hidden}
.mlp-graph .toolbar{display:flex;gap:9px;align-items:center;flex-wrap:wrap;padding:12px 16px;border-bottom:1px solid var(--border)}
.mlp-graph button{font:inherit;color:var(--ink);background:var(--paper);border:1px solid var(--border);border-radius:7px;padding:6px 11px;cursor:pointer}
.mlp-graph button:disabled{opacity:.45;cursor:default}.mlp-graph button:focus-visible,.mlp-graph [tabindex]:focus-visible{outline:3px solid var(--fn-line);outline-offset:2px}
.mlp-graph .indicator{font-weight:650}.mlp-graph .note{padding:10px 16px;border-bottom:1px solid var(--border);color:var(--muted);font-size:12px}.mlp-graph .note.warn{background:var(--unknown);color:var(--ink)}
.mlp-graph .legend{display:flex;flex-wrap:wrap;gap:9px 14px;padding:10px 16px;border-bottom:1px solid var(--border);font-size:11px;color:var(--muted)}
.mlp-graph .legend span{display:inline-flex;align-items:center;gap:5px}.mlp-graph .legend i{width:12px;height:12px;border:1px solid;border-radius:3px}
.mlp-graph .location{padding:9px 16px;font-weight:650}.mlp-graph .viewport{overflow:auto;max-height:1050px;padding:4px 8px 10px}
.mlp-graph svg{display:block;width:1120px;min-width:1120px;height:auto}.mlp-graph .edge{fill:none;stroke:var(--line);stroke-width:1.2;opacity:.7}
.mlp-graph .axis{font-size:11px;font-weight:700;fill:var(--muted);letter-spacing:.05em;text-anchor:middle}
.mlp-graph .object-label{font-size:12px;font-weight:600;fill:var(--ink);text-anchor:middle;dominant-baseline:middle;pointer-events:none}
.mlp-graph .bubble-label{font-size:11px;font-weight:700;fill:var(--ink);text-anchor:middle;dominant-baseline:middle;pointer-events:none}
.mlp-graph .caption{font-size:12px;font-weight:700;fill:var(--ink);text-anchor:middle}.mlp-graph .overflow{font-size:12px;fill:var(--muted);text-anchor:middle}
.mlp-graph .clickable{cursor:pointer}.mlp-graph .clickable:hover circle{stroke-width:3}.mlp-graph .footer{padding:12px 16px;border-top:1px solid var(--border);font-size:12px;color:var(--muted)}
.mlp-graph .static-fallback{padding:15px;border-top:1px solid var(--border)}.mlp-graph .static-fallback h3{font-size:14px;margin:0 0 7px}
.mlp-graph .static-fallback li{margin:3px 0;overflow-wrap:anywhere}
.mlp-graph .tip{position:fixed;z-index:9999;display:none;max-width:360px;min-width:230px;padding:12px 14px;border:1px solid var(--border);border-radius:9px;background:var(--paper);box-shadow:0 8px 25px #0003;pointer-events:none;font-size:12px}
.mlp-graph .tip.match{background:var(--ok)}.mlp-graph .tip.mismatch,.mlp-graph .tip.unavailable{background:var(--bad)}.mlp-graph .tip.unknown{background:var(--unknown)}
.mlp-graph .tip strong{display:block;font-size:13px;margin-bottom:6px;overflow-wrap:anywhere}.mlp-graph .tip div{border-top:1px solid var(--border);padding:3px 0;overflow-wrap:anywhere}
@media(max-width:680px){.mlp-graph{padding:14px}.mlp-graph h2{font-size:21px}}
"""

_SCRIPT = r"""
(() => {
'use strict';
const host=document.currentScript.closest('.mlp-graph'), model=JSON.parse(host.querySelector('script[type="application/json"]').textContent);
const svg=host.querySelector('svg'), tip=host.querySelector('.tip'), back=host.querySelector('.back'), prev=host.querySelector('.prev'), next=host.querySelector('.next');
const indicator=host.querySelector('.indicator'), location=host.querySelector('.location'), limits=model.limits;
const timestamp=host.querySelector('.timestamp');timestamp.textContent='Snapshot: '+new Date(model.generated_at).toLocaleString();
if(!model.runtime_strict_mode){const banner=host.querySelector('.note');banner.classList.add('warn');banner.textContent='Designed connections use strict-mode registration rules. Actual sources preview the current non-strict pipeline state; gates are not evaluated.'}
const nodes=new Map(model.nodes.map(node=>[node.id,node]));
const producers=new Map(model.nodes.map(node=>[node.pipeline.split('/').at(-1)+'/'+node.name,node.id]));
let selected={...model.focus},history=[];
const NS='http://www.w3.org/2000/svg', W=1120, XP=92, XI=305, XC=568, XO=806, XS=895, ROW=54;
const palette={output:['--out','--out-line'],config:['--cfg','--cfg-line'],constant:['--const','--const-line'],default:['--def','--def-line'],helper:['--arg','--arg-line'],
 literal:['--arg','--arg-line'],empty:['--arg','--arg-line'],logger:['--arg','--arg-line'],block:['--fn','--fn-line'],function:['--fn','--fn-line'],expression:['--expr','--expr-line'],atom:['--atom','--atom-line'],child:['--child','--child-line']};
function make(tag,attrs={},parent=svg){const el=document.createElementNS(NS,tag);for(const [key,value] of Object.entries(attrs))el.setAttribute(key,String(value));parent.appendChild(el);return el}
function label(text,x,y,cls,parent=svg){const el=make('text',{x,y,class:cls},parent);el.textContent=String(text);return el}
function short(text,n=21){text=String(text);return text.length<=n?text:text.slice(0,n-1)+'…'}
function tooltip(element,title,rows,status=''){const show=(x,y)=>{tip.replaceChildren();const header=document.createElement('strong');header.textContent=title;tip.append(header);for(const [key,value] of rows){const row=document.createElement('div');row.textContent=key+': '+String(value);tip.append(row)}tip.className='tip '+status;tip.style.display='block';
 const width=tip.offsetWidth,height=tip.offsetHeight;tip.style.left=Math.max(8,Math.min(x+12,innerWidth-width-8))+'px';tip.style.top=Math.max(8,Math.min(y+12,innerHeight-height-8))+'px'};
 element.addEventListener('pointerenter',e=>show(e.clientX,e.clientY));element.addEventListener('pointermove',e=>show(e.clientX,e.clientY));element.addEventListener('pointerleave',()=>tip.style.display='none');
 element.addEventListener('focus',()=>{const rect=element.getBoundingClientRect();show(rect.x+rect.width/2,rect.y+rect.height/2)});element.addEventListener('blur',()=>tip.style.display='none')}
function go(nodeId,index=0){let node=nodes.get(nodeId);if(!node)return;if(node.kind==='child'){nodeId=node.children[0]||node.id;node=nodes.get(nodeId);index=0}
 if(nodeId===selected.node_id&&index===selected.registration_index)return;history.push({...selected});selected={node_id:nodeId,registration_index:index};tip.style.display='none';render()}
function bubble(nodeId,x,y,r=18,index=0){const node=nodes.get(nodeId);if(!node)return;const color=palette[node.kind]||palette.block;
 const target=node.registrations[index];
 const group=make('g',{tabindex:0,role:'button','aria-label':`Focus on ${target?.name||node.name} in ${node.pipeline}/${node.name}`,'class':'clickable'});
 make('circle',{cx:x,cy:y,r,fill:`var(${color[0]})`,stroke:`var(${color[1]})`,'stroke-width':1.5,'stroke-dasharray':node.kind==='child'?'5 4':''},group);
 if(r>10)label(short(node.name,r>25?9:6),x,y,'bubble-label',group);
 tooltip(group,target?.name||node.name,[['Function',target?.name||'—'],['Node',node.name],['Pipeline',node.pipeline],['Priority',node.priority],['Priority group',node.priority_group],['Kind',node.kind],['Internal block',node.internal_block||'—'],['Gate',node.gate?node.gate.name+' (not evaluated)':'none']]);
 group.addEventListener('click',()=>go(nodeId,index));group.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go(nodeId,index)}})}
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
 if(!node){location.textContent='No registered nodes';indicator.textContent='';back.disabled=true;prev.hidden=next.hidden=true;svg.setAttribute('viewBox','0 0 1120 170');return}
 if(node.kind==='child'&&node.children.length){selected={node_id:node.children[0],registration_index:0};render();return}
 const registration=node.registrations[selected.registration_index], inputs=(registration?.inputs||[]).slice(0,limits.inputs), outputs=(registration?.outputs||[]).slice(0,limits.outputs);
 const rowCount=Math.max(8,inputs.length,outputs.length),height=116+rowCount*ROW,y0=78,center=y0+(rowCount-1)*ROW/2;svg.setAttribute('viewBox',`0 0 ${W} ${height}`);
 for(const [title,x] of [['PRODUCER',XP],['INPUT',XI],['FUNCTION',XC],['OUTPUT',XO],['CONSUMERS',1010]])label(title,x,28,'axis');
 inputs.forEach((item,i)=>{const y=y0+i*ROW,src=item.designed,actual=item.actual;
 if(src.address){const id=producerId(src.address);if(id){edge(XP+19,y,XI-78,y);const index=producerIndex(id,src.address.output);bubble(id,XP,y,18,index<0?0:index)}}
 edge(XI+78,y,XC-34,center);
 rect(item.argument+' ← '+(item.name??'None'),XI,y,item.kind==='helper'||item.kind==='variadic'?'helper':src.kind,
      item.default_comparison?[['Strict mode',item.default_comparison['Strict mode'].label],['Non-strict mode',item.default_comparison['Non-strict mode'].label]]:
      [['Designed source',src.label],['Actual source',actual.label],['Status',item.comparison]],item.comparison,true)});
 outputs.forEach((item,i)=>{const y=y0+i*ROW;edge(XC+34,center,XO-78,y);
 rect(item.name,XO,y,'output',[['Address',Object.values(item.address).join('.')],['Produced',item.produced?'Yes':'Not yet'],['Registered consumers',item.consumers.length]],'',false,item.produced);
 if(item.consumers.length){edge(XO+78,y,XS-9,y);item.consumers.slice(0,limits.consumers).forEach((consumer,j)=>bubble(consumer.node_id,XS+j*12,y,7,consumer.registration_index));
 if(item.consumers.length>limits.consumers)label('+'+(item.consumers.length-limits.consumers)+' not shown',1050,y+21,'overflow')}});
 const currentColor=palette[node.kind]||palette.block;
 const focusGroup=make('g',{tabindex:0,role:'img','aria-label':`Current function ${registration?.name||node.name} in ${node.pipeline}/${node.name}`});
 make('circle',{cx:XC,cy:center,r:34,fill:`var(${currentColor[0]})`,stroke:`var(${currentColor[1]})`,'stroke-width':2},focusGroup);
 label(short(registration?.name||node.name,10),XC,center,'bubble-label',focusGroup);
 label(short(registration?.name||node.name,26),XC,center+56,'caption',focusGroup);
 tooltip(focusGroup,registration?.name||node.name,[['Function',registration?.name||'—'],['Node',node.name],['Pipeline',node.pipeline],['Priority',node.priority],['Internal block',node.internal_block||'—']]);
 if((registration?.inputs.length||0)>limits.inputs)label('+'+(registration.inputs.length-limits.inputs)+' not shown',XI,height-12,'overflow');
 if((registration?.outputs.length||0)>limits.outputs)label('+'+(registration.outputs.length-limits.outputs)+' not shown',XO,height-12,'overflow');
 const multi=node.kind==='block'&&node.registrations.length>1;prev.hidden=next.hidden=!multi;prev.disabled=!multi||selected.registration_index===0;
 next.disabled=!multi||selected.registration_index===node.registrations.length-1;back.disabled=!history.length;
 indicator.textContent=(registration?.name||node.name)+(multi?` (${selected.registration_index+1}/${node.registrations.length})`:'');
 location.textContent=node.pipeline+' / '+node.name+(node.gate?' · gate configured (not evaluated)':'');}
back.addEventListener('click',()=>{if(history.length){selected=history.pop();tip.style.display='none';render()}});
prev.addEventListener('click',()=>{if(selected.registration_index>0){selected={...selected,registration_index:selected.registration_index-1};render()}});
next.addEventListener('click',()=>{const node=nodes.get(selected.node_id);if(node&&selected.registration_index<node.registrations.length-1){selected={...selected,registration_index:selected.registration_index+1};render()}});
render();
})();
"""


def _static_fallback(model: dict[str, Any]) -> str:
    """Provide source information when a notebook viewer disables scripts."""
    node = next((item for item in model["nodes"] if item["id"] == model["focus"]["node_id"]), None)
    if node is None:
        return '<section class="static-fallback"><h3>No registered nodes</h3></section>'
    registration = node["registrations"][model["focus"]["registration_index"]] if node["registrations"] else None
    if registration is None:
        return '<section class="static-fallback"><h3>No function in this node</h3></section>'
    inputs = "".join(
        "<li>" + html.escape(item["argument"]) + ": " + html.escape(item["designed"]["label"])
        + " → " + html.escape(item["actual"]["label"]) + "</li>"
        for item in registration["inputs"][: model["limits"]["inputs"]]
    )
    outputs = ", ".join(html.escape(item["name"]) for item in registration["outputs"][: model["limits"]["outputs"]])
    input_overflow = max(0, len(registration["inputs"]) - model["limits"]["inputs"])
    output_overflow = max(0, len(registration["outputs"]) - model["limits"]["outputs"])
    return (
        '<section class="static-fallback"><h3>' + html.escape(registration["name"])
        + ' — static source preview</h3><p>Interactive navigation requires scripts in the viewer.</p>'
        + '<ol>' + inputs + '</ol>'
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
        '<button class="prev" type="button">‹ Previous function</button>'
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
        '<span><i style="background:var(--atom);color:var(--atom-line)"></i>Atom</span></div>'
        '<div class="location"></div><div class="viewport"><svg role="group" '
        'aria-label="Interactive pipeline graph. Use Tab and Enter to navigate nodes."></svg></div>'
        '<div class="footer">Read-only graph · no artifact materialization · '
        '32 inputs/outputs and 16 consumers per output shown</div>'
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
