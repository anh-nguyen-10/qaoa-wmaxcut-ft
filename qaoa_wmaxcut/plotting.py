from pathlib import Path
import csv
from .io import read_json
from .problem import MaxCut
import matplotlib
import matplotlib.pyplot as plt

def plot_run(directory):
    matplotlib.use('Agg')
    import networkx as nx
    directory=Path(directory);m=read_json(directory/'metrics.json');counts=read_json(directory/'counts.json')
    problem=MaxCut.from_dict(m['problem']);bits=m['best_sampled_bitstring']
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    g=nx.Graph();g.add_nodes_from(range(problem.n));g.add_weighted_edges_from(problem.edges)
    pos=nx.spring_layout(g,seed=42)
    nx.draw_networkx(g,pos,ax=ax,node_color=['#3268a8' if b=='0' else '#e2a34f' for b in bits],edge_color=['#14877f' if bits[u]!=bits[v] else '#b9c0c6' for u,v in g.edges()],width=[2.4 if bits[u]!=bits[v] else 1.0 for u,v in g.edges()],font_color='white',node_size=600)
    if any(w!=1 for _,_,w in problem.edges):
        nx.draw_networkx_edge_labels(g,pos,edge_labels={(u,v):f'{w:g}' for u,v,w in problem.edges},ax=ax)
    ax.set_title(f'Best sampled cut = {m["best_sampled_cut"]:g}');ax.set_axis_off()
    fig.savefig(directory/'partition.png',dpi=180);plt.close(fig)
    ranked=sorted(counts,key=lambda b:(-counts[b],b))[:12]
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    ax.barh(ranked[::-1],[counts[b]/m['shots_observed'] for b in ranked[::-1]],color=['#14877f' if b==bits else '#3268a8' for b in ranked[::-1]])
    ax.set_xlabel('Observed probability');ax.set_ylabel('Bitstring (vertex order)');ax.set_title('Most frequent measurement outcomes');ax.grid(axis='x',alpha=.2)
    fig.savefig(directory/'distribution.png',dpi=180);plt.close(fig)
    if (directory/'history.json').exists():
        history=read_json(directory/'history.json');fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
        ax.plot([r['step'] for r in history],[r['expected_cut'] for r in history],label='Training expected cut')
        if m.get('exact_optimum') is not None: ax.axhline(m['exact_optimum'],ls='--',color='#56616c',label='Exact optimum')
        ax.axhline(m['random_expected_cut'],ls=':',color='#a77a34',label='Uniform random expectation')
        ax.set_xlabel('Evaluation index' if m.get('optimizer')=='grid' else 'Optimization step');ax.set_ylabel('Cut weight');ax.grid(alpha=.2);ax.legend()
        fig.savefig(directory/'convergence.png',dpi=180);plt.close(fig)


def compare(paths,output):
    """Only compare identical graph + frozen angles; shot mismatch is explicit."""
    matplotlib.use('Agg')
    from .io import new_dir,write_json
    rows=[read_json(Path(p)/'metrics.json' if Path(p).is_dir() else p) for p in paths]
    if len(rows)<2 or len({r['fingerprint'] for r in rows})!=1:
        raise ValueError('Compare at least two runs of the same graph and frozen parameters.')
    out=new_dir(output)
    fields=['backend','execution_kind','shots_requested','shots_observed','expected_cut','expected_cut_standard_error_iid','expected_approximation_ratio','best_sampled_cut','best_sampled_ratio','success_probability','exact_optimum']
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    warnings=[]
    if len({r['shots_observed'] for r in rows})!=1: warnings.append('Observed shot budgets differ; compare best-sampled metrics with caution.')
    if any(r['shots_requested']!=r['shots_observed'] for r in rows): warnings.append('At least one returned shot count differs from requested shots.')
    write_json(out/'comparison.json',{'fingerprint':rows[0]['fingerprint'],'warnings':warnings,'runs':rows})
    labels=[f'{r["backend"]}\n{r["execution_kind"]}' for r in rows]
    fig,ax=plt.subplots(figsize=(max(6,len(rows)*1.7),4),layout='constrained')
    ax.bar(range(len(rows)),[r['expected_cut'] for r in rows],yerr=[r.get('expected_cut_standard_error_iid') or 0 for r in rows],capsize=4,color='#3268a8')
    ax.set_xticks(range(len(rows)),labels,rotation=15,ha='right');ax.set_ylabel('Expected cut (sampled)');ax.set_title('Frozen-parameter execution comparison');ax.grid(axis='y',alpha=.2)
    if rows[0].get('exact_optimum') is not None: ax.axhline(rows[0]['exact_optimum'],ls='--',color='#56616c',label='Exact optimum');ax.legend()
    fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    return {'output':str(out),'warnings':warnings}
