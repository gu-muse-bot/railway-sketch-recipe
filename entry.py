"""Railway design: bridgeless detour core + greedy coverage branches,
then prune/relocate cycles. One recipe for every city; fixed seeds."""
import json, sys, math, heapq, time, random, itertools
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree, Delaunay
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree, shortest_path

def build(city,h=1.0,dens_thresh=300,dens_r=1.4,corridor_w=1.35,rot=0.0,offset=(0.0,0.0)):
    people=np.array(city['people'],float); peaks=np.array(city['peaks'],float)
    c,s=math.cos(rot),math.sin(rot); R=np.array([[c,-s],[s,c]])
    # grid in rotated frame covering box
    xs=np.arange(-42,42.01,h)+offset[0]; ys=np.arange(-42,42.01,h)+offset[1]
    gx,gy=np.meshgrid(xs,ys); grid_r=np.c_[gx.ravel(),gy.ravel()]
    grid=grid_r@R  # rotate back (R orthogonal; grid_r @ R = R^T applied?) consistent adjacency in rotated frame
    inside=(np.abs(grid[:,0])<=30)&(np.abs(grid[:,1])<=30)
    grid=grid[inside]; grid_r=grid_r[inside]
    tree=cKDTree(people[:,:2])
    balls=tree.query_ball_point(grid,dens_r)
    popnear=np.array([people[b,2].sum() if b else 0 for b in balls])
    keep=popnear>=dens_thresh
    M=minimum_spanning_tree(cdist(peaks,peaks)).tocoo()
    for a,b in zip(M.row,M.col):
        pa,pb=peaks[a],peaks[b]; ab=pb-pa
        t=np.clip((grid-pa)@ab/(ab@ab),0,1); d=np.hypot(*(grid-(pa+t[:,None]*ab)).T)
        keep|=d<=corridor_w
    keep|=cKDTree(peaks).query(grid)[0]<=1.2
    gnodes=grid[keep]; gr=grid_r[keep]
    pos={(round(x,3),round(y,3)):i for i,(x,y) in enumerate(gr)}
    nodes=np.vstack([gnodes,peaks]); ngrid=len(gnodes)
    edges=set()
    for i,(x,y) in enumerate(gr):
        for dx in (-h,0,h):
            for dy in (-h,0,h):
                if dx==0 and dy==0: continue
                q=(round(x+dx,3),round(y+dy,3))
                if q in pos and i<pos[q]: edges.add((i,pos[q]))
    tg=cKDTree(gnodes)
    for pi,p in enumerate(peaks):
        for j in tg.query_ball_point(p,2.3):
            a,b=j,ngrid+pi; edges.add((min(a,b),max(a,b)))
    D=cdist(peaks,peaks)
    for i in range(len(peaks)):
        for j in range(i+1,len(peaks)):
            if D[i,j]<3.5: edges.add((ngrid+i,ngrid+j))
    return people,peaks,nodes,np.array(sorted(edges),dtype=np.int64),ngrid


def core_edges(peaks,det_target=1.28,bridge_ratio_min=0.0,people=None,A_cov=0.0):
    gain_share=None
    if people is not None and A_cov>0:
        from scipy.spatial import cKDTree
        pop=people[:,2]; total=pop.sum(); tree=cKDTree(people[:,:2])
        gain_share=np.zeros((len(peaks),len(peaks)))
        for i in range(len(peaks)):
            for j in range(i+1,len(peaks)):
                a,b=peaks[i],peaks[j]; L=np.hypot(*(b-a))
                cand=tree.query_ball_point((a+b)/2,L/2+1.0)
                if cand:
                    cand=np.array(cand); ab=b-a; t=np.clip((people[cand,:2]-a)@ab/(ab@ab),0,1)
                    d=np.hypot(*(people[cand,:2]-(a+t[:,None]*ab)).T)
                    gain_share[i,j]=gain_share[j,i]=pop[cand[d<=1.0]].sum()/total
    D=cdist(peaks,peaks)
    W=D if gain_share is None else np.maximum(0.35*D, D-A_cov*gain_share)
    M=minimum_spanning_tree(W).tocoo()
    edges=[(int(a),int(b)) for a,b in zip(M.row,M.col)]
    for it in range(80):
        G=nx.Graph(); G.add_nodes_from(range(len(peaks))); G.add_edges_from(edges)
        bridges=list(nx.bridges(G))
        if not bridges: break
        H=G.copy(); H.remove_edges_from(bridges)
        comp={u:i for i,c in enumerate(nx.connected_components(H)) for u in c}
        T=nx.Graph()
        for a,b in bridges: T.add_edge(comp[a],comp[b],km=D[a,b])
        eset={tuple(sorted(e)) for e in edges}; best=None
        # all-pairs in T for covered length: use nx all_pairs_dijkstra
        ap=dict(nx.all_pairs_dijkstra_path_length(T,weight='km'))
        for i in range(len(peaks)):
            for j in range(i+1,len(peaks)):
                if (i,j) in eset or comp[i]==comp[j]: continue
                covered=ap[comp[i]][comp[j]]; ratio=(covered+(A_cov*gain_share[i,j] if gain_share is not None else 0))/D[i,j]
                if best is None or ratio>best[0]: best=(ratio,i,j)
        # stopping based on pure bridge ratio approx: use best ratio minus coverage bonus unknown; keep threshold on augmented ratio scaled
        if best[0]<bridge_ratio_min: break
        edges.append((best[1],best[2]))
    for it in range(60):
        adj=np.zeros((len(peaks),len(peaks)))
        for a,b in edges: adj[a,b]=adj[b,a]=D[a,b]
        dist=shortest_path(csr_matrix(adj)); iu=np.triu_indices(len(peaks),1)
        det=np.mean(dist[iu]/D[iu])
        if det<=det_target: break
        eset={tuple(sorted(e)) for e in edges}; best=None
        for i in range(len(peaks)):
            for j in range(i+1,len(peaks)):
                if (i,j) in eset: continue
                nd=np.minimum(dist,np.minimum(dist[:,[i]]+D[i,j]+dist[[j],:],dist[:,[j]]+D[i,j]+dist[[i],:]))
                gain=det-np.mean(nd[iu]/D[iu]); ratio=(gain*300+(A_cov*gain_share[i,j] if gain_share is not None else 0))/D[i,j]
                if best is None or ratio>best[0]: best=(ratio,i,j)
        edges.append((best[1],best[2]))
    return edges


def construct(city,cov_target=0.78,det_target=1.32,bridge_ratio_min=0.0,lambda_stop=None,A_cov=0.0,h=1.0,rot=0.0,offset=(0,0),verbose=True,seed=1,noise=0.0,nterm=220,term_sep=1.8):
    t0=time.time(); rng=np.random.default_rng(seed)
    people,peaks,gnodes_edges_nodes,edges0,ngrid = build(city,h=h,rot=rot,offset=offset)
    grid_nodes=gnodes_edges_nodes[:ngrid]
    core_peak=[(a,b) for a,b in core_edges(peaks,det_target,bridge_ratio_min,people=people,A_cov=A_cov)]
    # terminals: high pop cells separated
    order=np.argsort(-people[:,2]); terms=[]
    for idx in order:
        p=people[idx,:2]
        if np.min(np.hypot(peaks[:,0]-p[0],peaks[:,1]-p[1]))<1.0: continue
        if terms and np.min(np.hypot(np.array(terms)[:,0]-p[0],np.array(terms)[:,1]-p[1]))<term_sep: continue
        terms.append(p)
        if len(terms)>=nterm: break
    terms=np.array(terms)
    # subdivision nodes along core edges every ~1km
    subs=[]; core_sub_edges=[]  # placeholder indices later
    # node layout: grid, peaks, terms, subs
    peak_off=ngrid; term_off=ngrid+len(peaks)
    sub_points=[]
    core_paths=[]
    for a,b in core_peak:
        pa,pb=peaks[a],peaks[b]; length=np.hypot(*(pb-pa)); k=max(1,int(round(length/1.0)))
        path=[peak_off+a]
        for s in range(1,k):
            sub_points.append(pa+(pb-pa)*s/k); path.append(None)  # fill later
        path.append(peak_off+b); core_paths.append((path,k))
    sub_off=term_off+len(terms)
    nodes_list=[grid_nodes,peaks,terms]
    if sub_points: nodes_list.append(np.array(sub_points))
    nodes=np.vstack(nodes_list); n=len(nodes)
    peak_nodes=np.arange(peak_off,peak_off+len(peaks))
    edges=set()
    for a,b in edges0:
        # edges0 indices: grid+peaks in old layout same for grid/peaks
        edges.add((int(a),int(b)))
    # core paths as subdivided edges
    core_alive=[]
    si=0
    for path,k in core_paths:
        filled=[]
        for x in path:
            if x is None: filled.append(sub_off+si); si+=1
            else: filled.append(x)
        for a,b in zip(filled[:-1],filled[1:]):
            e=(min(a,b),max(a,b)); edges.add(e); core_alive.append(e)
    # peak-peak <12
    Dp=cdist(peaks,peaks)
    for i in range(len(peaks)):
        for j in range(i+1,len(peaks)):
            if Dp[i,j]<12: edges.add((peak_off+i,peak_off+j))
    # terminal Delaunay + terminal to peaks/grid/subs within 2.5, sub to grid/term within 1.6
    if len(terms)>=4:
        try:
            tri=Delaunay(terms)
            for simplex in tri.simplices:
                for a,b in [(0,1),(1,2),(2,0)]:
                    u,v=term_off+simplex[a],term_off+simplex[b]
                    if np.hypot(*(nodes[u]-nodes[v]))<8: edges.add((min(u,v),max(u,v)))
        except Exception: pass
    tree_all=cKDTree(nodes)
    for i in range(term_off,n):
        for j in tree_all.query_ball_point(nodes[i],2.2):
            if j>i and np.hypot(*(nodes[i]-nodes[j]))>0.05:
                edges.add((i,j))
    # terminal-terminal kNN
    if len(terms):
        tt=cKDTree(terms); d,ii=tt.query(terms,k=min(7,len(terms)))
        for i in range(len(terms)):
            for j in ii[i]:
                if j>i: edges.add((term_off+i,term_off+int(j)))
    edges=np.array(sorted(edges),dtype=np.int64)
    U=edges[:,0]; V=edges[:,1]; L=np.hypot(*(nodes[U]-nodes[V]).T)
    emap={tuple(e):i for i,e in enumerate(edges)}
    alive=np.zeros(len(edges),bool)
    for e in core_alive: alive[emap[e]]=True
    tree=cKDTree(people[:,:2]); pop=people[:,2]; total=pop.sum()
    edge_cells=[]; cover=np.zeros(len(people),dtype=np.int32)
    for eid in range(len(edges)):
        a,b=nodes[U[eid]],nodes[V[eid]]
        cand=tree.query_ball_point((a+b)/2,L[eid]/2+1.0)
        if cand:
            cand=np.array(cand); ab=b-a; t=np.clip((people[cand,:2]-a)@ab/(ab@ab),0,1)
            d=np.hypot(*(people[cand,:2]-(a+t[:,None]*ab)).T); cells=cand[d<=1.0]
        else: cells=np.empty(0,dtype=int)
        edge_cells.append(cells)
        if alive[eid]: cover[cells]+=1
    covered=float(pop[cover>0].sum()); cur_len=float(L[alive].sum())
    connected=np.zeros(n,bool)
    # core component nodes
    for e in np.where(alive)[0]: connected[U[e]]=connected[V[e]]=True
    adj=[[] for _ in range(n)]
    for eid in range(len(edges)): adj[U[eid]].append(eid); adj[V[eid]].append(eid)
    mult=np.exp(rng.normal(0,noise,len(edges))) if noise>0 else np.ones(len(edges))
    def gain(e):
        cells=edge_cells[e]; return float(pop[cells[cover[cells]==0]].sum()) if len(cells) else 0.0
    heap=[]
    def push(e):
        if not alive[e]:
            g=gain(e); heapq.heappush(heap,(-g*mult[e]/L[e],e,g))
    for e in range(len(edges)):
        if connected[U[e]] or connected[V[e]]: push(e)
    if verbose: print(f"core len={cur_len:.0f} cov={covered/total:.3f} nodes={n} cand={len(edges)} terms={len(terms)} subs={len(sub_points)}",flush=True)
    added=0
    while heap and covered<cov_target*total:
        neg,e,g=heapq.heappop(heap)
        if alive[e]: continue
        if not (connected[U[e]] or connected[V[e]]): continue
        g2=gain(e)
        if g2<g-1e-9:
            heapq.heappush(heap,(-g2*mult[e]/L[e],e,g2)); continue
        if g2<=0: break
        if lambda_stop is not None and g2/L[e] < lambda_stop and covered>0.55*total: break
        alive[e]=True; added+=1; cur_len+=L[e]; covered+=g2; cover[edge_cells[e]]+=1
        for node in (U[e],V[e]):
            if not connected[node]:
                connected[node]=True
                for e2 in adj[node]: push(e2)
    rows=np.r_[U[alive],V[alive]]; cols=np.r_[V[alive],U[alive]]; w=np.r_[L[alive],L[alive]]
    D=dijkstra(csr_matrix((w,(rows,cols)),shape=(n,n)),indices=peak_nodes)[:,peak_nodes]
    st=cdist(peaks,peaks); iu=np.triu_indices(len(peaks),1); det=float(np.mean(D[iu]/st[iu]))
    if verbose: print(f"DONE len={cur_len:.1f} cov={covered/total:.4f} det={det:.4f} added={added} t={time.time()-t0:.1f}s",flush=True)
    links=[[int(U[e]),int(V[e])] for e in range(len(edges)) if alive[e]]
    return {"nodes":nodes.tolist(),"links":links,"peaks":peak_nodes.tolist()},dict(length=cur_len,cov=covered/total,det=det,time=time.time()-t0)


def relocate(net,people,cov_target,A=400,passes=6,verbose=True,B=400.0,Cbridge=2.0,peaks=None):
    nodes=np.array(net['nodes'],float); links=[list(e) for e in net['links']]; peak_set=set(net['peaks'])
    pop=people[:,2]; total=pop.sum(); tree=cKDTree(people[:,:2])
    # adjacency
    def build_adj():
        adj={}
        for ei,(a,b) in enumerate(links):
            adj.setdefault(a,[]).append(ei); adj.setdefault(b,[]).append(ei)
        return adj
    def edge_cells(a,b):
        pa,pb=nodes[a],nodes[b]; cand=tree.query_ball_point((pa+pb)/2,np.hypot(*(pb-pa))/2+1.0)
        if not cand: return np.empty(0,dtype=int)
        cand=np.array(cand); ab=pb-pa; t=np.clip((people[cand,:2]-pa)@ab/(ab@ab),0,1)
        d=np.hypot(*(people[cand,:2]-(pa+t[:,None]*ab)).T); return cand[d<=1.0]
    def total_len():
        return sum(np.hypot(*(nodes[a]-nodes[b])) for a,b in links)
    def coverage():
        cover=np.zeros(len(people),bool)
        for a,b in links: cover[edge_cells(a,b)]=True
        return pop[cover].sum()/total,cover
    cov,cover_arr=coverage(); length=total_len()
    if verbose: print(f" relocate start len={length:.1f} cov={cov:.4f}")
    for p in range(passes):
        adj=build_adj(); improved=0
        # detour usage weights + bridges
        w_edge=np.zeros(len(links)); bridge_set=set()
        if peaks is not None:
            import networkx as nx
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import dijkstra
            from scipy.spatial.distance import cdist
            G=nx.Graph(); G.add_nodes_from(adj.keys())
            for a,b in links: G.add_edge(a,b)
            bset={tuple(sorted(e)) for e in nx.bridges(G)}
            for ei,(a,b) in enumerate(links):
                if tuple(sorted((a,b))) in bset: bridge_set.add(ei)
            # peak paths
            used=sorted(adj.keys()); idx={node:i for i,node in enumerate(used)}
            U=np.array([idx[a] for a,b in links]); V=np.array([idx[b] for a,b in links])
            Larr=np.array([np.hypot(*(nodes[a]-nodes[b])) for a,b in links])
            rows=np.r_[U,V]; cols=np.r_[V,U]; ww=np.r_[Larr,Larr]
            peak_idx=[idx[p] for p in net['peaks']]
            D,pred=dijkstra(csr_matrix((ww,(rows,cols)),shape=(len(used),len(used))),indices=peak_idx,return_predecessors=True)
            emap={}
            for ei,(a,b) in enumerate(links): emap[(a,b)]=ei; emap[(b,a)]=ei
            st=cdist(peaks,peaks); npairs=len(peaks)*(len(peaks)-1)/2
            for i,src in enumerate(net['peaks']):
                pr=pred[i]
                for j,dst in enumerate(net['peaks']):
                    if j<=i: continue
                    node=dst; guard=0
                    while node!=src and guard<10000:
                        par=pr[idx[node]]
                        if par<0: break
                        par_node=used[par]
                        e=emap.get((par_node,node))
                        if e is not None: w_edge[e]+=1.0/st[i,j]
                        node=par_node; guard+=1
            w_edge=w_edge/npairs  # detour change per km length change
        else:
            npairs=1
        # cover counts
        cover_cnt=np.zeros(len(people),dtype=np.int32); ecells=[]
        for a,b in links:
            c=edge_cells(a,b); ecells.append(c); cover_cnt[c]+=1
        covered=pop[cover_cnt>0].sum()
        used_nodes=sorted(adj.keys())
        for node in used_nodes:
            if node in peak_set: continue
            eis=adj[node]; neigh=[links[e][1] if links[e][0]==node else links[e][0] for e in eis]
            old_pos=nodes[node].copy()
            old_len=sum(np.hypot(*(old_pos-nodes[nb])) for nb in neigh)
            # cells solely covered by incident edges
            # candidate positions
            cand=[old_pos]
            if neigh:
                cand.append(np.mean(nodes[neigh],axis=0))
                # Weiszfeld iterations
                x=old_pos.copy()
                for _ in range(20):
                    d=np.hypot(*(nodes[neigh]-x).T); d=np.maximum(d,0.05)
                    x_new=np.sum(nodes[neigh]/d[:,None],axis=0)/np.sum(1/d)
                    if np.hypot(*(x_new-x))<1e-4: x=x_new; break
                    x=x_new
                cand.append(x)
            for dx,dy in [(0.3,0),(-0.3,0),(0,0.3),(0,-0.3),(0.3,0.3),(0.3,-0.3),(-0.3,0.3),(-0.3,-0.3),(0.6,0),(-0.6,0),(0,0.6),(0,-0.6)]:
                cand.append(old_pos+np.array([dx,dy]))
            # base coverage without incident edges
            base_cnt=cover_cnt.copy()
            for e in eis: base_cnt[ecells[e]]-=1
            base_covered=pop[base_cnt>0].sum()
            best=None
            for pos in cand:
                if np.max(np.abs(pos))>30: continue
                new_len=sum(np.hypot(*(pos-nodes[nb])) for nb in neigh)
                det_pen=B*sum(w_edge[e]*np.hypot(*(pos-nodes[links[e][1] if links[e][0]==node else links[e][0]])) for e in eis)
                bridge_pen=Cbridge*sum(np.hypot(*(pos-nodes[links[e][1] if links[e][0]==node else links[e][0]])) for e in eis if e in bridge_set)
                # coverage with new incident edges
                nodes[node]=pos
                cells_set=set()
                for nb in neigh:
                    # edge node-nb
                    pa,pb=pos,nodes[nb]; cand_cells=tree.query_ball_point((pa+pb)/2,np.hypot(*(pb-pa))/2+1.0)
                    if cand_cells:
                        cand_cells=np.array(cand_cells); ab=pb-pa; t=np.clip((people[cand_cells,:2]-pa)@ab/(ab@ab),0,1)
                        d=np.hypot(*(people[cand_cells,:2]-(pa+t[:,None]*ab)).T)
                        cells_set.update(cand_cells[d<=1.0].tolist())
                nodes[node]=old_pos
                new_covered=base_covered+pop[[c for c in cells_set if base_cnt[c]==0]].sum() if cells_set else base_covered
                # objective: length + A*uncovered share, hard cov floor penalty
                obj=new_len + A*(1-new_covered/total) + det_pen + bridge_pen
                if new_covered/total < cov_target: obj += 10000*(cov_target-new_covered/total)
                if best is None or obj<best[0]: best=(obj,pos.copy(),new_len,new_covered)
            old_det_pen=B*sum(w_edge[e]*np.hypot(*(old_pos-nodes[links[e][1] if links[e][0]==node else links[e][0]])) for e in eis)
            old_bridge_pen=Cbridge*sum(np.hypot(*(old_pos-nodes[links[e][1] if links[e][0]==node else links[e][0]])) for e in eis if e in bridge_set)
            old_obj=old_len + A*(1-covered/total) + old_det_pen + old_bridge_pen + (10000*(cov_target-covered/total) if covered/total<cov_target else 0)
            if best and best[0]<old_obj-0.01:
                nodes[node]=best[1]; improved+=1
                # update cover_cnt/ecells for incident edges
                for e in eis:
                    cover_cnt[ecells[e]]-=1
                for e in eis:
                    a,b=links[e]; c=edge_cells(a,b); ecells[e]=c; cover_cnt[c]+=1
                covered=pop[cover_cnt>0].sum()
        length=total_len(); cov=covered/total
        if verbose: print(f"  pass {p} improved={improved} len={length:.1f} cov={cov:.4f}")
        if improved==0: break
    return {"nodes":nodes.tolist(),"links":links,"peaks":net['peaks']},length,cov

def evaluate(nodes,alive_edges,peak_nodes,peaks,cover,pop):
    # alive_edges list of (a,b,L)
    length=sum(e[2] for e in alive_edges)
    cov=pop[cover>0].sum()/pop.sum()
    # detour + bridges
    used=sorted({a for a,b,l in alive_edges}|{b for a,b,l in alive_edges}|set(peak_nodes))
    idx={node:i for i,node in enumerate(used)}
    U=np.array([idx[a] for a,b,l in alive_edges]); V=np.array([idx[b] for a,b,l in alive_edges]); L=np.array([l for a,b,l in alive_edges])
    rows=np.r_[U,V]; cols=np.r_[V,U]; w=np.r_[L,L]
    D=dijkstra(csr_matrix((w,(rows,cols)),shape=(len(used),len(used))),indices=[idx[p] for p in peak_nodes])[:,[idx[p] for p in peak_nodes]]
    if not np.all(np.isfinite(D)): return length,cov,9.9,1e9
    st=cdist(peaks,peaks); iu=np.triu_indices(len(peaks),1); det=float(np.mean(D[iu]/st[iu]))
    G=nx.Graph(); G.add_nodes_from(used)
    for a,b,l in alive_edges: G.add_edge(a,b)
    bridges=list(nx.bridges(G))
    # bad km: bridges separating peaks
    H=G.copy(); H.remove_edges_from(bridges)
    comp={u:i for i,c in enumerate(nx.connected_components(H)) for u in c}
    from collections import defaultdict
    comp_peak=defaultdict(int)
    for p in peak_nodes: comp_peak[comp[p]]+=1
    T=nx.Graph()
    lenmap={(min(a,b),max(a,b)):l for a,b,l in alive_edges}
    for a,b in bridges: T.add_edge(comp[a],comp[b],km=lenmap[(min(a,b),max(a,b))])
    bad=0.0; total_peak=len(peak_nodes)
    for comp_nodes in nx.connected_components(T):
        root=next(iter(comp_nodes)); order=list(nx.dfs_postorder_nodes(T,root))
        par=dict((ch,pa) for pa,ch in nx.dfs_edges(T,root)); sub={u:comp_peak.get(u,0) for u in order}
        for u in order:
            if u in par:
                if 0<sub[u]<total_peak: bad+=T[u][par[u]]['km']
                sub[par[u]]+=sub[u]
    return length,cov,det,bad



def peak_bridge_bad(n, head, nbr, eid_arr, alive, U, V, L, is_peak, skip):
    """Km of bridges separating peaks; 1e9 if peaks disconnected or an
    island of track (component without peaks but with edges) would remain."""
    disc=[-1]*n; low=[0]*n; parent_e=[-1]*n
    sub_peak=[1 if is_peak[i] else 0 for i in range(n)]
    alive_deg=[0]*n
    for e in range(len(U)):
        if alive[e] and e!=skip:
            alive_deg[U[e]]+=1; alive_deg[V[e]]+=1
    total_peak=sum(sub_peak); bad=0.0; roots_with_peak=0; timer=0
    for start in range(n):
        if disc[start]!=-1: continue
        stack=[[start,int(head[start])]]; disc[start]=low[start]=timer; timer+=1
        comp_edges=0
        while stack:
            node,idx=stack[-1]
            if idx==head[node]:
                comp_edges+=alive_deg[node]
            if idx < head[node+1]:
                stack[-1][1]+=1
                nb=int(nbr[idx]); e=int(eid_arr[idx])
                if e==skip or not alive[e] or e==parent_e[node]: continue
                if disc[nb]==-1:
                    disc[nb]=low[nb]=timer; timer+=1; parent_e[nb]=e
                    stack.append([nb,int(head[nb])])
                elif disc[nb]<disc[node]:
                    if disc[nb]<low[node]: low[node]=disc[nb]
            else:
                stack.pop()
                if stack:
                    par=stack[-1][0]
                    if low[node]<low[par]: low[par]=low[node]
                    sub_peak[par]+=sub_peak[node]
                    if low[node]>disc[par] and 0<sub_peak[node]<total_peak:
                        bad+=float(L[parent_e[node]])
        if sub_peak[start]>0: roots_with_peak+=1
        elif comp_edges>0: return 1e9
    if roots_with_peak>1: return 1e9
    return bad

def prune_net(net,people,peaks,cov_target,det_target,bad_allow=8.0,passes=4,verbose=False):
    nodes=np.array(net['nodes'],float); peak_nodes=list(net['peaks']); pop=people[:,2]; total=pop.sum()
    links=[tuple(sorted(e)) for e in net['links']]
    # dedupe, remove zero length
    links=sorted({e for e in links if np.hypot(*(nodes[e[0]]-nodes[e[1]]))>0.01})
    Larr=np.array([np.hypot(*(nodes[a]-nodes[b])) for a,b in links])
    ptree=cKDTree(people[:,:2]); edge_cells=[]
    for a,b in links:
        pa,pb=nodes[a],nodes[b]; cc=ptree.query_ball_point((pa+pb)/2,np.hypot(*(pb-pa))/2+1.0)
        if cc:
            cc=np.array(cc); ab=pb-pa; t=np.clip((people[cc,:2]-pa)@ab/(ab@ab),0,1)
            d=np.hypot(*(people[cc,:2]-(pa+t[:,None]*ab)).T); cells=cc[d<=1.0]
        else: cells=np.empty(0,dtype=int)
        edge_cells.append(cells)
    alive=np.ones(len(links),bool); cover=np.zeros(len(people),dtype=np.int32)
    # adjacency CSR for island/bridge check
    n=len(nodes); U=np.array([a for a,b in links],dtype=np.int64); V=np.array([b for a,b in links],dtype=np.int64)
    deg=np.zeros(n+1,dtype=np.int64)
    for a,b in links: deg[a+1]+=1; deg[b+1]+=1
    head=np.cumsum(deg); nbr=np.empty(head[-1],dtype=np.int64); earr=np.empty(head[-1],dtype=np.int64); cur=head[:-1].copy()
    for eid,(a,b) in enumerate(links):
        nbr[cur[a]]=b; earr[cur[a]]=eid; cur[a]+=1; nbr[cur[b]]=a; earr[cur[b]]=eid; cur[b]+=1
    is_peak=np.zeros(n,bool); is_peak[peak_nodes]=True
    for e in range(len(links)): cover[edge_cells[e]]+=1
    def state():
        edges=[(links[e][0],links[e][1],Larr[e]) for e in np.where(alive)[0]]
        return evaluate(nodes,edges,peak_nodes,peaks,cover,pop)
    length,cov,det,bad=state()
    for p in range(passes):
        order=list(np.where(alive)[0])
        def sole(e):
            cells=edge_cells[e]; return pop[cells[cover[cells]==1]].sum() if len(cells) else 0
        order.sort(key=lambda e: sole(e)/max(Larr[e],0.05))
        covered=pop[cover>0].sum(); removed=[]
        for e in order:
            if not alive[e]: continue
            s=sole(e)
            if covered-s < cov_target*total: continue
            bad2=peak_bridge_bad(n,head,nbr,earr,alive,U,V,Larr,is_peak,e)
            if bad2>max(bad_allow,bad)+1e-9: continue
            alive[e]=False; cover[edge_cells[e]]-=1; covered-=s; removed.append(e); bad=bad2
        # check det/bad, revert reverse until ok
        l2,c2,d2,b2=state()
        while removed and (d2>det_target or b2>bad_allow or c2<cov_target):
            e=removed.pop(); alive[e]=True; cover[edge_cells[e]]+=1
            l2,c2,d2,b2=state()
        if verbose: print(f"  prune pass{p} len={l2:.1f} cov={c2:.3f} det={d2:.3f} bad={b2:.1f} removed={len(removed)}")
        if not removed: break
        length,cov,det,bad=l2,c2,d2,b2
    links2=[list(links[e]) for e in np.where(alive)[0]]
    return {"nodes":nodes.tolist(),"links":links2,"peaks":peak_nodes},length,cov,det,bad


COV_TARGET=0.75
DET_TARGET=1.34
BRIDGE_RATIO=0.85
BAD_ALLOW=10.0

def run_config(city,rot=0.0,term_sep=1.8,offset=(0,0)):
    people=np.array(city['people'],float); peaks=np.array(city['peaks'],float)
    net,st=construct(city,cov_target=COV_TARGET,det_target=DET_TARGET,bridge_ratio_min=BRIDGE_RATIO,
                     verbose=False,seed=1,rot=rot,term_sep=term_sep,offset=offset)
    length=st['length']; cov=st['cov']
    for cycle in range(4):
        net,length,cov,det,bad=prune_net(net,people,peaks,COV_TARGET,DET_TARGET,bad_allow=BAD_ALLOW)
        net,length,cov=relocate(net,people,COV_TARGET,A=400,B=300,passes=3,verbose=False,peaks=peaks)
    net,length,cov,det,bad=prune_net(net,people,peaks,COV_TARGET,DET_TARGET,bad_allow=BAD_ALLOW)
    return net,length,cov,det,bad

def solve(city):
    configs=[dict(rot=0.0),dict(rot=0.4),dict(rot=0.8),dict(term_sep=1.3),dict(offset=(0.5,0.0)),dict(rot=1.2,term_sep=2.4)]
    best=None
    for cfg in configs:
        try:
            net,length,cov,det,bad=run_config(city,**cfg)
        except Exception:
            continue
        feasible = cov>=COV_TARGET-0.003 and det<=DET_TARGET+0.04 and bad<=BAD_ALLOW+2
        key=(0 if feasible else 1, length)
        if best is None or key<best[0]:
            best=(key,net)
    net=best[1]
    # keep only nodes used by links plus peaks, remap
    nodes=np.array(net['nodes'],float); links=[tuple(e) for e in net['links']]
    used=sorted({a for a,b in links}|{b for a,b in links}|set(net['peaks']))
    remap={old:i for i,old in enumerate(used)}
    out_nodes=[nodes[i].tolist() for i in used]
    out_links=[[remap[a],remap[b]] for a,b in links if a!=b]
    out_peaks=[remap[p] for p in net['peaks']]
    return {"nodes":out_nodes,"links":out_links,"peaks":out_peaks}

if __name__=="__main__":
    city=json.load(open(sys.argv[1]))
    net=solve(city)
    json.dump(net,open(sys.argv[2],"w"))
