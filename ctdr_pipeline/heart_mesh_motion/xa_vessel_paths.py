"""Landmark-guided paths through connected vessel probability maps.

Keep all coordinates in memory. A connected projected tree can contain
overlaps and catheters, so off-trunk paths are always provisional.
"""
import networkx as nx
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


def _medial_graph(binary, score):
    radius = nd.distance_transform_edt(binary)
    skeleton = skeletonize(binary)
    graph = nx.Graph()
    for y,x in np.argwhere(skeleton):
        graph.add_node((int(x),int(y)))
    for x,y in graph:
        for dx,dy in ((1,0),(0,1),(1,1),(-1,1)):
            v = (x+dx,y+dy)
            if v not in graph:
                continue
            if dx and dy and ((x+dx,y) in graph or (x,y+dy) in graph):
                continue
            r = .5*(radius[y,x]+radius[y+dy,x+dx])
            p = .5*(score[y,x]+score[y+dy,x+dx])
            length = float(np.hypot(dx,dy))
            graph.add_edge((x,y),v,length=length,weight=length*(1+(3/r)**2 + 2*(1-p)**2))
    return graph,radius


def _len(x):
    return float(np.linalg.norm(np.diff(x,axis=0),axis=1).sum())


def _smooth(points):
    xy = np.array(points,dtype=float)
    path = nd.gaussian_filter1d(xy, 1.5, axis=0, mode="nearest")
    path[[0,-1]] = xy[[0,-1]]
    return path


def _paths(graph, path, radius, score):
    # Grow from all main-line nodes, so branches sharing a proximal segment
    # do not count that segment twice. Split projected loops at the watershed.
    _, routes = nx.multi_source_dijkstra(graph,path,weight="weight")
    tree = nx.DiGraph()
    for route in routes.values():
        if len(route)>1:
            tree.add_edge(*route[-2:])
    index = {k:i for i,k in enumerate(path)}
    length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    # Trim short terminal spurs. Count only paths attached to the main line.
    changed = True
    while changed:
        changed = False
        for end in list(tree):
            if end not in tree or tree.out_degree(end) or end in index:
                continue
            strip = [end]
            while tree.in_degree(strip[-1]):
                node = next(tree.predecessors(strip[-1]))
                strip.append(node)
                if node in index or tree.out_degree(node)>1:
                    break
            if _len(strip) < 10:
                tree.remove_nodes_from(strip[:-1])
                changed = True
    candidates = []
    for root in path:
        if root not in tree:
            continue
        parent = index[root]
        for neighbor in tree.successors(root):
            # Pick one representative extension per direct takeoff. Terminal
            # endpoints and daughter subtrees stay visible in the 2-D layer.
            leaves = [k for k in nx.descendants(tree,neighbor)|{neighbor} if not tree.out_degree(k)]
            branch = max((routes[k] for k in sorted(leaves)),key=_len)
            span = _len(branch)
            if span < 14 or np.linalg.norm(np.subtract(branch[-1],root))<9:
                continue
            frac = float(length[parent]/length[-1])
            xy = _smooth(branch)
            field = np.asarray(branch)[2:14]
            width = float(np.median(radius[field[:,1],field[:,0]]))
            avg = float(np.mean(score[field[:,1],field[:,0]]))
            end = "P1" if frac<=.08 else ("P2" if frac>=.92 else None)
            candidates.append(dict(frac=frac, line=xy, radius=width, score=avg,
                                   terminal=end,length=span))
    side = np.zeros_like(score,dtype=bool)
    for x,y in tree:
        if (x,y) not in index and tree.degree((x,y)):
            side[y,x] = True
    return side,candidates


def vessel_paths(score, anchors, *, threshold=.30):
    score,anchors = np.asarray(score,float),np.asarray(anchors,float)
    if (score.ndim!=2 or anchors.shape!=(2,2) or not np.isfinite(score).all()
            or not np.isfinite(anchors).all() or not (0<threshold<1)
            or np.any((anchors<0)|(anchors>=np.array(score.shape[::-1])))):
        raise ValueError("Invalid image or junctions")
    cc, n = nd.label(score>=threshold,np.ones((3,3)))
    sizes = np.bincount(cc.ravel())
    mask = (cc>0)&(sizes[cc]>=32)&(nd.maximum(score, labels=cc,index=np.arange(n+1))[cc]>.52)
    mask = nd.binary_closing(np.pad(mask,1),structure=np.ones((3,3)))[1:-1,1:-1]
    holes,_ = nd.label(~mask)
    mask |= (~mask)&(np.bincount(holes.ravel())[holes]<22)
    graph,radius = _medial_graph(mask, score)
    if not graph:
        raise ValueError("No visible vessel network")
    nodes=list(graph)
    snap, idx = cKDTree(nodes).query(anchors)
    a,b = [nodes[j] for j in idx]
    if max(snap)>10 or a==b or not nx.has_path(graph,a,b):
        raise ValueError("No supported path between the two landmarks")
    path = nx.shortest_path(graph,a,b,weight="weight")
    if len(path)<9:
        raise ValueError("Segment too short")
    side,legs = _paths(graph,path,radius,score)
    line = _smooth([anchors[0],*path,anchors[1]])
    measured = nd.map_coordinates(score,line[:,::-1].T,order=1)
    stats = dict(area_pct=100*float(mask.mean()), max_snap=float(max(snap)),
                 arc=_len(line),supported_pct=100*float(np.mean(measured>=threshold)),
                 side_candidates=sum(x["terminal"] is None for x in legs),
                 terminal_candidates=sum(x["terminal"] is not None for x in legs))
    return dict(line=line,mask=mask,side=side,legs=legs,stats=stats)
