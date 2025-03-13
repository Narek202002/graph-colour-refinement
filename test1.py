from graph import Graph
from graph_io import load_graph
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

# Adjust this value: only branch in parallel when the recursion depth is less than this.
PARALLEL_DEPTH_LIMIT = 2


def basic_colorref(file_path):
    with open(file_path, 'r') as f:
        graphs, _ = load_graph(f, read_list=True)
    union = []
    for gi, graph in enumerate(graphs):
        for v in graph.vertices:
            v._graph_index = gi
            union.append(v)
    final_color, _ = _refine_union(union)
    indiv_iters = []
    count_vectors = []
    aut_counts = []
    max_color = max(final_color.values()) if final_color else 0
    for graph in graphs:
        col_map, iters = _refine_graph_individual(graph)
        indiv_iters.append(iters)
        vec = [0] * max_color
        for v in graph.vertices:
            vec[final_color[v] - 1] += 1
        count_vectors.append(tuple(vec))
        # Compute automorphism count (G -> G)
        aut = count_isomorphisms(graph, graph, [], [], depth=0)
        aut_counts.append(aut)

    discrete_flags = [all(x == 1 for x in vec if x > 0) for vec in count_vectors]
    profiles = []
    for i in range(len(graphs)):
        profiles.append((indiv_iters[i], discrete_flags[i], count_vectors[i], aut_counts[i]))
    groups = {}
    for i, prof in enumerate(profiles):
        groups.setdefault(prof, []).append(i)
    output = []
    for prof, indices in groups.items():
        iters_val, discrete_val, count_vec, aut_val = prof
        sorted_cells = sorted(x for x in count_vec if x > 0)
        output.append((sorted(indices), list(sorted_cells), iters_val, discrete_val, aut_val))
    output.sort(key=lambda t: t[0][0])
    return output


def _refine_union(vertices):
    if not vertices:
        return {}, 0
    col = {v: 1 for v in vertices}
    iters = 0
    while True:
        new_col = {}
        sig_to_col = {}
        next_col = 1
        for v in vertices:
            counts = {}
            for w in v.neighbours:
                counts[col[w]] = counts.get(col[w], 0) + 1
            sig = (col[v], tuple(sorted(counts.items())))
            if sig not in sig_to_col:
                sig_to_col[sig] = next_col
                next_col += 1
            new_col[v] = sig_to_col[sig]
        if all(new_col[v] == col[v] for v in vertices):
            break
        col = new_col
        iters += 1
    return col, iters


def _refine_graph_individual(graph):
    vertices = graph.vertices
    if not vertices:
        return {}, 0
    col = {v: 1 for v in vertices}
    iters = 0
    while True:
        new_col = {}
        sig_to_col = {}
        next_col = 1
        for v in vertices:
            counts = {}
            for w in v.neighbours:
                counts[col[w]] = counts.get(col[w], 0) + 1
            sig = (col[v], tuple(sorted(counts.items())))
            if sig not in sig_to_col:
                sig_to_col[sig] = next_col
                next_col += 1
            new_col[v] = sig_to_col[sig]
        if all(new_col[v] == col[v] for v in vertices):
            break
        col = new_col
        iters += 1
    return col, iters


#####################################
# Individualisation Refinement Section
#####################################

def refine_union_with_initial(vertices, initial_col):
    """
    Given vertices and an initial colouring initial_col (a dict mapping vertices to colours),
    run colour refinement starting from that initial colouring.
    Here, vertices that have been individualised (i.e. initial_col[v] != 1) have their colour fixed.
    """
    col = {v: initial_col.get(v, 1) for v in vertices}
    iters = 0
    while True:
        new_col = {}
        sig_to_col = {}
        next_col = 1
        for v in vertices:
            if initial_col.get(v, 1) != 1:
                new_col[v] = col[v]
                continue
            counts = {}
            for w in v.neighbours:
                counts[col[w]] = counts.get(col[w], 0) + 1
            sig = (col[v], tuple(sorted(counts.items())))
            if sig not in sig_to_col:
                sig_to_col[sig] = next_col
                next_col += 1
            new_col[v] = sig_to_col[sig]
        if all(new_col[v] == col[v] for v in vertices):
            break
        col = new_col
        iters += 1
    return col, iters


def count_isomorphisms(G, H, D, I, depth=0):
    """
    Count the number of colour-preserving isomorphisms from G to H that follow the individualisation
    specified by D (from G) and I (from H). Initially call with D=[] and I=[].
    The parameter 'depth' controls parallel branching.
    """
    union = []
    for v in G.vertices:
        v._graph_index = 0
        union.append(v)
    for v in H.vertices:
        v._graph_index = 1
        union.append(v)
    initial_col = {v: 1 for v in union}
    for i, x in enumerate(D):
        initial_col[x] = i + 2
    for i, y in enumerate(I):
        initial_col[y] = i + 2

    col, _ = refine_union_with_initial(union, initial_col)
    distG = {}
    distH = {}
    for v in union:
        c = col[v]
        if v._graph_index == 0:
            distG[c] = distG.get(c, 0) + 1
        else:
            distH[c] = distH.get(c, 0) + 1
    for c in set(distG.keys()).union(distH.keys()):
        if distG.get(c, 0) != distH.get(c, 0):
            return 0
    if all(count == 1 for count in distG.values()):
        return 1
    chosen_color = None
    for c in distG:
        if distG[c] > 1:
            chosen_color = c
            break
    if chosen_color is None:
        return 0
    candG = [v for v in union if v._graph_index == 0 and col[v] == chosen_color]
    candH = [v for v in union if v._graph_index == 1 and col[v] == chosen_color]
    num = 0
    x = candG[0]
    # Branch over every candidate y in H in the chosen color class.
    if depth < PARALLEL_DEPTH_LIMIT:
        with ProcessPoolExecutor() as executor:
            futures = [executor.submit(count_isomorphisms, G, H, D + [x], I + [y], depth + 1)
                       for y in candH]
            for future in as_completed(futures):
                num += future.result()
    else:
        for y in candH:
            num += count_isomorphisms(G, H, D + [x], I + [y], depth + 1)
    return num


def group_isomorphic_graphs(graphs):
    """
    Given a list of graphs, compare every pair using individualisation refinement (count_isomorphisms)
    and then group graphs into equivalence classes (isomorphism classes) based on connectivity
    in the isomorphism relation.
    """
    n = len(graphs)
    iso_relation = [set() for _ in range(n)]
    for i in range(n):
        iso_relation[i].add(i)
    for i in range(n):
        for j in range(i + 1, n):
            iso_count = count_isomorphisms(graphs[i], graphs[j], [], [], depth=0)
            if iso_count > 0:
                iso_relation[i].add(j)
                iso_relation[j].add(i)
                print(f"Graph {i} is isomorphic to Graph {j} with {iso_count} isomorphisms")
    visited = [False] * n
    groups = []
    for i in range(n):
        if not visited[i]:
            comp = set()
            stack = [i]
            while stack:
                u = stack.pop()
                if not visited[u]:
                    visited[u] = True
                    comp.add(u)
                    for v in iso_relation[u]:
                        if not visited[v]:
                            stack.append(v)
            groups.append(sorted(comp))
    return groups


if __name__ == '__main__':
    test_file = "./SampleGraphSetBranching/cubes3.grl"  # Adjust file path as needed
    with open(test_file, 'r') as f:
        graphs, _ = load_graph(f, read_list=True)

    print("Grouping by basic colour refinement:")
    basic_groups = basic_colorref(test_file)
    print(basic_groups)

    print("Grouping by isomorphism (individualisation refinement):")
    iso_groups = group_isomorphic_graphs(graphs)
    for group in iso_groups:
        rep = group[0]
        aut = count_isomorphisms(graphs[rep], graphs[rep], [], [], depth=0)
