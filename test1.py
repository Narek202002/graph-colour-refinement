import os
import sys
import time
from graph import Graph
from graph_io import load_graph
from collections import defaultdict, Counter, deque
from concurrent.futures import ProcessPoolExecutor

# Global cache to avoid repeated exploration of the same prescribed mapping.
visited_prescribed = set()

#####################################
# Fast Partition/Colour Refinement
#####################################

def fast_color_refinement(vertices, neighbor_map):
    """
    Compute a stable colouring (partition) of vertices using fast partition refinement.
    vertices: list of vertex objects.
    neighbor_map: dict mapping each vertex to its list of neighbors.
    The initial colouring groups vertices by degree.
    Returns:
        vertex_color: dict mapping each vertex to its final colour.
        partition: dict mapping each colour to the set of vertices with that colour.
    """
    vertex_color = {}
    partition = defaultdict(set)
    for v in vertices:
        col = v.degree  # initial colour based on degree
        vertex_color[v] = col
        partition[col].add(v)

    Q = deque(partition.keys())
    new_color_counter = max(partition.keys()) + 1 if partition else 0

    while Q:
        pivot_color = Q.popleft()
        pivot_set = partition[pivot_color]
        if not pivot_set:
            continue
        affected_count = defaultdict(int)
        for u in pivot_set:
            for w in neighbor_map[u]:
                affected_count[w] += 1
        affected_colors = {vertex_color[w] for w in affected_count}
        for col in affected_colors:
            groups = defaultdict(set)
            for v in partition[col]:
                groups[affected_count.get(v, 0)].add(v)
            if len(groups) <= 1:
                continue
            largest_key = max(groups, key=lambda k: len(groups[k]))
            partition[col] = groups[largest_key]
            for v in groups[largest_key]:
                vertex_color[v] = col
            for key, group in groups.items():
                if key == largest_key:
                    continue
                new_col = new_color_counter
                new_color_counter += 1
                for v in group:
                    vertex_color[v] = new_col
                partition[new_col] = group
                Q.append(new_col)
    return vertex_color, partition

def fast_colorref(path):
    """
    Loads graphs from the file at 'path', computes a fast partition refinement
    on the combined vertices (so that the same colours are used across graphs),
    and then groups graphs by their final colour signature.
    """
    with open(path) as f:
        graph_lists = load_graph(f, read_list=True)[0]
        all_vertices = [vertex for graph in graph_lists for vertex in graph.vertices]
    neighbor_map = {vertex: vertex.neighbours for vertex in all_vertices}
    vertex_color, partition = fast_color_refinement(all_vertices, neighbor_map)
    color_signature = {
        graph: sorted(vertex_color[vertex] for vertex in graph.vertices)
        for graph in graph_lists
    }
    signature_groups = defaultdict(list)
    for i, graph in enumerate(graph_lists):
        key = tuple(color_signature[graph])
        signature_groups[key].append(i)
    results = []
    for indices in signature_groups.values():
        index = indices[0]
        color_frequencies = Counter(vertex_color[vertex] for vertex in graph_lists[index].vertices)
        freq_of_freqs = Counter(color_frequencies.values())
        stable_color_freqs = sorted(k for k, v in freq_of_freqs.items() for _ in range(v))
        is_discrete = (len(graph_lists[index].vertices) == min(color_frequencies.values()))
        results.append((indices, stable_color_freqs, None, is_discrete))
    print(results)
    return results

#####################################
# Automorphism Group Generation with Pruning
#####################################

# Wrapper class for vertex copies.
class VertexCopy:
    def __init__(self, original, index):
        self.original = original    # reference to original vertex
        self._graph_index = index   # 0 for "domain", 1 for "image"
        self.degree = original.degree
        self.neighbours = []        # will be filled in later
    def __hash__(self):
        return hash((self.original, self._graph_index))
    def __eq__(self, other):
        return (self.original, self._graph_index) == (other.original, other._graph_index)
    def __repr__(self):
        return f"Copy({self.original}, {self._graph_index})"

def copy_vertices(G):
    """
    Create two copies of the vertex set of G.
    Returns (V0, V1, mapping0, mapping1) where V0 and V1 are lists of VertexCopy,
    and mapping0, mapping1 map original vertices to their copies.
    """
    V0, V1 = [], []
    mapping0, mapping1 = {}, {}
    for v in G.vertices:
        v0 = VertexCopy(v, 0)
        v1 = VertexCopy(v, 1)
        V0.append(v0)
        V1.append(v1)
        mapping0[v] = v0
        mapping1[v] = v1
    for v in G.vertices:
        v0 = mapping0[v]
        v1 = mapping1[v]
        for w in v.neighbours:
            v0.neighbours.append(mapping0[w])
            v1.neighbours.append(mapping1[w])
    return V0, V1, mapping0, mapping1

def basic_refine_union_isomorphism(union, initial_col=None):
    if initial_col is None:
        colors = {v: v.degree for v in union}
    else:
        colors = {v: initial_col.get(v, v.degree) for v in union}
    neighbor_map = {v: v.neighbours for v in union}
    while True:
        new_colors = {
            v: (colors[v], tuple(sorted(colors[w] for w in neighbor_map[v])))
            for v in union
        }
        color_to_id = {sig: idx for idx, sig in enumerate(sorted(set(new_colors.values())))}
        new_colors = {v: color_to_id[new_colors[v]] for v in union}
        if all(new_colors[v] == colors[v] for v in union):
            break
        colors = new_colors
    return colors

def find_unique_automorphism(G, D, I):
    """
    Given a graph G and prescribed mapping (D, I) (lists of original vertices),
    try to compute the unique automorphism f of G that follows (D, I) using colour refinement.
    Returns:
       - A dict f mapping original vertices to original vertices if the refinement is discrete.
       - The string "multiple" if the refinement is not discrete.
       - None if no automorphism follows (D, I).
    """
    V0, V1, mapping0, mapping1 = copy_vertices(G)
    union = V0 + V1
    initial_col = {v: v.degree for v in union}
    new_color = max(initial_col.values()) + 1
    for x, y in zip(D, I):
        v0 = mapping0[x]
        v1 = mapping1[y]
        initial_col[v0] = new_color
        initial_col[v1] = new_color
        new_color += 1
    refined = basic_refine_union_isomorphism(union, initial_col)
    groups = defaultdict(list)
    for v in union:
        groups[refined[v]].append(v)
    f = {}
    for col, group in groups.items():
        count0 = sum(1 for v in group if v._graph_index == 0)
        count1 = sum(1 for v in group if v._graph_index == 1)
        if count0 != count1:
            return None  # inconsistency: no automorphism follows.
        if count0 > 1:
            return "multiple"
        # Exactly one in each copy; record the mapping.
        for v in group:
            if v._graph_index == 0:
                domain_v = v
            else:
                image_v = v
        f[domain_v.original] = image_v.original
    return f

def in_generating_set(X, f):
    for g in X:
        if f == g:
            return True
    return False

def generate_automorphisms(D, I, G, X, depth=0):
    # Build a key for the prescribed mapping (using original vertex IDs)
    key = (tuple(id(x) for x in D), tuple(id(y) for y in I))
    if key in visited_prescribed:
        return
    visited_prescribed.add(key)
    # Terminate if recursion is too deep or if mapping covers all vertices.
    if depth > len(G.vertices) or len(D) >= len(G.vertices):
        return
    f = find_unique_automorphism(G, D, I)
    if f is None:
        return
    if f != "multiple":
        if not in_generating_set(X, f):
            X.append(f)
            print("Found unique automorphism:", f)
        return
    # If the prescribed mapping is trivial (D equals I) and nonempty, prune further.
    if D and D == I:
        return
    # Use fast colour refinement on G to choose a branching cell.
    vertex_color, partition = fast_color_refinement(G.vertices, {v: v.neighbours for v in G.vertices})
    branching_cell = None
    for col, cell in partition.items():
        if len(cell) >= 2:
            branching_cell = cell
            break
    if branching_cell is None:
        return
    x = next(iter(branching_cell))
    candidates = list(branching_cell)
    if x in candidates:
        candidates.remove(x)
        candidates.insert(0, x)
    for y in candidates:
        D_new = D + [x]
        I_new = I + [y]
        generate_automorphisms(D_new, I_new, G, X, depth+1)

#####################################
# Basic Iterative Refinement for Isomorphism
#####################################

def basic_refine_union_isomorphism_wrapper(union, initial_col=None):
    return basic_refine_union_isomorphism(union, initial_col)

def refine_union_with_initial(union, initial_col):
    return basic_refine_union_isomorphism(union, initial_col)

#####################################
# Individualisation Refinement for Isomorphism (unchanged)
#####################################

def count_isomorphisms(G, H, D, I, depth=0):
    union = [v for v in G.vertices] + [v for v in H.vertices]
    for v in G.vertices:
        v._graph_index = 0
    for v in H.vertices:
        v._graph_index = 1
    initial_col = {v: 1 for v in union}
    for i, x in enumerate(D):
        initial_col[x] = i + 2
    for i, y in enumerate(I):
        initial_col[y] = i + 2
    col = basic_refine_union_isomorphism(union, initial_col)
    distG = Counter(col[v] for v in union if v._graph_index == 0)
    distH = Counter(col[v] for v in union if v._graph_index == 1)
    for c in set(distG.keys()).union(distH.keys()):
        if distG.get(c, 0) != distH.get(c, 0):
            return 0
    if all(count == 1 for count in distG.values()):
        return 1
    chosen_color = next((c for c in distG if distG[c] > 1), None)
    if chosen_color is None:
        return 0
    candG = [v for v in union if v._graph_index == 0 and col[v] == chosen_color]
    candH = [v for v in union if v._graph_index == 1 and col[v] == chosen_color]
    num = 0
    x = max(candG, key=lambda v: v.degree)
    candH = sorted(candH, key=lambda v: v.degree, reverse=True)
    for y in candH:
        num += count_isomorphisms(G, H, D + [x], I + [y], depth + 1)
    return num

def compare_graphs(args):
    i, j, graph_i, graph_j = args
    iso_count = count_isomorphisms(graph_i, graph_j, [], [], depth=0)
    return (i, j, iso_count)

def group_isomorphic_graphs(graphs):
    n = len(graphs)
    iso_relation = [set([i]) for i in range(n)]
    tasks = [(i, j, graphs[i], graphs[j]) for i in range(n) for j in range(i + 1, n)]
    with ProcessPoolExecutor() as executor:
        for i, j, iso_count in executor.map(compare_graphs, tasks):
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
                    stack.extend(v for v in iso_relation[u] if not visited[v])
            groups.append(sorted(comp))
    return groups

#####################################
# Main: Process One File or a Directory
#####################################

def process_file(file_path):
    print(f"\nProcessing file: {file_path}")
    start = time.time()
    fast_results = fast_colorref(file_path)
    with open(file_path, 'r') as f_in:
        graphs, _ = load_graph(f_in, read_list=True)
    iso_groups = group_isomorphic_graphs(graphs)
    group_info = []
    for group in iso_groups:
        rep = group[0]
        aut = count_isomorphisms(graphs[rep], graphs[rep], [], [], depth=0)
        group_info.append((group, aut))
    X = []
    generate_automorphisms([], [], graphs[0], X)
    print("Generating set for Aut(graph 0):", X)
    end = time.time()
    results = {
        'fast': fast_results,
        'iso_groups': group_info,
        'time': end - start
    }
    print(f"Time for {file_path}: {end - start:.2f} seconds")
    print(results)
    return results

def process_directory(directory):
    files = [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.grl')]
    all_results = {}
    for file in files:
        result = process_file(file)
        all_results[file] = result
    return all_results

def main():
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    else:
        input_path = "./SampleGraphSetBranching/cubes5.grl"
    if os.path.isdir(input_path):
        overall_results = process_directory(input_path)
        print("\nOverall Results:")
        for file, results in overall_results.items():
            print(f"\nFile: {file}")
            print("Fast refinement groups:", results['fast'])
            print("Isomorphism groups (with automorphism counts):", results['iso_groups'])
            print("Time taken: {:.2f} seconds".format(results['time']))
    elif os.path.isfile(input_path):
        process_file(input_path)
    else:
        print("Invalid input. Please provide a valid file or directory.")

if __name__ == '__main__':
    main()
