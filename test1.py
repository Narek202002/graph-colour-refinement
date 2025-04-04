import os
import sys
import time
from graph import Graph, Vertex  # Import Vertex directly
from graph_io import load_graph
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
import threading

#####################################
# Basic Colour Refinement Section (from old code)
#####################################

def basic_colorref(path):
    with open(path) as f:
        graph_lists = load_graph(f, read_list=True)[0]
        all_vertices = [vertex for graph in graph_lists for vertex in graph.vertices]

    colors = {vertex: vertex.degree for vertex in all_vertices}
    neighbor_map = {vertex: vertex.neighbours for vertex in all_vertices}

    not_stable_graph = {graph: True for graph in graph_lists}
    iterations = {i: 0 for i in range(len(graph_lists))}
    previous_frequencies = {i: [len(graph_lists[i].vertices)] for i in range(len(graph_lists))}

    while any(not_stable_graph.values()):
        new_colors = {
            vertex: (colors[vertex], tuple(sorted(colors[neighbour] for neighbour in neighbor_map[vertex])))
            for vertex in all_vertices
        }
        color_to_color_identifier = {sig: idx for idx, sig in enumerate(sorted(set(new_colors.values())))}
        new_colors = {vertex: color_to_color_identifier[sig] for vertex, sig in new_colors.items()}

        refinement_occurred = False
        for i, graph in enumerate(graph_lists):
            color_frequencies = Counter(new_colors[vertex] for vertex in graph.vertices)
            current_frequencies = sorted(color_frequencies.values())
            if previous_frequencies[i] != current_frequencies:
                iterations[i] += 1
                previous_frequencies[i] = current_frequencies
                not_stable_graph[graph] = True
                refinement_occurred = True
            else:
                not_stable_graph[graph] = False
        if refinement_occurred:
            for i, graph in enumerate(graph_lists):
                if not_stable_graph[graph]:
                    iterations[i] += 1
        colors = new_colors

    color_signature = {graph: sorted(colors[vertex] for vertex in graph.vertices)
                        for graph in graph_lists}
    signature_groups = {}
    for i, graph in enumerate(graph_lists):
        key = tuple(color_signature[graph])
        signature_groups.setdefault(key, []).append(i)

    results = []
    for indices in signature_groups.values():
        index = indices[0]
        color_frequencies = Counter(colors[vertex] for vertex in graph_lists[index].vertices)
        freq_of_freqs = Counter(color_frequencies.values())
        stable_color_freqs = sorted(k for k, v in freq_of_freqs.items() for _ in range(v))
        if iterations[index] != 0:
            iterations[index] += 2
        is_discrete = len(graph_lists[index].vertices) == sorted(freq_of_freqs.items())[0][1]
        results.append((indices, stable_color_freqs, iterations[index], is_discrete))

    print(results)
    return results

#####################################
# Basic Iterative Refinement for Isomorphism (from old code)
#####################################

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

def refine_union_with_initial(union, initial_col):
    return basic_refine_union_isomorphism(union, initial_col)

#####################################
# Individualisation Refinement Section (from old code with memoization and parallelization)
#####################################

def memoize(func):
    """A simple decorator for memoizing function results."""
    cache = {}
    lock = threading.Lock()
    def wrapper(*args, **kwargs):
        hashable_args = tuple(convert_to_hashable(arg) for arg in args)
        hashable_kwargs = tuple(sorted(kwargs.items()))
        key = (hashable_args, hashable_kwargs)
        with lock:
            if key in cache:
                return cache[key]
        result = func(*args, **kwargs)
        with lock:
            cache[key] = result
        return result
    return wrapper

def convert_to_hashable(obj):
    if isinstance(obj, dict):
        return tuple(sorted((k, convert_to_hashable(v)) for k, v in obj.items()))
    elif isinstance(obj, list) or isinstance(obj, tuple) or isinstance(obj, set):
        if obj and all(isinstance(item, Vertex) for item in obj):
            return tuple(sorted(obj, key=lambda v: id(v)))
        else:
            return tuple(sorted(convert_to_hashable(item) for item in obj))
    else:
        return obj

def _count_isomorphisms_helper(args):
    G, H, D, I, depth = args
    return count_isomorphisms(G, H, D, I, depth)

@memoize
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

    if len(candH) > 4:  # Threshold for parallelization
        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(_count_isomorphisms_helper, (G, H, D + (x,), I + (y,), depth + 1)) for y in candH]
            for future in as_completed(futures):
                num += future.result()
    else:
        for y in candH:
            num += count_isomorphisms(G, H, D + (x,), I + (y,), depth + 1)

    return num

# Helper function for parallel graph comparison.
def compare_graphs(args):
    i, j, graph_i, graph_j = args
    iso_count = count_isomorphisms(graph_i, graph_j, (), (), depth=0)
    return (i, j, iso_count)

def group_isomorphic_graphs(graphs):
    n = len(graphs)
    iso_relation = [set([i]) for i in range(n)]
    # Create tasks for each unique graph pair.
    tasks = [(i, j, graphs[i], graphs[j]) for i in range(n) for j in range(i+1, n)]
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
    basic_results = basic_colorref(file_path)
    with open(file_path, 'r') as f_in:
        graphs, _ = load_graph(f_in, read_list=True)
    iso_groups = group_isomorphic_graphs(graphs)
    group_info = []
    for group in iso_groups:
        rep = group[0]
        aut = count_isomorphisms(graphs[rep], graphs[rep], (), (), depth=0)
        group_info.append((group, aut))
    end = time.time()
    results = {
        'basic': basic_results,
        'iso_groups': group_info,
        'time': end - start
    }
    print(f"Time for {file_path}: {end - start:.2f} seconds")
    print(f"Isomorphism Groups with Automorphisms:")
    for group, aut_count in group_info:
        print(f"{group}: {aut_count}")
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
        input_path = "./SampleGraphSetBranching"
    if os.path.isdir(input_path):
        overall_results = process_directory(input_path)
        print("\nOverall Results:")
        for file, results in overall_results.items():
            print(f"\nFile: {file}")
            print("Time taken: {:.2f} seconds".format(results['time']))
    elif os.path.isfile(input_path):
        process_file(input_path)
    else:
        print("Invalid input. Please provide a valid file or directory.")

if __name__ == '__main__':
    main()