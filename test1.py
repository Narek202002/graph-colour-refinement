"""
Individualisation Refinement Algorithm for Graph Isomorphism (Counting Version)

This version uses colour refinement and an individualisation/refinement approach
to both test isomorphism and to count automorphisms (self‐isomorphisms) of a graph.
For automorphism counting, a modified recursion “breaks the symmetry” of ambiguous
cells by fixing one candidate from such a cell and then multiplying the recursive
result by the size of the cell.
"""

import sys
import time
import math
from collections import defaultdict
from graph_io import load_graph

    # ----------------------------------------------------------
    # Optimized Colour Refinement Routine
    # ----------------------------------------------------------
def refine_colors(graphs_to_refine, init_colors):
    """
    Performs colour refinement on the union of graphs in 'graphs_to_refine',
    starting from the initial colouring given by init_colors.
    Any vertex not in init_colors is assigned colour 0.

    Returns a dictionary mapping each vertex to its refined colour.
    """
    all_vertices = [v for graph in graphs_to_refine for v in graph.vertices]
    if not all_vertices:
        return {}
    colors = {v: init_colors.get(v, 0) for v in all_vertices}
    while True:
        new_signatures = {}
        for v in all_vertices:
            nbr_colors = tuple(sorted(colors[n] for n in v.neighbours))
            new_signatures[v] = (colors[v], nbr_colors)
        unique_signatures = sorted(set(new_signatures.values()))
        mapping = {sig: i for i, sig in enumerate(unique_signatures)}
        refined_colors = {v: mapping[new_signatures[v]] for v in all_vertices}
        if refined_colors == colors:
            break
        colors = refined_colors
    return colors

# ----------------------------------------------------------
# Helpers for Checking Balanced Colouring and Bijection
# ----------------------------------------------------------
def is_balanced(colors, G, H):
    """
    Checks whether the colour distributions in graphs G and H are the same.
    """
    freq_G = defaultdict(int)
    for v in G.vertices:
        freq_G[colors[v]] += 1
    freq_H = defaultdict(int)
    for v in H.vertices:
        freq_H[colors[v]] += 1
    if set(freq_G.keys()) != set(freq_H.keys()):
        return False
    for c in freq_G:
        if freq_G[c] != freq_H[c]:
            return False
    return True

def is_bijection(colors, G, H):
    """
    Checks whether the colouring is discrete (i.e. each vertex in G obtains a unique colour).
    """
    num_vertices = len(G.vertices)
    distinct_colors = len(set(colors[v] for v in G.vertices))
    return distinct_colors == num_vertices

# ----------------------------------------------------------
# Non-memoized Automorphism Counting with Symmetry Breaking
# ----------------------------------------------------------
def count_auto(D, G):
    """
    Recursively counts the number of automorphisms of graph G that extend the partial
    individualisation (fixed set) D. Here D is a list of vertices that have been fixed.

    When the colouring is not discrete, we choose an ambiguous cell (a cell with >1 vertex)
    and break the symmetry by fixing just one candidate (say, the first in that cell) and then
    multiplying the recursive count by the size of that cell. This ensures every automorphism
    is counted exactly once.
    """
    if len(D) == len(G.vertices):
        return 1
    # Initial colouring based on the fixed vertices D.
    init_colors = {v: i+1 for i, v in enumerate(D)}
    colors = refine_colors([G, G], init_colors)
    if not is_balanced(colors, G, G):
        return 0
    if is_bijection(colors, G, G):
        return 1
    # Group non-fixed vertices by their colour.
    groups = defaultdict(list)
    for v in G.vertices:
        if v not in D:
            groups[colors[v]].append(v)
    # Find an ambiguous cell (with more than one vertex).
    chosen_cell = None
    for cell in groups.values():
        if len(cell) > 1:
            if chosen_cell is None or len(cell) < len(chosen_cell):
                chosen_cell = cell
    if chosen_cell is None:
        # All non-fixed vertices are uniquely coloured.
        return 1
    # Break symmetry: pick one candidate from the ambiguous cell
    candidate = chosen_cell[0]
    sub_count = count_auto(D + [candidate], G)
    # Multiply by the number of vertices in the ambiguous cell
    return len(chosen_cell) * sub_count

def full_automorphism_count(G):
    """
    Returns the full automorphism group order of G by starting with an empty fixed set.
    """
    return int(round(count_auto([], G)))

# ----------------------------------------------------------
# Memoized Isomorphism Counting for Non-identical Graphs
# ----------------------------------------------------------
def count_isomorphisms_recursive(D, I, G, H, memo=None):
    """
    Recursively counts the number of isomorphisms from G to H that extend the partial mapping
    defined by lists D (vertices in G) and I (vertices in H).
    Uses memoization for efficiency.
    """
    if memo is None:
        memo = {}
    state_key = (tuple(id(v) for v in D), tuple(id(v) for v in I))
    if state_key in memo:
        return memo[state_key]
    if len(D) == len(G.vertices):
        memo[state_key] = 1
        return 1
    init_colors = {}
    for idx, v in enumerate(D):
        init_colors[v] = idx+1
    for idx, v in enumerate(I):
        init_colors[v] = idx+1
    colors = refine_colors([G, H], init_colors)
    if not is_balanced(colors, G, H):
        memo[state_key] = 0
        return 0
    if is_bijection(colors, G, H):
        memo[state_key] = 1
        return 1
    groupsG = defaultdict(list)
    groupsH = defaultdict(list)
    for v in G.vertices:
        if v not in D:
            groupsG[colors[v]].append(v)
    for v in H.vertices:
        if v not in I:
            groupsH[colors[v]].append(v)
    ambiguous_color = -1
    min_size = float('inf')
    for c in groupsG:
        if len(groupsG[c]) > 1 and len(groupsH.get(c, [])) > 1:
            if len(groupsG[c]) < min_size:
                min_size = len(groupsG[c])
                ambiguous_color = c
    if ambiguous_color == -1:
        memo[state_key] = 0
        return 0
    x = groupsG[ambiguous_color][0]
    total_count = 0
    for y in groupsH[ambiguous_color]:
        total_count += count_isomorphisms_recursive(D + [x], I + [y], G, H, memo)
    memo[state_key] = total_count
    return total_count

def count_isomorphisms(G, H):
    """
    Returns the number of isomorphisms between graphs G and H.
    When G is compared with itself, this is equivalent to the automorphism count.
    """
    if G is H:
        return full_automorphism_count(G)
    if len(G.vertices) != len(H.vertices):
        return 0
    try:
        if G.edge_count() != H.edge_count():
            return 0
    except AttributeError:
        print("Warning: Graph class does not have an edge_count method. Skipping edge count check.")
    return count_isomorphisms_recursive([], [], G, H)

# ----------------------------------------------------------
# Grouping Graphs by Isomorphism (Equivalence Classes)
# ----------------------------------------------------------
def group_isomorphic_graphs(graph_list):
    """
    Groups graphs from graph_list into isomorphism (equivalence) classes.
    Each group is a list of indices of graphs that are mutually isomorphic.
    """
    num_graphs = len(graph_list)
    if num_graphs == 0:
        return []
    groups = []
    assigned = [False] * num_graphs
    for i in range(num_graphs):
        if assigned[i]:
            continue
        current_group = [i]
        assigned[i] = True
        rep_graph = graph_list[i]
        for j in range(i+1, num_graphs):
            if not assigned[j]:
                candidate_graph = graph_list[j]
                if count_isomorphisms(rep_graph, candidate_graph) > 0:
                    current_group.append(j)
                    assigned[j] = True
        groups.append(current_group)
    return groups

# ----------------------------------------------------------
# New Function: Print Equivalence and Automorphism Classes
# ----------------------------------------------------------
def print_isomorphic_groups_with_automorphisms(filepath):
    """
    Reads a .grl file specified by 'filepath', groups graphs into isomorphism classes,
    and then prints each equivalence class along with the automorphism group order
    (as computed by full_automorphism_count on a representative graph).

    The output is in the format:

    <filename>

    Sets of isomorphic graphs with automorphisms:

    [0, 3]: 6
    [1, 4]: 1
    [2, 5]: 2
    """
    try:
        with open(filepath) as f:
            graphs, _ = load_graph(f, read_list=True)
    except FileNotFoundError:
        print(f"Error: File not found at '{filepath}'")
        return
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return

    print(filepath)
    print("\nSets of isomorphic graphs with automorphisms:\n")
    groups = group_isomorphic_graphs(graphs)
    for group in groups:
        rep_index = group[0]
        auto_count = full_automorphism_count(graphs[rep_index])
        print(f"{group}: {auto_count}")

# ----------------------------------------------------------
# Main Routine
# ----------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    else:
        input_file = "basic2025/basic01GI.grl"
        print(f"No input file specified, using default: {input_file}")
    start_time = time.time()
    print_isomorphic_groups_with_automorphisms(input_file)
    end_time = time.time()
    print(f"\nTotal execution time: {end_time - start_time:.3f} seconds")
