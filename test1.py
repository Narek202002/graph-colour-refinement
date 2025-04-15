#!/usr/bin/env python3
"""
Individualisation Refinement Algorithm for Graph Isomorphism

This implementation uses a colour refinement routine and an
individualisation/refinement approach to determine graph isomorphism.
It leverages the transitivity of isomorphism to efficiently group graphs
into equivalence classes.
"""

import sys
import time
from collections import defaultdict
# Assuming graph_io.py defines a Graph class with vertices (having neighbours and label)
# and load_graph function. If not, these need to be defined appropriately.
# Make sure graph_io is in the same directory or accessible via PYTHONPATH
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

    # Precompute neighbour lists for efficiency if graphs are large
    # For simplicity here, we access neighbours directly. If performance is
    # critical on huge graphs, a cache like in the original could be used.
    # neighbour_cache = {v: v.neighbours for v in all_vertices}

    # Initialize colours. Use object ID as key if vertices aren't hashable otherwise.
    colors = {v: init_colors.get(v, 0) for v in all_vertices}

    while True:
        new_signatures = {}
        for v in all_vertices:
            # Get colours of neighbours, sort them to make the signature canonical
            nbr_colors = tuple(sorted(colors[n] for n in v.neighbours))
            # Signature includes current color and sorted neighbour colors
            new_signatures[v] = (colors[v], nbr_colors)

        # Map unique signatures to new integer colours (0, 1, 2...)
        unique_signatures = sorted(list(set(new_signatures.values())))
        mapping = {sig: i for i, sig in enumerate(unique_signatures)}

        refined_colors = {v: mapping[new_signatures[v]] for v in all_vertices}

        if refined_colors == colors:
            break # Colors stabilized
        colors = refined_colors

    # Optionally update vertex labels (useful for debugging)
    # for v in all_vertices:
    #     v.label = colors[v]
    return colors


# ----------------------------------------------------------
# Helpers for checking balanced colouring and bijection
# ----------------------------------------------------------
def is_balanced(colors, G, H):
    """Checks if the colour distribution is the same in G and H."""
    freq_G = defaultdict(int)
    for v in G.vertices:
        freq_G[colors[v]] += 1

    freq_H = defaultdict(int)
    for v in H.vertices:
        freq_H[colors[v]] += 1

    # Check if the set of colours and their frequencies match
    if set(freq_G.keys()) != set(freq_H.keys()):
        return False
    for c in freq_G:
        if freq_G[c] != freq_H[c]:
            return False
    return True


def is_bijection(colors, G, H):
    """Checks if the colouring defines a bijection (all colours unique)."""
    # If balanced, we only need to check one graph
    num_vertices = len(G.vertices)
    num_distinct_colors_G = len(set(colors[v] for v in G.vertices))
    return num_distinct_colors_G == num_vertices


# ----------------------------------------------------------
# Individualisation Refinement Algorithm (Boolean Version)
# ----------------------------------------------------------
def check_isomorphism_recursive(D, I, G, H, memo=None):
    """
    Recursively checks if an isomorphism exists from G to H that respects the
    partial mapping defined by individualisation (D, I).
    D and I are lists of vertices (from G and H respectively) that are mapped.
    Returns True if an isomorphism is found, False otherwise.
    Uses memoisation.
    """
    if memo is None:
        memo = {}

    # Create a hashable state key (using vertex IDs is safer)
    state_key = (tuple(id(v) for v in D), tuple(id(v) for v in I))
    if state_key in memo:
        return memo[state_key]

    # Base case: If all vertices of G are individualized, we found a mapping.
    # The refinement checks ensure it's valid.
    if len(D) == len(G.vertices):
        memo[state_key] = True
        return True

    # Define initial colouring based on the individualised vertices D and I.
    # Vertices in D and I get unique positive integers, others get 0.
    init_colors = {}
    for i, v in enumerate(D):
        init_colors[v] = i + 1 # Assign unique color based on position in D
    for i, v in enumerate(I):
        # Check if a vertex from H is already colored by D (shouldn't happen if G!=H)
        if v in init_colors and init_colors[v] != i + 1:
             # This indicates an inconsistent mapping attempt
             memo[state_key] = False
             return False
        init_colors[v] = i + 1 # Assign unique color based on position in I

    # Refine colours starting from the initial assignment
    colors = refine_colors([G, H], init_colors)

    # Check if the refined colouring is balanced
    if not is_balanced(colors, G, H):
        memo[state_key] = False
        return False

    # Check if the colouring defines a bijection (isomorphism found)
    if is_bijection(colors, G, H):
        memo[state_key] = True
        return True

    # If not a bijection, find an ambiguous colour class to branch on.
    # An ambiguous class has more than one vertex of that colour in both graphs.
    groupsG = defaultdict(list)
    groupsH = defaultdict(list)
    for v in G.vertices:
        # Only consider non-individualized vertices for branching
        if v not in D:
            groupsG[colors[v]].append(v)
    for v in H.vertices:
        # Only consider non-individualized vertices for branching
        if v not in I:
            groupsH[colors[v]].append(v)

    ambiguous_color = -1 # Use -1 to indicate not found
    min_size = float('inf')
    # Choose the smallest ambiguous class for efficiency (heuristic)
    for c in groupsG:
        if len(groupsG[c]) > 1 and len(groupsH.get(c, [])) > 1:
             if len(groupsG[c]) < min_size:
                 min_size = len(groupsG[c])
                 ambiguous_color = c
            # break # Found one ambiguous color, can stop searching

    # If no ambiguous colour class exists, but it's not a bijection,
    # then no isomorphism exists along this path.
    if ambiguous_color == -1:
        memo[state_key] = False
        return False

    # Branch: Pick one vertex 'x' from the ambiguous class in G.
    # Try mapping 'x' to each vertex 'y' in the corresponding class in H.
    x = groupsG[ambiguous_color][0] # Pick the first vertex in G's group

    for y in groupsH[ambiguous_color]:
        # Recursively check if an isomorphism exists with the extended mapping
        if check_isomorphism_recursive(D + [x], I + [y], G, H, memo):
            memo[state_key] = True # Found an isomorphism down this branch
            return True # No need to check other mappings for 'x'

    # If no mapping for 'x' led to an isomorphism
    memo[state_key] = False
    return False


# ----------------------------------------------------------
# Top-Level Isomorphism Check
# ----------------------------------------------------------
def are_graphs_isomorphic(G, H):
    """
    Checks if graphs G and H are isomorphic using the recursive helper.
    Performs basic checks first.
    """
    # Basic invariants: must have same number of vertices and edges
    if len(G.vertices) != len(H.vertices):
        return False
    # Edge count check requires iterating or storing edge count on graph object
    # Assuming Graph class has an edge_count() method or similar
    try:
         if G.edge_count() != H.edge_count():
             return False
    except AttributeError:
         print("Warning: Graph class does not have edge_count method. Skipping edge count check.")
         pass # Or implement edge counting here if needed

    # Optional: Check degree sequences (can be faster than full refinement)
    # degrees_G = sorted(len(v.neighbours) for v in G.vertices)
    # degrees_H = sorted(len(v.neighbours) for v in H.vertices)
    # if degrees_G != degrees_H:
    #     return False

    # Call the recursive function with empty initial mappings
    return check_isomorphism_recursive([], [], G, H)


# ----------------------------------------------------------
# Grouping Graphs using Transitive Isomorphism
# ----------------------------------------------------------
def group_isomorphic_graphs(graph_list):
    """
    Groups graphs from graph_list into isomorphism classes.
    Uses transitivity: compares each graph only to representatives of existing classes.

    Args:
        graph_list: A list of Graph objects.

    Returns:
        A list of lists, where each inner list contains the *indices* of isomorphic
        graphs from the original graph_list.
    """
    num_graphs = len(graph_list)
    if num_graphs == 0:
        return []

    groups = [] # List of lists, each inner list holds indices of isomorphic graphs
    assigned = [False] * num_graphs # Keep track of which graphs are already grouped

    for i in range(num_graphs):
        if assigned[i]:
            continue # Skip if already part of a group

        # Start a new group with graph i as the representative
        current_group = [i]
        assigned[i] = True
        representative_graph = graph_list[i]

        # Compare subsequent unassigned graphs to the representative of this new group
        for j in range(i + 1, num_graphs):
            if not assigned[j]:
                candidate_graph = graph_list[j]
                # Check isomorphism ONLY with the representative
                if are_graphs_isomorphic(representative_graph, candidate_graph):
                    current_group.append(j)
                    assigned[j] = True # Mark as assigned

        groups.append(current_group)

    return groups


# ----------------------------------------------------------
# Main Routine
# ----------------------------------------------------------
if __name__ == "__main__":
    # Use a fixed input file or take from command line
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    else:
        # Default file path - CHANGE AS NEEDED
        input_file = "./basic2025/basic07GIAut.grl"
        print(f"No input file specified, using default: {input_file}")

    try:
        start_time = time.time()
        with open(input_file) as f:
            # Assuming load_graph returns a list of Graph objects
            graphs, options = load_graph(f, read_list=True)
        num_graphs = len(graphs)
        print(f"\nLoaded {num_graphs} graphs from '{input_file}'")

        if num_graphs < 1:
            print("No graphs found in the file.")
        else:
            print("\nGrouping graphs by isomorphism...")
            # Group graphs using the transitive approach
            isomorphism_classes = group_isomorphic_graphs(graphs)

            print("\nIsomorphism Equivalence Classes:")
            for i, group_indices in enumerate(isomorphism_classes):
                # Format output as [g1_idx, g2_idx, ...]
                group_str = ", ".join(map(str, group_indices))
                print(f"Class {i + 1}: [{group_str}]")

        end_time = time.time()
        print(f"\nTotal execution time: {end_time - start_time:.3f} seconds")

    except FileNotFoundError:
        print(f"Error: Input file not found at '{input_file}'")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

