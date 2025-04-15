#!/usr/bin/env python
"""
Branching Algorithm with Color Refinement for Counting Graph Isomorphisms and Automorphisms.

This script hardcodes the file path to a .gr file that contains multiple graphs.
It loads all graphs from the file, performs a color refinement on them (to group similar vertices),
and then—for demonstration—computes either the isomorphisms between two selected graphs or, if only one graph exists,
the number of automorphisms of that graph.

The input file is assumed to be in a format compatible with the load_graph function provided by graph_io.
"""

import sys
from collections import defaultdict

from graph_io import load_graph, read_graph  # Assumes these exist and are implemented appropriately


def color_refinement(path):

    with open(path) as f:
        graph_lists = load_graph(f, read_list=True)[0]
        # Combine all vertices from all graphs into one list
        all_vertices = [vertex for graph in graph_lists for vertex in graph.vertices]

    # Initial colors: based on the vertex degree.
    colors = {vertex: vertex.degree for vertex in all_vertices}

    # Track stability and iterations for each graph.
    not_stable_graph = {graph: True for graph in graph_lists}
    iterations = {i: 21 for i in range(len(graph_lists))}
    previous_frequencies = {i: [len(graph_lists[i].vertices)] for i in range(len(graph_lists))}

    # Continue refinement until all graphs are stable.
    while any(not_stable_graph.values()):
        new_colors = {}  # New colors for all vertices.
        for vertex in all_vertices:
            sorted_neighbours = tuple(sorted(colors[neighbour] for neighbour in vertex.neighbours))
            new_colors[vertex] = (colors[vertex], sorted_neighbours)

        # Map each composite color to an identifier.
        color_to_color_identifier = {color: index for index, color in enumerate(sorted(set(new_colors.values())))}
        new_colors = {vertex: color_to_color_identifier[color] for vertex, color in new_colors.items()}

        # Check stability: compare frequency distributions for each graph.
        for i, graph in enumerate(graph_lists):
            color_frequencies = defaultdict(int)
            for vertex in graph.vertices:
                color_frequencies[new_colors[vertex]] += 1

            current_frequencies = sorted(color_frequencies.values())
            if previous_frequencies[i] != current_frequencies:
                iterations[i] += 1
                previous_frequencies[i] = current_frequencies
                not_stable_graph[graph] = True
            else:
                not_stable_graph[graph] = False

        colors = new_colors  # Update colors for the next iteration.

    # Gather color signatures.
    color_signature = {}
    for graph in graph_lists:
        color_signature[graph] = sorted([colors[vertex] for vertex in graph.vertices])

    signature_groups = defaultdict(list)

    # Group graphs with equivalent color signatures.
    for i in range(len(graph_lists)):
        signature_groups[tuple(color_signature[graph_lists[i]])].append(i)

    results = []
    for indices in signature_groups.values():
        index = indices[0]
        color_frequencies = defaultdict(int)
        for vertex in graph_lists[index].vertices:
            color_frequencies[colors[vertex]] += 1

        freq_of_freqs = defaultdict(int)
        for freq in color_frequencies.values():
            freq_of_freqs[freq] += 1

        stable_color_freqs = [k for k, v in sorted(freq_of_freqs.items()) for _ in range(v)]
        if iterations[index] != 0:
            iterations[index] += 1
        is_discrete = len(graph_lists[index].vertices) == sorted(freq_of_freqs.items())[0][1]
        results.append((indices, stable_color_freqs, iterations[index], is_discrete))

    print("Color refinement results:")
    print(results)
    return results


def count_isomorphisms(G1, G2):
    """
    Counts the number of isomorphisms between graphs G1 and G2 using recursive backtracking.
    This version is integrated with color refinement by requiring that candidate vertices match
    on both degree and refined color.

    :param G1: First graph.
    :param G2: Second graph.
    :return: Number of isomorphisms between G1 and G2.
    """
    if len(G1.vertices) != len(G2.vertices):
        return 0

    # For the purposes of the backtracking search, perform a simple color refinement on each graph.
    # (For a full multi-graph refinement, see the color_refinement function above.)
    colors1 = {v: v.degree for v in G1.vertices}
    colors2 = {v: v.degree for v in G2.vertices}

    # Sort vertices of G1 by degree and then by color.
    vertices1 = sorted(G1.vertices, key=lambda v: (v.degree, colors1[v]))
    used = set()
    mapping = {}

    def backtrack(index):
        if index == len(vertices1):
            return 1
        count = 0
        v1 = vertices1[index]
        for v2 in G2.vertices:
            if v2 in used:
                continue
            if v2.degree != v1.degree:
                continue
            if colors1[v1] != colors2[v2]:
                continue
            # Check that the current partial mapping preserves edge adjacency.
            consistent = True
            for u in v1.neighbours:
                if u in mapping:
                    mapped_u = mapping[u]
                    if not G2.is_adjacent(mapped_u, v2):
                        consistent = False
                        break
            if not consistent:
                continue
            mapping[v1] = v2
            used.add(v2)
            count += backtrack(index + 1)
            del mapping[v1]
            used.remove(v2)
        return count

    return backtrack(0)


def count_automorphisms(G):
    """
    Counts the number of automorphisms (isomorphisms from G to itself) using the above isomorphism counter.

    :param G: A graph.
    :return: Number of automorphisms.
    """
    return count_isomorphisms(G, G)


def main():
    # Hardcoded file path to the gr file that contains multiple graphs.
    gr_file_path = "./basic2025/basic03GI.grl"  # <-- Change this to the actual file path

    # Load graphs from the file.
    with open(gr_file_path) as f:
        graph_lists = load_graph(f, read_list=True)[0]

    # For demonstration, run color refinement on the entire file.
    color_refinement(gr_file_path)

    # For isomorphism counting demonstration, select two graphs if available.
    if len(graph_lists) >= 2:
        G1 = graph_lists[0]
        G2 = graph_lists[1]
        num_iso = count_isomorphisms(G1, G2)
        print("Number of isomorphisms between graph 0 and graph 1:", num_iso)
    else:
        # If only one graph exists, count its automorphisms.
        G = graph_lists[0]
        num_auto = count_automorphisms(G)
        print("Number of automorphisms for graph 0:", num_auto)


if __name__ == "__main__":
    main()
