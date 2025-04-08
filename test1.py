import os
import sys
import time
from graph import Graph, Vertex, Edge
from graph_io import load_graph
from collections import defaultdict, Counter


def color_refinement(G):
    """
    Perform color refinement to partition vertices.
    Returns a dictionary mapping vertices to their color.
    """
    # Initial coloring by degree
    colors = {v: v.degree for v in G.vertices}

    stable = False
    while not stable:
        stable = True
        # For each vertex, create a signature based on neighbors' colors
        new_colors = {}
        for v in G.vertices:
            # Create signature: (current color, multiset of neighbor colors)
            neighbor_colors = sorted(colors[n] for n in v.neighbours)
            signature = (colors[v], tuple(neighbor_colors))
            new_colors[v] = signature

        # Assign new integer colors based on signatures
        color_map = {sig: i for i, sig in enumerate(sorted(set(new_colors.values())))}
        new_int_colors = {v: color_map[sig] for v, sig in new_colors.items()}

        # Check if refinement was done
        if any(colors[v] != new_int_colors[v] for v in G.vertices):
            stable = False

        colors = new_int_colors

    return colors


def count_isomorphisms(G, H, g_to_h=None, h_to_g=None, g_colors=None, h_colors=None, depth=0):
    """
    Optimized isomorphism counter using color refinement and smart vertex selection.
    """
    if g_to_h is None:
        g_to_h = {}
        h_to_g = {}

        # Perform color refinement if not provided
        if g_colors is None:
            g_colors = color_refinement(G)
        if h_colors is None:
            h_colors = color_refinement(H)

        # Quick check: color distributions must match
        g_color_counts = Counter(g_colors.values())
        h_color_counts = Counter(h_colors.values())
        if g_color_counts != h_color_counts:
            return 0

    # If all vertices are mapped, we found an isomorphism
    if len(g_to_h) == len(G.vertices):
        return 1

    # Choose unmapped vertex from G with most mapped neighbors (most constrained)
    unmapped_g = [(v, sum(1 for n in v.neighbours if n in g_to_h))
                  for v in G.vertices if v not in g_to_h]
    g_vertex, _ = max(unmapped_g, key=lambda x: x[1])

    # Get candidates from H with same color
    g_color = g_colors[g_vertex]
    candidates = [v for v in H.vertices
                  if v not in h_to_g and g_color == h_colors[v]]

    # Optimization: Sort candidates by how many mapped neighbors they share
    # This promotes early success or failure
    def candidate_score(h_v):
        shared_mapped = 0
        for g_n in g_vertex.neighbours:
            if g_n in g_to_h and g_to_h[g_n] in h_v.neighbours:
                shared_mapped += 1
        return shared_mapped

    candidates.sort(key=candidate_score, reverse=True)

    count = 0
    for h_vertex in candidates:
        # Check if mapping g_vertex to h_vertex preserves adjacency with mapped vertices
        valid = True
        for g_n in g_vertex.neighbours:
            if g_n in g_to_h:
                h_n = g_to_h[g_n]
                if not h_vertex.is_adjacent(h_n):
                    valid = False
                    break

        if not valid:
            continue

        # Also check the other direction
        for g_n in g_to_h:
            h_n = g_to_h[g_n]
            if g_vertex.is_adjacent(g_n) != h_vertex.is_adjacent(h_n):
                valid = False
                break

        if valid:
            # Add the mapping and continue
            g_to_h[g_vertex] = h_vertex
            h_to_g[h_vertex] = g_vertex

            # Recurse
            count += count_isomorphisms(G, H, g_to_h, h_to_g, g_colors, h_colors, depth + 1)

            # Backtrack
            del g_to_h[g_vertex]
            del h_to_g[h_vertex]

    return count


def count_automorphisms(G):
    """Optimized automorphism counter."""
    # Perform color refinement on G
    g_colors = color_refinement(G)

    # Create a copy of the graph
    H = Graph(directed=G.directed)
    vertex_map = {}

    # Copy vertices
    for v in G.vertices:
        new_v = Vertex(H, v.label)
        H.add_vertex(new_v)
        vertex_map[v] = new_v

    # Copy edges
    for v in G.vertices:
        for n in v.neighbours:
            if not H.find_edge(vertex_map[v], vertex_map[n]):
                new_edge = Edge(vertex_map[v], vertex_map[n])
                H.add_edge(new_edge)

    # Map colors to the new graph
    h_colors = {vertex_map[v]: color for v, color in g_colors.items()}

    # Optimization: pre-map vertices with unique colors
    g_to_h = {}
    h_to_g = {}

    # Group vertices by color
    color_classes = defaultdict(list)
    for v, color in g_colors.items():
        color_classes[color].append(v)

    # For colors with only one vertex, mapping is forced
    for color, vertices in color_classes.items():
        if len(vertices) == 1:
            g_v = vertices[0]
            h_v = vertex_map[g_v]
            g_to_h[g_v] = h_v
            h_to_g[h_v] = g_v

    return count_isomorphisms(G, H, g_to_h, h_to_g, g_colors, h_colors)


def process_gr_file(file_path):
    """Process a single graph file (.gr) - compute automorphisms only"""
    print(f"\nProcessing graph file: {file_path}")
    start = time.time()

    with open(file_path, 'r') as f_in:
        # Load a single graph from a .gr file
        G = load_graph(f_in)

    # Calculate automorphisms
    print(f"Calculating automorphisms...")
    start_aut = time.time()
    aut = count_automorphisms(G)
    end_aut = time.time()
    print(f"  Found {aut} automorphisms in {end_aut - start_aut:.2f} seconds")

    end = time.time()
    print(f"Total time for {file_path}: {end - start:.2f} seconds")

    return {
        'automorphisms': aut,
        'time': end - start
    }


def process_grl_file(file_path):
    """Process a graph list file (.grl) - find equivalence classes and automorphisms if needed"""
    print(f"\nProcessing graph list file: {file_path}")
    start = time.time()

    with open(file_path, 'r') as f_in:
        # Load a list of graphs from a .grl file
        graphs, _ = load_graph(f_in, read_list=True)

    # Determine if we need to compute automorphisms
    compute_automorphisms = "basicgiaut" in file_path.lower()

    # Group isomorphic graphs
    print("Finding isomorphic groups...")
    isomorphic_groups = []
    visited = [False] * len(graphs)

    # First, use color refinement to quickly rule out non-isomorphic graphs
    colors = [color_refinement(G) for G in graphs]
    signatures = {}

    # Group by color signatures
    for i, graph_colors in enumerate(colors):
        color_counts = Counter(graph_colors.values())
        sig = tuple(sorted(color_counts.items()))
        if sig not in signatures:
            signatures[sig] = []
        signatures[sig].append(i)

    # For each potential isomorphic group, verify with exact isomorphism check
    for group_indices in signatures.values():
        if len(group_indices) == 1:
            # Only one graph with this signature, it's in its own group
            isomorphic_groups.append([group_indices[0]])
            visited[group_indices[0]] = True
        else:
            # Need to check isomorphism within this group
            for i in range(len(group_indices)):
                if visited[group_indices[i]]:
                    continue

                # Start a new group
                current_group = [group_indices[i]]
                visited[group_indices[i]] = True

                # Check isomorphism with other graphs in the same color class
                for j in range(i + 1, len(group_indices)):
                    if not visited[group_indices[j]]:
                        g1 = graphs[group_indices[i]]
                        g2 = graphs[group_indices[j]]

                        iso_count = count_isomorphisms(g1, g2,
                                                       g_colors=colors[group_indices[i]],
                                                       h_colors=colors[group_indices[j]])

                        if iso_count > 0:
                            current_group.append(group_indices[j])
                            visited[group_indices[j]] = True
                            print(f"Graph {group_indices[i]} is isomorphic to Graph {group_indices[j]}")

                isomorphic_groups.append(sorted(current_group))

    # Calculate automorphisms for each group if required
    results = []
    for group in isomorphic_groups:
        rep = group[0]  # Representative graph

        # Compute automorphisms only if this is a basicGIAUT file
        aut = None
        if compute_automorphisms:
            print(f"Calculating automorphisms for graph {rep}...")
            start_aut = time.time()
            aut = count_automorphisms(graphs[rep])
            end_aut = time.time()
            print(f"  Found {aut} automorphisms in {end_aut - start_aut:.2f} seconds")

        results.append((group, aut))

    end = time.time()
    print(f"Total time for {file_path}: {end - start:.2f} seconds")

    # Display results based on whether automorphisms were computed
    print("Equivalence classes:")
    for group, aut_count in results:
        if aut_count is not None:
            print(f"{group}: {aut_count}")
        else:
            print(f"{group}")

    return {
        'groups': results,
        'time': end - start
    }


def process_file(file_path):
    """Process a file based on its extension and name"""
    base_name = os.path.basename(file_path).lower()

    if file_path.endswith('.gr') and "basicaut" in base_name:
        return process_gr_file(file_path)
    elif file_path.endswith('.grl'):
        return process_grl_file(file_path)
    else:
        print(f"Unsupported file type or naming convention: {file_path}")
        return None


def process_directory(directory):
    """Process all valid files in a directory"""
    print(f"Processing directory: {directory}")
    all_results = {}

    # Get all .gr and .grl files
    files = [os.path.join(directory, f) for f in os.listdir(directory)]
    valid_files = []

    # Filter files based on criteria
    for file_path in files:
        base_name = os.path.basename(file_path).lower()
        if file_path.endswith('.gr') and "basicaut" in base_name:
            valid_files.append(file_path)
        elif file_path.endswith('.grl'):
            valid_files.append(file_path)

    # Process all valid files
    for file_path in valid_files:
        all_results[file_path] = process_file(file_path)

    return all_results


def main():
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    else:
        input_path = "./test"

    overall_start = time.time()

    if os.path.isdir(input_path):
        results = process_directory(input_path)
        print("\nSummary:")
        for file_path, result in results.items():
            if result:
                base_name = os.path.basename(file_path)
                print(f"\n{base_name}:")

                if 'automorphisms' in result:
                    print(f"Graph:\t\t#Aut:")
                    print(f"0\t\t{result['automorphisms']}")
                elif 'groups' in result:
                    if "basicgiaut" in file_path.lower():
                        print(f"Equivalence classes:\t\t#Aut:")
                        for group, aut in result['groups']:
                            print(f"{group}\t\t\t\t{aut}")
                    else:
                        print(f"Equivalence classes:")
                        for group, _ in result['groups']:
                            print(f"{group}")
    elif os.path.isfile(input_path):
        result = process_file(input_path)
        if result:
            base_name = os.path.basename(input_path)
            print(f"\n{base_name}:")

            if 'automorphisms' in result:
                print(f"Graph:\t\t#Aut:")
                print(f"0\t\t{result['automorphisms']}")
            elif 'groups' in result:
                if "basicgiaut" in input_path.lower():
                    print(f"Equivalence classes:\t\t#Aut:")
                    for group, aut in result['groups']:
                        print(f"{group}\t\t\t\t{aut}")
                else:
                    print(f"Equivalence classes:")
                    for group, _ in result['groups']:
                        print(f"{group}")
    else:
        print("Invalid input path. Please provide a valid file or directory.")

    overall_end = time.time()
    print(f"\nTotal execution time: {overall_end - overall_start:.2f} seconds")


if __name__ == '__main__':
    main()
