import os
import sys
import time
from graph import Graph, Vertex, Edge
from graph_io import load_graph
from collections import defaultdict, Counter
import zipfile


def color_refinement(G):
    """
    Perform color refinement to partition vertices.
    Returns a dictionary mapping vertices to their color.
    """
    # Initial coloring by degree
    colors = {vertex: vertex.degree for vertex in G.vertices}

    stable = False
    while not stable:
        stable = True
        # For each vertex, create a signature based on neighbors' colors
        new_colors = {}
        for vertex in G.vertices:
            # Create signature: (current color, neighbor colors)
            neighbor_colors = sorted(colors[n] for n in vertex.neighbours)
            signature = (colors[vertex], tuple(neighbor_colors))
            new_colors[vertex] = signature

        # Assign new integer colors based on the  signatures
        color_map = {sig: i for i, sig in enumerate(sorted(set(new_colors.values())))}
        new_int_colors = {vertex: color_map[sig] for vertex, sig in new_colors.items()}

        # Check if any change occured
        if any(colors[vertex] != new_int_colors[vertex] for vertex in G.vertices):
            stable = False

        colors = new_int_colors

    return colors


def count_isomorphisms(G, H, g_to_h=None, h_to_g=None, g_colors=None, h_colors=None, depth=0):
    """
    Counts the number of isomorphisms between TWo graphs  (G,H).

    Parameters:
    - G, H: Graphs
    - g_to_h, h_to_g: Mapping between G and H nodes.
    - g_colors, h_colors: Dicts mapping vertices to colors for pruning.
    - depth: depth
    """
    if g_to_h is None:
        #Only called when the mapping doesn't exist yet to prevent redundant recomputations.
        return add_to_colorref(G, H)
    #Shorcut, if all the vertices are mapped, we can conclude we found an isomorphism
    if len(g_to_h) == len(G.vertices):
        return 1

    # Choose the most constrained unmapped vertex from the first graph, so the one with most neighbours that are already mapped
    unmapped_g = [
        (vertex, sum(1 for n in vertex.neighbours if n in g_to_h))
        for vertex in G.vertices if vertex not in g_to_h
    ]
    g_vertex, _ = max(unmapped_g, key=lambda x: x[1])

    # We filter the potential candidates on:
    # - IF not yet used in the mapping
    # - IF same color as g_vertex
    g_color = g_colors[g_vertex]
    candidates = [
        h_vertex for h_vertex in H.vertices
        if h_vertex not in h_to_g and h_colors[h_vertex] == g_color
    ]

    count = 0
    for h_vertex in candidates:
        if mapping_is_valid(g_vertex, h_vertex, g_to_h):
            # Temporarily add mapping and recurse
            g_to_h[g_vertex] = h_vertex
            h_to_g[h_vertex] = g_vertex

            count += count_isomorphisms(G, H, g_to_h, h_to_g, g_colors, h_colors, depth + 1)

            # Start the backtracking process
            del g_to_h[g_vertex]
            del h_to_g[h_vertex]

    return count


def add_to_colorref(G, H):
    """
    Initializes mapping dictionaries with the given graphs and performs color refinement
     check as a shortcut to detect that it is NOT a isomorphism.
    """
    g_to_h = {}
    h_to_g = {}

    # Compute the initial colorings
    g_colors = color_refinement(G)
    h_colors = color_refinement(H)

    # Shortcut: graphs must have identical color histograms
    if Counter(g_colors.values()) != Counter(h_colors.values()):
        return 0

    return count_isomorphisms(G, H, g_to_h, h_to_g, g_colors, h_colors)


def mapping_is_valid(g_vertex, h_vertex, g_to_h):
    """
    Checks if mapping g_vertex to h_vertex is valid
     to already-mapped neighbors.
    """
    # Check if every neighbor of g_vertex maps to a neighbor of h_vertex
    for g_n in g_vertex.neighbours:
        if g_n in g_to_h:
            h_n = g_to_h[g_n]
            if not h_vertex.is_adjacent(h_n):
                return False

    # Other direction, check that no extra edges are introduced
    for g_other in g_to_h:
        h_other = g_to_h[g_other]
        if g_vertex.is_adjacent(g_other) != h_vertex.is_adjacent(h_other):
            return False

    return True


def count_automorphisms(G):
    """It might count the amount of automorphisms."""
    # Color refinement on G
    g_colors = color_refinement(G)

    # Create a copy of the graph.
    H = Graph(directed=G.directed)
    vertex_map = {}

    # Copy all the vertices
    for vertex in G.vertices:
        new_v = Vertex(H, vertex.label)
        H.add_vertex(new_v)
        vertex_map[vertex] = new_v

    # Copy all the edges
    for vertex in G.vertices:
        for neighbour in vertex.neighbours:
            if not H.find_edge(vertex_map[vertex], vertex_map[neighbour]):
                new_edge = Edge(vertex_map[vertex], vertex_map[neighbour])
                H.add_edge(new_edge)

    # Map colors to the new graph
    h_colors = {vertex_map[vertex]: color for vertex, color in g_colors.items()}

    # Performance: pre-map the vertices with unique colors
    g_to_h = {}
    h_to_g = {}

    # Group the vertices by color
    color_classes = defaultdict(list)
    for vertex, color in g_colors.items():
        color_classes[color].append(vertex)


    for color, vertices in color_classes.items():
        if len(vertices) == 1:
            # For colors with only one vertex, mapping is always forced
            g_vertex = vertices[0]
            h_vertex = vertex_map[g_vertex]
            g_to_h[g_vertex] = h_vertex
            h_to_g[h_vertex] = g_vertex

    return count_isomorphisms(G, H, g_to_h, h_to_g, g_colors, h_colors)


def process_gr_file(file_path):
    """Process .gr, we only should be computing automorphisms only"""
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
    """Process .grl,  find equivalence classes and automorphisms"""
    print(f"\nProcessing graph list file: {file_path}")
    start = time.time()

    with open(file_path, 'r') as f_in:
        # Load a list of graphs from a .grl file
        graphs, _ = load_graph(f_in, read_list=True)

    # Determine if we even need to compute automorphisms
    compute_automorphisms = "basicgiaut" in file_path.lower()

    # Group the isomorphic graphs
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

    # For each potential isomorphic group, verify with ONE of the graphs in each isomorphic group
    # Note: we stop checking once it founds an isomorphic group where it feels home.
    for group_indices in signatures.values():
        if len(group_indices) == 1:
            # Only one graph with this signature, so gets its own group
            isomorphic_groups.append([group_indices[0]])
            visited[group_indices[0]] = True
        else:
            # Need to check for isomorphism within this group
            for i in range(len(group_indices)):
                if visited[group_indices[i]]:
                    continue

                # Make new group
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

    # Calculate automorphisms for each group
    results = []
    for group in isomorphic_groups:
        rep = group[0]  # Just a random graph from a group
        # (first index but in this case it doesn't matter which one we choose).

        # Compute automorphisms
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

    # Display the result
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


def handle_type_of_file(file_path):
    """Process a file based on .grl or .gr"""
    base_name = os.path.basename(file_path).lower()

    if file_path.endswith('.gr') and "basicaut" in base_name:
        return process_gr_file(file_path)
    elif file_path.endswith('.grl'):
        return process_grl_file(file_path)
    else:
        print(f"Unsupported file type or file no found:  {file_path}")
        return None


def handle_graph_directory(directory):
    """Process all valid files in a directory"""
    print(f"Processing directory: {directory}")
    result_per_file = {}

    # Get all .gr and .grl files
    files = [os.path.join(directory, f) for f in os.listdir(directory)]
    graph_files = []

    # Filter files
    for file_path in files:
        base_name = os.path.basename(file_path).lower()
        if file_path.endswith('.gr') and "basicaut" in base_name:
            graph_files.append(file_path)
        elif file_path.endswith('.grl'):
            graph_files.append(file_path)

    # Process all valid files
    for file_path in graph_files:
        result_per_file[file_path] = handle_type_of_file(file_path)

    return result_per_file


def main():
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    else:
        input_path = "./basic2025.zip" #input wanted file

    if input_path.endswith(".zip"):
        with zipfile.ZipFile(input_path, 'r') as zip_ref:
            zip_ref.extractall("./exam_practical")
        input_path = "./exam_practical"  # update path to extracted folder

    overall_start = time.time()

    if os.path.isdir(input_path):
        results = handle_graph_directory(input_path)
        print("\nSummary:")
        for file_path, graph_file in results.items():
            if graph_file:
                base_name = os.path.basename(file_path)
                print(f"\n{base_name}:")

                if 'automorphisms' in graph_file:
                    print(f"Graph:\t\t#Aut:")
                    print(f"0\t\t{graph_file['automorphisms']}")
                elif 'groups' in graph_file:
                    if "basicgiaut" in file_path.lower():
                        print(f"Equivalence classes:\t\t#Aut:")
                        for group, aut in graph_file['groups']:
                            print(f"{group}\t\t\t\t{aut}")
                    else:
                        print(f"Equivalence classes:")
                        for group, _ in graph_file['groups']:
                            print(f"{group}")
    elif os.path.isfile(input_path):
        graph_file = handle_type_of_file(input_path)
        if graph_file:
            base_name = os.path.basename(input_path)
            print(f"\n{base_name}:")

            if 'automorphisms' in graph_file:
                print(f"Graph:\t\t#Aut:")
                print(f"0\t\t{graph_file['automorphisms']}")
            elif 'groups' in graph_file:
                if "basicgiaut" in input_path.lower():
                    print(f"Equivalence classes:\t\t#Aut:")
                    for group, aut in graph_file['groups']:
                        print(f"{group}\t\t\t\t{aut}")
                else:
                    print(f"Equivalence classes:")
                    for group, _ in graph_file['groups']:
                        print(f"{group}")
    else:
        print("Invalid input path. Please provide a valid file or directory.")

    overall_end = time.time()
    print(f"\nTotal execution time: {overall_end - overall_start:.2f} seconds")


if __name__ == '__main__':
    main()

