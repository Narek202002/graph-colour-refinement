import os
import sys
import time
from graph import Graph, Vertex, Edge
from graph_io import load_graph
from collections import defaultdict, Counter

# Cache for color refinement results, keyed by graph object ID
# It's better managed locally within processing functions though.
# _color_refinement_cache = {} # Avoid global cache, manage per-process

def color_refinement(G, cache=None):
    """
    Perform color refinement to partition vertices.
    Uses a cache if provided to avoid recomputing for the same graph object.
    Returns a dictionary mapping vertices to their color.
    """
    # Check cache first using the graph object itself as the key
    # (relies on object identity)
    if cache is not None and G in cache:
        # print(f"DEBUG: Cache hit for graph {id(G)}") # Optional debug print
        return cache[G]

    # print(f"DEBUG: Computing colors for graph {id(G)}") # Optional debug print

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
        # Make sure signature sorting is consistent for map creation
        unique_signatures = sorted(list(set(new_colors.values())))
        color_map = {sig: i for i, sig in enumerate(unique_signatures)}
        new_int_colors = {v: color_map[sig] for v, sig in new_colors.items()}

        # Check if refinement was done
        if any(colors[v] != new_int_colors[v] for v in G.vertices):
            stable = False

        colors = new_int_colors

    # Store the result in the cache before returning
    if cache is not None:
        cache[G] = colors

    return colors


def count_isomorphisms(G, H, g_to_h=None, h_to_g=None, g_colors=None, h_colors=None, depth=0, cache=None):
    """
    Optimized isomorphism counter using color refinement and smart vertex selection.
    Accepts precomputed colors. Uses cache if colors need to be computed internally.
    """
    # Initialize mapping if it's the first call
    is_root_call = False
    if g_to_h is None:
        is_root_call = True
        g_to_h = {}
        h_to_g = {}

        # Ensure cache is initialized if needed
        local_cache = cache if cache is not None else {}

        # Perform color refinement if not provided, using the cache
        if g_colors is None:
            g_colors = color_refinement(G, cache=local_cache)
        if h_colors is None:
            h_colors = color_refinement(H, cache=local_cache)

        # Quick check: color distributions must match
        g_color_counts = Counter(g_colors.values())
        h_color_counts = Counter(h_colors.values())
        if g_color_counts != h_color_counts:
            return 0

    # Base case: If all vertices are mapped, we found an isomorphism
    if len(g_to_h) == len(G.vertices):
        # Sanity check: ensure H is also fully mapped
        if len(h_to_g) == len(H.vertices):
            return 1
        else:
            # This case should ideally not happen if graphs are isomorphic
            # and the algorithm is correct, but it's a safeguard.
            print("Warning: Mismatch in mapped vertex counts at base case.")
            return 0 # Or raise an error

    # --- Vertex Selection Strategy ---
    # Choose unmapped vertex from G. Prioritize:
    # 1. Vertices in the smallest remaining color class (reduces branching factor)
    # 2. Among those, pick one with the most *already mapped* neighbors (most constrained)

    # Find the color with the minimum number of *unmapped* vertices in G
    unmapped_g_vertices = [v for v in G.vertices if v not in g_to_h]
    min_color_size = float('inf')
    best_color = -1
    unmapped_color_counts = Counter(g_colors[v] for v in unmapped_g_vertices)

    if not unmapped_color_counts: # Should not happen if len(g_to_h) < len(G.vertices)
         print("Warning: No unmapped vertices found, but mapping not complete.")
         return 0 # Or raise error

    # Find the color class with the minimum size among unmapped vertices
    min_color_size = min(unmapped_color_counts.values())
    candidate_colors = [c for c, count in unmapped_color_counts.items() if count == min_color_size]

    # Select the best vertex from the smallest color classes based on mapped neighbors
    g_vertex = None
    max_mapped_neighbors = -1

    for color_to_check in candidate_colors:
        vertices_in_color = [v for v in unmapped_g_vertices if g_colors[v] == color_to_check]
        for v_candidate in vertices_in_color:
            mapped_neighbors_count = sum(1 for n in v_candidate.neighbours if n in g_to_h)
            if mapped_neighbors_count > max_mapped_neighbors:
                max_mapped_neighbors = mapped_neighbors_count
                g_vertex = v_candidate

    if g_vertex is None:
        # Fallback: if the above fails (e.g., no mapped neighbours yet), just pick one
        g_vertex = min(unmapped_g_vertices, key=lambda v: g_colors[v]) # Pick from smallest color class

    # --- Candidate Selection in H ---
    g_color = g_colors[g_vertex]
    # Find candidate vertices in H: must be unmapped and have the same color
    potential_h_candidates = [
        v for v in H.vertices if v not in h_to_g and h_colors[v] == g_color
    ]

    # --- Recursive Backtracking ---
    count = 0
    for h_vertex in potential_h_candidates:
        # Check if mapping g_vertex to h_vertex preserves adjacency with *already mapped* neighbors
        valid_map = True
        # Check G's neighbors -> H's neighbors
        for g_neighbour in g_vertex.neighbours:
            if g_neighbour in g_to_h: # If the neighbor is already mapped
                h_mapped_neighbour = g_to_h[g_neighbour]
                # The potential h_vertex MUST be adjacent to the mapped neighbor in H
                if not h_vertex.is_adjacent(h_mapped_neighbour):
                    valid_map = False
                    break
        if not valid_map:
            continue

        # Check H's neighbors -> G's neighbors (crucial for correctness)
        for h_neighbour in h_vertex.neighbours:
             if h_neighbour in h_to_g: # If H's neighbour is mapped back to G
                 g_mapped_neighbour = h_to_g[h_neighbour]
                 # The chosen g_vertex MUST be adjacent to that mapped neighbour in G
                 if not g_vertex.is_adjacent(g_mapped_neighbour):
                     valid_map = False
                     break
        if not valid_map:
            continue

        # If the mapping looks valid based on current assignments, recurse
        g_to_h[g_vertex] = h_vertex
        h_to_g[h_vertex] = g_vertex

        # Recursive call - pass existing colors, no need to recompute/pass cache here
        count += count_isomorphisms(G, H, g_to_h, h_to_g, g_colors, h_colors, depth + 1, cache) # Pass cache for consistency if needed deeper? No.

        # Backtrack
        del g_to_h[g_vertex]
        del h_to_g[h_vertex]

    return count


def count_automorphisms(G, cache=None):
    """Optimized automorphism counter using a cache for color refinement."""
    # Ensure cache exists
    local_cache = cache if cache is not None else {}

    # Perform color refinement on G using the cache
    g_colors = color_refinement(G, cache=local_cache)

    # --- Create a copy H of the graph G ---
    # It's important H is structurally identical but consists of new objects
    H = Graph(directed=G.directed)
    # Map from original vertices (G) to new vertices (H)
    g_to_h_map_struct = {}

    # Copy vertices
    for v_g in G.vertices:
        new_v_h = Vertex(H, v_g.label) # Create new Vertex instance for H
        H.add_vertex(new_v_h)
        g_to_h_map_struct[v_g] = new_v_h

    # Copy edges using the map
    for v_g in G.vertices:
        v_h = g_to_h_map_struct[v_g] # Get corresponding vertex in H
        for g_neighbour in v_g.neighbours:
            h_neighbour = g_to_h_map_struct[g_neighbour] # Get corresponding neighbour in H
            # Add edge in H only if it doesn't exist (undirected case)
            if not H.find_edge(v_h, h_neighbour):
                 # Check if edge exists in G (should always be true here)
                 # edge_in_g = G.find_edge(v_g, g_neighbour) # or v_g.is_adjacent(g_neighbour) - assuming graph class handles this
                 # Create and add new Edge instance for H
                 new_edge = Edge(v_h, h_neighbour) # Potentially add weight/label if needed
                 H.add_edge(new_edge)

    # --- Prepare for isomorphism counting (G -> H) ---
    # Map the computed colors of G to the corresponding vertices in H
    h_colors = {g_to_h_map_struct[v_g]: color for v_g, color in g_colors.items()}

    # Optimization: pre-map vertices with unique colors
    g_to_h_initial = {} # This will be the initial mapping for count_isomorphisms
    h_to_g_initial = {}

    # Group vertices by color in G
    color_classes_g = defaultdict(list)
    for v_g, color in g_colors.items():
        color_classes_g[color].append(v_g)

    # For colors with only one vertex, the mapping is forced
    for color, vertices_g in color_classes_g.items():
        if len(vertices_g) == 1:
            g_v = vertices_g[0]
            h_v = g_to_h_map_struct[g_v] # Find the corresponding vertex in H
            # Ensure the corresponding vertex in H also has a unique color (should be true)
            if h_colors[h_v] == color: # Check color consistency
                 h_vertices_with_color = [vh for vh, c in h_colors.items() if c == color]
                 if len(h_vertices_with_color) == 1 and h_vertices_with_color[0] == h_v:
                     g_to_h_initial[g_v] = h_v
                     h_to_g_initial[h_v] = g_v
                 else:
                     # This indicates an issue either in graph copying or color mapping
                     print(f"Warning: Unique color {color} in G does not map uniquely in H.")
            else:
                 print(f"Warning: Color mismatch for presumed unique vertex mapping.")


    # Call count_isomorphisms with G, H, the precomputed colors, and the initial mapping
    # Pass the cache down in case count_isomorphisms needs it (though it shouldn't if colors are passed)
    return count_isomorphisms(G, H,
                              g_to_h=g_to_h_initial,
                              h_to_g=h_to_g_initial,
                              g_colors=g_colors,
                              h_colors=h_colors,
                              cache=local_cache) # Pass cache


def process_gr_file(file_path):
    """Process a single graph file (.gr) - compute automorphisms only"""
    print(f"\nProcessing graph file: {file_path}")
    start = time.time()
    color_cache = {} # Initialize cache for this file processing

    G = None
    try:
        with open(file_path, 'r') as f_in:
            # Load a single graph from a .gr file
            G = load_graph(f_in, read_list=False) # Assuming load_graph returns single graph if read_list=False
        if G is None:
             raise ValueError("Failed to load graph.")
    except Exception as e:
        print(f"Error loading graph from {file_path}: {e}")
        return None # Or handle error appropriately

    # Calculate automorphisms using the cache
    print(f"Calculating automorphisms for Graph 0...")
    start_aut = time.time()
    aut = count_automorphisms(G, cache=color_cache)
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
    start_time = time.time()
    color_cache = {} # Initialize cache for this file processing

    graphs = []
    try:
        with open(file_path, 'r') as f_in:
            # Load a list of graphs from a .grl file
            graphs, _ = load_graph(f_in, read_list=True)
        if not graphs:
             print(f"Warning: No graphs loaded from {file_path}")
             # Decide how to handle empty file: return empty results or raise error
             return {'groups': [], 'time': time.time() - start_time}
    except Exception as e:
        print(f"Error loading graphs from {file_path}: {e}")
        return None # Or handle error appropriately


    # Determine if we need to compute automorphisms based on filename
    compute_automorphisms_flag = "basicgiaut" in os.path.basename(file_path).lower()

    # 1. Initial Color Refinement and Signature Grouping (using cache)
    print("Performing initial color refinement...")
    start_refine = time.time()
    # Store computed colors using graph index as key for easy lookup later
    computed_colors = {}
    signatures = defaultdict(list) # Groups indices by color signature
    for i, G in enumerate(graphs):
        # Compute colors using the cache
        colors_g = color_refinement(G, cache=color_cache)
        computed_colors[i] = colors_g
        # Create a canonical signature from the color counts
        color_counts = Counter(colors_g.values())
        # Sort items (color, count) to make the signature independent of color values
        sig = tuple(sorted(color_counts.items()))
        signatures[sig].append(i)
    end_refine = time.time()
    print(f"  Initial refinement done in {end_refine - start_refine:.2f} seconds.")

    # 2. Grouping Isomorphic Graphs within Signature Classes
    print("Finding isomorphic groups...")
    start_iso = time.time()
    isomorphic_groups = []
    visited = [False] * len(graphs) # Track which graph indices have been assigned to a group

    # Iterate through potential groups identified by signatures
    for sig, group_indices in signatures.items():
        if not group_indices: continue # Skip empty signature groups (shouldn't happen)

        # Process indices within this signature group
        for i in range(len(group_indices)):
            idx1 = group_indices[i]
            if visited[idx1]:
                continue # Already assigned to a group

            # Start a new isomorphism group with graph idx1 as representative
            current_group = [idx1]
            visited[idx1] = True
            g1 = graphs[idx1]
            g1_colors = computed_colors[idx1] # Get precomputed colors

            # Compare g1 with subsequent graphs in the same signature group
            for j in range(i + 1, len(group_indices)):
                idx2 = group_indices[j]
                if not visited[idx2]:
                    g2 = graphs[idx2]
                    g2_colors = computed_colors[idx2] # Get precomputed colors

                    # Check for isomorphism using precomputed colors
                    # Pass cache in case count_isomorphisms needs it internally (shouldn't here)
                    iso_count = count_isomorphisms(g1, g2,
                                                   g_colors=g1_colors,
                                                   h_colors=g2_colors,
                                                   cache=color_cache) # Pass cache

                    if iso_count > 0:
                        # Graphs are isomorphic, add idx2 to the current group
                        current_group.append(idx2)
                        visited[idx2] = True
                        # print(f"  Graph {idx1} is isomorphic to Graph {idx2}") # Optional debug

            # Add the completed group (sorted for consistent output)
            isomorphic_groups.append(sorted(current_group))

    end_iso = time.time()
    print(f"  Isomorphism checks done in {end_iso - start_iso:.2f} seconds.")


    # 3. Calculate Automorphisms for Representatives if Required
    results = [] # List to store tuples: (group_list, automorphism_count or None)
    aut_time_total = 0

    for group in isomorphic_groups:
        rep_index = group[0] # Use the first graph in the group as representative
        representative_graph = graphs[rep_index]

        aut_count = None
        if compute_automorphisms_flag:
            # print(f"Calculating automorphisms for representative graph {rep_index}...")
            start_aut_single = time.time()
            # Calculate automorphisms using the cache
            aut_count = count_automorphisms(representative_graph, cache=color_cache)
            end_aut_single = time.time()
            aut_time_total += (end_aut_single - start_aut_single)
            # print(f"  Found {aut_count} automorphisms in {end_aut_single - start_aut_single:.2f} seconds")

        results.append((group, aut_count))

    if compute_automorphisms_flag:
         print(f"  Total automorphism calculation time: {aut_time_total:.2f} seconds.")

    end_time = time.time()
    print(f"Total time for {file_path}: {end_time - start_time:.2f} seconds")

    # Display results clearly
    print("\nResults:")
    if compute_automorphisms_flag:
        print("Equivalence classes (Indices):\t#Aut:")
        for group, aut in results:
            # Format group list nicely
            group_str = '[' + ', '.join(map(str, group)) + ']'
            print(f"{group_str}\t\t\t{aut}")
    else:
        print("Equivalence classes (Indices):")
        for group, _ in results:
            group_str = '[' + ', '.join(map(str, group)) + ']'
            print(f"{group_str}")

    return {
        'groups': results,
        'time': end_time - start_time
    }


def process_file(file_path):
    """Process a file based on its extension and name"""
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return None

    base_name = os.path.basename(file_path).lower()
    file_ext = os.path.splitext(file_path)[1].lower()

    if file_ext == '.gr' and "basicaut" in base_name:
        return process_gr_file(file_path)
    elif file_ext == '.grl':
        # Handles both basicGI and basicGIAut based on filename check inside
        return process_grl_file(file_path)
    else:
        print(f"Skipping unsupported file type or naming convention: {file_path}")
        return None


def process_directory(directory):
    """Process all valid files (.gr with 'basicaut', .grl) in a directory"""
    if not os.path.isdir(directory):
        print(f"Error: Directory not found: {directory}")
        return {}

    print(f"Processing directory: {directory}")
    all_results = {}
    valid_files = []

    try:
        # List files and handle potential permission errors
        files_in_dir = os.listdir(directory)
    except OSError as e:
        print(f"Error accessing directory {directory}: {e}")
        return {}

    # Identify valid files based on naming convention and extension
    for f_name in files_in_dir:
        file_path = os.path.join(directory, f_name)
        if not os.path.isfile(file_path): # Skip directories/other non-files
             continue

        base_name_lower = f_name.lower()
        file_ext_lower = os.path.splitext(f_name)[1].lower()

        if file_ext_lower == '.gr' and "basicaut" in base_name_lower:
            valid_files.append(file_path)
        elif file_ext_lower == '.grl':
             # Includes both basicGI and basicGIAut naming conventions
            valid_files.append(file_path)

    # Sort files for potentially consistent processing order (optional)
    valid_files.sort()

    # Process each valid file
    for file_path in valid_files:
        result = process_file(file_path)
        if result is not None: # Store result only if processing was successful
             all_results[file_path] = result
        else:
             print(f"Processing failed or was skipped for {file_path}")


    return all_results


def main():
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    else:
        # Default to './test' directory if no argument provided
        input_path = "./test"
        print(f"No input path provided. Defaulting to directory: {input_path}")

    overall_start = time.time()
    final_results = {}

    if os.path.isdir(input_path):
        final_results = process_directory(input_path)
    elif os.path.isfile(input_path):
        # Process a single file
        result = process_file(input_path)
        if result is not None:
            final_results[input_path] = result
        else:
            print(f"Could not process file: {input_path}")
    else:
        print(f"Error: Input path '{input_path}' is neither a valid file nor a directory.")
        sys.exit(1) # Exit if input path is invalid


    # --- Summary Output ---
    print("\n--- Processing Summary ---")
    if not final_results:
        print("No files were processed successfully.")
    else:
        for file_path, result in final_results.items():
            base_name = os.path.basename(file_path)
            print(f"\nFile: {base_name} (Time: {result.get('time', 0):.2f}s)")

            if 'automorphisms' in result: # Result from process_gr_file
                print(f"  Graph 0:\t#Aut: {result['automorphisms']}")
            elif 'groups' in result: # Result from process_grl_file
                groups_data = result['groups']
                # Check if the first group tuple has a non-None second element (aut count)
                has_aut_counts = bool(groups_data and groups_data[0][1] is not None)

                if has_aut_counts:
                    print("  Equivalence classes (Indices):\t#Aut:")
                    for group, aut in groups_data:
                        group_str = '[' + ', '.join(map(str, group)) + ']'
                        print(f"  {group_str}\t\t\t{aut}")
                else:
                    print("  Equivalence classes (Indices):")
                    for group, _ in groups_data:
                         group_str = '[' + ', '.join(map(str, group)) + ']'
                         print(f"  {group_str}")
            else:
                print("  No standard results found for this file.")


    overall_end = time.time()
    print(f"\nTotal execution time: {overall_end - overall_start:.2f} seconds")


if __name__ == '__main__':
    # Add basic error handling for imports if graph/graph_io are missing
    try:
        from graph import Graph, Vertex, Edge
        from graph_io import load_graph
    except ImportError as e:
        print(f"Error: Missing required modules ({e}). Please ensure graph.py and graph_io.py are available.")
        sys.exit(1)
    main()