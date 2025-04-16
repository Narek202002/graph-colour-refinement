import sys
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Any
import time
import os
import copy
# import traceback # No longer needed unless debugging

# Assume graph_io and graph are available and correct
try:
    from graph import Graph, Vertex
    from graph_io import load_graph
except ImportError as e:
    # Keep this minimal check as it's about environment setup
    print(f"FATAL Error importing graph modules: {e}", file=sys.stderr)
    sys.exit(1)


def refine_colors(graphs: List[Graph]):
    """
    Performs color refinement on the vertex.label attribute of the given graphs.
    Modifies vertex labels in place until a stable coloring is reached.
    ASSUMES valid graph structure and attributes.
    """
    all_vertices = [vertex for graph in graphs for vertex in graph.vertices]
    if not all_vertices:
        return

    stable = False
    while not stable:
        stable = True
        new_color_components = {}
        for vertex in all_vertices:
            # Assume neighbours exists and is iterable, label exists
            neighbours_list = vertex.neighbours
            sorted_neighbour_labels = tuple(
                sorted(neighbour.label for neighbour in neighbours_list)
            )
            current_label = vertex.label
            new_color_components[vertex] = (current_label, sorted_neighbour_labels)

        unique_components = sorted(list(set(new_color_components.values())))
        component_to_label = {
            comp: i for i, comp in enumerate(unique_components)
        }

        for vertex in all_vertices:
            new_label = component_to_label[new_color_components[vertex]]
            if vertex.label != new_label:
                # Assume label exists and is settable
                vertex.label = new_label
                stable = False


# --- Helper functions needed by branch ---

def backup_cols(graphs: List[Graph]) -> Dict[Vertex, Any]:
    """
    Stores the current label of each vertex.
    ASSUMES vertices are hashable and have 'label'.
    """
    backup = {}
    for graph in graphs:
        for vertex in graph.vertices:
            backup[vertex] = vertex.label
    return backup

def restore_cols(backup: Dict[Vertex, Any]):
    """
    Restores vertex labels from the backup.
    ASSUMES vertices have settable 'label'.
    """
    for vertex, label in backup.items():
        vertex.label = label

def balanced(g1: Graph, g2: Graph) -> bool:
    """
    Checks if the color partitions of g1 and g2 are identical after refinement.
    ASSUMES vertices have 'label'.
    """
    counts1 = defaultdict(int)
    for v in g1.vertices:
        counts1[v.label] += 1

    counts2 = defaultdict(int)
    for v in g2.vertices:
        counts2[v.label] += 1

    # No need to pop None if we assume labels always exist and are valid
    if set(counts1.keys()) != set(counts2.keys()):
        return False
    # Using direct comparison assumes keys exist in both if sets were equal
    for label in counts1:
        if counts1[label] != counts2[label]:
            return False
    return True


def is_discrete(g: Graph) -> bool:
    """
    Checks if the coloring of graph g is discrete (all vertices have unique labels).
    ASSUMES vertices have 'label'.
    """
    if not g.vertices:
        return True
    labels = {v.label for v in g.vertices}
    return len(labels) == len(g.vertices)

def pick_class(g: Graph, D: List[Vertex]) -> Optional[Any]:
    """
    Picks a color label (class) that appears on more than one vertex in g,
    ensuring that at least one of these vertices is NOT in D.
    Prefers classes with the smallest number of vertices.
    ASSUMES vertices have 'label'.
    """
    label_counts = defaultdict(int)
    vertices_in_D = set(D)
    candidates_by_label = defaultdict(list)

    for v in g.vertices:
        label = v.label # Assume label exists
        label_counts[label] += 1
        if v not in vertices_in_D:
            candidates_by_label[label].append(v)

    candidate_labels = []
    for label, count in label_counts.items():
        if count > 1 and label in candidates_by_label:
            candidate_labels.append((count, label))

    if not candidate_labels:
        return None

    candidate_labels.sort()
    return candidate_labels[0][1]


# --- Branching Algorithm ---

def branch(g1: Graph, g2: Graph, D: List[Vertex], I: List[Vertex], GI: bool) -> int:
    """
    Recursive branching algorithm for graph isomorphism/automorphism.
    ASSUMES valid inputs and graph structures.
    """
    # 1. Backup current labels (Assume backup_cols succeeds)
    backup = backup_cols([g1, g2])

    # 2. Individualize mapped vertices (D, I) (Assume vertices/labels exist)
    max_label = -1
    all_vertices_for_max = g1.vertices + g2.vertices
    for v in all_vertices_for_max:
        current_label = v.label
        if isinstance(current_label, int) and current_label > max_label:
             max_label = current_label
        elif not isinstance(current_label, int):
             max_label = max(max_label, len(all_vertices_for_max))

    next_new_label = max_label + 1
    for i, (v1, v2) in enumerate(zip(D, I)):
        # Assume label exists and is settable
        v1.label = next_new_label + i
        v2.label = next_new_label + i

    # 3. Refine colors (Assume refine_colors succeeds)
    refine_colors([g1, g2])

    # 4. Check for inconsistencies
    if not balanced(g1, g2):
        restore_cols(backup)
        return 0

    # 5. Check for isomorphism/automorphism found
    if is_discrete(g1):
        restore_cols(backup)
        return 1

    # 6. Pick a color class for branching
    colour_class_picked = pick_class(g1, D)

    if colour_class_picked is None:
        restore_cols(backup)
        return 0

    # 7. Branch
    vertices_in_D = set(D)
    x_candidates = [
        v for v in g1.vertices
        if v.label == colour_class_picked and v not in vertices_in_D
    ]

    if not x_candidates:
         restore_cols(backup)
         return 0

    x = x_candidates[0]

    vertices_in_I = set(I)
    y_candidates = [
        v for v in g2.vertices
        if v.label == colour_class_picked and v not in vertices_in_I
    ]

    num_found = 0
    for y in y_candidates:
        # Assume recursive call succeeds
        count = branch(g1, g2, D + [x], I + [y], GI)
        num_found += count

        if GI and num_found > 0:
            restore_cols(backup)
            return 1

    # 8. Restore labels before returning up the recursion stack
    restore_cols(backup)
    return num_found


# --- Top-level functions ---

def initialize_labels_by_degree(graphs: List[Graph]):
    """
    Sets initial vertex labels based on degree calculated from neighbours.
    ASSUMES valid graph structure and attributes.
    """
    for graph in graphs:
        for vertex in graph.vertices:
            # Assume neighbours exists and is iterable, label exists and is settable
            neighbours_list = vertex.neighbours
            degree = len(neighbours_list)
            vertex.label = degree


def count_isomorphisms(g1: Graph, g2: Graph, check_existence_only: bool = False) -> int:
    """
    Top-level function to count isomorphisms between two graphs.
    Handles label initialization. ASSUMES valid inputs. Returns count >= 0.
    """
    # Basic checks (Assume vertices exist)
    g1_nv = len(g1.vertices)
    g2_nv = len(g2.vertices)

    if g1_nv != g2_nv:
        return 0
    if g1_nv == 0:
        return 1

    # Initialize labels (Assume succeeds)
    initialize_labels_by_degree([g1, g2])

    # Initial call to branch (Assume succeeds)
    result = branch(g1, g2, [], [], check_existence_only)
    return result


# --- Main execution ---

if __name__ == "__main__":
    path = "./basic2025/basic04GI.grl"

    start_time = time.time()
    try:
        # Minimal check for file existence
        with open(path) as f:
            graph_list, _ = load_graph(f, read_list=True)
    except FileNotFoundError:
        print(f"Error: File not found at {path}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        # Catch potential errors from load_graph itself
        print(f"Error loading graph file: {e}", file=sys.stderr)
        # traceback.print_exc() # Keep commented unless needed
        sys.exit(1)

    load_time = time.time()

    if not graph_list:
        print("No graphs found in the file.")
        sys.exit(0)

    num_graphs = len(graph_list)
    isomorphism_groups = []
    assigned_indices = set()
    automorphism_counts = {} # Store aut counts {rep_index: count}

    grouping_start_time = time.time()

    # --- Isomorphism Grouping ---
    for i in range(num_graphs):
        if i in assigned_indices:
            continue
        current_group = [i]
        assigned_indices.add(i)
        g1 = graph_list[i]
        for j in range(i + 1, num_graphs):
            if j in assigned_indices:
                continue
            g2 = graph_list[j]
            # Basic vertex count check first (Assume vertices exist)
            if len(g1.vertices) != len(g2.vertices):
                continue
            # Perform isomorphism check (Assume count_isomorphisms returns >= 0)
            iso_check = count_isomorphisms(g1, g2, check_existence_only=True)

            if iso_check > 0:
                current_group.append(j)
                assigned_indices.add(j)
        isomorphism_groups.append(current_group)

    grouping_time = time.time() - grouping_start_time


    # --- Automorphism Calculation (Conditional) ---
    filename = os.path.basename(path)
    aut_calculated = False
    if "aut" in filename.lower():
        aut_start_time = time.time()
        aut_calculated = True

        for group in isomorphism_groups:
            if not group: continue
            representative_index = group[0]
            if representative_index in automorphism_counts:
                 continue

            g_rep = graph_list[representative_index]
            count = 0 # Default to 0 if calculation fails (though it shouldn't now)
            try:
                # Assume deepcopy works
                g_copy = copy.deepcopy(g_rep)
                # Assume count_isomorphisms works and returns >= 0
                count = count_isomorphisms(g_rep, g_copy, check_existence_only=False)
            except Exception as e:
                 # Catch unexpected errors during copy or count_iso call
                 print(f"Warning: Error during automorphism calculation for graph {representative_index}: {e}", file=sys.stderr)
                 count = 0 # Treat as 0 automorphisms on error

            # Store the count (should be >= 0)
            automorphism_counts[representative_index] = count

        aut_total_time = time.time() - aut_start_time
    # --- End Automorphism Calculation ---


    # --- Final Output ---
    print("\n--- Results ---") # Keep this header
    output_lines = []
    for group in isomorphism_groups:
        if not group: continue

        group_str = "[" + ", ".join(map(str, group)) + "]"
        count_str = ""

        if aut_calculated:
            rep_index = group[0]
            # Assume count exists in dict if aut_calculated is True
            count_val = automorphism_counts.get(rep_index, 0) # Default to 0 if somehow missing
            count_str = f" {count_val}"

        output_lines.append(group_str + count_str)

    # Print all results together
    for line in output_lines:
        print(line)


    total_time = time.time() - start_time
    # print(f"\nTotal time: {total_time:.2f} seconds.") # Optional final timing
