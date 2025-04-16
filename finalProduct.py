import sys
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Any
import time
import os
import copy
from graph import Graph, Vertex
from graph_io import load_graph


def refine_colors(graphs: List[Graph]):
    """
    refines the color of graph. inserts refined color into vertex's label
    """
    all_vertices = [vertex for graph in graphs for vertex in graph.vertices]
    if not all_vertices:
        return

    stable = False
    while not stable:
        stable = True
        new_color_components = {}
        for vertex in all_vertices:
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
                vertex.label = new_label
                stable = False


def backup_cols(graphs: List[Graph]) -> Dict[Vertex, Any]:
    backup = {}
    for graph in graphs:
        for vertex in graph.vertices:
            backup[vertex] = vertex.label
    return backup

def restore_cols(backup: Dict[Vertex, Any]):
    for vertex, label in backup.items():
        vertex.label = label

def balanced(g1: Graph, g2: Graph) -> bool:
    counts1 = defaultdict(int)
    for v in g1.vertices:
        counts1[v.label] += 1

    counts2 = defaultdict(int)
    for v in g2.vertices:
        counts2[v.label] += 1

    if set(counts1.keys()) != set(counts2.keys()):
        return False
    for label in counts1:
        if counts1[label] != counts2[label]:
            return False
    return True


def is_discrete(g: Graph) -> bool:
    if not g.vertices:
        return True
    labels = {v.label for v in g.vertices}
    return len(labels) == len(g.vertices)

def pick_class(g: Graph, D: List[Vertex]) -> Optional[Any]:
    """
    picks color class with less verteices
    that appear in more than one vertx in g.
    """
    label_counts = defaultdict(int)
    vertices_in_D = set(D)
    candidates_by_label = defaultdict(list)

    for v in g.vertices:
        label = v.label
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


def branch(g1: Graph, g2: Graph, D: List[Vertex], I: List[Vertex], GI: bool) -> int:
    backup = backup_cols([g1, g2])

    max_label = -1
    all_verts = g1.vertices + g2.vertices
    for v in all_verts:
        current_label = v.label
        if isinstance(current_label, int) and current_label > max_label:
             max_label = current_label
        elif not isinstance(current_label, int):
             max_label = max(max_label, len(all_verts))

    next_new_label = max_label + 1
    for i, (v1, v2) in enumerate(zip(D, I)):
        v1.label = next_new_label + i
        v2.label = next_new_label + i

    refine_colors([g1, g2])

    if not balanced(g1, g2):
        restore_cols(backup)
        return 0

    if is_discrete(g1):
        restore_cols(backup)
        return 1

    colour_class_picked = pick_class(g1, D)

    if colour_class_picked is None:
        restore_cols(backup)
        return 0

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
        count = branch(g1, g2, D + [x], I + [y], GI)
        num_found += count

        if GI and num_found > 0:
            restore_cols(backup)
            return 1

    restore_cols(backup)
    return num_found


def initialize_labels_by_degree(graphs: List[Graph]):
    for graph in graphs:
        for vertex in graph.vertices:
            neighbours_list = vertex.neighbours
            degree = len(neighbours_list)
            vertex.label = degree


def count_isomorphisms(g1: Graph, g2: Graph, check_existence_only: bool = False) -> int:
    g1_nv = len(g1.vertices)
    g2_nv = len(g2.vertices)
    if g1_nv != g2_nv:
        return 0
    if g1_nv == 0:
        return 1

    initialize_labels_by_degree([g1, g2])
    result = branch(g1, g2, [], [], check_existence_only)
    return result


def find_isomorphism_groups(graph_list: List[Graph]) -> List[List[int]]:
    num_graphs = len(graph_list)
    isomorphism_groups = []
    assigned_indices = set()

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
            if len(g1.vertices) != len(g2.vertices):
                continue

            iso_check = count_isomorphisms(g1, g2, check_existence_only=True)

            if iso_check > 0:
                current_group.append(j)
                assigned_indices.add(j)

        isomorphism_groups.append(current_group)

    return isomorphism_groups

def calculate_automorphism_counts(
    graph_list: List[Graph], isomorphism_groups: List[List[int]]
) -> Dict[int, int]:
    automorphism_counts = {}
    for group in isomorphism_groups:
        if not group: continue
        representative_index = group[0]

        if representative_index in automorphism_counts:
             continue

        g_rep = graph_list[representative_index]
        count = 0
        try:
            g_copy = copy.deepcopy(g_rep)
            count = count_isomorphisms(g_rep, g_copy, check_existence_only=False)
        except Exception as e:
             print(f"Warning: Error during automorphism calculation for graph {representative_index}: {e}", file=sys.stderr)
             count = 0

        automorphism_counts[representative_index] = count
    return automorphism_counts

def print_results(
    isomorphism_groups: List[List[int]],
    automorphism_counts: Dict[int, int],
    aut_calculated: bool
):
    print("\n--- Results ---")
    output_lines = []
    for group in isomorphism_groups:
        if not group: continue

        group_str = "[" + ", ".join(map(str, group)) + "]"
        count_str = ""

        if aut_calculated:
            rep_index = group[0]
            count_val = automorphism_counts.get(rep_index, 0)
            count_str = f" {count_val}"

        output_lines.append(group_str + count_str)

    for line in output_lines:
        print(line)


if __name__ == "__main__":
    path = "./basic2025/basic07GIAut.grl"

    with open(path) as f:
        graph_list, _ = load_graph(f, read_list=True)
    if not graph_list:
        print("No graphs found in the file.")
        sys.exit(0)

    isomorphism_groups = find_isomorphism_groups(graph_list)

    filename = os.path.basename(path)
    aut_calculated = "aut" in filename.lower()
    automorphism_counts = {}
    if aut_calculated:
        automorphism_counts = calculate_automorphism_counts(graph_list, isomorphism_groups)

    print_results(isomorphism_groups, automorphism_counts, aut_calculated)
