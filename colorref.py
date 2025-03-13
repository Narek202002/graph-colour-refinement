from graph_io import load_graph
from collections import defaultdict

def basic_colorref(path):
    with open(path) as f:
        graph_lists = load_graph(f, read_list=True)[0]
        #Add all vertices of all graphs together in a single list so we iterate
        #over it in one go (colours will mean the same thing in each graph)
        all_vertices = [vertex for graph in graph_lists for vertex in graph.vertices]

    # Initialize colors based on the amount of neighbours
    colors = {vertex: vertex.degree for vertex in all_vertices}

    # Track the stability of each graph
    not_stable_graph = {graph: True for graph in graph_lists}
    #Track how many iterations each graph needs to become stable
    iterations = {i:0 for i in range(len(graph_lists))}
    #Track frequencies of each graph so we know the frequencies of each colour
    previous_frequencies = {i: [len(graph_lists[i].vertices)] for i in range(len(graph_lists))}

    # Continue colour-refining until all graphs are stable
    while any(not_stable_graph.values()):
        new_colors = {} # Used as a dictionary to compare change later
        for vertex in all_vertices:
            # Get neighbour colours
            sorted_neighbours = tuple(sorted(colors[neighbour] for neighbour in vertex.neighbours))
            #Set dictionary per vertex (key) to (color, neighbour_colours_
            new_colors[vertex] = (colors[vertex], sorted_neighbours)

        # Create a mapping from color to an identifier (color of vertex + neighbourhood colours)
        color_to_color_identifier = {color: index for index, color in enumerate(sorted(set(new_colors.values())))}
        #update new_colors
        new_colors = {vertex: color_to_color_identifier[color] for vertex, color in new_colors.items()}
        refinement_occurred = False  # Track if any refinement happens in this iteration

        # Check if the graph's coloring refinement
        # has stabilized by comparing frequencies (should always be lowering or equal)
        for i, graph in enumerate(graph_lists):
            color_frequencies = defaultdict(int)
            for vertex in graph.vertices:
                color_frequencies[new_colors[vertex]] += 1

            current_frequencies = sorted(color_frequencies.values())
            if previous_frequencies[i] != current_frequencies:
                #If frequencies changed we are not done refining yet and increase the iteration
                iterations[i] += 1
                previous_frequencies[i] = current_frequencies
                not_stable_graph[graph] = True
                refinement_occurred = True
            else:
                #Frequencies are stable compared to last iteration
                #meaning we are already done with refining
                not_stable_graph[graph] = False
        if refinement_occurred:
            for i, graph in enumerate(graph_lists):
                if not_stable_graph[graph]:
                    iterations[i] += 1
        colors = new_colors  # Update colors for the next iteration

    # Now we gather the results
    color_signature = {}
    for graph in graph_lists:
        color_signature[graph] = sorted([colors[vertex] for vertex in graph.vertices])

    signature_groups = defaultdict(list)

    # Make equivelent classes
    for i in range(len(graph_lists)):
        signature_groups[tuple(color_signature[graph_lists[i]])].append(i)

    results = []

    # Go over each group of equivelent classes
    for indices in signature_groups.values():
        # Use only the first index in the group for frequency calculations
        index = indices[0]
        color_frequencies = defaultdict(int)

        # Count color frequencies per graph
        for vertex in graph_lists[index].vertices:
            color_frequencies[colors[vertex]] += 1

        # Count frequencies of frequencies, so 1,1,1,1,1 = 1:5
        freq_of_freqs = defaultdict(int)
        for freq in color_frequencies.values():
            freq_of_freqs[freq] += 1

        # Create a sorted list of color frequencies
        stable_color_freqs = [k for k, v in sorted(freq_of_freqs.items()) for _ in range(v)]
        if iterations[index] != 0:
            iterations[index] +=1

        # one = len(signature_groups[index])
        # two = len(freq_of_freqs[0])
        if iterations[index] != 0:
            iterations[index] += 1
        is_discrete = len(graph_lists[index].vertices) == sorted(freq_of_freqs.items())[0][1]
        results.append((indices, stable_color_freqs, iterations[index], is_discrete))


    # Print the final result
    print(results)
    return results

path = "SampleGraphsColourRefinement/test_iter.grl"
basic_colorref(path)
