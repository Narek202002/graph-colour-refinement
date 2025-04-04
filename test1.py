import os
import sys
import time
from graph import Graph, Vertex
from graph_io import load_graph
from line_profiler_pycharm import profile
from collections import defaultdict, Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import threading
import functools


#####################################
# High-Performance Color Refinement
#####################################
@profile
def fast_color_refinement(vertices, initial_colors=None):
    """Optimized array-based implementation of color refinement."""
    # Create vertex indexing for faster access
    vertex_list = list(vertices)
    vertex_to_index = {v: i for i, v in enumerate(vertex_list)}

    # Initialize colors
    if initial_colors is None:
        color_array = [v.degree for v in vertex_list]
    else:
        color_array = [initial_colors[v] for v in vertex_list]

    # Pre-compute adjacency lists using indices instead of objects
    neighbor_indices = []
    for v in vertex_list:
        neighbor_indices.append([vertex_to_index[n] for n in v.neighbours])

    # Keep refining until stable
    changed = True
    iteration = 0

    while changed and iteration < 1000:
        iteration += 1
        changed = False

        # Compute signatures efficiently
        signatures = []
        for i, v in enumerate(vertex_list):
            # Get neighbor colors by direct array indexing
            neighbor_colors = [color_array[idx] for idx in neighbor_indices[i]]
            neighbor_colors.sort()  # Sort in-place
            # Use current color as first element for faster comparison
            signatures.append((color_array[i], tuple(neighbor_colors)))

        # Map signatures to new colors
        unique_signatures = {}
        next_color = 0
        new_colors = [0] * len(vertex_list)

        for i, sig in enumerate(signatures):
            if sig not in unique_signatures:
                unique_signatures[sig] = next_color
                next_color += 1

            new_color = unique_signatures[sig]
            if new_color != color_array[i]:
                changed = True
            new_colors[i] = new_color

        color_array = new_colors

    # Convert back to the expected dictionary format
    return {vertex_list[i]: color_array[i] for i in range(len(vertex_list))}


#####################################
# Optimized LRU Cache Implementation
#####################################

class LRUCache:
    """Simple LRU cache implementation for isomorphism results"""

    def __init__(self, capacity=10000):
        self.capacity = capacity
        self.cache = {}
        self.queue = deque()

    def get(self, key):
        if key in self.cache:
            # Move to the end to mark as recently used
            self.queue.remove(key)
            self.queue.append(key)
            return self.cache[key]
        return None

    def put(self, key, value):
        if key in self.cache:
            self.queue.remove(key)
        elif len(self.cache) >= self.capacity:
            # Remove least recently used item
            oldest = self.queue.popleft()
            del self.cache[oldest]

        self.cache[key] = value
        self.queue.append(key)


# Thread-safe LRU cache for isomorphism counting
iso_cache = LRUCache(capacity=100000)
iso_cache_lock = threading.Lock()
cache_stats = {"hits": 0, "misses": 0}


#####################################
# Optimized Individualization Refinement
#####################################

def create_fast_key(G, H, D, I):
    """Create an efficient cache key"""
    g_id = id(G)
    h_id = id(H)
    # Use vertex IDs with position information for uniqueness
    d_hash = sum((i + 1) * hash(id(v)) for i, v in enumerate(D)) if D else 0
    i_hash = sum((i + 1) * hash(id(v)) for i, v in enumerate(I)) if I else 0
    return (g_id, h_id, d_hash, i_hash)


@profile
def count_isomorphisms(G, H, D, I, depth=0):
    """
    Count isomorphisms between graphs G and H where vertices in D are mapped to vertices in I.
    Optimized version with efficient caching and array-based operations.
    """
    # Early termination for obvious cases
    if len(G.vertices) != len(H.vertices):
        return 0

    # Create efficient cache key
    cache_key = create_fast_key(G, H, D, I)

    # Check cache first with optimized access
    with iso_cache_lock:
        cached_result = iso_cache.get(cache_key)
        if cached_result is not None:
            cache_stats["hits"] += 1
            return cached_result
        cache_stats["misses"] += 1

    # Unified vertex set
    g_vertices = list(G.vertices)
    h_vertices = list(H.vertices)
    all_vertices = g_vertices + h_vertices

    # More efficient graph membership tracking
    graph_membership = {}
    for v in g_vertices:
        graph_membership[v] = 0
    for v in h_vertices:
        graph_membership[v] = 1

    # Initial coloring with individualization
    initial_colors = {v: 1 for v in all_vertices}

    # Set individualized vertex colors
    for i, x in enumerate(D):
        initial_colors[x] = i + 2
    for i, y in enumerate(I):
        initial_colors[y] = i + 2

    # Apply optimized color refinement
    colors = fast_color_refinement(all_vertices, initial_colors)

    # Efficiently check color distributions
    g_colors = defaultdict(int)
    h_colors = defaultdict(int)

    for v in all_vertices:
        if graph_membership[v] == 0:
            g_colors[colors[v]] += 1
        else:
            h_colors[colors[v]] += 1

    # Quick check for unbalanced coloring
    for color in set(g_colors) | set(h_colors):
        if g_colors[color] != h_colors[color]:
            with iso_cache_lock:
                iso_cache.put(cache_key, 0)
            return 0

    # Discrete coloring - found a single isomorphism
    if all(count == 1 for count in g_colors.values()):
        with iso_cache_lock:
            iso_cache.put(cache_key, 1)
        return 1

    # Choose a color class for branching with better heuristics
    candidate_colors = [(color, count) for color, count in g_colors.items() if count > 1]
    if not candidate_colors:
        with iso_cache_lock:
            iso_cache.put(cache_key, 0)
        return 0

    # Choose smallest color class for minimal branching
    chosen_color, _ = min(candidate_colors, key=lambda x: x[1])

    # Get candidates with pre-filtering by color
    candG = [v for v in g_vertices if colors[v] == chosen_color]
    candH = [v for v in h_vertices if colors[v] == chosen_color]

    # More intelligent vertex selection using multiple criteria
    def vertex_score(v):
        # Combined metric for better pruning
        neighbor_colors = [colors[n] for n in v.neighbours]
        return (v.degree, sum(neighbor_colors), len(set(neighbor_colors)))

    # Choose best vertex for branching
    x = max(candG, key=vertex_score)

    # Sort candidates by multiple criteria for better pruning
    candH.sort(key=vertex_score, reverse=True)

    # Count isomorphisms through branching
    count = 0

    # Adaptive parallelization based on problem size and depth
    parallelize = (len(candH) > 4 and depth == 0 and len(g_vertices) > 20)

    if parallelize:
        # Choose optimal worker count
        workers = min(8, len(candH))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # Use chunking for better thread efficiency
            chunk_size = max(1, len(candH) // (workers * 2))
            futures = []

            # Submit work in chunks
            for i in range(0, len(candH), chunk_size):
                chunk = candH[i:min(i + chunk_size, len(candH))]
                for y in chunk:
                    futures.append(executor.submit(
                        count_isomorphisms, G, H, D + (x,), I + (y,), depth + 1
                    ))

            # Collect results
            for future in as_completed(futures):
                count += future.result()
    else:
        # Sequential processing with early stopping
        for y in candH:
            # Early similarity check for better pruning
            if x.degree == y.degree:
                count += count_isomorphisms(G, H, D + (x,), I + (y,), depth + 1)
                # Early termination if we already found isomorphisms (optional)
                if depth > 2 and count > 0 and len(candH) > 10:
                    break

    # Cache result efficiently
    with iso_cache_lock:
        iso_cache.put(cache_key, count)

    return count


#####################################
# Optimized Union-Find Implementation
#####################################

class UnionFind:
    """Efficient Union-Find data structure for grouping"""

    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # Path compression
        return self.parent[x]

    def union(self, x, y):
        root_x = self.find(x)
        root_y = self.find(y)

        if root_x == root_y:
            return

        # Union by rank
        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        else:
            self.parent[root_y] = root_x
            if self.rank[root_x] == self.rank[root_y]:
                self.rank[root_x] += 1


#####################################
# Optimized Graph Comparison Functions
#####################################

def compute_automorphism_count(graph, verbose=False):
    """Compute the number of automorphisms for a graph."""
    start = time.time()

    # Clear cache for each new computation
    with iso_cache_lock:
        iso_cache = LRUCache(capacity=100000)
        cache_stats["hits"] = 0
        cache_stats["misses"] = 0

    # Count isomorphisms from a graph to itself = automorphisms
    count = count_isomorphisms(graph, graph, (), ())

    elapsed = time.time() - start
    if verbose:
        print(
            f"Found {count} automorphisms in {elapsed:.3f}s (cache: {cache_stats['hits']} hits, {cache_stats['misses']} misses)")

    return count, elapsed


def compare_graphs(i, j, graph_i, graph_j, verbose=False):
    """Compare two graphs and return isomorphism count and timing."""
    # Quick check for obvious non-isomorphism
    if len(graph_i.vertices) != len(graph_j.vertices):
        return i, j, 0, 0.0

    # Different edge counts means not isomorphic
    if sum(v.degree for v in graph_i.vertices) != sum(v.degree for v in graph_j.vertices):
        return i, j, 0, 0.0

    # If degree sequences don't match, graphs aren't isomorphic
    deg_seq_i = sorted([v.degree for v in graph_i.vertices])
    deg_seq_j = sorted([v.degree for v in graph_j.vertices])
    if deg_seq_i != deg_seq_j:
        return i, j, 0, 0.0

    start = time.time()

    # Thread-local cache for this comparison
    local_iso_cache = LRUCache(capacity=10000)

    # Count isomorphisms between the two graphs
    count = count_isomorphisms(graph_i, graph_j, (), ())

    elapsed = time.time() - start
    if verbose:
        if count > 0:
            print(f"Graphs {i} and {j} are isomorphic with {count} isomorphisms (took {elapsed:.3f}s)")
        else:
            print(f"Graphs {i} and {j} are not isomorphic (verified in {elapsed:.3f}s)")

    return i, j, count, elapsed


def group_isomorphic_graphs(graphs, verbose=True):
    """Group graphs by isomorphism classes using Union-Find."""
    n = len(graphs)

    if n <= 1:
        return [[0]] if n == 1 else []

    # Initialize Union-Find data structure
    uf = UnionFind(n)

    # First apply quick filtering to reduce comparisons
    # Group by number of vertices and edges
    initial_groups = defaultdict(list)
    for i, graph in enumerate(graphs):
        key = (len(graph.vertices), sum(v.degree for v in graph.vertices) // 2)
        initial_groups[key].append(i)

    # Create tasks only for graphs with matching size characteristics
    tasks = []
    for group in initial_groups.values():
        if len(group) > 1:
            for i_idx, i in enumerate(group):
                for j in group[i_idx + 1:]:
                    tasks.append((i, j, graphs[i], graphs[j]))

    # Process in parallel with optimal chunk size
    results = []
    if n <= 3 or len(tasks) <= 3:  # For small graph sets, sequential is faster
        for task in tasks:
            results.append(compare_graphs(*task, verbose=verbose))
    else:
        # Determine optimal parallelization strategy
        cpu_count = os.cpu_count() or 4
        max_workers = min(cpu_count, len(tasks))
        chunk_size = max(1, min(50, len(tasks) // max_workers))

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit tasks in chunks for better load balancing
            for i in range(0, len(tasks), chunk_size):
                chunk = tasks[i:min(i + chunk_size, len(tasks))]
                chunk_futures = [executor.submit(compare_graphs, *task, verbose=False)
                                 for task in chunk]

                for future in as_completed(chunk_futures):
                    i, j, count, elapsed = future.result()
                    results.append((i, j, count, elapsed))
                    if verbose and count > 0:
                        print(f"Graph {i} is isomorphic to Graph {j} with {count} isomorphisms (took {elapsed:.3f}s)")

    # Build isomorphism relation using Union-Find
    for i, j, count, _ in results:
        if count > 0:
            uf.union(i, j)

    # Extract groups from Union-Find structure
    group_map = defaultdict(list)
    for i in range(n):
        group_map[uf.find(i)].append(i)

    return list(group_map.values())


#####################################
# Main Processing Functions
#####################################

def process_file(file_path):
    """Process a single graph file with performance tracking."""
    print(f"\nProcessing file: {file_path}")

    # Reset cache and stats
    global iso_cache
    with iso_cache_lock:
        iso_cache = LRUCache(capacity=100000)
        cache_stats["hits"] = 0
        cache_stats["misses"] = 0

    # Timing and loading
    start_time = time.time()
    with open(file_path, 'r') as f:
        graphs, _ = load_graph(f, read_list=True)

    loading_time = time.time() - start_time
    print(f"Loaded {len(graphs)} graphs in {loading_time:.3f} seconds")

    # Quick analysis for better processing
    sizes = [(i, len(g.vertices), sum(v.degree for v in g.vertices) // 2)
             for i, g in enumerate(graphs)]
    print(f"Graph sizes: {', '.join(f'#{i}: V={v}, E={e}' for i, v, e in sizes[:5])}" +
          ("..." if len(sizes) > 5 else ""))

    # Group graphs by isomorphism
    grouping_start = time.time()
    iso_groups = group_isomorphic_graphs(graphs)
    grouping_time = time.time() - grouping_start

    print(f"\nFound {len(iso_groups)} isomorphism groups:")
    for i, group in enumerate(iso_groups):
        print(f"  Group {i + 1}: {group}")

    # Calculate automorphisms for each group
    auto_start = time.time()
    group_info = []
    for group in iso_groups:
        rep = group[0]
        aut_count, aut_time = compute_automorphism_count(graphs[rep], verbose=True)
        group_info.append((group, aut_count, aut_time))
        print(f"Group {group}: {aut_count} automorphisms (calculated in {aut_time:.3f}s)")
    auto_time = time.time() - auto_start

    # Performance reporting
    end_time = time.time()
    total_time = end_time - start_time

    print(f"\nPerformance metrics for {file_path}:")
    print(f"  Total time: {total_time:.3f}s")
    print(f"  Loading time: {loading_time:.3f}s")
    print(f"  Grouping time: {grouping_time:.3f}s")
    print(f"  Automorphism time: {auto_time:.3f}s")
    print(f"  Cache stats: {cache_stats['hits']} hits, {cache_stats['misses']} misses")

    return {
        'iso_groups': group_info,
        'time': total_time,
        'metrics': {
            'loading_time': loading_time,
            'grouping_time': grouping_time,
            'auto_time': auto_time,
            'cache_hits': cache_stats['hits'],
            'cache_misses': cache_stats['misses']
        }
    }


def process_directory(directory):
    """Process all .grl files in a directory with improved reporting."""
    files = sorted([os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.grl')])
    all_results = {}

    total_start = time.time()
    for file in files:
        print(f"\n{'=' * 60}\nProcessing {os.path.basename(file)}\n{'=' * 60}")
        result = process_file(file)
        all_results[file] = result

    total_time = time.time() - total_start

    # Summary report
    print(f"\n{'=' * 60}\nOverall Summary\n{'=' * 60}")
    print(f"Processed {len(files)} files in {total_time:.3f} seconds")

    for file, results in all_results.items():
        print(f"\n{os.path.basename(file)}:")
        print(f"  Time: {results['time']:.3f}s")
        print(f"  Groups: {len(results['iso_groups'])}")
        for i, (group, aut_count, _) in enumerate(results['iso_groups']):
            print(f"    Group {i + 1}: {len(group)} graphs, {aut_count} automorphisms")

    return all_results


def main():
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    else:
        input_path = "./SampleGraphSetBranching/cubes6.grl"

    if os.path.isdir(input_path):
        overall_results = process_directory(input_path)
    elif os.path.isfile(input_path):
        process_file(input_path)
    else:
        print("Invalid input. Please provide a valid file or directory.")


if __name__ == '__main__':
    main()
