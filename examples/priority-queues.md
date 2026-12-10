# Priority queues and binary heaps

A priority queue retrieves an item by priority. A hospital triage desk is a
useful analogy: the next patient depends on urgency, and two patients with
the same urgency may be ordered by arrival time if the system chooses that
tie-breaker.

**How a binary heap implements the queue**

In a min-heap, every parent has a priority less than or equal to that of its
children. That makes the root a minimum. Siblings can be in either order. The
heap represents a complete binary tree, filling each level from left to right.
In a zero-indexed array, the children of position `i` are at `2*i + 1` and
`2*i + 2` when those positions exist.

**Inserting and removing an item**

To insert, append the item and move it up while its priority is smaller than
its parent's. To remove the minimum, return the root, put the last item in the
root's place if any items remain, and move it down by swapping with the smaller
child until the heap property holds again.

Reading the minimum takes constant time in a non-empty heap. Insertion and
removal take logarithmic time for the heap adjustments, since each adjustment
follows one path through the tree. An array resize on insertion can incur an
additional cost.
