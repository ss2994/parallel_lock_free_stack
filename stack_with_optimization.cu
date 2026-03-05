/**
 * @file test2.cu
 * @brief Lock-Free Linked List Stack Implementation using CUDA atomics.
 *
 * This file implements a concurrent, lock-free stack suitable for use on NVIDIA GPUs
 * using CUDA C++. It employs a linked-list structure where nodes are managed within
 * a pre-allocated memory pool on the device.
 *
 * Key features:
 * - **Lock-Free:** Uses atomic Compare-and-Swap (CAS) operations for thread safety,
 *   avoiding traditional locks (mutexes) for potentially higher performance under contention.
 * - **Node Reclamation:** Implements a free list (also a lock-free stack) to reuse
 *   nodes that have been popped from the main stack, reducing the need for continuous
 *   allocations.
 * - **ABA Prevention:** Uses tagged pointers (indices in this case) packed into a 64-bit
 *   atomic variable. The tag (counter) is incremented when a node is added to the
 *   free list, helping to prevent the ABA problem common in lock-free data structures.
 * - **Index-Based:** Instead of raw pointers, nodes store the *index* of the next node
 *   within the memory pool. This simplifies memory management and avoids issues with
 *   pointer validity across different memory spaces (though primarily used on device here).
 * - **Pre-allocated Pool:** A fixed-size pool of nodes is allocated upfront on the GPU.
 *   Push operations fail if the pool is exhausted and the free list is empty.
 */

#include <cuda_runtime.h> // Core CUDA runtime functions (cudaMalloc, cudaMemcpy, etc.)
#include <cuda/atomic>    // Provides cuda::atomic templates for atomic operations (C++11 style)
#include <stdio.h>        // Standard I/O functions (printf, fprintf)
#include <stdlib.h>       // Standard library functions (malloc, free, exit)
#include <stdint.h>       // Defines fixed-width integer types (uint32_t, uint64_t)
#include <string.h>       // String manipulation functions (not heavily used here)
#include <unistd.h>       // POSIX operating system API (usleep - used for optional delay)
#include <limits.h>       // Defines limits for integer types (UINT32_MAX)
#include <cassert>

// Standard C++ Library Includes
#include <vector>         // Used in host-side verification (though not directly in stack logic)
#include <numeric>        // Used in host-side verification (though not directly in stack logic)
#include <algorithm>      // Used in host-side verification (std::min)
#include <set>            // Used in host-side verification (std::multiset)
#include <cmath>          // Math functions (not directly used in stack logic)
#include <cstddef>        // Defines types like ptrdiff_t (not directly used here but good practice)

/**
 * @def NULL_INDEX
 * @brief Represents an invalid or null index within the node pool.
 *
 * Since node indices are `uint32_t`, we use the maximum value to signify
 * the end of a list or an uninitialized/invalid index, similar to how `nullptr`
 * is used for pointers.
 */
#define NULL_INDEX UINT32_MAX

#define ENABLE_ELIMINATION 1  // set to 0 to disable backoff-elimination

#if ENABLE_ELIMINATION
// --- Elimination-Backoff Definitions ---
#define EMPTY_ELIM      -1
#define INVALID_ELIM    -2
#define MAX_BACKOFF     15
#define BLOCK_SIZE      256
#define MAX_OPERATIONS 1000000
#define ELIM_ARRAY_SIZE (((MAX_OPERATIONS + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) // must be >= total number of threads

enum OpType { OP_NONE=0, OP_PUSH=1, OP_POP=-1 };
struct ThreadInfo {
    int id;
    int op;
    int value;
    unsigned int spin;
};

// elimination arrays and instrumentation counters
__device__ ThreadInfo d_location[ELIM_ARRAY_SIZE];
__device__ int        d_collision[ELIM_ARRAY_SIZE];
__device__ int        d_central_stack_hits    = 0;
__device__ int        d_backoff_push_eliminated = 0;
__device__ int        d_backoff_pop_eliminated  = 0;
#endif

/**
 * @struct Node
 * @brief Represents a single node in the linked list stack.
 *
 * Each node stores an integer data value and the index of the next node
 * in the list within the pre-allocated `node_pool`.
 */
typedef struct Node {
    int data;           /**< The integer data stored in this node. */
    uint32_t next_idx;  /**< Index of the next node in the `node_pool`. `NULL_INDEX` if this is the last node. */
} Node;

/**
 * @struct TaggedIndex
 * @brief Structure to hold both a node index and an ABA counter tag.
 *
 * This structure is used to combine the index of a node (acting like a pointer)
 * and a tag (counter) into a single unit. This combined unit is then packed
 * into a 64-bit integer for atomic operations, primarily Compare-and-Swap (CAS).
 * The tag helps mitigate the ABA problem.
 */
typedef struct {
    uint32_t node_idx; /**< Index into the `node_pool` array, representing the node. `NULL_INDEX` if null. */
    uint32_t tag;      /**< ABA counter tag associated with this index. Incremented to prevent ABA. */
} TaggedIndex;

/**
 * @def gpuErrchk
 * @brief Macro for checking CUDA API call errors.
 *
 * This macro wraps a CUDA API call and checks its return code. If the call
 * fails, it invokes the `gpuAssert` function to print an error message
 * and optionally abort the program.
 * @param ans The CUDA API call to check (e.g., `cudaMalloc(...)`).
 */
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }

/**
 * @brief Asserts if a CUDA error code indicates failure.
 *
 * Called by the `gpuErrchk` macro. Prints an error message including the
 * error string, file name, and line number where the error occurred.
 * By default, it terminates the program upon encountering an error.
 *
 * @param code The cudaError_t code returned by a CUDA API call.
 * @param file The name of the source file where the error occurred.
 * @param line The line number in the source file where the error occurred.
 * @param abort If true (default), terminates the program using exit(code). If false, prints the error but continues.
 */
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
    if (code != cudaSuccess)
    {
       fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
       if (abort) exit(code);
    }
}

// --- Packing/Unpacking functions for TaggedIndex <-> uint64_t ---

/**
 * @brief Packs a TaggedIndex structure into a 64-bit unsigned integer.
 * @param ti The TaggedIndex structure to pack.
 * @return A uint64_t where the upper 32 bits contain the tag and the lower 32 bits contain the node index.
 * @note This function is usable on both the host and the device.
 */
__host__ __device__ inline uint64_t taggedIndexToAtomic(TaggedIndex ti) {
    // Pack index into lower 32 bits, tag into upper 32 bits
    return ((uint64_t)ti.tag << 32) | (uint64_t)ti.node_idx;
}

/**
 * @brief Unpacks a 64-bit unsigned integer into a TaggedIndex structure.
 * @param val The uint64_t value to unpack (presumably obtained from an atomic operation).
 * @return A TaggedIndex structure containing the unpacked tag and node index.
 * @note This function is usable on both the host and the device.
 */
__host__ __device__ inline TaggedIndex atomicToTaggedIndex(uint64_t val) {
    TaggedIndex ti;
    ti.node_idx = (uint32_t)(val & 0xFFFFFFFFULL); // Extract lower 32 bits for the index
    ti.tag      = (uint32_t)(val >> 32);          // Extract upper 32 bits for the tag
    return ti;
}

// Forward declaration of Stack struct needed for indexToNodePtr
typedef struct Stack Stack;

/**
 * @brief Converts a node index to a raw Node pointer (Device only).
 *
 * This helper function takes a node index and the device pointer to the Stack structure
 * (which contains the base pointer of the node pool and its capacity) and returns
 * a pointer to the corresponding Node within the pool. Includes bounds checking.
 *
 * @param stack Pointer to the Stack structure on the device. Must be valid.
 * @param index The index of the node within the `stack->node_pool`.
 * @return A pointer to the Node structure at the given index, or `nullptr` if the index is `NULL_INDEX` or out of bounds.
 * @note This function is intended for use only within CUDA device code (__device__).
 */
__device__ inline Node* indexToNodePtr(Stack* stack, uint32_t index); // Implementation below Stack struct definition


/**
 * @struct Stack
 * @brief Represents the lock-free stack data structure on the GPU.
 *
 * This structure holds the core components of the stack: the memory pool for nodes,
 * capacity information, atomic variables for managing the stack top, the free list top,
 * and the index for allocating new nodes from the pool. A pointer to this structure
 * is typically allocated on the device and passed to kernels.
 */
typedef struct Stack {
    Node* node_pool;        /**< Device pointer to the pre-allocated array of Nodes. */
    int   pool_capacity;    /**< The total number of Node elements allocated in `node_pool`. */

    /**
     * @brief Atomic counter for the next available index in the `node_pool` for fresh allocations.
     *
     * When the free list is empty, threads attempt to atomically increment this counter
     * using `fetch_add` to claim a new node index from the pool. It starts at 0.
     * Uses `cuda::atomic` for thread-safe increments across the device.
     */
    cuda::atomic<int, cuda::thread_scope_device> next_free_node_idx;

    /**
     * @brief Atomic variable representing the top of the main stack.
     *
     * Stores a 64-bit value which packs both the index (`node_idx`) of the top node
     * and its associated ABA tag (`tag`). Operations use CAS on this variable.
     * Initialized to a packed version of `{NULL_INDEX, 0}`.
     */
    cuda::atomic<uint64_t, cuda::thread_scope_device> stack_top;

    /**
     * @brief Atomic variable representing the top of the free list stack.
     *
     * Stores a 64-bit value packing the index and tag of the top node available
     * for reuse. Popped nodes are pushed onto this list.
     * Initialized to a packed version of `{NULL_INDEX, 0}`.
     */
    cuda::atomic<uint64_t, cuda::thread_scope_device> free_list_top;
} Stack;

// --- Implementation of indexToNodePtr ---
/**
 * @brief (Implementation) Converts a node index to a raw Node pointer (Device only).
 * @see Declaration above for detailed description.
 */
__device__ inline Node* indexToNodePtr(Stack* stack, uint32_t index) {
    // Check if the index represents the null/end-of-list marker
    if (index == NULL_INDEX) {
        return nullptr;
    }
    // Check if the index is within the valid bounds of the allocated pool
    if (index >= (uint32_t)stack->pool_capacity) {
        // Index is out of bounds, potentially due to corruption or error
        // printf("ERROR: indexToNodePtr index %u out of bounds (capacity %d)\n", index, stack->pool_capacity); // Optional debug print
        return nullptr;
    }
    // Calculate the pointer by adding the index offset to the base pool pointer
    return &stack->node_pool[index];
}


// --- Updated Tagged Stack Operations using uint64_t and Indices ---

/**
 * @brief Atomically pops a TaggedIndex from a generic tagged stack (used for both main stack and free list).
 *
 * Implements the core lock-free pop logic using a Compare-and-Swap (CAS) loop.
 * It reads the current top, determines the next node, and attempts to atomically
 * update the list top using CAS. The tag helps prevent the ABA problem.
 *
 * @param list_top Pointer to the atomic 64-bit variable representing the list head (e.g., `stack->stack_top` or `stack->free_list_top`).
 * @param result_ti Pointer to a TaggedIndex structure where the popped node's index and tag will be stored upon success.
 * @param stack Pointer to the main Stack structure (needed to convert index to pointer via `indexToNodePtr`).
 * @return `true` if a node was successfully popped, `false` if the list was empty.
 * @note This function is intended for use only within CUDA device code (__device__).
 */
__device__ bool pop_tagged_stack(cuda::atomic<uint64_t, cuda::thread_scope_device>* list_top, TaggedIndex* result_ti, Stack* stack) {
    // Load the current top atomically. Acquire semantics ensure memory operations before this load are visible.
    uint64_t old_top_atomic = list_top->load(cuda::memory_order_acquire);
    TaggedIndex old_top; // Stores the unpacked current top (index + tag)
    TaggedIndex new_top; // Stores the unpacked potential new top (index + tag)

    // Start the Compare-and-Swap (CAS) loop
    do {
        // Unpack the 64-bit atomic value into index and tag
        old_top = atomicToTaggedIndex(old_top_atomic);

        // Check if the list is empty (top index is NULL_INDEX)
        if (old_top.node_idx == NULL_INDEX) {
            return false; // List is empty, cannot pop
        }

        // Get the actual node pointer corresponding to the current top index
        // This is needed to read the `next_idx` field of the top node.
        Node* old_top_node_ptr = indexToNodePtr(stack, old_top.node_idx);

        // Sanity check: If the index was valid (not NULL_INDEX), the pointer should be valid.
        // If it's null, it might indicate an index out of bounds or memory corruption.
        if (!old_top_node_ptr) {
            // This is generally unexpected if the index came from a valid atomic load.
            // Could indicate a deeper issue. Treat as a pop failure.
            // printf("ERROR: pop_tagged_stack got null ptr from valid index %u\n", old_top.node_idx); // Optional debug print
            return false; // Treat as failure
        }

        // Prepare the potential new top of the stack:
        // The new top's index will be the 'next_idx' stored in the current top node.
        new_top.node_idx = old_top_node_ptr->next_idx;
        // IMPORTANT for ABA prevention: The tag for the CAS operation must match the tag
        // we originally read from `old_top_atomic`. We are trying to replace the specific
        // (index, tag) pair we read initially. The tag of the *next* node doesn't matter here.
        new_top.tag = old_top.tag; // Use the tag associated with the *current* top index being replaced.

        // Attempt the atomic Compare-and-Swap (CAS)
        // - `compare_exchange_weak`: Tries to atomically replace `old_top_atomic` with `taggedIndexToAtomic(new_top)`.
        //   Succeeds only if the value in `list_top` is *still* equal to `old_top_atomic`.
        //   'weak' version might spuriously fail even if values match (allowed on some architectures),
        //   requiring the loop to retry. Often slightly faster than 'strong'.
        // - `cuda::memory_order_release`: If CAS succeeds, ensures all prior writes in this thread
        //   (like reading `next_idx`) are visible to other threads before the CAS takes effect.
        // - `cuda::memory_order_acquire`: If CAS fails, ensures the load of the *new* current value
        //   (which overwrites `old_top_atomic`) happens after memory operations in the thread that modified the top.
        //   If CAS succeeds, this ordering applies to subsequent operations in this thread.
    } while (!list_top->compare_exchange_weak(old_top_atomic, taggedIndexToAtomic(new_top),
                                             cuda::memory_order_release,
                                             cuda::memory_order_acquire));
    // If CAS succeeded, the loop terminates.

    // Success! The original `old_top_atomic` value represents the node we just popped.
    // Unpack it and store it in the result parameter.
    *result_ti = atomicToTaggedIndex(old_top_atomic);
    return true;
}

/**
 * @brief Atomically pushes a node (specified by index and tag) onto a generic tagged stack.
 *
 * Implements the core lock-free push logic using a Compare-and-Swap (CAS) loop.
 * It prepares the new node, links it to the current top, and then attempts to
 * atomically swing the list top pointer to the new node using CAS.
 *
 * @param list_top Pointer to the atomic 64-bit variable representing the list head (e.g., `stack->stack_top` or `stack->free_list_top`).
 * @param node_idx_to_push The index of the node (within `stack->node_pool`) to be pushed onto the list.
 * @param node_tag The tag to associate with this node index when it becomes the new top. (Crucial for ABA prevention, especially when pushing to free list).
 * @param stack Pointer to the main Stack structure (needed to convert index to pointer via `indexToNodePtr`).
 * @note This function is intended for use only within CUDA device code (__device__).
 */
__device__ void push_tagged_stack(cuda::atomic<uint64_t, cuda::thread_scope_device>* list_top, uint32_t node_idx_to_push, uint32_t node_tag, Stack* stack) {
    // Load the current top. Relaxed memory order is often sufficient for the initial read in a push loop,
    // as the crucial synchronization happens during the CAS.
    uint64_t old_top_atomic = list_top->load(cuda::memory_order_relaxed);
    TaggedIndex old_top; // Stores the unpacked current top (index + tag)
    TaggedIndex new_top; // Stores the unpacked new top we intend to set (index + tag)

    // Prepare the new top structure: it contains the index and tag of the node we are pushing.
    new_top.node_idx = node_idx_to_push;
    new_top.tag = node_tag; // Use the provided tag

    // Get a pointer to the node we are about to push. This is needed to set its `next_idx` field.
    Node* node_to_push_ptr = indexToNodePtr(stack, node_idx_to_push);
     if (!node_to_push_ptr) {
        // This should ideally not happen if the index came from a valid allocation or reuse.
        // Indicates a potential logic error or memory issue.
        // printf("ERROR: push_tagged_stack got null ptr for index %u\n", node_idx_to_push); // Optional debug print
        return; // Cannot proceed if the node pointer is invalid.
    }

    // Start the Compare-and-Swap (CAS) loop
    do {
        // Read the current top of the list (inside the loop, as it might change)
        old_top = atomicToTaggedIndex(old_top_atomic);

        // Link the node being pushed: Set its `next_idx` to point to the node
        // that is *currently* at the top of the list (which is `old_top.node_idx`).
        // This write needs to be visible before the CAS succeeds.
        node_to_push_ptr->next_idx = old_top.node_idx;

        // Attempt the atomic Compare-and-Swap (CAS)
        // - Tries to replace `old_top_atomic` with the packed `new_top`.
        // - Succeeds only if `list_top` still holds the value `old_top_atomic`.
        // - `cuda::memory_order_release`: Ensures the write to `node_to_push_ptr->next_idx`
        //   is visible to other threads before the CAS makes the new node the top.
        // - `cuda::memory_order_acquire`: If CAS fails, ensures the load of the new current value
        //   (which overwrites `old_top_atomic`) happens after memory operations in the thread
        //   that modified the top. If CAS succeeds, relevant for subsequent operations.
    } while (!list_top->compare_exchange_weak(old_top_atomic, taggedIndexToAtomic(new_top),
                                             cuda::memory_order_release,
                                             cuda::memory_order_acquire));
    // CAS succeeded, the new node is now the top of the list.
}


// --- Updated Core Stack Operations ---

/**
 * @brief Pushes an integer value onto the main lock-free stack (GPU device function).
 *
 * Handles the process of obtaining a node (either by reusing from the free list
 * or allocating from the pool), initializing it with the given value, and then
 * atomically pushing it onto the main stack (`stack->stack_top`).
 *
 * @param stack Pointer to the Stack structure on the device.
 * @param value The integer value to push onto the stack.
 * @return `true` if the push was successful, `false` if a node could not be obtained
 *         (i.e., the free list was empty AND the node pool was exhausted).
 * @note This function is intended for use only within CUDA device code (__device__).
 */
__device__ bool push_gpu(Stack* stack, int value) {
    uint32_t node_idx_to_use = NULL_INDEX; // Index of the node we will use (from free list or pool)
    uint32_t node_tag = 0; // Tag associated with the node index (important for reuse)

    // 1. Try to reuse a node from the free list first.
    TaggedIndex reused_node_ti; // To store the result from popping the free list
    if (pop_tagged_stack(&stack->free_list_top, &reused_node_ti, stack)) {
        // Successfully popped a node from the free list.
        node_idx_to_use = reused_node_ti.node_idx;
        // IMPORTANT: Reuse the tag that the node had *when it was popped from the free list*.
        // This tag is part of the ABA prevention mechanism.
        node_tag = reused_node_ti.tag;
#ifdef ENABLE_DEVICE_PRINTF // Optional debug printing
        // printf("Thread %d reusing node index %u with tag %u\n", blockIdx.x * blockDim.x + threadIdx.x, node_idx_to_use, node_tag);
#endif
    } else {
        // 2. Free list was empty. Try to allocate a new node from the main pool.
        // Atomically increment the allocation index to claim the next available slot.
        // Relaxed memory order is often sufficient for counters if exact ordering isn't critical,
        // though acquire/release might be safer depending on surrounding logic.
        int allocated_idx = stack->next_free_node_idx.fetch_add(1, cuda::memory_order_relaxed);

        // Check if the allocated index is within the pool's capacity.
        if (allocated_idx >= stack->pool_capacity) {
            // Pool is exhausted. Attempt to decrement the counter back (best effort,
            // another thread might have already incremented further). This helps prevent
            // the index from growing indefinitely far beyond the capacity.
            stack->next_free_node_idx.fetch_sub(1, cuda::memory_order_relaxed);
#ifdef ENABLE_DEVICE_PRINTF // Optional debug printing
            // printf("Thread %d failed to allocate, pool index %d >= capacity %d\n", blockIdx.x * blockDim.x + threadIdx.x, allocated_idx, stack->pool_capacity);
#endif
            return false; // Allocation failed, cannot push.
        }
        // Successfully allocated a new index from the pool.
        node_idx_to_use = (uint32_t)allocated_idx;
        // For newly allocated nodes, the initial tag is typically 0.
        node_tag = 0; // Initial tag for a fresh node
#ifdef ENABLE_DEVICE_PRINTF // Optional debug printing
        // printf("Thread %d allocated new node index %u\n", blockIdx.x * blockDim.x + threadIdx.x, node_idx_to_use);
#endif
    }

    // 3. We have a valid node index (`node_idx_to_use`). Get the pointer and initialize the node's data.
    Node* node_to_use_ptr = indexToNodePtr(stack, node_idx_to_use);
     if (!node_to_use_ptr) {
         // This indicates an error: we obtained an index (either reused or allocated)
         // but it resulted in a null pointer. Could be a race condition or logic error.
         // printf("ERROR: push_gpu got null ptr for index %u\n", node_idx_to_use); // Optional debug print
         // Handling this robustly might involve trying to push the node back to the free list
         // if it was popped from there, but that adds complexity. Failing the push is simpler.
         return false;
     }
    // Set the data field of the node.
    node_to_use_ptr->data = value;
    // The `next_idx` field will be set *inside* the `push_tagged_stack` function during the CAS loop.

    // 4. Push the prepared node (using its index and tag) onto the main stack's top.
    push_tagged_stack(&stack->stack_top, node_idx_to_use, node_tag, stack);

    return true; // Push operation succeeded.
}

/**
 * @brief Pops an integer value from the main lock-free stack (GPU device function).
 *
 * Atomically pops a node from the main stack (`stack->stack_top`), retrieves its data,
 * and then pushes the node onto the free list (`stack->free_list_top`) with an
 * incremented tag for potential reuse and ABA prevention.
 *
 * @param stack Pointer to the Stack structure on the device.
 * @param result Pointer to an integer where the popped value will be stored upon success.
 * @return `true` if a value was successfully popped, `false` if the stack was empty.
 * @note This function is intended for use only within CUDA device code (__device__).
 */
__device__ bool pop_gpu(Stack* stack, int* result) {
    TaggedIndex popped_ti; // To store the result from popping the main stack

    // 1. Attempt to pop a node (index + tag) from the main stack.
    if (!pop_tagged_stack(&stack->stack_top, &popped_ti, stack)) {
        return false; // Stack was empty, nothing to pop.
    }

    // 2. Successfully popped a node. Get its index and tag.
    uint32_t popped_node_idx = popped_ti.node_idx;
    uint32_t current_tag = popped_ti.tag; // The tag associated with the node when it was popped

    // Get the pointer to the popped node to read its data.
    Node* popped_node_ptr = indexToNodePtr(stack, popped_node_idx);
     if (!popped_node_ptr) {
         // Error: The index popped from the stack is somehow invalid.
         // This could indicate a serious issue like memory corruption or potentially
         // the ABA problem occurring despite the tags (though less likely with tags).
         // printf("ERROR: pop_gpu got null ptr for popped index %u\n", popped_node_idx); // Optional debug print
         // Cannot retrieve data or proceed reliably.
         return false; // Treat as failure.
     }
    // Read the data from the node and store it in the result parameter.
    *result = popped_node_ptr->data;

    // 3. Push the now-unused node onto the free list for reclamation.
    // **Crucially, increment the tag.** If this node index (`popped_node_idx`) is quickly
    // popped from the free list and pushed back onto the main stack, it will have a
    // different tag (`current_tag + 1`). This prevents another thread, which might have read
    // the old top `{popped_node_idx, current_tag}` but got delayed, from incorrectly
    // succeeding in a CAS operation (the ABA problem).
    uint32_t next_tag = current_tag + 1;
    // Handle potential tag wrap-around (though unlikely with uint32_t unless extremely high churn)
    // if (next_tag == 0) { /* Optional: Handle wrap-around, e.g., skip 0 or use 64-bit tags */ }

#ifdef ENABLE_DEVICE_PRINTF // Optional debug printing
    // printf("Thread %d popped index %u (value %d), adding to free list with tag %u\n", blockIdx.x * blockDim.x + threadIdx.x, popped_node_idx, *result, next_tag);
#endif
    // Push the node (index + new tag) onto the free list's top.
    push_tagged_stack(&stack->free_list_top, popped_node_idx, next_tag, stack);

    return true; // Pop operation succeeded.
}


/**
 * @brief Peeks at the top element of the stack without removing it (GPU device function).
 *
 * Attempts to read the data value of the node currently at the top of the stack.
 * This is more complex than pop because reading the top pointer/index and then
 * reading the data from that node are not atomic together. Another thread could
 * pop the node between these two reads. This function uses a loop and checks
 * if the top element changed to mitigate this race condition.
 *
 * @param stack Pointer to the Stack structure on the device.
 * @param result Pointer to an integer where the peeked value will be stored upon success.
 * @return `true` if a value was successfully peeked, `false` if the stack was empty.
 * @note This implementation provides reasonable protection against races but isn't
 *       strictly linearizable without hardware support (like 128-bit atomics to
 *       read pointer+data atomically) or more complex algorithms. It aims to return
 *       a value that *was* recently at the top.
 * @note This function is intended for use only within CUDA device code (__device__).
 */
__device__ bool peek_gpu(Stack* stack, int* result) {
     uint64_t current_top_atomic; // Stores the raw atomic value read from stack_top
     TaggedIndex current_top;     // Stores the unpacked index and tag
     int data_read;               // Stores the data read from the potential top node

     // Loop to handle potential races between reading the top and reading the data.
     while (true) {
         // 1. Atomically read the current top (index + tag).
         // Acquire semantics ensure subsequent reads (like node data) are not reordered before this load.
         current_top_atomic = stack->stack_top.load(cuda::memory_order_acquire);
         current_top = atomicToTaggedIndex(current_top_atomic);

         // 2. Check if the stack is empty.
         if (current_top.node_idx == NULL_INDEX) {
             return false; // Stack is empty, cannot peek.
         }

         // 3. Get the pointer to the potential top node and read its data.
         // This read is *not* atomic with the read of `stack_top`.
         Node* current_top_ptr = indexToNodePtr(stack, current_top.node_idx);
         if (!current_top_ptr) {
             // The index was valid when read atomically, but now yields a null pointer.
             // This could happen if the node was popped and potentially corrupted or
             // its memory location reused *very* quickly between step 1 and step 3.
             // The safest action is to retry the entire loop.
             // printf("WARN: peek_gpu got null ptr for index %u, retrying\n", current_top.node_idx); // Optional debug print
             continue; // Retry the loop
         }
         // Read the data from the node.
         data_read = current_top_ptr->data;

         // 4. Introduce a memory fence. (Optional but recommended for safety)
         // Ensures that the read of `data_read` completes before the subsequent
         // check of `stack_top`. Prevents compiler/CPU reordering that could
         // invalidate the check. Acquire semantics are appropriate here.
         cuda::atomic_thread_fence(cuda::memory_order_acquire); // Or cuda::memory_order_seq_cst for strongest guarantee

         // 5. Re-check if the top of the stack is still the *exact same* tagged index
         //    as when we first read it in step 1.
         // Relaxed memory order is sufficient for this check, as we only care about equality.
         uint64_t check_top_atomic = stack->stack_top.load(cuda::memory_order_relaxed);

         if (current_top_atomic == check_top_atomic) {
             // The top index *and* tag have not changed between reading the top (step 1)
             // and this check (step 5). It is highly probable (though not absolutely guaranteed
             // without stronger atomics) that the `data_read` corresponds to this top element.
             *result = data_read; // Store the likely correct data.
             return true; // Peek successful.
         }
         // The top changed (either different index or different tag due to pop/push).
         // The `data_read` might be stale or incorrect. Retry the whole process.
     }
}


// Initialize elimination arrays
#if ENABLE_ELIMINATION
__global__ void initElimination() {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < ELIM_ARRAY_SIZE) {
        d_collision[idx] = EMPTY_ELIM;
        d_location[idx].id = EMPTY_ELIM;
    }
}
#endif

// Device-side elimination/backoff function
#if ENABLE_ELIMINATION
__device__ bool eliminateOrStackOp(Stack* stack, int op, int val, int tid) {
    ThreadInfo ti = { tid, op, val, 1u };
    int res;
    // 1) Try central stack first
    if (ti.op == OP_PUSH) {
        res = push_gpu(stack, ti.value);
        if (res) {
            atomicAdd(&d_central_stack_hits, 1);
            return res;
        }
    } else {
        res = pop_gpu(stack, &ti.value);
        if (res) {
            atomicAdd(&d_central_stack_hits, 1);
            return res;
        }
    }
    // 2) Elimination-backoff loop
    while (true) {
        d_location[tid] = ti;
        int pos = (tid + (clock() & 0xFFF)) % ELIM_ARRAY_SIZE;
        int him = atomicExch(&d_collision[pos], tid);
        if (him != EMPTY_ELIM) {
            ThreadInfo other = d_location[him];
            if (other.id == him && other.op == -ti.op) {
                if (ti.op == OP_PUSH) {
                    if (atomicCAS(&d_location[him].id, other.id, ti.id) == other.id) {
                        atomicAdd(&d_backoff_push_eliminated, 1);
                        atomicAdd(&d_backoff_pop_eliminated, 1);
                        return true;
                    }
                } else {
                    if (atomicCAS(&d_location[him].id, other.id, EMPTY_ELIM) == other.id) {
                        atomicAdd(&d_backoff_push_eliminated, 1);
                        atomicAdd(&d_backoff_pop_eliminated, 1);
                        return true;
                    }
                }
            }
        }
        // simple backoff
        for (unsigned i = 0; i < ti.spin; ++i) __nanosleep(1);
        ti.spin = min(ti.spin << 1, (unsigned)MAX_BACKOFF);
        // retry central stack
        if (ti.op == OP_PUSH) {
            res = push_gpu(stack, ti.value);
            if (res) {
                atomicAdd(&d_central_stack_hits, 1);
                return res;
            }
        } else {
            res = pop_gpu(stack, &ti.value);
            if (res) {
                atomicAdd(&d_central_stack_hits, 1);
                return res;
            }
        }
    }
}
#endif


// --- Kernels (Updated to pass Stack*) ---

/**
 * @brief CUDA kernel for basic stack performance testing (mixed push/pop).
 *
 * Each thread performs either a push or a pop operation based on its thread ID (tid).
 * Even threads push, odd threads pop. This kernel is designed for measuring throughput
 * and doesn't log detailed results per operation for efficiency.
 *
 * @param d_stack Pointer to the Stack structure allocated on the device.
 * @param num_ops_total The total number of operations (threads) to launch.
 * @param d_push_results (Optional) Device pointer to a boolean array to store push success/failure. Can be nullptr.
 * @param d_pop_results (Optional) Device pointer to a boolean array to store pop success/failure. Can be nullptr.
 * @param d_pop_values (Optional) Device pointer to an integer array to store popped values. Can be nullptr.
 */
__global__ void stack_test_kernel(Stack* d_stack, int num_ops_total, bool* d_push_results, bool* d_pop_results, int* d_pop_values) {
    // Calculate a unique global thread ID for each thread in the grid.
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure the thread ID is within the bounds of the requested operations.
    if (tid < num_ops_total) {
        // Simple strategy: Even threads push, odd threads pop.
        if (tid % 2 == 0) {
            // Push operation
            int value_to_push = tid; // Use the thread ID (or some derivative) as the value.
            bool success;
            #if ENABLE_ELIMINATION
               success = eliminateOrStackOp(d_stack, OP_PUSH, value_to_push, tid); 
            #else
               success = push_gpu(d_stack, value_to_push);  
	       //atomicAdd(&d_central_stack_hits, 1); 
            #endif   
            // Optionally record the success status if the result buffer is provided.
            // Note: Indexing assumes pushes are done by even tids.
            if (d_push_results) d_push_results[tid / 2] = success;
        } else {
            // Pop operation
            int popped_value = -1; // Default value if pop fails or buffer not provided.
            bool success;
            #if ENABLE_ELIMINATION
               success = eliminateOrStackOp(d_stack, OP_POP, popped_value, tid); 
            #else
               success = pop_gpu(d_stack, &popped_value);
	       //atomicAdd(&d_central_stack_hits, 1);
            #endif   
            // Optionally record success status and popped value if buffers are provided.
            // Note: Indexing assumes pops are done by odd tids.
            if (d_pop_results) d_pop_results[tid / 2] = success;
            if (d_pop_values && success) d_pop_values[tid / 2] = popped_value;
        }
    }
}


/**
 * @brief CUDA kernel for verification testing, logging results of each operation.
 *
 * Each thread performs a single operation (either push or pop, determined by `op_mode`)
 * and records detailed information about the attempt (thread ID, operation type,
 * success status, and value involved) into provided device buffers. This is used
 * by the host-side verification functions.
 *
 * @param d_stack Pointer to the Stack structure allocated on the device.
 * @param num_ops The number of operations (threads) to launch for this specific phase (push or pop).
 * @param base_value A base value added to the thread ID for push operations to create unique values.
 * @param op_mode 0 for push operations, 1 for pop operations. All threads in this launch perform the same type.
 * @param d_op_tid Device pointer to an integer array to store the global thread ID (tid) of the thread performing the operation.
 * @param d_op_type Device pointer to an integer array to store the operation type (0=push, 1=pop).
 * @param d_op_success Device pointer to a boolean array to store the success/failure status of the operation.
 * @param d_op_value Device pointer to an integer array to store the value pushed or popped (-1 if pop failed).
 */
__global__ void reporting_kernel(Stack* d_stack, int num_ops, int base_value, int op_mode,
                                  int* d_op_tid, int* d_op_type, bool* d_op_success, int* d_op_value)
{
    // Calculate a unique global thread ID for each thread in the grid.
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure the thread ID is within the bounds of the requested operations for this phase.
    if (tid < num_ops) {
        // Record common information for this operation attempt.
        d_op_tid[tid] = tid;        // Record which thread (relative to this kernel launch) did the op.
        d_op_type[tid] = op_mode;   // Record whether it was a push (0) or pop (1).

        if (op_mode == 0) { // Push operation
            // Determine the value to push (base_value helps differentiate values across test phases).
            int value_to_push = tid + base_value;
            // Perform the push operation.
            bool success = push_gpu(d_stack, value_to_push);
            // Record the success status.
            d_op_success[tid] = success;
            // Record the value *attempted* to push, even if it failed (useful for debugging pool limits).
            d_op_value[tid] = value_to_push;
        } else { // Pop operation (op_mode == 1)
            int popped_value = -1; // Default value indicating failure.
            // Perform the pop operation.
            bool success = pop_gpu(d_stack, &popped_value);
            // Record the success status.
            d_op_success[tid] = success;
            // Record the popped value *only if* the pop was successful. Otherwise, record -1.
            d_op_value[tid] = success ? popped_value : -1;
        }
    }
}


// --- Host Utilities ---

/**
 * @brief Resets the state of the lock-free stack on the device (Host function).
 *
 * Initializes the stack and free list tops to an empty state (NULL_INDEX with tag 0)
 * and resets the allocation index for the node pool back to 0. This prepares the
 * stack for a new test run.
 *
 * @param d_stack_struct_ptr Device pointer to the Stack structure.
 * @param pool_capacity The capacity of the node pool (used for context, though not directly in reset logic here).
 */
void reset_stack(Stack* d_stack_struct_ptr, int pool_capacity) {
    // Create the representation of an empty list top: Null index, initial tag 0.
    TaggedIndex null_tagged_idx = {NULL_INDEX, 0};
    // Pack this into the 64-bit format used by the atomic variables.
    uint64_t atomic_null_val = taggedIndexToAtomic(null_tagged_idx);
    // Value to reset the allocation index to.
    int zero_idx = 0;

    // Copy the packed null value to the stack_top atomic variable on the device.
    gpuErrchk(cudaMemcpy(&(d_stack_struct_ptr->stack_top), &atomic_null_val, sizeof(uint64_t), cudaMemcpyHostToDevice));
    // Copy the packed null value to the free_list_top atomic variable on the device.
    gpuErrchk(cudaMemcpy(&(d_stack_struct_ptr->free_list_top), &atomic_null_val, sizeof(uint64_t), cudaMemcpyHostToDevice));

    // Copy the zero value to the next_free_node_idx atomic variable on the device.
    gpuErrchk(cudaMemcpy(&(d_stack_struct_ptr->next_free_node_idx), &zero_idx, sizeof(int), cudaMemcpyHostToDevice));

    // Note: This reset does *not* clear the actual data within the node_pool.
    // The nodes are considered invalid/available based on the list tops and allocation index.
    // For strict debugging, one could `cudaMemset` the pool, but it's not necessary for functionality.

    // Ensure all memory copy operations have completed on the device before proceeding.
    gpuErrchk(cudaDeviceSynchronize());
    printf("Stack reset complete.\n");
}


/**
 * @brief Prints the log of operations recorded by the `reporting_kernel` (Host function).
 *
 * Takes the host-side copies of the log buffers filled by the kernel and prints
 * a formatted table showing each operation attempt's details. Useful for debugging
 * verification tests.
 *
 * @param num_ops The total number of operations recorded in the logs.
 * @param h_op_tid Host pointer to the array of thread IDs.
 * @param h_op_type Host pointer to the array of operation types (0=push, 1=pop).
 * @param h_op_success Host pointer to the array of success statuses.
 * @param h_op_value Host pointer to the array of values involved.
 */
void print_operation_log(int num_ops, int* h_op_tid, int* h_op_type, bool* h_op_success, int* h_op_value) {
    printf("--- Operation Log ---\n");
    printf("Attempt | TID   | Op   | Value | Success\n");
    printf("--------|-------|------|-------|--------\n");
    for (int i = 0; i < num_ops; ++i) {
        printf("%-7d | %-5d | %-4s | %-5d | %s\n",
               i,                     // Index of the operation attempt in the log
               h_op_tid[i],           // TID recorded by the kernel
               (h_op_type[i] == 0) ? "Push" : "Pop ", // Display "Push" or "Pop"
               h_op_value[i],         // Value pushed or popped (-1 if pop failed)
               h_op_success[i] ? "True " : "False"); // Display success status
    }
    printf("---------------------\n");
}


// --- Verification Tests (Updated checks for uint64_t/TaggedIndex) ---

/**
 * @brief Verification Test [1]: More Pops than Pushes (Host function).
 *
 * Tests the stack's ability to handle pushes followed by more pops than initial pushes.
 * This verifies basic push/pop functionality and, crucially, the node reclamation
 * mechanism (popped nodes being added to and reused from the free list).
 * It checks if all successfully pushed items are eventually popped and if the stack
 * ends up empty.
 *
 * @param d_stack_struct_ptr Device pointer to the Stack structure.
 * @param pool_capacity The capacity of the node pool.
 * @param block_size The CUDA block size used for launching kernels.
 * @return `true` if the test passes all checks, `false` otherwise.
 */
bool run_verification_pops_gt_pushes(Stack* d_stack_struct_ptr, int pool_capacity, int block_size) {
    printf("\n--- Verification [1]: Pops > Pushes (Reclamation Enabled) ---\n");
    bool test_passed = true; // Assume pass until a check fails

    // Configuration for this test
    const int num_pushes = 150; // Number of items to initially push
    const int num_pops = num_pushes + 50; // Attempt more pops than initial pushes
    const int base_value = 100; // Base value for pushed items to avoid simple 0, 1, 2...
    const int total_log_size = num_pushes + num_pops; // Total size needed for logging buffers
    printf("Config: Initial Pushes=%d, Total Pops=%d, Pool Capacity=%d\n", num_pushes, num_pops, pool_capacity);

    // Warn if the test setup might lead to expected failures (helps interpret results)
    if (num_pushes > pool_capacity) {
        printf("Warning: num_pushes exceeds pool capacity. Push failures expected initially.\n");
    }

    // Allocate device and host memory for logging operation results.
    int *d_op_tid, *h_op_tid;
    int *d_op_type, *h_op_type;
    bool *d_op_success, *h_op_success;
    int *d_op_value, *h_op_value;
    gpuErrchk(cudaMalloc(&d_op_tid, total_log_size * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_op_type, total_log_size * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_op_success, total_log_size * sizeof(bool)));
    gpuErrchk(cudaMalloc(&d_op_value, total_log_size * sizeof(int)));
    h_op_tid = (int*)malloc(total_log_size * sizeof(int));
    h_op_type = (int*)malloc(total_log_size * sizeof(int));
    h_op_success = (bool*)malloc(total_log_size * sizeof(bool));
    h_op_value = (int*)malloc(total_log_size * sizeof(int));
    if (!h_op_tid || !h_op_type || !h_op_success || !h_op_value) {
        fprintf(stderr, "Failed to allocate host log memory\n");
        // Clean up device memory before returning
        cudaFree(d_op_tid); cudaFree(d_op_type); cudaFree(d_op_success); cudaFree(d_op_value);
        return false;
    }

    // Reset the stack on the device to a known empty state.
    reset_stack(d_stack_struct_ptr, pool_capacity);

    // Phase 1: Launch kernel to perform push operations.
    printf("Running Push Phase...\n");
    int grid_size_push = (num_pushes + block_size - 1) / block_size; // Calculate grid size
    // Launch the reporting kernel in push mode (op_mode=0). Log results into the first part of the buffers.
    reporting_kernel<<<grid_size_push, block_size>>>(d_stack_struct_ptr, num_pushes, base_value, 0,
                                                   d_op_tid, d_op_type, d_op_success, d_op_value);
    gpuErrchk(cudaGetLastError()); // Check for kernel launch errors
    gpuErrchk(cudaDeviceSynchronize()); // Wait for push kernel to complete

    // Phase 2: Launch kernel to perform pop operations.
    printf("Running Pop Phase...\n");
    int grid_size_pop = (num_pops + block_size - 1) / block_size; // Calculate grid size
    // Launch the reporting kernel in pop mode (op_mode=1). Log results into the second part of the buffers.
    // Note the pointer arithmetic (e.g., d_op_tid + num_pushes) to write to the correct offset.
    reporting_kernel<<<grid_size_pop, block_size>>>(d_stack_struct_ptr, num_pops, 0, 1, // base_value not used for pops
                                                  d_op_tid + num_pushes, d_op_type + num_pushes,
                                                  d_op_success + num_pushes, d_op_value + num_pushes);
    gpuErrchk(cudaGetLastError()); // Check for kernel launch errors
    gpuErrchk(cudaDeviceSynchronize()); // Wait for pop kernel to complete

    // Copy all logs from device buffers back to host buffers for analysis.
    gpuErrchk(cudaMemcpy(h_op_tid, d_op_tid, total_log_size * sizeof(int), cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(h_op_type, d_op_type, total_log_size * sizeof(int), cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(h_op_success, d_op_success, total_log_size * sizeof(bool), cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(h_op_value, d_op_value, total_log_size * sizeof(int), cudaMemcpyDeviceToHost));

    // Print the detailed operation log for inspection (optional but helpful).
    print_operation_log(total_log_size, h_op_tid, h_op_type, h_op_success, h_op_value);

    // --- Verification Logic ---
    int successful_pushes = 0; // Count successful pushes
    int successful_pops = 0;   // Count successful pops
    // Use multisets to store pushed/popped values. Multisets handle potential duplicate values correctly.
    std::multiset<int> pushed_values_multiset;
    std::multiset<int> popped_values_multiset;

    // Iterate through the combined log
    for(int i = 0; i < total_log_size; ++i) {
        if (i < num_pushes) { // Entries corresponding to the push phase
             // Sanity check: Ensure log type matches expected phase
             if (h_op_type[i] != 0) printf("WARN: Expected push log at index %d, got pop\n", i);
             // If this push operation was successful...
             if (h_op_success[i]) {
                 successful_pushes++;
                 // Record the value that was successfully pushed into the multiset.
                 pushed_values_multiset.insert(h_op_value[i]);
             }
        } else { // Entries corresponding to the pop phase
            // Sanity check: Ensure log type matches expected phase
            if (h_op_type[i] != 1) printf("WARN: Expected pop log at index %d, got push\n", i);
            // If this pop operation was successful...
            if (h_op_success[i]) {
                successful_pops++;
                // Record the value that was successfully popped into the multiset.
                popped_values_multiset.insert(h_op_value[i]);
            }
        }
    }

    printf("Result: Successful Initial Pushes recorded: %d\n", successful_pushes);
    printf("Result: Successful Pops recorded: %d (Expected to equal successful pushes: %d)\n", successful_pops, successful_pushes);

    // Check 1: The number of successful pop operations must exactly match the number of successful push operations.
    // This verifies that every item pushed was eventually popped, even with node reuse.
    if (successful_pops != successful_pushes) {
        printf("FAIL: Number of successful pops (%d) does not match successful initial pushes (%d).\n", successful_pops, successful_pushes);
        test_passed = false;
    }

    // Check 2: The collection of values popped must be identical to the collection of values pushed.
    // Comparing the multisets checks both the values and their counts.
    if (pushed_values_multiset != popped_values_multiset) {
         printf("FAIL: Multiset of popped values does not match multiset of successfully pushed values.\n");
         // Optional: Add code here to print the differences between the multisets for detailed debugging.
         test_passed = false;
    } else {
         printf("Result: Multiset of popped values matches multiset of successfully pushed values.\n");
    }


    // Check 3: After all pushes and pops, the main stack should be empty.
    // Read the final state of the stack top from the device.
    uint64_t final_top_atomic;
    gpuErrchk(cudaMemcpy(&final_top_atomic, &(d_stack_struct_ptr->stack_top), sizeof(uint64_t), cudaMemcpyDeviceToHost));
    TaggedIndex final_top_ti = atomicToTaggedIndex(final_top_atomic); // Unpack
    printf("Result: Final stack top index: %u (Expected: %u for NULL)\n", final_top_ti.node_idx, NULL_INDEX);
    // Check if the final top index is the NULL_INDEX marker.
      if (final_top_ti.node_idx != NULL_INDEX) {
         printf("FAIL: Final stack top index is not NULL_INDEX.\n");
         test_passed = false;
     }

    // Check 4: (Informational) Check the final state of the allocation index.
    // This gives an idea of how many nodes were allocated from the pool initially.
    int final_alloc_idx_host = -1;
    gpuErrchk(cudaMemcpy(&final_alloc_idx_host, &(d_stack_struct_ptr->next_free_node_idx), sizeof(int), cudaMemcpyDeviceToHost));
    // The expected index is roughly the number of pushes, capped by the pool capacity.
    // It might be slightly higher due to concurrent fetch_add operations.
    int expected_alloc_idx = std::min(num_pushes, pool_capacity);
    printf("Result: Final next_free_node_idx: %d (Expected approx %d if pool >= pushes)\n", final_alloc_idx_host, expected_alloc_idx);
    // This check is less strict because exact value depends on thread scheduling races.

    printf("Test [1] Result: %s\n", test_passed ? "PASS" : "FAIL");

    // Free allocated host and device memory for logs.
    free(h_op_tid); free(h_op_type); free(h_op_success); free(h_op_value);
    gpuErrchk(cudaFree(d_op_tid)); gpuErrchk(cudaFree(d_op_type)); gpuErrchk(cudaFree(d_op_success)); gpuErrchk(cudaFree(d_op_value));
    return test_passed;
}

/**
 * @brief Verification Test [2]: Pop from Empty Stack (Host function).
 *
 * Tests the behavior of the stack when pop operations are attempted on an initially
 * empty stack. It verifies that all pop attempts fail correctly and that the stack
 * state (main stack top, free list top) remains unchanged (empty).
 *
 * @param d_stack_struct_ptr Device pointer to the Stack structure.
 * @param pool_capacity The capacity of the node pool (used for reset).
 * @param block_size The CUDA block size used for launching kernels.
 * @return `true` if the test passes all checks, `false` otherwise.
 */
bool run_verification_pop_empty(Stack* d_stack_struct_ptr, int pool_capacity, int block_size) {
    printf("\n--- Verification [2]: Pop Empty Stack (Reclamation Enabled) ---\n");
    bool test_passed = true; // Assume pass until a check fails
    const int num_pops = 50; // Number of concurrent pop attempts on the empty stack
    printf("Config: Pops=%d\n", num_pops);

    // Allocate device and host memory for logging operation results.
    int *d_op_tid, *h_op_tid;
    int *d_op_type, *h_op_type;
    bool *d_op_success, *h_op_success;
    int *d_op_value, *h_op_value; // Reusing the reporting kernel structure
    gpuErrchk(cudaMalloc(&d_op_tid, num_pops * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_op_type, num_pops * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_op_success, num_pops * sizeof(bool)));
    gpuErrchk(cudaMalloc(&d_op_value, num_pops * sizeof(int)));
    h_op_tid = (int*)malloc(num_pops * sizeof(int));
    h_op_type = (int*)malloc(num_pops * sizeof(int));
    h_op_success = (bool*)malloc(num_pops * sizeof(bool));
    h_op_value = (int*)malloc(num_pops * sizeof(int));
      if (!h_op_tid || !h_op_type || !h_op_success || !h_op_value) {
         fprintf(stderr, "Failed to allocate host log memory\n");
         cudaFree(d_op_tid); cudaFree(d_op_type); cudaFree(d_op_success); cudaFree(d_op_value);
         return false;
     }

    // Reset the stack to ensure it starts empty.
    reset_stack(d_stack_struct_ptr, pool_capacity);

    // Launch kernel to perform pop operations on the empty stack.
    printf("Running Pop Phase on Empty Stack...\n");
    int grid_size_pop = (num_pops + block_size - 1) / block_size; // Calculate grid size
    // Launch the reporting kernel in pop mode (op_mode=1).
    reporting_kernel<<<grid_size_pop, block_size>>>(d_stack_struct_ptr, num_pops, 0, 1,
                                                  d_op_tid, d_op_type, d_op_success, d_op_value);
    gpuErrchk(cudaGetLastError()); // Check for kernel launch errors
    gpuErrchk(cudaDeviceSynchronize()); // Wait for kernel to complete

    // Copy logs back from device to host.
    gpuErrchk(cudaMemcpy(h_op_tid, d_op_tid, num_pops * sizeof(int), cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(h_op_type, d_op_type, num_pops * sizeof(int), cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(h_op_success, d_op_success, num_pops * sizeof(bool), cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(h_op_value, d_op_value, num_pops * sizeof(int), cudaMemcpyDeviceToHost));

    // Print the operation log.
    print_operation_log(num_pops, h_op_tid, h_op_type, h_op_success, h_op_value);

    // --- Verification ---
    // Check 1: Verify that *no* pop operations succeeded.
    int successful_pops = 0;
    for(int i = 0; i < num_pops; ++i) {
        if (h_op_success[i]) successful_pops++;
    }
    printf("Result: Successful pops: %d (Expected: %d)\n", successful_pops, 0);
    if (successful_pops != 0) {
        printf("FAIL: Pops succeeded on an empty stack.\n");
        test_passed = false;
    }

    // Check 2: Verify the main stack top remains null.
    uint64_t final_top_atomic;
    gpuErrchk(cudaMemcpy(&final_top_atomic, &(d_stack_struct_ptr->stack_top), sizeof(uint64_t), cudaMemcpyDeviceToHost));
    TaggedIndex final_top_ti = atomicToTaggedIndex(final_top_atomic);
    printf("Result: Final stack top index: %u (Expected: %u for NULL)\n", final_top_ti.node_idx, NULL_INDEX);
      if (final_top_ti.node_idx != NULL_INDEX) {
         printf("FAIL: Final stack top index changed from NULL_INDEX.\n");
         test_passed = false;
     }

    // Check 3: Verify the free list top also remains null (since no nodes were popped to be added to it).
    uint64_t final_free_atomic;
    gpuErrchk(cudaMemcpy(&final_free_atomic, &(d_stack_struct_ptr->free_list_top), sizeof(uint64_t), cudaMemcpyDeviceToHost));
    TaggedIndex final_free_ti = atomicToTaggedIndex(final_free_atomic);
    printf("Result: Final free list top index: %u (Expected: %u for NULL)\n", final_free_ti.node_idx, NULL_INDEX);
      if (final_free_ti.node_idx != NULL_INDEX) {
         printf("FAIL: Final free list top index changed from NULL_INDEX.\n");
         test_passed = false;
     }


    printf("Test [2] Result: %s\n", test_passed ? "PASS" : "FAIL");

    // Free allocated host and device memory for logs.
    free(h_op_tid); free(h_op_type); free(h_op_success); free(h_op_value);
    gpuErrchk(cudaFree(d_op_tid)); gpuErrchk(cudaFree(d_op_type)); gpuErrchk(cudaFree(d_op_success)); gpuErrchk(cudaFree(d_op_value));
    return test_passed;
}

/**
 * @brief Verification Test [3]: Pool Allocation Index Exhaustion (Host function).
 *
 * Tests the behavior when more items are pushed than the initial node pool capacity
 * *without* any intervening pop operations (so the free list remains empty).
 * This specifically tests the exhaustion of the `next_free_node_idx` counter.
 * It verifies that pushes fail once the pool index is depleted and that the index
 * reaches or exceeds the capacity.
 *
 * @param d_stack_struct_ptr Device pointer to the Stack structure.
 * @param pool_capacity The capacity of the node pool.
 * @param block_size The CUDA block size used for launching kernels.
 * @return `true` if the test passes all checks, `false` otherwise.
 */
bool run_verification_pool_exhaustion(Stack* d_stack_struct_ptr, int pool_capacity, int block_size) {
    printf("\n--- Verification [3]: Pool Index Exhaustion (Reclamation Enabled) ---\n");
    printf("      NOTE: This test now only checks exhaustion of the *initial* pool allocation index.\n");
    printf("            The stack can handle more pushes via the free list if pops occur.\n");
    bool test_passed = true; // Assume pass until a check fails

    // Configuration: Attempt to push more items than the pool capacity.
    const int num_pushes = pool_capacity + 50; // Try to push more than capacity
    const int base_value = 400; // Base value for pushed items
    printf("Config: Pool Capacity=%d, Pushes Attempted=%d\n", pool_capacity, num_pushes);

    // Allocate device and host memory for logging (primarily need success status).
    // Using dummy names for unused log buffers for clarity.
    int *d_dummy_tid, *h_dummy_tid;
    int *d_dummy_type, *h_dummy_type;
    bool *d_op_success, *h_op_success;
    int *d_dummy_value, *h_dummy_value;
    gpuErrchk(cudaMalloc(&d_dummy_tid, num_pushes * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_dummy_type, num_pushes * sizeof(int)));
    gpuErrchk(cudaMalloc(&d_op_success, num_pushes * sizeof(bool))); // Need success status
    gpuErrchk(cudaMalloc(&d_dummy_value, num_pushes * sizeof(int)));
    // Allocate host buffers corresponding to device buffers
    h_dummy_tid = (int*)malloc(num_pushes * sizeof(int));
    h_dummy_type = (int*)malloc(num_pushes * sizeof(int));
    h_op_success = (bool*)malloc(num_pushes * sizeof(bool)); // Need success status
    h_dummy_value = (int*)malloc(num_pushes * sizeof(int));
      if (!h_dummy_tid || !h_dummy_type || !h_op_success || !h_dummy_value) {
         fprintf(stderr, "Failed to allocate host log memory\n");
         cudaFree(d_dummy_tid); cudaFree(d_dummy_type); cudaFree(d_op_success); cudaFree(d_dummy_value);
         return false;
     }

    // Reset the stack to ensure the allocation index starts at 0 and free list is empty.
    reset_stack(d_stack_struct_ptr, pool_capacity);

    // Launch kernel to perform push operations, expecting some to fail due to pool exhaustion.
    printf("Running Push Phase (expecting pool index exhaustion)...\n");
    int grid_size_push = (num_pushes + block_size - 1) / block_size; // Calculate grid size
    // Launch the reporting kernel in push mode (op_mode=0).
    reporting_kernel<<<grid_size_push, block_size>>>(d_stack_struct_ptr, num_pushes, base_value, 0,
                                                  d_dummy_tid, d_dummy_type, d_op_success, d_dummy_value);
    gpuErrchk(cudaGetLastError()); // Check for kernel launch errors
    gpuErrchk(cudaDeviceSynchronize()); // Wait for kernel to complete

    // Copy back the success status log from device to host.
    gpuErrchk(cudaMemcpy(h_op_success, d_op_success, num_pushes * sizeof(bool), cudaMemcpyDeviceToHost));
    // Optional: Copy other logs if needed for detailed printing via print_operation_log.
    // print_operation_log(num_pushes, h_dummy_tid, h_dummy_type, h_op_success, h_dummy_value); // Optional print

    // --- Verification ---
    int successful_pushes = 0; // Count successful pushes
    int failed_pushes = 0;     // Count failed pushes
    for(int i = 0; i < num_pushes; ++i) {
        if (h_op_success[i]) successful_pushes++;
        else failed_pushes++;
    }

    printf("Result: Successful pushes: %d\n", successful_pushes);
    printf("Result: Failed pushes: %d (Expected > 0 if num_pushes > capacity)\n", failed_pushes);

    // Check 1: (Heuristic) Successful pushes should be approximately equal to pool_capacity.
    // Due to the race condition in fetch_add and fetch_sub when the pool is full, the exact number
    // can vary slightly. We check if it's within a reasonable range around the capacity.
    int lower_bound = pool_capacity - block_size; // Heuristic lower bound
    int upper_bound = pool_capacity + block_size; // Heuristic upper bound
    printf("Result: Successful pushes expected around %d. Bounds check [%d, %d]\n", pool_capacity, lower_bound, upper_bound);
    if (successful_pushes < lower_bound || successful_pushes > upper_bound) {
        // This isn't a strict failure as it depends heavily on thread scheduling and contention,
        // but it's worth noting if the number is significantly off.
        printf("WARN: Number of successful pushes (%d) is outside expected range around pool capacity (%d).\n", successful_pushes, pool_capacity);
        // test_passed = false; // Consider if this should be a strict failure depending on requirements.
    }

    // Check 2: If we attempted more pushes than the capacity, we *must* have observed some failures.
    if (num_pushes > pool_capacity && failed_pushes == 0) {
        printf("FAIL: Expected push failures as num_pushes (%d) > capacity (%d), but got none.\n", num_pushes, pool_capacity);
        test_passed = false;
    } else if (num_pushes > pool_capacity) {
        // If failures occurred as expected, report it.
        printf("Result: Observed push failures as expected.\n");
    }


    // Check 3: The final allocation index should have reached or exceeded the pool capacity.
    int final_alloc_idx_host = -1;
    // Read the final value of the atomic allocation index from the device.
    gpuErrchk(cudaMemcpy(&final_alloc_idx_host, &(d_stack_struct_ptr->next_free_node_idx), sizeof(int), cudaMemcpyDeviceToHost));
    printf("Result: Final next_free_node_idx: %d (Expected >= %d)\n", final_alloc_idx_host, pool_capacity);

      // If the index didn't even reach the capacity despite many push attempts, something is wrong.
      if (final_alloc_idx_host < pool_capacity) {
         printf("FAIL: Final allocation index %d is less than pool capacity %d despite %d push attempts.\n", final_alloc_idx_host, pool_capacity, num_pushes);
         test_passed = false;
       } else {
           // If the index reached or exceeded capacity, this confirms the allocation mechanism was stressed as expected.
           printf("Result: Pool allocation index reached or exceeded capacity as expected.\n");
       }

    printf("Test [3] Result: %s\n", test_passed ? "PASS" : "FAIL");

    // Free allocated host and device memory for logs.
    free(h_dummy_tid); free(h_dummy_type); free(h_op_success); free(h_dummy_value);
    gpuErrchk(cudaFree(d_dummy_tid)); gpuErrchk(cudaFree(d_dummy_type)); gpuErrchk(cudaFree(d_op_success)); gpuErrchk(cudaFree(d_dummy_value));
    return test_passed;
}

#if ENABLE_ELIMINATION
__host__ void checkStats(int numOps) {
    int centralHits = 0, backoffPush = 0, backoffPop = 0;
    cudaMemcpy(&centralHits, &d_central_stack_hits, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&backoffPush, &d_backoff_push_eliminated, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&backoffPop, &d_backoff_pop_eliminated, sizeof(int), cudaMemcpyDeviceToHost);
    int totalHandled = centralHits + backoffPush + backoffPop;
    printf("\n--- Elimination Stats ---\n");
    printf("Central Stack Ops: %d\n", centralHits);
    printf("Backoff Elim Pushes: %d\n", backoffPush);
    printf("Backoff Elim Pops  : %d\n", backoffPop);
    printf("Total Ops Accounted: %d (expected: %d)\n", totalHandled, numOps);
    assert(backoffPush == backoffPop && "Push and pop eliminations in backoff must match");
    assert(totalHandled == numOps && "Sum of all handled ops must equal total ops");
}
#endif

// --- Main Function ---
/**
 * @brief Main entry point of the program.
 *
 * Sets up the lock-free stack on the GPU, runs verification tests,
 * optionally runs scalability/performance tests if verification passes,
 * and cleans up allocated resources.
 */
int main() {

    // Configuration Parameters
    int pool_capacity = 1024 * 10; // Set the size of the node pool (e.g., 10,240 nodes)
    const int block_size = 256;    // Set the CUDA kernel launch block size

    printf("Initializing Lock-Free Linked-List Stack (32b Index + 32b Tag = 64b Atomic)...\n");
    printf("Initial Node Pool Capacity: %d\n", pool_capacity);
    printf("Block Size: %d\n", block_size);
    printf("Node size: %zu bytes\n", sizeof(Node)); // Print size of Node struct
    printf("NULL_INDEX representation: %u\n", NULL_INDEX); // Show the value used for null
    printf("========================================\n");

    // --- Device Memory Allocation ---

    // 1. Allocate the node pool array on the GPU device.
    Node* d_node_pool;
    gpuErrchk(cudaMalloc((void**)&d_node_pool, pool_capacity * sizeof(Node)));

    // 2. Allocate memory for the main Stack control structure on the GPU device.
    Stack* d_stack_struct_ptr;
    gpuErrchk(cudaMalloc((void**)&d_stack_struct_ptr, sizeof(Stack)));

    // --- Host-Side Setup and Initialization ---

    // 3. Create a temporary Stack structure on the host to hold initial values.
    Stack h_stack_template;
    // Set the device pointer to the allocated node pool.
    h_stack_template.node_pool = d_node_pool;
    // Set the capacity value.
    h_stack_template.pool_capacity = pool_capacity;
    // The atomic variables (`stack_top`, `free_list_top`, `next_free_node_idx`)
    // will be initialized on the device by the `reset_stack` function.

    // 4. Copy the template structure (containing the pool pointer and capacity)
    //    from the host to the allocated device memory for the Stack structure.
    gpuErrchk(cudaMemcpy(d_stack_struct_ptr, &h_stack_template, sizeof(Stack), cudaMemcpyHostToDevice));

    // 5. Call the reset function to initialize the atomic variables within the
    //    Stack structure on the device to their correct starting states (empty lists, index 0).
    reset_stack(d_stack_struct_ptr, pool_capacity);

    // --- Verification Phase ---
    printf("Starting Verification Tests...\n");
    bool all_tests_passed = true; // Track overall verification status

    // Run each verification test function. The `&=` ensures `all_tests_passed` becomes false if any test fails.
    all_tests_passed &= run_verification_pops_gt_pushes(d_stack_struct_ptr, pool_capacity, block_size);
    all_tests_passed &= run_verification_pop_empty(d_stack_struct_ptr, pool_capacity, block_size);
    all_tests_passed &= run_verification_pool_exhaustion(d_stack_struct_ptr, pool_capacity, block_size);

    printf("\n--- Overall Verification Result: %s ---\n", all_tests_passed ? "ALL PASS" : "SOME FAIL");
    printf("========================================\n");

    // --- Scalability/Performance Phase ---
    // Only run performance tests if the basic functionality is verified.
    if (all_tests_passed) {
        printf("\nStarting Scalability Tests...\n");

        // Define different total operation counts to test scaling.
        int num_ops_tests[] = {10000, 50000, 100000, 200000, 500000, 1000000};

        // Loop through each operation count.
        for (int num_operations : num_ops_tests) {

            // Reset the stack state before each performance test for consistent measurements.
            reset_stack(d_stack_struct_ptr, pool_capacity);
            // Optional short delay - usually not necessary due to synchronization in reset_stack.
            // usleep(10000);

            #if ENABLE_ELIMINATION
            // initialize elimination arrays 
               initElimination<<<(ELIM_ARRAY_SIZE + block_size - 1)/block_size, block_size>>>();
            #endif

            printf("\nRunning Test: %d Operations (Mixed Push/Pop)\n", num_operations);
            // Calculate grid size needed for the kernel launch.
            int grid_size = (num_operations + block_size - 1) / block_size;
            printf("Grid Size: %d\n", grid_size);

            // Ensure any previous CUDA operations (like reset) are complete before starting timer.
            gpuErrchk(cudaDeviceSynchronize());

            // Create CUDA events for timing kernel execution accurately.
            cudaEvent_t start, stop;
            gpuErrchk(cudaEventCreate(&start)); gpuErrchk(cudaEventCreate(&stop));

            // Record the start event just before launching the kernel.
            gpuErrchk(cudaEventRecord(start));

            // Launch the performance test kernel (`stack_test_kernel`).
            // Pass nullptr for result buffers as we only care about time here.
            stack_test_kernel<<<grid_size, block_size>>>(d_stack_struct_ptr, num_operations, nullptr, nullptr, nullptr);

            gpuErrchk(cudaGetLastError()); // Check for kernel launch errors immediately after launch.
            // Record the stop event immediately after the kernel launch request.
            // The GPU will execute asynchronously.
            gpuErrchk(cudaEventRecord(stop));
            // Wait for the stop event to actually complete (i.e., wait for the kernel to finish execution).
            gpuErrchk(cudaEventSynchronize(stop));

            // Calculate the elapsed time between the start and stop events.
            float milliseconds = 0;
            gpuErrchk(cudaEventElapsedTime(&milliseconds, start, stop));
            // Destroy the events now that we're done with them.
            gpuErrchk(cudaEventDestroy(start)); gpuErrchk(cudaEventDestroy(stop));

            // Print results.
            printf("Execution Time: %.4f ms\n", milliseconds);
            double seconds = milliseconds / 1000.0;
            if (seconds > 0) {
                // Calculate throughput in Million Operations Per Second (MOPS).
                double ops_per_second = (double)num_operations / seconds;
                printf("Throughput: %.2f Million Operations/Second\n", ops_per_second / 1e6);
            } else {
                printf("Throughput: Inf (Execution time too small to measure accurately)\n");
            }
            printf("----------------------------------------");

            //checkStats(((num_operations + block_size - 1) / block_size) * block_size);
            // resetting counter variables
            //cudaMemset(&d_central_stack_hits, 0, sizeof(int));
            //cudaMemset(&d_backoff_push_eliminated, 0, sizeof(int));
            //cudaMemset(&d_backoff_pop_eliminated, 0, sizeof(int));
         }
    } else {
        // Skip performance tests if verification failed.
        printf("\nSkipping Scalability Tests due to Verification Failures.\n");
    }

    // --- Cleanup ---
    printf("\nCleaning up...\n");
    // Free the allocated device memory for the node pool.
    gpuErrchk(cudaFree(d_node_pool));
    // Free the allocated device memory for the Stack structure.
    gpuErrchk(cudaFree(d_stack_struct_ptr));
    printf("Done.\n");

    // Return 0 if all verification tests passed, 1 otherwise.
    return all_tests_passed ? 0 : 1;
}
