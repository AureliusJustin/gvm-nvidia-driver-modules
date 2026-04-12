#ifndef _GVM_DEBUGFS_H
#define _GVM_DEBUGFS_H

#include <linux/debugfs.h>
#include <linux/sched.h>

#include "uvm_types.h"
#include "uvm_processors.h"
#include "uvm_va_space.h"

//
// GVM Debugfs interface for GPU process control
//
// This provides a per-process debugfs interface that allows cross-process
// GPU resource management without requiring kernel cgroup modifications.
//

#define GVM_MAX_PROCESSORS UVM_MAX_PROCESSORS

// Per-GPU debugfs directory structure
struct gvm_gpu_debugfs {
    struct dentry *gpu_dir;          // /sys/kernel/debug/nvidia-uvm/processes/<pid>/<gpu_id>/
    struct dentry *memory_limit_high;  // memory.limit.high file
    struct dentry *memory_limit_low;   // memory.limit.low file
    struct dentry *memory_limit_min;   // memory.limit.min file
    struct dentry *memory_current;   // memory.current file (read-only)
    struct dentry *memory_swap_current;   // memory.swap.current file (read-only)
    struct dentry *compute_priority;     // compute.priority file
    struct dentry *compute_freeze;       // compute.freeze file
    struct dentry *gcgroup_stat;  // gcgroup.stat file (read-only)
    pid_t pid;                       // Process ID
    uvm_gpu_id_t gpu_id;                      // GPU ID
};

// Per-process debugfs directory structure
struct gvm_process_debugfs {
    struct hlist_node hash_node;  // Hash table linkage
    struct dentry *process_dir;   // /sys/kernel/debug/nvidia-uvm/processes/<pid>/
    struct gvm_gpu_debugfs gpus[GVM_MAX_PROCESSORS];  // Per-GPU subdirectories
    pid_t pid;                                        // Process ID
    int num_gpus_created;                             // Number of GPU directories created
};

// Main debugfs interface functions
int gvm_debugfs_init(void);
void gvm_debugfs_exit(void);

// Per-process debugfs management
int gvm_debugfs_create_process_dir(pid_t pid);
void gvm_debugfs_remove_process_dir(pid_t pid);
int gvm_debugfs_create_gpu_dir(pid_t pid, uvm_gpu_id_t gpu_id);
int gvm_debugfs_remove_gpu_dir(pid_t pid, uvm_gpu_id_t gpu_id);

int try_charge_gpu_memcg_debugfs(uvm_va_space_t *va_space, uvm_gpu_id_t gpu_id, size_t size, bool swap);
int try_uncharge_gpu_memcg_debugfs(uvm_va_space_t *va_space, uvm_gpu_id_t gpu_id, size_t size, bool swap);

size_t get_gpu_memcg_current(uvm_va_space_t *va_space, uvm_gpu_id_t gpu_id);
size_t get_gpu_memcg_limit_high(uvm_va_space_t *va_space, uvm_gpu_id_t gpu_id);
size_t get_gpu_memcg_limit_low(uvm_va_space_t *va_space, uvm_gpu_id_t gpu_id);
size_t get_gpu_memcg_limit_min(uvm_va_space_t *va_space, uvm_gpu_id_t gpu_id);
unsigned int get_gpu_mem_high_watermark(void);
unsigned int get_gpu_mem_low_watermark(void);

NV_STATUS gvm_update_event_count(UVM_UPDATE_EVENT_COUNT_PARAMS *params, uvm_va_space_t *va_space, uvm_gpu_id_t gpu_id);

// Unified reclaim: cooperative notification (if umfd registered and
// current > limit_low), then force-evict remainder above target.
void gvm_request_reclaim(uvm_va_space_t *va_space, uvm_gpu_id_t gpu_id,
                         NvProcessorUuid uuid, NvU64 target_memory);

// target_memory: target physical memory usage for this process (bytes)
// current_memory: current total memory usage, physical + swap (bytes)
void gvm_send_eviction_notice(uvm_va_space_t *va_space, NvU32 gpu_idx,
                              NvProcessorUuid uuid,
                              NvU64 target_memory, NvU64 current_memory);
void gvm_notice_broadcast_eviction(uvm_gpu_t *gpu, NvU64 bytes_to_reclaim);

void gvm_send_availability_notice(uvm_va_space_t *va_space, NvU32 gpu_idx,
                                  NvU64 available_memory);
void gvm_notice_broadcast_availability(uvm_gpu_t *gpu, NvU64 available_bytes);

NV_STATUS gvm_wait_notice(uvm_va_space_t *va_space, UVM_WAIT_NOTICE_PARAMS *params);

// umfd (user memory fd) — cooperative reclaim registration
NV_STATUS gvm_register_umfd(uvm_va_space_t *va_space);
NV_STATUS gvm_unregister_umfd(uvm_va_space_t *va_space);
NV_STATUS gvm_reclaim_ack(uvm_va_space_t *va_space, NvProcessorUuid uuid);

#endif  // _GVM_DEBUGFS_H
