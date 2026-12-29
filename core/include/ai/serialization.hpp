/**
 * @file serialization.hpp
 * @brief Portable little-endian binary checkpoint serialization (AICP v1) with Strong Exception
 *        Guarantee.
 */

#pragma once

#include "ai/module.hpp"
#include "ai/optimizers.hpp"
#include "ai/schedulers.hpp"

#include <filesystem>
#include <map>
#include <string>

namespace ai::io {

/// Deterministic key-sorted string metadata stored inside AICP checkpoints.
using Metadata = std::map<std::string, std::string>;

/**
 * @brief Saves model parameters, buffers, optional optimizer/scheduler state, and metadata to an
 *        atomic little-endian AICP v1 binary checkpoint with CRC32 trailer.
 *
 * Writes to a sibling temporary file, flushes, closes, and renames over path so any write failure
 * leaves an existing checkpoint intact. Shared/tied Parameter and Tensor pointers are emitted once
 * under their canonical first-appearance dotted path. Strided buffers are materialized to compact
 * Row-Major snapshots without mutating the source module.
 *
 * @param path Destination checkpoint file path (must not refer to an existing directory).
 * @param model Target Module whose named_parameters() and named_buffers() are serialized.
 * @param optimizer Optional decoupled Optimizer whose full internal state is serialized.
 * @param scheduler Optional LRScheduler (when both optimizer and scheduler are non-null, scheduler
 *        must be bound to that exact Optimizer instance).
 * @param metadata Optional key-sorted string metadata dictionary.
 * @throws std::logic_error If module discovery reports null pointers, empty names, colliding names,
 *         or violated parameter invariants.
 * @throws std::invalid_argument If scheduler references a different Optimizer than optimizer, or if
 *         any tensor/parameter is empty.
 * @throws std::runtime_error If the checkpoint file cannot be created, written, or renamed.
 */
void save_checkpoint(const std::filesystem::path& path,
                     Module& model,
                     const Optimizer* optimizer = nullptr,
                     const LRScheduler* scheduler = nullptr,
                     const Metadata& metadata = {});

/**
 * @brief Loads an AICP v1 binary checkpoint into pre-constructed targets with Strong Exception
 *        Guarantee.
 *
 * Validates magic bytes, format version, flags, section mask, exact payload length against EOF
 * (zero trailing bytes), and CRC32 (when flagged) before staging and validating all sections in
 * temporary memory. If any check fails, throws without mutating model parameters, Parameter::grad,
 * buffers, optimizer state, scheduler state, or *out_metadata.
 *
 * When the checkpoint contains optimizer or scheduler sections and the caller passes nullptr, those
 * sections are still fully validated and discarded (weights-only inference loading). Requesting a
 * non-null optimizer or scheduler whose section is absent from the checkpoint throws.
 *
 * @param path Source checkpoint file path.
 * @param model Pre-constructed Module whose named parameter and buffer sets, shapes, and dtypes
 *        must match the checkpoint exactly.
 * @param optimizer Optional pre-constructed Optimizer of matching concrete type and group topology;
 *        validated hyperparameters, groups, step_count, and moment/velocity buffers are restored.
 * @param scheduler Optional pre-constructed LRScheduler of matching concrete type and base_lrs
 *        count; validated hyperparameters, base_lrs, and step_count are restored.
 * @param out_metadata Optional destination overwritten with checkpoint metadata upon success.
 * @throws std::runtime_error On I/O errors, bad magic, unsupported version, unknown flags/sections,
 *         CRC32 mismatch, truncation, trailing bytes, overflowed counts/shapes, duplicate keys, or
 *         non-finite/out-of-domain hyperparameters.
 * @throws std::invalid_argument On missing/extra parameter or buffer keys, shape/dtype mismatches,
 *         requested sections absent from file, or optimizer/scheduler type/topology mismatches.
 * @throws std::logic_error If module discovery reports null pointers, empty names, colliding names,
 *         or violated parameter invariants.
 */
void load_checkpoint(const std::filesystem::path& path,
                     Module& model,
                     Optimizer* optimizer = nullptr,
                     LRScheduler* scheduler = nullptr,
                     Metadata* out_metadata = nullptr);

/**
 * @brief Validates an AICP v1 checkpoint envelope and returns only its metadata section.
 *
 * Verifies file readability, header magic, version, flags, section mask, exact payload length
 * against EOF (zero trailing bytes), and CRC32 trailer (when flagged) before decoding the
 * metadata table. Does not require a pre-constructed Module, Optimizer, or LRScheduler.
 *
 * @param path Source checkpoint file path.
 * @return Key-sorted Metadata dictionary stored in the checkpoint, or an empty map if the
 *         checkpoint omits the metadata section.
 * @throws std::runtime_error On I/O errors, directory paths, bad magic, unsupported version,
 *         unknown flags/sections, CRC32 mismatch, truncation, trailing bytes, overflowed counts
 *         or string lengths, or duplicate metadata keys.
 */
[[nodiscard]] Metadata read_checkpoint_metadata(const std::filesystem::path& path);

}  // namespace ai::io
